"""Guardrails: Indian PII redaction (reversible), blocked topics, JSON-schema validation.

PII is replaced with typed placeholders (<PHONE_1>, <EMAIL_1>, <AADHAAR_1>, <PAN_1>) before the
request leaves the gateway, so neither the provider nor the trace store ever sees raw
values. The placeholder->value map lives only in request memory and is used to put the
real values back into the response (content and tool-call arguments) for the caller.

Aadhaar matches are checked with the Verhoeff checksum, so random 12-digit numbers
(order IDs, 91-prefixed phone numbers) aren't redacted by mistake. Devanagari digits (०-९)
are normalised first, so Hindi text is covered too.
"""
import functools
import json
import re
import unicodedata

import jsonschema

# ---------------------------------------------------------------- Verhoeff
_D = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5], [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
      [3, 4, 0, 1, 2, 8, 9, 5, 6, 7], [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
      [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3], [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
      [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]
_P = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4], [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
      [8, 9, 1, 6, 0, 4, 3, 5, 2, 7], [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
      [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8]]


def verhoeff_ok(num: str) -> bool:
    c = 0
    for i, ch in enumerate(reversed(num)):
        c = _D[c][_P[i % 8][int(ch)]]
    return c == 0


_ZW = re.compile(r"[\u200b-\u200f\u2060\ufeff]")


def norm_digits(text: str) -> str:
    """Any Unicode decimal digit (Devanagari, Bengali, Tamil, fullwidth...) -> ASCII. Length-preserving."""
    if text.isascii():
        return text
    return "".join(str(unicodedata.decimal(ch)) if ch.isdecimal() and not ch.isascii() else ch for ch in text)


# also "ravi @ gmail.com" and the fullwidth at-sign
EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+ ?[@\uff20] ?[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
# "ravi at gmail dot com", "ravi[at]gmail[dot]com"
EMAIL_OBF = re.compile(r"\b[A-Za-z0-9._%+\-]+\s*(?:\[at\]|\(at\)|\{at\}|\sat\s)\s*[A-Za-z0-9\-]+"
                       r"(?:\s*(?:\[dot\]|\(dot\)|\{dot\}|\sdot\s|\.)\s*[A-Za-z]{2,})+\b", re.IGNORECASE)
# UPI VPA: handle@psp (no TLD, so EMAIL misses it)
# PSP handles: the known list plus the families banks use for new ones (*bank, *pay, *upi, ok*, pt*, wa*, yes*)
UPI = re.compile(r"(?<![\w.\-])[A-Za-z0-9.\-_]{2,}@(?:ok[a-z]+|ybl|ibl|axl|upi|paytm|apl|yapl|pt[a-z]+|icici|sbi|"
                 r"axisbank|kotak|freecharge|airtel|jio|ikwik|naviaxis|slc|fbl|kbl|indus|federal|rbl|cnrb|pnb|"
                 r"sib|boi|ubi|uco|iob|idbi|kmbl|kvb|dcb|dbs|hsbc|citi|scb|fam|jupiteraxis|tapicici|zoicici|"
                 r"rajgovhdfcbank|mahb|cbin|equitas|dlb|tjsb|timecosmos|pingpay|[a-z]*bank|[a-z]*pay|[a-z]*upi|"
                 r"wa[a-z]+|yes[a-z]*|super[a-z]+)(?![\w.])", re.IGNORECASE)
# 13-19 digit runs (optionally grouped): cards (Luhn) or 16-digit Aadhaar VIDs (Verhoeff / keyword)
LONGNUM = re.compile(r"(?<![\d])\d(?:[ \-]?\d){12,18}(?![\d])")
# Aadhaar grouped 4-4-4 with any space/hyphen/dot separators: always redacted (format is unambiguous)
# (separators: any whitespace incl. NBSP, hyphen, en/em dash, dot, slash; up to 3 of them)
AADHAAR_GROUPED = re.compile(r"(?<![\d])(\d{4})[\s\-.\/\u2010-\u2015]{1,3}(\d{4})[\s\-.\/\u2010-\u2015]{1,3}(\d{4})(?![\d])")
# bare 12 digits: Aadhaar if Verhoeff-valid (first digit 2-9) or an Aadhaar keyword is nearby
AADHAAR_BARE = re.compile(r"(?<![\d])\d{12}(?![\d])")
AADHAAR_KW = re.compile(r"(aadh?aa?r|adhar|\buid\b|\bvid\b|आधार)", re.IGNORECASE)
# PAN: 5 letters, 4 digits, 1 letter; any case, optional space/hyphen. (4th-char holder type is not required:
# test values like ABCDE1234F must still be caught.)
PAN = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{5}[ \-.]?\d{4}[ \-.]?[A-Za-z](?![A-Za-z0-9])")
# Indian mobile: optional (+91)/91/0091/0 prefix, 10 digits starting 6-9, any space/hyphen/dot/bracket grouping
# (separators include NBSP, slash and en/em dashes, up to 3 in a row: "98765 - 43210", "+91 - 98765...")
PHONE = re.compile(r"(?<![\d+])(?:\(?(?:\+|00)?91\)?[\s\-.\u2010-\u2015]{0,3}|0)?\(?[6-9]"
                   r"(?:[\s\-.()\/\u2010-\u2015]{0,3}\d){9}(?![\d])")
_DW = {"zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
       "seven": "7", "eight": "8", "nine": "9", "shunya": "0", "ek": "1", "teen": "3", "char": "4", "chaar": "4",
       "paanch": "5", "panch": "5", "chhe": "6", "che": "6", "saat": "7", "aath": "8", "nau": "9",
       "शून्य": "0", "एक": "1", "दो": "2", "तीन": "3", "चार": "4", "पांच": "5", "पाँच": "5", "छह": "6", "छः": "6",
       "सात": "7", "आठ": "8", "नौ": "9"}
_DWALT = "|".join(sorted(map(re.escape, _DW), key=len, reverse=True))
# spoken numbers also say "double seven" / "triple nine"
_REP = r"(?:(?:double|triple|dubble)[\s,\-]+)?"
SPELLED = re.compile(rf"(?<![^\W\d_])(?:{_REP}(?:{_DWALT})[\s,\-]+){{5,11}}{_REP}(?:{_DWALT})(?![^\W\d_])", re.IGNORECASE)

KINDS = ("PHONE", "EMAIL", "AADHAAR", "PAN", "UPI", "CARD")
PLACEHOLDER = re.compile(r"<(PHONE|EMAIL|AADHAAR|PAN|UPI|CARD)_(\d+)>")


_OBF_MARK = re.compile(r"\[at\]|\(at\)|\{at\}|\sat\s", re.IGNORECASE)
_ASCII_WORDS = re.compile(r"[A-Za-z]+")
_DW_ASCII = {k for k in _DW if k.isascii()}


def _ndig(t: str) -> int:
    return sum(t.count(d) for d in "0123456789")


def _n_number_words(t: str) -> int:
    return sum(1 for w in _ASCII_WORDS.findall(t) if w.lower() in _DW_ASCII)


def luhn_ok(num: str) -> bool:
    total, alt = 0, False
    for ch in reversed(num):
        d = int(ch)
        if alt:
            d = d * 2 - 9 if d > 4 else d * 2
        total, alt = total + d, not alt
    return total % 10 == 0


class Redactor:
    def __init__(self):
        self.forward: dict[str, str] = {}  # value -> placeholder
        self.reverse: dict[str, str] = {}  # placeholder -> value
        self.counts = {k: 0 for k in KINDS}

    def _ph(self, kind: str, value: str) -> str:
        if value in self.forward:
            return self.forward[value]
        self.counts[kind] += 1
        ph = f"<{kind}_{self.counts[kind]}>"
        self.forward[value] = ph
        self.reverse[ph] = value
        return ph

    def redact(self, text: str) -> str:
        if not text:
            return text
        text = norm_digits(_ZW.sub("", text))
        # cheap exact prefilters: a pattern is only run when the text holds the minimum it needs to match
        # (an @, an obfuscation marker, enough digits, enough number words); same output, far less regex work
        if "@" in text or "\uff20" in text:
            text = EMAIL.sub(lambda m: self._ph("EMAIL", m.group(0)), text)
        if _OBF_MARK.search(text):
            text = EMAIL_OBF.sub(lambda m: self._ph("EMAIL", m.group(0)), text)
        if "@" in text:
            text = UPI.sub(lambda m: self._ph("UPI", m.group(0)), text)
        nd = _ndig(text)
        if nd < 4 and (text.isascii() and _n_number_words(text) < 6):
            return text  # nothing below can match: PAN needs 4 digits, phone 10, Aadhaar 12, spelled 6 words

        def _long(m):
            d = re.sub(r"\D", "", m.group(0))
            if len(d) == 16 and (verhoeff_ok(d) or AADHAAR_KW.search(text[max(0, m.start() - 40):m.start()])):
                return self._ph("AADHAAR", m.group(0))  # 16-digit Aadhaar Virtual ID
            if luhn_ok(d):
                return self._ph("CARD", m.group(0))
            return m.group(0)

        if nd >= 13:
            text = LONGNUM.sub(_long, text)
        def _grouped(m):
            # classic 4-4-4 with space/hyphen/dot: always Aadhaar. Looser separators (slash, dashes, wide gaps)
            # also appear in invoice/date-like IDs, so those need the checksum or an Aadhaar keyword nearby
            seps = re.sub(r"\d", "", m.group(0))
            if re.fullmatch(r"[ \u00a0\-.]{2,4}", seps) and len(seps) <= 4 or verhoeff_ok("".join(m.groups())) or \
                    AADHAAR_KW.search(text[max(0, m.start() - 40):m.start()]):
                return self._ph("AADHAAR", m.group(0))
            return m.group(0)

        if nd >= 12:
            text = AADHAAR_GROUPED.sub(_grouped, text)

        def _bare(m):
            d = m.group(0)
            if (d[0] in "23456789" and verhoeff_ok(d)) or AADHAAR_KW.search(text[max(0, m.start() - 40):m.start()]):
                return self._ph("AADHAAR", d)
            return d

        if nd >= 12:
            text = AADHAAR_BARE.sub(_bare, text)
        if nd >= 4:
            text = PAN.sub(lambda m: self._ph("PAN", m.group(0)), text)
        if nd >= 10:
            text = PHONE.sub(lambda m: self._ph("PHONE", m.group(0)), text)

        def _spelled(m):
            d, rep = "", 1
            for w in re.findall(rf"double|triple|dubble|{_DWALT}", m.group(0), re.IGNORECASE):
                w = w.lower()
                if w in ("double", "dubble", "triple"):
                    rep = 3 if w == "triple" else 2
                    continue
                d, rep = d + _DW[w] * rep, 1
            ok = (len(d) == 10 and d[0] in "6789") or (len(d) == 12 and d.startswith("91") and d[2] in "6789")
            return self._ph("PHONE", m.group(0)) if ok else m.group(0)

        if not text.isascii() or _n_number_words(text) >= 6:
            text = SPELLED.sub(_spelled, text)
        return text

    @property
    def found(self) -> bool:
        return any(self.counts.values())

    def restore(self, text: str) -> str:
        if not text or not self.reverse:
            return text
        return PLACEHOLDER.sub(lambda m: self.reverse.get(m.group(0), m.group(0)), text)


class StreamRestorer:
    """Restores placeholders in streamed deltas, holding back a partial '<PHO...' tail."""

    def __init__(self, red: Redactor):
        self.red = red
        self.buf = ""

    def feed(self, s: str) -> str:
        if not self.red.reverse:
            return s
        self.buf += s
        cut = self.buf.rfind("<")
        if cut != -1 and ">" not in self.buf[cut:] and len(self.buf) - cut <= 14:
            out, self.buf = self.buf[:cut], self.buf[cut:]
        else:
            out, self.buf = self.buf, ""
        return self.red.restore(out)

    def flush(self) -> str:
        out, self.buf = self.buf, ""
        return self.red.restore(out)


def redact_messages(messages: list, red: Redactor) -> list:
    out = []
    for m in messages:
        m = dict(m)
        c = m.get("content")
        if isinstance(c, str):
            m["content"] = red.redact(c)
        elif isinstance(c, list):
            parts = []
            for p in c:
                if isinstance(p, dict) and p.get("type") == "text":
                    p = {**p, "text": red.redact(p.get("text", ""))}
                parts.append(p)
            m["content"] = parts
        if m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                tc = json.loads(json.dumps(tc))
                fn = tc.get("function") or {}
                if isinstance(fn.get("arguments"), str):
                    fn["arguments"] = red.redact(fn["arguments"])
                tcs.append(tc)
            m["tool_calls"] = tcs
        out.append(m)
    return out


def message_text(m: dict) -> str:
    c = m.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return " ".join(p.get("text", "") for p in c if isinstance(p, dict))
    return ""


def redact_text_for_log(text: str) -> str:
    return Redactor().redact(text)


# ---------------------------------------------------------------- blocked topics
_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_STOP = {"a", "an", "the", "of", "and", "or", "to", "in", "on", "for", "about", "with", "is", "are"}


@functools.lru_cache(maxsize=65536)
def _stem(w: str) -> str:
    w = w.lower()
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    for suf in ("ing", "es", "s"):
        if len(w) > 4 and w.endswith(suf):
            return w[: -len(suf)]
    return w


_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})
_SPACED = re.compile(r"(?<![^\W_])(?:[^\W\d_][\s.\-_*]){2,}[^\W\d_](?![^\W_])")


def topic_normalise(text: str) -> str:
    """Defeat cheap obfuscation before topic checks: NFKC (homoglyph/fullwidth), zero-width chars,
    spaced/dotted letters (c.r.y.p.t.o), and leetspeak inside alphanumeric words (cr1pt0)."""
    t = _ZW.sub("", unicodedata.normalize("NFKC", text or ""))
    t = _SPACED.sub(lambda m: re.sub(r"[\s.\-_*]", "", m.group(0)), t)
    if _LEET_ANY.search(t):  # the leet pattern needs one of 0-9 @ $ to match at all
        t = _LEET_RX.sub(lambda m: m.group(0).translate(_LEET) if _HAS_LETTER.search(m.group(0)) else m.group(0), t)
    return t


_LEET_ANY = re.compile(r"[0-9@$]")
_LEET_RX = re.compile(r"[A-Za-z]*[0-9@$][A-Za-z0-9@$]*")
_HAS_LETTER = re.compile(r"[A-Za-z]")


@functools.lru_cache(maxsize=1024)
def _topic_plan(topics: tuple) -> list:
    out = []
    for t in topics:
        tl = t.lower().strip()
        if tl:
            out.append((t, tl, [_stem(w) for w in _WORD.findall(tl) if w.lower() not in _STOP]))
    return out


def _phrase_at_boundary(low: str, tl: str) -> bool:
    """Same as re.search(rf"(?<![^\\W_]){re.escape(tl)}(?![^\\W_])", low): str.isalnum is exactly [^\\W_]."""
    i, n = low.find(tl), len(tl)
    while i != -1:
        j = i + n
        if (i == 0 or not low[i - 1].isalnum()) and (j >= len(low) or not low[j].isalnum()):
            return True
        i = low.find(tl, i + 1)
    return False


def keyword_topic_hit(text: str, topics: list[str]) -> str | None:
    text = topic_normalise(text)
    words = None
    low = text.lower()
    for t, tl, tw in _topic_plan(tuple(topics)):
        if _phrase_at_boundary(low, tl):
            return t
        if tw:
            if words is None:
                words = {_stem(w) for w in set(_WORD.findall(text))}
            if all(w in words for w in tw):
                return t
    return None


# ---------------------------------------------------------------- JSON schema
def schema_of(response_format: dict | None) -> dict | None:
    if not response_format or response_format.get("type") != "json_schema":
        return None
    js = response_format.get("json_schema") or {}
    return js.get("schema") or js


def strip_fences(text: str) -> str:
    t = (text or "").strip()
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*", "", t)
        t = re.sub(r"\s*```$", "", t)
    return t


def _first_json(text: str):
    t = strip_fences(text)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        m = re.search(r"[\[{].*[\]}]", t, re.S)  # "Here is the JSON: {...}"
        if m:
            return json.loads(m.group(0))
        raise


def validate_json(text: str, schema: dict) -> tuple[bool, str, object]:
    try:
        obj = _first_json(text)
    except json.JSONDecodeError as e:
        return False, f"invalid JSON: {e.msg} at pos {e.pos}", None
    errors = sorted(jsonschema.Draft202012Validator(schema).iter_errors(obj), key=lambda e: list(e.path))
    if errors:
        msgs = [f"at /{'/'.join(map(str, e.path))}: {e.message}" for e in errors[:5]]
        return False, "; ".join(msgs), obj
    return True, "", obj
