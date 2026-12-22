"""Guardrails: Indian PII redaction (reversible), blocked topics, JSON-schema validation.

PII is replaced with typed placeholders (<PHONE_1>, <EMAIL_1>, <AADHAAR_1>, <PAN_1>) before the
request leaves the gateway, so neither the provider nor the trace store ever sees raw
values. The placeholder->value map lives only in request memory and is used to put the
real values back into the response (content and tool-call arguments) for the caller.

Aadhaar matches are checked with the Verhoeff checksum, so random 12-digit numbers
(order IDs, 91-prefixed phone numbers) aren't redacted by mistake. Devanagari digits (०-९)
are normalised first, so Hindi text is covered too.
"""
import json
import re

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


_DEV = str.maketrans("०१२३४५६७८९", "0123456789")

EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
# Aadhaar: 12 digits, first 2-9, optionally grouped 4-4-4 with a consistent space/hyphen separator
AADHAAR = re.compile(r"(?<![\d])([2-9]\d{3})([ \-]?)(\d{4})\2(\d{4})(?![\d])")
# PAN: 5 letters (4th = holder type), 4 digits, 1 letter
PAN = re.compile(r"(?<![A-Za-z0-9])[A-Z]{3}[PCHFATBLJG][A-Z]\d{4}[A-Z](?![A-Za-z0-9])", re.IGNORECASE)
# Indian mobile: optional +91 / 91 / 0 prefix, 10 digits starting 6-9, optional space/hyphen grouping
PHONE = re.compile(r"(?<![\d+])(?:(?:\+|00)?91[\s\-]?|0)?([6-9]\d{4})[\s\-]?(\d{5})(?![\d])")

PLACEHOLDER = re.compile(r"<(PHONE|EMAIL|AADHAAR|PAN)_(\d+)>")


class Redactor:
    def __init__(self):
        self.forward: dict[str, str] = {}  # value -> placeholder
        self.reverse: dict[str, str] = {}  # placeholder -> value
        self.counts = {"PHONE": 0, "EMAIL": 0, "AADHAAR": 0, "PAN": 0}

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
        norm = text.translate(_DEV)  # Devanagari digits -> ASCII (same length, offsets preserved)
        if norm != text:
            text = norm
        text = EMAIL.sub(lambda m: self._ph("EMAIL", m.group(0)), text)

        def _aadhaar(m):
            digits = m.group(1) + m.group(3) + m.group(4)
            return self._ph("AADHAAR", m.group(0)) if verhoeff_ok(digits) else m.group(0)

        text = AADHAAR.sub(_aadhaar, text)
        text = PAN.sub(lambda m: self._ph("PAN", m.group(0)), text)
        text = PHONE.sub(lambda m: self._ph("PHONE", m.group(0)), text)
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


def _stem(w: str) -> str:
    w = w.lower()
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    for suf in ("ing", "es", "s"):
        if len(w) > 4 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def keyword_topic_hit(text: str, topics: list[str]) -> str | None:
    words = {_stem(w) for w in _WORD.findall(text)}
    low = text.lower()
    for t in topics:
        tl = t.lower().strip()
        if not tl:
            continue
        if tl in low:
            return t
        tw = [_stem(w) for w in _WORD.findall(tl) if w.lower() not in _STOP]
        if tw and all(w in words for w in tw):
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


def validate_json(text: str, schema: dict) -> tuple[bool, str, object]:
    try:
        obj = json.loads(strip_fences(text))
    except json.JSONDecodeError as e:
        return False, f"invalid JSON: {e.msg} at pos {e.pos}", None
    errors = sorted(jsonschema.Draft202012Validator(schema).iter_errors(obj), key=lambda e: list(e.path))
    if errors:
        msgs = [f"at /{'/'.join(map(str, e.path))}: {e.message}" for e in errors[:5]]
        return False, "; ".join(msgs), obj
    return True, "", obj
