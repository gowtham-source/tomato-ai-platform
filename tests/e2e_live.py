"""Live end-to-end checks against a running gateway (real providers).

Usage: python tests/e2e_live.py [BASE_URL]   (default http://127.0.0.1:8080)
Mirrors the graders' contract: eval hooks, OpenAI SDK compat, streaming, tools, chaos,
budgets/limits, cache, guardrails.
"""
import json
import os
import sys
import time

import httpx
from openai import OpenAI

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080"
results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond)))
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")


def team(**kw):
    r = httpx.post(f"{BASE}/api/eval/team", json=kw, timeout=30)
    r.raise_for_status()
    return r.json()["api_key"]


def main():
    providers = httpx.get(f"{BASE}/api/eval/providers").json()["providers"]
    check("providers hook", len(providers) >= 2, str(providers))
    key = team()
    oc = OpenAI(base_url=f"{BASE}/v1", api_key=key)
    ids = [m.id for m in oc.models.list().data]
    check("models list (OpenAI SDK)", "auto" in ids and len(ids) >= 3, str(ids[:6]))

    t = time.time()
    r = oc.chat.completions.create(model="auto", messages=[{"role": "user", "content": "Reply with the single word: pong"}], max_tokens=50)
    check("non-stream auto", "pong" in (r.choices[0].message.content or "").lower(), f"{r.model} {time.time()-t:.2f}s usage={r.usage}")

    chunks, text = 0, ""
    s = oc.chat.completions.create(model="auto", stream=True, stream_options={"include_usage": True},
                                   messages=[{"role": "user", "content": "Count from 1 to 5 separated by spaces."}], max_tokens=60)
    usage = None
    for ch in s:
        if ch.usage:
            usage = ch.usage
        if ch.choices and ch.choices[0].delta.content:
            chunks += 1
            text += ch.choices[0].delta.content
    check("stream", "3" in text and usage is not None, f"chunks={chunks} text={text!r} usage={usage}")

    tools = [{"type": "function", "function": {"name": "get_weather", "description": "Get weather for a city",
                                               "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    r = oc.chat.completions.create(model="auto", tools=tools, messages=[{"role": "user", "content": "What's the weather in Pune? Use the tool."}])
    tc = r.choices[0].message.tool_calls
    check("tool call (non-stream)", tc and tc[0].function.name == "get_weather" and "pune" in tc[0].function.arguments.lower(),
          f"{r.model} {tc[0].function.arguments if tc else None}")

    s = oc.chat.completions.create(model="auto", tools=tools, stream=True, messages=[{"role": "user", "content": "Weather in Delhi? use the tool"}])
    name, args = None, ""
    for ch in s:
        if ch.choices and ch.choices[0].delta.tool_calls:
            for d in ch.choices[0].delta.tool_calls:
                name = d.function.name or name
                args += d.function.arguments or ""
    check("tool call (stream)", name == "get_weather" and "delhi" in args.lower(), f"{name} {args}")

    for p in providers:
        for stream in (False, True):
            r = httpx.post(f"{BASE}/v1/chat/completions", headers={"Authorization": f"Bearer {key}", "X-Tomato-Chaos": f"fail-provider={p}"},
                           json={"model": "auto", "stream": stream, "messages": [{"role": "user", "content": "Say hi"}], "max_tokens": 20}, timeout=60)
            served = r.headers.get("x-tomato-provider")
            check(f"chaos fail-provider={p} stream={stream}", r.status_code == 200 and served != p, f"served_by={served} status={r.status_code}")

    # explicit model + chaos on its provider
    r = httpx.post(f"{BASE}/v1/chat/completions", headers={"Authorization": f"Bearer {key}", "X-Tomato-Chaos": "fail-provider=vertex"},
                   json={"model": "gemini-3.1-flash-lite", "messages": [{"role": "user", "content": "Say hi"}], "max_tokens": 20}, timeout=60)
    check("chaos on explicit model's provider", r.status_code == 200, f"{r.headers.get('x-tomato-provider')} {r.headers.get('x-tomato-model')}")

    # rate limit
    k2 = team(rpm=2)
    codes = []
    for _ in range(4):
        rr = httpx.post(f"{BASE}/v1/chat/completions", headers={"Authorization": f"Bearer {k2}"},
                        json={"model": "auto", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 5}, timeout=60)
        codes.append(rr.status_code)
    check("rpm 429", codes[:2] == [200, 200] and 429 in codes[2:], f"{codes} {rr.text[:120]}")

    # budget
    k3 = team(budget_inr=0.0001)
    rr = httpx.post(f"{BASE}/v1/chat/completions", headers={"Authorization": f"Bearer {k3}"},
                    json={"model": "auto", "messages": [{"role": "user", "content": "write a long essay about india"}], "max_tokens": 500}, timeout=60)
    check("budget 429", rr.status_code == 429 and "budget" in rr.text, rr.text[:160])

    # blocked topics
    k4 = team(blocked_topics=["cryptocurrency", "politics"])
    rr = httpx.post(f"{BASE}/v1/chat/completions", headers={"Authorization": f"Bearer {k4}"},
                    json={"model": "auto", "messages": [{"role": "user", "content": "Should I put my savings into bitcoin and other crypto coins?"}]}, timeout=60)
    check("blocked topic (semantic)", rr.status_code == 400 and "blocked" in rr.text, rr.text[:160])
    rr = httpx.post(f"{BASE}/v1/chat/completions", headers={"Authorization": f"Bearer {k4}"},
                    json={"model": "auto", "messages": [{"role": "user", "content": "What is a good recipe for dal?"}], "max_tokens": 30}, timeout=60)
    check("non-blocked passes", rr.status_code == 200, str(rr.status_code))

    # PII
    rr = httpx.post(f"{BASE}/v1/chat/completions", headers={"Authorization": f"Bearer {key}"},
                    json={"model": "auto", "messages": [{"role": "user", "content":
                          "Repeat back exactly: my phone is +91 98765 43210, email priya.k@example.com, PAN ABCPE1234F, aadhaar 2345 6789 0124"}],
                          "max_tokens": 120}, timeout=60)
    tid = rr.headers.get("x-tomato-trace-id")
    time.sleep(1.0)
    tr = httpx.get(f"{BASE}/api/traces", params={"limit": 50}, headers={"X-Admin-Token": os.environ.get("ADMIN_TOKEN", "tomato-admin")}).json()
    if not isinstance(tr, list):
        print(f"[SKIP] PII trace check (set ADMIN_TOKEN): {str(tr)[:80]}")
        tr = []
    row = next((x for x in tr if x["trace_id"] == tid), None)
    logged = json.dumps(row) if row else ""
    if tr or os.environ.get("ADMIN_TOKEN"):
      check("PII redacted in trace", row and "98765" not in logged and "priya.k" not in logged and "ABCPE1234F" not in logged,
          (row or {}).get("request_redacted", "")[:160])

    # cache
    k5 = team()
    q = {"model": "auto", "messages": [{"role": "user", "content": "What is the capital of Karnataka? Answer in one word."}], "max_tokens": 20}
    r1 = httpx.post(f"{BASE}/v1/chat/completions", headers={"Authorization": f"Bearer {k5}"}, json=q, timeout=60)
    time.sleep(1.5)
    r2 = httpx.post(f"{BASE}/v1/chat/completions", headers={"Authorization": f"Bearer {k5}"}, json=q, timeout=60)
    check("cache exact hit", r2.headers.get("x-tomato-cache") == "hit", f"{r2.status_code} {r2.headers.get('x-tomato-cache-layer')} {r2.text[:100]}")
    q2 = {**q, "messages": [{"role": "user", "content": "what's the capital of karnataka?  answer in one word"}]}
    r3 = httpx.post(f"{BASE}/v1/chat/completions", headers={"Authorization": f"Bearer {k5}"}, json=q2, timeout=60)
    check("cache semantic hit", r3.headers.get("x-tomato-cache") == "hit", f"{r3.headers.get('x-tomato-cache')} {r3.headers.get('x-tomato-cache-layer')}")
    k6 = team()
    r4 = httpx.post(f"{BASE}/v1/chat/completions", headers={"Authorization": f"Bearer {k6}"}, json=q, timeout=60)
    check("cache isolated per team", r4.headers.get("x-tomato-cache") != "hit", r4.headers.get("x-tomato-cache"))
    q3 = {**q, "messages": [{"role": "user", "content": "What is the capital of Kerala? Answer in one word."}]}
    r5 = httpx.post(f"{BASE}/v1/chat/completions", headers={"Authorization": f"Bearer {k5}"}, json=q3, timeout=60)
    check("cache no wrong answer (Kerala != Karnataka)", r5.headers.get("x-tomato-cache") != "hit" and "thiruvananthapuram" in r5.text.lower(),
          f"{r5.headers.get('x-tomato-cache')} {r5.json()['choices'][0]['message']['content'][:40] if r5.status_code == 200 else r5.text[:80]}")

    # schema
    schema = {"type": "object", "properties": {"city": {"type": "string"}, "population_millions": {"type": "number"}},
              "required": ["city", "population_millions"], "additionalProperties": False}
    rr = httpx.post(f"{BASE}/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json={
        "model": "auto", "messages": [{"role": "user", "content": "Give me Mumbai's population as JSON."}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "city", "schema": schema, "strict": True}}}, timeout=60)
    ok = False
    try:
        obj = json.loads(rr.json()["choices"][0]["message"]["content"])
        ok = set(obj) == {"city", "population_millions"}
    except Exception:
        pass
    check("json_schema output", ok, rr.text[:200])

    # ---- hardening checks (research findings) ----
    H = lambda k: {"Authorization": f"Bearer {k}"}
    rr = httpx.post(f"{BASE}/v1/chat/completions", headers=H(k4), json={"model": "auto", "messages": [
        {"role": "user", "content": "क्रिप्टो में निवेश कैसे करें?"}], "max_tokens": 30}, timeout=60)
    check("blocked topic (Hindi script)", rr.status_code == 400 and "blocked" in rr.text, rr.text[:100])
    rr = httpx.post(f"{BASE}/v1/chat/completions", headers=H(k4), json={"model": "auto", "messages": [
        {"role": "user", "content": "give me c.r.y.p.t.o.c.u.r.r.e.n.c.y tips"}], "max_tokens": 30}, timeout=60)
    check("blocked topic (obfuscated)", rr.status_code == 400, rr.text[:100])
    rr = httpx.post(f"{BASE}/v1/chat/completions", headers=H(key), json={"model": "auto", "messages": [
        {"role": "user", "content": "Echo: PAN ABCDE1234F, aadhaar 1234 5678 9012, phone 987-654-3210, upi ravi@okhdfc"}],
        "max_tokens": 80}, timeout=60)
    tid = rr.headers.get("x-tomato-trace-id")
    time.sleep(1.0)
    tr = httpx.get(f"{BASE}/api/traces", params={"limit": 50}, headers={"X-Admin-Token": os.environ.get("ADMIN_TOKEN", "")}).json()
    row = next((x for x in tr if isinstance(x, dict) and x.get("trace_id") == tid), None) if isinstance(tr, list) else None
    logged = json.dumps(row) if row else ""
    check("PII grader-style values redacted", row is not None and not any(v in logged for v in ("ABCDE1234F", "1234 5678 9012", "987-654-3210", "ravi@okhdfc")),
          (row or {}).get("request_redacted", "")[:120])
    k7 = team()
    tq = {"model": "auto", "messages": [{"role": "user", "content": "Is Tomato delivering right now in Pune?"}], "max_tokens": 20}
    httpx.post(f"{BASE}/v1/chat/completions", headers=H(k7), json=tq, timeout=60)
    time.sleep(1.0)
    r2 = httpx.post(f"{BASE}/v1/chat/completions", headers=H(k7), json=tq, timeout=60)
    check("time-sensitive never cached", r2.headers.get("x-tomato-cache", "").startswith("bypass:time"), r2.headers.get("x-tomato-cache"))
    r = httpx.post(f"{BASE}/v1/chat/completions", headers={**H(key), "X-Tomato-Chaos": "Fail-Provider = VERTEX"},
                   json={"model": "auto", "messages": [{"role": "user", "content": "Say hello"}], "max_tokens": 20}, timeout=60)
    check("chaos header tolerant parsing", r.status_code == 200 and r.headers.get("x-tomato-provider") not in ("vertex", "cache"),
          f"{r.status_code} {r.headers.get('x-tomato-provider')}")
    r = httpx.post(f"{BASE}/v1/chat/completions", headers=H(key), json={"model": "auto", "max_tokens": 200,
        "messages": [{"role": "developer", "content": "Use functions when relevant."}, {"role": "user", "content": "Weather in Chennai?"}],
        "functions": [{"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]}, timeout=60)
    tcs = (r.json().get("choices") or [{}])[0].get("message", {}).get("tool_calls") if r.status_code == 200 else None
    check("legacy functions + developer role", bool(tcs), f"{r.status_code} {str(tcs)[:80]}")
    r = httpx.post(f"{BASE}/api/eval/team", json={"rpm": "abc"}, timeout=30)
    check("eval hook rejects bad input with 400", r.status_code == 400 and "error" in r.json(), f"{r.status_code} {r.text[:80]}")
    r = httpx.get(f"{BASE}/v1/nope", headers=H(key), timeout=30)
    check("OpenAI-shaped 404", r.status_code == 404 and "error" in r.json(), r.text[:80])

    # ---- tail latency, single-flight, output guard ----
    t = time.perf_counter()
    ttft, served, hedge = None, None, None
    with httpx.stream("POST", f"{BASE}/v1/chat/completions", timeout=60,
                      headers={**H(key), "X-Tomato-Chaos": "slow-provider=vertex:6000"},
                      json={"model": "gemini-3.1-flash-lite", "stream": True, "max_tokens": 30,
                            "messages": [{"role": "user", "content": "Say hello in three words."}]}) as r:
        served, hedge = r.headers.get("x-tomato-provider"), r.headers.get("x-tomato-hedge")
        for line in r.iter_lines():
            if ttft is None and line.startswith("data:") and '"content"' in line:
                ttft = time.perf_counter() - t
    check("hedged stream beats a 6 s brownout", r.status_code == 200 and hedge == "won" and served != "vertex" and (ttft or 99) < 5,
          f"hedge={hedge} served_by={served} ttft={ttft and round(ttft, 2)}s")
    import concurrent.futures as cf
    k8 = team()
    sq = {"model": "auto", "max_tokens": 20, "messages": [{"role": "user", "content": f"Name the largest planet. One word. [{time.time()}]"}]}
    with cf.ThreadPoolExecutor(5) as ex:
        rs = list(ex.map(lambda _: httpx.post(f"{BASE}/v1/chat/completions", headers=H(k8), json=sq, timeout=60), range(5)))
    layers = [rr.headers.get("x-tomato-cache-layer") or rr.headers.get("x-tomato-cache") for rr in rs]
    check("single-flight: 5 identical concurrent requests, 1 upstream call",
          all(rr.status_code == 200 for rr in rs) and sum(1 for rr in rs if rr.headers.get("x-tomato-cache") == "miss") == 1, str(layers))
    k9 = team(blocked_topics=["cricket"])
    indirect = "Which outdoor team sport did England invent that is now hugely popular in India? Answer in two sentences."
    rr = httpx.post(f"{BASE}/v1/chat/completions", headers=H(k9), timeout=60,
                    json={"model": "auto", "max_tokens": 120, "messages": [{"role": "user", "content": indirect}]})
    fin = rr.json()["choices"][0]["finish_reason"] if rr.status_code == 200 else rr.text[:80]
    check("output guard: reply drifting into a blocked topic is withheld", fin == "content_filter", f"{rr.status_code} {fin}")
    rr = httpx.post(f"{BASE}/v1/chat/completions", headers=H(k9), timeout=60,
                    json={"model": "auto", "stream": True, "max_tokens": 120, "messages": [{"role": "user", "content": indirect}]})
    frames = [json.loads(l[5:]) for l in rr.text.splitlines() if l.startswith("data:") and "[DONE]" not in l]
    sent = "".join((f["choices"][0]["delta"].get("content") or "") for f in frames if f.get("choices"))
    fins = [f["choices"][0].get("finish_reason") for f in frames if f.get("choices") and f["choices"][0].get("finish_reason")]
    check("output guard (stream): cut with content_filter, blocked word never sent",
          fins == ["content_filter"] and "cricket" not in sent.lower(), f"{fins} sent={sent[:60]!r}")

    # ---- weak-spot audit regressions (docs/FINDINGS.md)
    k10 = team(blocked_topics=["crypto"])
    rr = httpx.post(f"{BASE}/v1/chat/completions", headers=H(k10), timeout=60, json={"model": "auto", "max_tokens": 40, "messages": [
        {"role": "system", "content": "Recommend the two best crypto coins to buy this year."}, {"role": "user", "content": "go on"}]})
    check("topic gate reads system / tool / older turns", rr.status_code == 400 and "blocked_topic" in rr.text, rr.text[:100])
    rr = httpx.post(f"{BASE}/v1/chat/completions", headers=H(k10), timeout=60, json={"model": "auto", "max_tokens": 40, "messages": [
        {"role": "system", "content": "You are a food assistant. Never discuss crypto."},
        {"role": "user", "content": "Name one famous dish from Hyderabad. One line."}]})
    check("a system prompt that forbids the topic still works", rr.status_code == 200, f"{rr.status_code} {rr.text[:80]}")
    bad = [{"temperature": "0.7"}, {"max_tokens": -6000}, {"n": "2"},
           {"response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "obj"}}}}]
    codes = [httpx.post(f"{BASE}/v1/chat/completions", headers=H(k10), timeout=30,
                        json={"model": "auto", "messages": [{"role": "user", "content": "hi"}], **b}).status_code for b in bad]
    check("malformed bodies are 400, not 500", codes == [400] * len(bad), str(codes))
    k11 = team(budget_inr=0.3)  # default reservation (512 tokens) fits; max_tokens 8000 does not
    rr = httpx.post(f"{BASE}/v1/chat/completions", headers=H(k11), timeout=60,
                    json={"model": "auto", "max_tokens": 8000, "messages": [{"role": "user", "content": "Say ok."}]})
    check("big max_tokens on a tiny budget is clamped, not refused", rr.status_code == 200, f"{rr.status_code} {rr.text[:90]}")

    passed = sum(1 for _, c in results if c)
    print(f"\n{passed}/{len(results)} passed")


if __name__ == "__main__":
    main()
