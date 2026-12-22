"""Deterministic OpenAI-compatible mock upstream, used for load tests and offline tests.

Env: MOCK_TTFT_MS (default 150), MOCK_CHUNKS (20), MOCK_CHUNK_MS (10).
Run: python -m uvicorn tomato.mock_upstream:app --port 9900
"""
import asyncio
import json
import os
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

app = FastAPI()
TTFT = float(os.getenv("MOCK_TTFT_MS", "150")) / 1000
CHUNKS = int(os.getenv("MOCK_CHUNKS", "20"))
CHUNK_S = float(os.getenv("MOCK_CHUNK_MS", "10")) / 1000


@app.post("/v1/chat/completions")
async def chat(request: Request):
    body = await request.json()
    words = [f"tok{i} " for i in range(CHUNKS)]
    cid = "chatcmpl-" + uuid.uuid4().hex[:12]
    pt = sum(len(str(m.get("content", ""))) for m in body.get("messages", [])) // 4 + 1
    if not body.get("stream"):
        await asyncio.sleep(TTFT + CHUNKS * CHUNK_S)
        return JSONResponse({"id": cid, "object": "chat.completion", "created": int(time.time()), "model": body.get("model"),
                             "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(words)}, "finish_reason": "stop"}],
                             "usage": {"prompt_tokens": pt, "completion_tokens": CHUNKS, "total_tokens": pt + CHUNKS}})

    async def gen():
        await asyncio.sleep(TTFT)
        for i, w in enumerate(words):
            ch = {"id": cid, "object": "chat.completion.chunk", "created": int(time.time()), "model": body.get("model"),
                  "choices": [{"index": 0, "delta": {"content": w} if i else {"role": "assistant", "content": w},
                               "finish_reason": None}]}
            yield f"data: {json.dumps(ch)}\n\n"
            await asyncio.sleep(CHUNK_S)
        yield f"data: {json.dumps({'id': cid, 'object': 'chat.completion.chunk', 'model': body.get('model'), 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]})}\n\n"
        yield f"data: {json.dumps({'id': cid, 'object': 'chat.completion.chunk', 'model': body.get('model'), 'choices': [], 'usage': {'prompt_tokens': pt, 'completion_tokens': CHUNKS, 'total_tokens': pt + CHUNKS}})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")
