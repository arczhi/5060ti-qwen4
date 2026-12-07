#!/usr/bin/env python3
"""Smoke test for the vision path of Qwen4-35B-A3B on llama-server.

Draws a red square, a blue circle and a black rectangle containing the word
"QWEN4", sends it as a base64 image and prints the model's description.

Usage: python3 vision_test.py [port]
Requires Pillow.
"""
import base64
import io
import json
import sys
import time
import urllib.request

from PIL import Image, ImageDraw

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 18080
BASE = f"http://127.0.0.1:{PORT}"

img = Image.new("RGB", (640, 320), "white")
d = ImageDraw.Draw(img)
d.rectangle([30, 30, 300, 290], fill="red")
d.ellipse([340, 30, 610, 290], fill="blue")
d.rectangle([250, 140, 390, 190], fill="black")
d.text((285, 158), "QWEN4", fill="white")
buf = io.BytesIO()
img.save(buf, format="PNG")
b64 = base64.b64encode(buf.getvalue()).decode()

body = {
    "model": "qwen4",
    "max_tokens": 200,
    "temperature": 0.2,
    "stream": False,
    "messages": [{
        "role": "user",
        "content": [
            {"type": "text", "text": "Describe this image: what shapes and colors do you see? What text is inside the black rectangle?"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
        ],
    }],
}
req = urllib.request.Request(
    BASE + "/v1/chat/completions",
    data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json"},
)
t0 = time.time()
with urllib.request.urlopen(req, timeout=600) as r:
    d = json.load(r)
elapsed = time.time() - t0
msg = (d.get("choices") or [{}])[0].get("message", {})
print("elapsed=%.2fs" % elapsed)
print("usage:", d.get("usage"))
print("finish:", (d.get("choices") or [{}])[0].get("finish_reason"))
print("content:", msg.get("content"))
print("reasoning:", (msg.get("reasoning_content") or "")[:300])
