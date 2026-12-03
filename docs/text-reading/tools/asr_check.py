"""把 lexicon_probe 落盘的 wav 逐条转写回来 —— 用 ASR 当耳朵，
验证 TTS 到底把「CUDA」「5 2 1 6 3」「handoff.md」念成了什么。

用法：C:\\Python313\\python.exe asr_check.py [目录]
"""
import base64
import json
import os
import sys
import urllib.request
import uuid

ASR = "http://127.0.0.1:8787/v1/audio/transcriptions"
DIR = sys.argv[1] if len(sys.argv) > 1 else "lex"


def transcribe(path):
    boundary = "----dsh" + uuid.uuid4().hex
    with open(path, "rb") as f:
        audio = f.read()
    parts = []
    parts.append(
        (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; filename="a.wav"\r\n'
            "Content-Type: audio/wav\r\n\r\n"
        ).encode()
        + audio
        + b"\r\n"
    )
    parts.append(
        (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="response_format"\r\n\r\njson\r\n'
        ).encode()
    )
    body = b"".join(parts) + f"--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        ASR,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read().decode("utf-8"))


base = os.path.dirname(os.path.abspath(__file__))
folder = os.path.join(base, DIR)
files = sorted(f for f in os.listdir(folder) if f.endswith(".wav"))
rows = []
for f in files:
    try:
        data = transcribe(os.path.join(folder, f))
        rows.append({"wav": f[:-4], "heard": data.get("text", "")})
    except Exception as e:  # noqa: BLE001
        rows.append({"wav": f[:-4], "heard": f"!! {e}"})

out = os.path.join(base, f"asr_result_{DIR}.json")
with open(out, "w", encoding="utf-8") as fh:
    json.dump(rows, fh, ensure_ascii=False, indent=1)
print(f"wrote {out} ({len(rows)} rows)")

