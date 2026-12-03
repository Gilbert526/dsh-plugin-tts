"""把指定文本送去本地 TTS，落盘成 wav，方便用耳朵和指标对比。

用法：C:\\Python313\\python.exe probe.py out.wav "要念的文本"
"""
import base64
import json
import sys
import urllib.request

out, text = sys.argv[1], sys.argv[2]
body = json.dumps({"text": text}).encode("utf-8")
req = urllib.request.Request(
    "http://127.0.0.1:7890/tts",
    data=body,
    headers={"Content-Type": "application/json; charset=utf-8"},
)
with urllib.request.urlopen(req, timeout=300) as r:
    data = json.loads(r.read().decode("utf-8"))
open(out, "wb").write(base64.b64decode(data["audio_base64"]))
print(f"wrote {out}  sr={data.get('sample_rate')}  text={text}")
