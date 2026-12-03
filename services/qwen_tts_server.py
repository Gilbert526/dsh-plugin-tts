"""本地 Qwen3-TTS 常驻服务 —— dsh-plugin-tts 的 qwen3-tts 后端参考实现。

插件只负责「连上来发请求」，这个服务负责「拿着模型把字念出来」。
协议故意做成和 cosy-server.py 一样，所以插件那边不用为它写任何特殊逻辑：

    GET  /health   -> {"ok": true}
    GET  /voices   -> {"voices": ["..."], "count": 1}
    POST /tts      -> {"audio_base64": "...", "sample_rate": 24000}
        请求体：{"text": "...", "voice": "..."}   # voice 目前只用于挑选参考音

准备：
    pip install qwen-tts soundfile torch
    # CUDA 版 torch 要从 PyTorch 自己的源装，PyPI 上那个是 CPU 版：
    # pip install torch --index-url https://download.pytorch.org/whl/cu128

运行：
    python qwen_tts_server.py            # 默认 7890 端口，0.6b 模型
    python qwen_tts_server.py 7890 0.6b  # 显式指定端口和模型档位

在插件里：提供者选 Qwen3-TTS，服务地址填 http://127.0.0.1:7890。

关于参考音：
    这个服务靠「给一段音频 + 它的逐字稿」来克隆声线（零样本，不需要训练）。
    Qwen3-TTS 的 Base 模型就是按 3 秒设计的，太长不会更好，反而可能带进噪声。
    把想克隆的音频放到本文件旁边，命名 example.wav，然后把下面 REF_TEXT
    改成一字不差的那段话。
"""

import atexit
import base64
import io
import json
import os
import re
import sys
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

HERE = os.path.dirname(os.path.abspath(__file__))

# 官方模型 id 会自动下载到 HF 缓存；也可以直接给本地目录。
# 用环境变量覆盖，方便模型放在别的盘上。
MODELS = {
    "1.7b": os.environ.get("QWEN_TTS_MODEL_1_7B", "Qwen/Qwen3-TTS-12Hz-1.7B-Base"),
    "0.6b": os.environ.get("QWEN_TTS_MODEL_0_6B", "Qwen/Qwen3-TTS-12Hz-0.6B-Base"),
}
MODEL_KEY = sys.argv[2].lower() if len(sys.argv) > 2 else "0.6b"
MODEL = MODELS.get(MODEL_KEY, MODELS["0.6b"])

# 参考音：3 秒左右的人声，别用静音或合成音。
REF = os.environ.get("QWEN_TTS_REF", os.path.join(HERE, "example.wav"))
# 必须和 REF 里说的话一字不差，否则克隆出来的音色会飘。
REF_TEXT = os.environ.get("QWEN_TTS_REF_TEXT", "")

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 7890
SEED = int(os.environ.get("QWEN_TTS_SEED", "20260101"))

_model = None
_prompt = None
_lock = threading.Lock()


def load():
    global _model, _prompt
    if not os.path.exists(REF):
        print(f"参考音不存在：{REF}\n请把一段人声放到这个位置，或设置 QWEN_TTS_REF。", flush=True)
        raise SystemExit(2)
    if not REF_TEXT.strip():
        print("缺少参考音的逐字稿：请设置 QWEN_TTS_REF_TEXT（或改本文件里的 REF_TEXT）。", flush=True)
        raise SystemExit(2)
    print(f"loading {MODEL} ...", flush=True)
    _model = Qwen3TTSModel.from_pretrained(MODEL, device_map="cuda:0", dtype=torch.bfloat16)
    _prompt = _model.create_voice_clone_prompt(ref_audio=REF, ref_text=REF_TEXT)
    print("ready", flush=True)


_CODE_FENCE = re.compile(r"```.*?```", re.S)
_MD_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_MD_NOISE = re.compile(r"[*_`#>|]+")
_URL = re.compile(r"https?://\S+")
# 网络用语「w」（笑）：独立的 w（前后都不是字母数字）换成波浪号。
# 不能要求前面是汉字——插件按长度分块后，w 可能落在块首。
_W_TILDE = re.compile(r"(?<![A-Za-z0-9])w+(?![A-Za-z0-9])")
# 汉字之间的空格：替换掉代码段之后容易留下「在 这个地方」这种断口。
_CJK_GAP = re.compile(r"(?<=[\u4e00-\u9fa5，。！？…；：、])\s+(?=[\u4e00-\u9fa5])")
_END_PUNCT = "。！？!?…"


def normalize(text):
    """把 markdown 和换行整理成适合朗读的纯句子。"""
    s = _W_TILDE.sub("~", text)
    s = _CODE_FENCE.sub("。", s)
    s = _MD_LINK.sub(r"\1", s)
    s = _URL.sub("", s)
    s = _MD_NOISE.sub("", s)
    out = []
    for line in s.splitlines():
        line = line.strip()
        if not line:
            continue
        if line[-1] not in _END_PUNCT:
            line += "。"
        out.append(line)
    return "".join(out)


def synth(text):
    with _lock:
        torch.manual_seed(SEED)
        wavs, sr = _model.generate_voice_clone(
            text=text, language="Chinese", voice_clone_prompt=_prompt
        )
    buf = io.BytesIO()
    sf.write(buf, wavs[0], sr, format="WAV")
    return base64.b64encode(buf.getvalue()).decode("ascii"), int(sr)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._json({"ok": True})
        elif self.path == "/voices":
            self._json({"voices": ["example"], "count": 1})
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        if self.path != "/tts":
            self._json({"error": "not found"}, 404)
            return
        length = int(self.headers.get("Content-Length") or 0)
        try:
            data = json.loads(self.rfile.read(length) or b"{}")
        except Exception:
            self._json({"error": "bad json"}, 400)
            return
        text = normalize(str(data.get("text") or ""))
        if not text:
            self._json({"error": "empty text"}, 400)
            return
        try:
            audio_b64, sr = synth(text)
            self._json({"audio_base64": audio_b64, "sample_rate": sr})
        except Exception as exc:  # noqa: BLE001
            print("synth failed:", exc, flush=True)
            self._json({"error": str(exc)}, 500)


def write_pidfile():
    """把自己的 pid 写下来，DSH 重启后 host 能认出这个遗留进程。"""
    path = os.environ.get("DSH_TTS_PIDFILE", "")
    if not path:
        return
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(str(os.getpid()))
        atexit.register(lambda: os.path.exists(path) and os.remove(path))
    except OSError:
        pass


class Server(ThreadingHTTPServer):
    # Windows 的 SO_REUSEADDR 允许多个进程绑同一端口，全都「启动成功」但只有
    # 最早那个收连接——每次启动都叠一个僵尸。关掉，端口被占时直接失败退出。
    allow_reuse_address = False
    daemon_threads = True


if __name__ == "__main__":
    write_pidfile()
    load()
    try:
        server = Server(("127.0.0.1", PORT), Handler)
    except OSError as exc:
        print(f"端口 {PORT} 已被占用，本实例退出：{exc}", flush=True)
        raise SystemExit(1)
    print(f"listening on http://127.0.0.1:{PORT}", flush=True)
    server.serve_forever()
