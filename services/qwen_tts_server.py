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
# 网络用语「w」（笑）：句末的 w 换成波浪号（括号/引号/换行都算句末）。
# 句中单独的 w 不动——那多半是在说这个字母本身。
# 前提是干净的行：w 必须后面跟着收尾标点、行末或串尾。
# ⚠️ 空白里排除换行，否则 `说的 w\n下一行` 这种行末 w 会漏掉。
_W_TILDE = re.compile(
    r"(?<![A-Za-z0-9])w+(?=[^\S\n]*(?:[，。！？!?…~～、；：）)\]」』”"
    r'"】》\n]|$))',
    re.M,
)
# 比较号要在「清 md 残留」之前处理：_MD_NOISE 会把 `>` 当引用符号删掉，
# `064>055>14` 会被念成一串数字。
_GT_LT = re.compile(r"(?<=[\w\u4e00-\u9fa5])\s*([<>])\s*(?=[\w\u4e00-\u9fa5])")
# 开括号紧跟省略号：纯停顿噪音，而且「（……x ~）」三者同现时模型不吐结束符，
# 会一路生成到上限（GPU 满载、服务像卡死）。实测去掉任一个都不触发。
_ELLIPSIS_IN_PAREN = re.compile(r"([（(])\s*(?:…+|\.{3,})\s*")
# 汉字之间的空格：替换掉代码段之后容易留下「在 这个地方」这种断口。
_CJK_GAP = re.compile(r"(?<=[\u4e00-\u9fa5，。！？…；：、])\s+(?=[\u4e00-\u9fa5])")
_END_PUNCT = "。！？!?…"


def token_budget(text):
    """按字数给 generation 一个上限。**不是为了截断正常朗读**，是防止模型遇到
    英文/符号时不吐结束符、一路生成到默认的 2048（≈170 秒音频，表现为卡死）。"""
    return max(64, int(len(text) * 2.7 * 1.6) + 32)


def normalize(text):
    """把 markdown 和换行整理成适合朗读的纯句子。

    完整规则见 docs/text-reading/SPEC.md；这里只保留与「念坏」直接相关的几条。
    """
    s = _W_TILDE.sub("~", str(text))
    s = _CODE_FENCE.sub("。", s)
    s = _MD_LINK.sub(r"\1", s)
    s = _URL.sub("", s)
    # 符号必须赶在 _MD_NOISE 之前（否则 `>` 被当引用符号吃掉）
    s = _GT_LT.sub(lambda m: "大于" if m.group(1) == ">" else "小于", s)
    s = _ELLIPSIS_IN_PAREN.sub(r"\1", s)
    s = _MD_NOISE.sub("", s)
    s = _CJK_GAP.sub("", s)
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
            text=text,
            # "Auto" 而不是 "Chinese"：混了英文的文本用 Chinese 会被念歪、念两遍，
            # 甚至不收敛。这是实测踩过的坑。
            language="Auto",
            voice_clone_prompt=_prompt,
            max_new_tokens=token_budget(text),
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
