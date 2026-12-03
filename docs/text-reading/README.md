# text-reading

把「中文里夹代码」的文本，清洗成 TTS 真的能念对的口语。

> 「日志在 `qwen_tts_server.py:247`，端口 `52163`，`XVEC=False`，见 §3.2。」
>
> 不处理：读成一串下划线、五万二千一百六十三、XVEC 黏成一块。
> 处理后：日志在这个文件的第二百四十七行，端口五二一六三，ex vec 是假，见三点二节。

---

## 为什么需要这个

中文 TTS 遇到代码会出三类问题，**都不是调参能解决的**：

| 现象 | 例子 | 实测结果 |
|---|---|---|
| 符号/英文导致过量生成 | `写好了：ISSUES.` | 12 字合成出 6.5 秒音频 |
| 数字当数值念 | `端口 52163` | 读成「五万二千一百六十三」 |
| 英汉连读出字 | `这张图是 jpeg 格式` | 读成「这批个折饰」 |
| 字母串黏连 | `XVEC` | 读成一坨；`X V E C` 才清楚 |
| 引号长停顿 | `念「ex vec」` | 引号处空一大段 |

这些**只能靠改写送进模型的文本**解决。本目录就是那套改写规则，以及支撑它们的实测记录。

完整规则见 [SPEC.md](./SPEC.md)，每条规则的实验依据见 [EVIDENCE.md](./EVIDENCE.md)。

---

## 三层管线

```
markdown 原文
  │
  ├─ 结构层   判「这是什么结构」→ 代码块/表格/分隔线丢弃，列表引用补标点
  ├─ 形状层   判「这个 token 是什么形状」→ 路径/文件名/命令/数字/标识符
  └─ 读音层   纯文本上的词典、中文数字、符号、单位、比值
```

**结构信息只在第一层存在**，剥完符号就没了；读音规则放最后一层，
因为它迭代最快（改完重启一个服务，不用重建前端）。

---

## 用法

### Python（服务端那一半，本目录自带）

```python
import sys
sys.path.insert(0, "python")
from text_norm import normalize

normalize("端口是 52163，CUDA 跑满 8GB 用了 200ms。")
# '端口是五二一六三，kuda 跑满 8 G 用了 200 毫秒。'

normalize("单测 24/24 通过，第 2985 行有问题。")
# '单测全部 24 个通过，第二千九百八十五行有问题。'

normalize("这张图是 jpeg 格式，见 §3.2。")
# '这张图是 jay peg 格式，见 3.2 节。'
```

只依赖标准库，不装任何东西。

**词典**在 `python/lexicon.json`，改完重启即可，不用改代码：

```json
{
  "aliases":   { "CUDA": "kuda", "XVEC": "ex vec", "jpeg": "jay peg" },
  "ext_spell": { "jpg": "jay peg", "json": "json", "png": "p n g" },
  "units":     { "Hz": "赫兹", "ms": "毫秒", "GB": "G" }
}
```

- `aliases`：正文里的词 → 念法（小写 key 自动补全大写变体）
- `ext_spell`：文件后缀 → 念法（值等于 key 表示「当单词念，别拆字母」）
- `units`：数字后的单位

### JavaScript（客户端那一半）

在 `js/reading-text.js`（待补）。它处理的是**还没被剥掉反引号的 markdown**，
`python/` 那一半处理的是**已经变成纯文本的句子**，两者不重叠。

---

## 验证方式（重要）

**文本规则可以单测，模型行为不能。** 你必须真的合成出来听。

```bash
cd python && python test_text_norm.py     # 规则单测，不需要模型
```

```bash
python tools/probe_tts.py out.wav "端口是 52163"   # 打本地 TTS 服务
python tools/asr_check.py 目录/                     # 用 whisper 转写回来对照
```

### ASR 只能当参考，不能当判据

实测踩过的坑：`X V E C` 转写回来有时是 `XVC`（少一个字母），
但人耳听明明是分开的；`j p e g` 和 `jpeg` 转写出来一模一样。
**ASR 分不清字母序列**——它和你耳朵冲突时，信耳朵。

这套规则里几乎每一条，都是「先测出模型实际念什么，再去改文本」得来的，
不是设计出来的。EVIDENCE.md 里记了每条的失败尝试。

---

## 目录

```
SPEC.md              规则正文（决策表 + 判据）
EVIDENCE.md          实测记录：每条规则试过什么、为什么长这样
python/text_norm.py  服务端实现（纯标准库）
python/lexicon.json  词典
python/test_text_norm.py  单测（38 条）
tools/probe_tts.py   直接打 TTS 服务落盘 wav
tools/asr_check.py   批量转写回来对照
```

---

## 已知边界

- 代码块整块丢弃，所以「把代码念出来」做不到（需要单独模式）
- 裸文本里的普通英文词不处理，只拆驼峰
- `03/12` 这种「B 比较大」的日期会被当成比值
- 词根阈值写死在代码里（`NAMING_MAX_ROOTS = 2`），没做 UI

## License

MIT
