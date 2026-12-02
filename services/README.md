# 本地引擎参考实现

`qwen_tts_server.py` 是 `qwen3-tts` 后端的参考实现。插件只负责连上来发请求，模型和声线都归这个服务管。

## 准备

1. PyTorch（**CUDA 版**要从 PyTorch 自己的源装，PyPI 上那个是 CPU 版）
   ```
   pip install torch --index-url https://download.pytorch.org/whl/cu128
   ```
2. `pip install qwen-tts soundfile`
3. 准备一段 **3 秒左右的人声**，放到本文件旁边命名 `example.wav`（别用静音或合成的正弦波）

> Qwen3-TTS 的 Base 模型就是按 3 秒设计的。参考音更长不会更好，反而可能带进环境噪声；更重要的是，换一段音频等于换一条声线，所以定了就别轻易换。

## 配置

脚本里的 `REF_TEXT` 必须填成 `example.wav` 里说的话，**一字不差**——对不上音色会飘。
也可以用环境变量，省得改文件：

| 变量 | 含义 |
|---|---|
| `QWEN_TTS_REF` | 参考音路径（默认同目录 `example.wav`） |
| `QWEN_TTS_REF_TEXT` | 参考音的逐字稿（必填） |
| `QWEN_TTS_MODEL_0_6B` / `QWEN_TTS_MODEL_1_7B` | 覆盖模型 id 或本地目录 |
| `QWEN_TTS_SEED` | 采样种子（固定后同输入必同输出） |

## 运行

```sh
python qwen_tts_server.py            # 7890 端口，0.6b
python qwen_tts_server.py 7890 0.6b
```

然后在插件里：提供者选 **Qwen3-TTS**，服务地址填 `http://127.0.0.1:7890`，点「刷新音色」。

## 两个坑

- **端口被占时它会直接退出**。这是故意的：Windows 的 `SO_REUSEADDR` 允许多个进程绑同一端口，全都"启动成功"但只有最早那个收连接，结果就是每次启动都叠一个僵尸进程。
- **同一句话 + 同一参考音 + 同一 seed = 完全一样的音频**。种子固定是特性不是 bug，想听变化就换 seed。
