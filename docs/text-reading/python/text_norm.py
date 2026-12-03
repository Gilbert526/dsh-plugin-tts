"""朗读文本归一化（服务端那一层）。

职责边界（见 TEXT-CLEAN.md）：
  - 这里拿到的**已经是纯文本**：markdown 结构、反引号、路径/文件名形状
    都在客户端 plainText() 里判完了。
  - 所以这一层只做「读音」：词典、单位、符号、编号数字、断口整理。

单独成模块是为了能离线测试——它不 import torch，跑测试不用加载模型。
"""

import json
import os
import re
import threading

_HERE = os.path.dirname(os.path.abspath(__file__))
LEXICON_PATH = os.path.join(_HERE, "lexicon.json")

# 兜底词条：lexicon.json 不存在或读坏了也不至于没规则可用。
_DEFAULT_LEXICON = {
    "aliases": {"CUDA": "kuda", "md": "markdown", "py": "python"},
    "ext_spell": {"jpeg": "jay peg", "png": "p n g"},
    "units": {"Hz": "赫兹", "ms": "毫秒", "dB": "分贝"},
}


def _read_lexicon(path):
    """严格读：文件不存在 / JSON 坏了就抛错。热加载靠这个信号决定「先别刷新」。"""
    lex = {k: dict(v) for k, v in _DEFAULT_LEXICON.items()}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    for key in ("aliases", "ext_spell", "units"):
        if isinstance(data.get(key), dict):
            lex[key].update(
                {str(k): str(v) for k, v in data[key].items() if str(k)}
            )
    return lex


def load_lexicon(path=LEXICON_PATH):
    """读 lexicon.json；读不到就用内置兜底。never raises。"""
    try:
        return _read_lexicon(path)
    except Exception:  # noqa: BLE001
        return {k: dict(v) for k, v in _DEFAULT_LEXICON.items()}


LEXICON = load_lexicon()

# ---------------------------------------------------------------- 词典

def _build_alias_rules(aliases):
    """按 key 长度降序编译：`md 文件` 要先于 `md`，否则短的先吃掉。"""
    # 小写 ASCII key 自动补一条全大写变体：`jpg` 也要认 `.JPG` / `.JPG`。
    expanded = dict(aliases)
    for key, rep in list(aliases.items()):
        up = key.upper()
        if (
            up != key
            and up not in expanded
            and key.isascii()
            and key.islower()
        ):
            expanded[up] = rep

    rules = []
    for key in sorted(expanded, key=len, reverse=True):
        rep = expanded[key]
        if not key or key == rep:
            continue
        # 区分大小写；两侧不能紧贴字母数字，避免 md 命中 AMD
        pat = re.compile(
            r"(?<![A-Za-z0-9])" + re.escape(key) + r"(?![A-Za-z0-9])"
        )
        rules.append((pat, rep))
    return rules


def _build_unit_rules(units):
    if not units:
        return None, {}
    keys = sorted(units, key=len, reverse=True)
    pat = re.compile(
        r"(\d+(?:\.\d+)?)\s*("
        + "|".join(re.escape(k) for k in keys)
        + r")(?![A-Za-z])"
    )
    return pat, dict(units)


_ALIAS_RULES = _build_alias_rules(LEXICON["aliases"])
_UNIT_RE, _UNIT_MAP = _build_unit_rules(LEXICON["units"])

# ---------------------------------------------------------------- 热加载
# 词典是我们会一直调的东西，每次改都重启服务（要重载模型）太慢。
# 每个合成请求 getmtime 一次，文件变了就重建规则；文件正写到一半读坏了
# 就保留旧规则（_read_lexicon 会抛错），下次请求再试。
_LEXICON_MTIME = None
_LEXICON_LOCK = threading.Lock()


def _refresh_lexicon():
    global LEXICON, _ALIAS_RULES, _UNIT_RE, _UNIT_MAP, _LEXICON_MTIME
    try:
        mtime = os.path.getmtime(LEXICON_PATH)
    except OSError:
        return
    if mtime == _LEXICON_MTIME:
        return
    with _LEXICON_LOCK:
        if mtime == _LEXICON_MTIME:
            return
        try:
            lex = _read_lexicon(LEXICON_PATH)
            alias_rules = _build_alias_rules(lex["aliases"])
            unit_re, unit_map = _build_unit_rules(lex["units"])
        except Exception:  # noqa: BLE001
            return
        LEXICON = lex
        _ALIAS_RULES = alias_rules
        _UNIT_RE, _UNIT_MAP = unit_re, unit_map
        _LEXICON_MTIME = mtime

# ---------------------------------------------------------------- 结构残留

_CODE_FENCE = re.compile(r"```.*?```", re.S)
_MD_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_MD_NOISE = re.compile(r"[*_`#>|]+")
_LIST_PREFIX = re.compile(r"^\s*(?:[-+]|\d+[.)])\s+", re.M)
_URL = re.compile(r"https?://\S+")
# 网络用语「w」（笑）：只有句末的 w 当语气词，换成波浪号。
# 「里面带 w 的」这种句中的独立 w 不动，免得把描述字母的地方念成欢快语气。
# 前面不要求是汉字——插件按长度分块后 w 可能落在块首。
# ⚠️ 收尾标点必须列全：他习惯写成「（……可爱了 w）」，
#    右括号不认的话 w 会原样送进模型，念成「大不溜」。
# ⚠️ 空白里要排除换行：`说的 w\n念一长串` 这种行末 w，\s* 会把换行吃掉，
#    后面的 $ 就对不上位置了。改成「空格可以吃，换行另外算」。
_W_TILDE = re.compile(
    r"(?<![A-Za-z0-9])w+(?=[^\S\n]*(?:[，。！？!?…~～、；：）)\]」』”"
    r'"】》\n]|$))',
    re.M,
)
# 汉字之间被替换符号后留下的空格（「在 这里」），TTS 会当停顿。
_CJK_GAP = re.compile(r"(?<=[\u4e00-\u9fa5，。！？…；：、])\s+(?=[\u4e00-\u9fa5])")
_END_PUNCT = "。！？!?…"

# ---------------------------------------------------------------- 数字

_CN_DIGIT = "零一二三四五六七八九"

# 真·编号：念的时候要逐位，念成数值反而听不懂。
# 注意**不放「第」**——「第 247 行」是序数，模型本来就会念成「第二百四十七行」，
# 逐位念成「第二四七行」才是错的。
_INDEX_WORDS = (
    "端口号|端口|编号|序号|哈希|hash|HASH|手机号|手机|电话|尾号|工号|"
    "证件号|订单号|seed|SEED|ID|id"
)
_INDEX_NUM = re.compile(
    r"(" + _INDEX_WORDS + r")(\s*(?:是|为|在|：|:)?\s*)(\d{2,})(?![\d.])"
)


def _cn_digits(s):
    return "".join(_CN_DIGIT[int(c)] for c in s)


def _cn_int(n):
    """整数 → 中文读法（0–99999999）。行号靠它：
    实测「第 2985 行」会被念成「第298500」，「第二千九百八十五行」才对。"""
    n = int(n)
    if n == 0:
        return "零"
    units = ["", "十", "百", "千"]
    big = ["", "万", "亿"]
    groups = []
    v = n
    while v > 0:
        groups.append(v % 10000)
        v //= 10000
    out = ""
    for g in range(len(groups) - 1, -1, -1):
        part = groups[g]
        if not part:
            if out:
                out += "零"
            continue
        ps = ""
        zero = False
        for i in (3, 2, 1, 0):
            d = (part // (10 ** i)) % 10
            if not d:
                if ps:
                    zero = True
                continue
            if zero:
                ps += "零"
                zero = False
            ps += _CN_DIGIT[d] + units[i]
        out += ps + big[g]
    out = re.sub(r"^一十", "十", out)
    return re.sub(r"零+$", "", out)


# 「第 2985 行」：行/页 这类序数必须转中文数字，阿拉伯数字会被模型念错数量级。
_ORDINAL_LINE = re.compile(r"第\s*(\d{3,})\s*(行|页)")


# ---------------------------------------------------------------- 符号

_COMPARE = [
    (re.compile(r">="), "大于等于"),
    (re.compile(r"<="), "小于等于"),
    (re.compile(r"!="), "不等于"),
    (re.compile(r"=="), "等于"),
    (re.compile(r"->|=>"), "指向"),
]

# 只替换**数字之间**的运算符：`2×3` → `2乘3`。
# 不碰正文里的 × 和 +（`**加粗**` 那类早被清掉了，剩下的多半是数学）。
_BETWEEN_DIGITS = [
    (re.compile(r"(?<=\d)\s*[×xX]\s*(?=\d)"), "乘"),
    (re.compile(r"(?<=\d)\s*\+\s*(?=\d)"), "加"),
    (re.compile(r"(?<=\d)\s*[-−]\s*(?=\d)"), "减"),
    (re.compile(r"(?<=\d)\s*[~～]\s*(?=\d)"), "到"),
]

_PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*%")
# 比较号夹在东西中间时不能当 md 残留删掉：`064>055>14` 会被念成一串数字。
# 两边都得有实字，才不算行首引用符号。
_GT_LT = re.compile(r"(?<=[\w\u4e00-\u9fa5])\s*([<>])\s*(?=[\w\u4e00-\u9fa5])")
# 开括号紧跟省略号：纯停顿噪音，而且「（……x ~）」这个组合会让模型不吐结束符
# （实测：三者同时出现才触发，去掉任何一个都正常）。
_ELLIPSIS_IN_PAREN = re.compile(r"([（(])\s*(?:…+|\.{3,})\s*")
# 0 开头的数字是编号，不是数值：`064` 要念「零六四」，不能念「六十四」。
# 排除 `12/03`、`2026-03` 这类日期里的那一段（前面是分隔符就不算编号）。
_LEADING_ZERO = re.compile(r"(?<![\d./\\:\-])(0\d+)(?![\d./\\:\-])")
# 中文引号「」『』：模型会在这里停很久（实测一整段空档）。朗读时引号没有价值，
# 去掉留内容即可。
_QUOTES = re.compile(r"[「」『』]")
# 章节号：§3.2 → 3.2 节。模型不认 § 这个符号，会直接吞掉。
_SECTION = re.compile(r"§\s*(\d+(?:\.\d+)*)")
_ARROW = re.compile(r"[→⇒]")
_AMP = re.compile(r"&")
# 等号：两侧都不能是空格，否则「a = b」这种排版会被拆成三个词
_EQ = re.compile(r"(?<=[\w\u4e00-\u9fa5])\s*=\s*(?=[\w\u4e00-\u9fa5])")

# 「24/24 通过」这种计数比值：斜杠不能原样念（会念成「斜杠」或「除以」）。
# 不靠后面的动词判断——那样 `29/29` 单独出现就漏了。
# 靠**数字本身**判：A == B 全过、A < B 部分过、A > B 多半是日期（12/03）就不动。
#   24/24 通过 → 全部 24 个通过
#   23/24 通过 → 24 个里 23 个通过
# 两边都不超过 3 位：把年份（2026/12）、编号排除在外。
_RATIO = re.compile(r"(?<![\d.])(\d{1,3})\s*/\s*(\d{1,3})(?![\d.])")
# 后面紧跟统计动词时，「全部 N 个」才成立；否则只报数量（「单测 35 个」）。
_RATIO_VERB_HEAD = re.compile(r"^\s*(?:通过|完成|成功|失败|正确|命中|跑通|过了|达标|可用)")


def _apply_aliases(s):
    for pat, rep in _ALIAS_RULES:
        s = pat.sub(rep, s)
    return s


def _apply_units(s):
    if not _UNIT_RE:
        return s

    def repl(m):
        num, unit = m.group(1), m.group(2)
        word = _UNIT_MAP.get(unit) or _UNIT_MAP.get(unit.lower()) or unit
        return f"{num} {word}"

    return _UNIT_RE.sub(repl, s)


def _apply_symbols(s):
    for pat, rep in _COMPARE:
        s = pat.sub(rep, s)
    s = _PERCENT.sub(r"百分之\1", s)
    s = _ELLIPSIS_IN_PAREN.sub(r"\1", s)
    # 比较号必须赶在 _MD_NOISE 之前（它会把 `>` 当引用符号删掉）
    s = _GT_LT.sub(lambda m: "大于" if m.group(1) == ">" else "小于", s)
    s = _QUOTES.sub("", s)
    s = _SECTION.sub(lambda m: m.group(1) + " 节", s)
    s = s.replace("§", "节")
    for pat, rep in _BETWEEN_DIGITS:
        s = pat.sub(rep, s)
    s = _ARROW.sub("指向", s)
    s = _AMP.sub("和", s)
    s = _EQ.sub(" 等于 ", s)
    return s


def _apply_ratio(s):
    def repl(m):
        a, b = int(m.group(1)), int(m.group(2))
        if a > b:
            return m.group(0)  # 日期形状，别动
        has_verb = bool(_RATIO_VERB_HEAD.match(m.string[m.end():]))
        if a == b:
            # 「24/24 通过」→ 全部 24 个通过
            # 「单测 35/35」 → 35 个（没有动词，「全部」会悬空）
            return f"全部 {a} 个" if has_verb else f"{a} 个"
        return f"{b} 个里 {a} 个"

    return _RATIO.sub(repl, s)


def _apply_index_numbers(s):
    def repl(m):
        word, conn, num = m.group(1), m.group(2), m.group(3)
        return f"{word}{conn}{_cn_digits(num)}"

    s = _INDEX_NUM.sub(repl, s)

    # 0 开头的数字：编号，逐位念
    s = _LEADING_ZERO.sub(lambda m: _cn_digits(m.group(1)), s)

    # 行号/页码：转中文数字（「第二百四十七行」）
    s = _ORDINAL_LINE.sub(lambda m: f"第{_cn_int(m.group(1))}{m.group(2)}", s)
    return s


# ---------------------------------------------------------------- 主入口

def normalize(text):
    """纯文本 → 适合朗读的句子。"""
    _refresh_lexicon()
    s = str(text or "")
    s = _W_TILDE.sub("~", s)
    s = _CODE_FENCE.sub("。", s)
    s = _MD_LINK.sub(r"\1", s)
    s = _URL.sub("", s)
    # 符号必须赶在 _MD_NOISE 之前：`->` 里的 `>` 会被它当 markdown 残留吃掉，
    # 变成 `A - B` 才轮到符号表，就再也认不出来了。
    s = _apply_symbols(s)
    s = _apply_ratio(s)
    s = _LIST_PREFIX.sub("", s)
    s = _MD_NOISE.sub("", s)
    s = _apply_aliases(s)
    s = _apply_units(s)
    s = _apply_index_numbers(s)
    s = _CJK_GAP.sub("", s)
    s = re.sub(r"[ \t]+", " ", s)

    out = []
    for line in s.splitlines():
        line = line.strip()
        if not line:
            continue
        if line[-1] not in _END_PUNCT:
            line += "。"
        out.append(line)
    s = "".join(out).strip()

    # 只剩标点/空白就别送了，免得合成一段噪音
    if not re.search(r"[\u4e00-\u9fa5A-Za-z0-9]", s):
        return ""
    return s
