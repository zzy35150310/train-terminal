"""文本宽度、换行、光标定位与预训练自动切分工具。"""
from __future__ import annotations

import unicodedata

# 自动切分时优先考虑的断句标点
PUNCT = "，。！？；：、,.!?;:"


def char_width(ch: str) -> int:
    """单个字符在等宽终端里占的列数（中文/全角为 2，其余为 1）。"""
    if unicodedata.combining(ch):
        return 0
    code = ord(ch)
    if code < 32 or code == 127:
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def display_width(text: str) -> int:
    return sum(char_width(ch) for ch in text)


def clip_text(text: str, width: int) -> str:
    """按显示宽度截断，不加省略号；换行符显示成空格。"""
    if width <= 0:
        return ""
    out: list[str] = []
    used = 0
    for ch in text:
        if ch == "\n":
            ch, cw = " ", 1
        else:
            cw = char_width(ch)
        if used + cw > width:
            break
        out.append(ch)
        used += cw
    return "".join(out)


def truncate(text: str, width: int) -> str:
    """按显示宽度截断，超出时末尾加 …。"""
    if width <= 0:
        return ""
    if display_width(text) <= width:
        return text
    return clip_text(text, width - 1) + "…"


def pad_text(text: str, width: int) -> str:
    """先按宽度截断，再用空格补到指定显示宽度。"""
    text = clip_text(text, max(0, width))
    return text + " " * max(0, width - display_width(text))


def wrap_text(text: str, width: int) -> list[str]:
    """把一段文本按显示宽度折成多行（保留原有换行）。"""
    width = max(1, width)
    lines: list[str] = []
    cur: list[str] = []
    used = 0
    for ch in text:
        if ch == "\n":
            lines.append("".join(cur))
            cur = []
            used = 0
            continue
        cw = char_width(ch)
        if cur and used + cw > width:
            lines.append("".join(cur))
            cur = []
            used = 0
        cur.append(ch)
        used += cw
    lines.append("".join(cur))
    return lines


def visual_layout(text: str, width: int) -> list[tuple[int, int, str]]:
    """返回 [(起始字符下标, 结束下标(不含), 该行文本), ...]。

    软换行与换行符都会开启新的视觉行，用于多行编辑器定位光标。
    """
    width = max(1, width)
    lines: list[tuple[int, int, str]] = []
    start = 0
    cur: list[str] = []
    used = 0
    for i, ch in enumerate(text):
        if ch == "\n":
            lines.append((start, i, "".join(cur)))
            cur = []
            used = 0
            start = i + 1
            continue
        cw = char_width(ch)
        if cur and used + cw > width:
            lines.append((start, i, "".join(cur)))
            cur = []
            used = 0
            start = i
        cur.append(ch)
        used += cw
    lines.append((start, len(text), "".join(cur)))
    return lines


def locate(text: str, pos: int, width: int) -> tuple[int, int]:
    """光标位于字符下标 pos 时，返回 (视觉行号, 列号)。"""
    width = max(1, width)
    line = 0
    x = 0
    for ch in text[:pos]:
        if ch == "\n":
            line += 1
            x = 0
            continue
        cw = char_width(ch)
        if x > 0 and x + cw > width:
            line += 1
            x = 0
        x += cw
    return line, x


def index_at_x(text: str, start: int, end: int, x: int) -> int:
    """在 [start, end) 文本行里，找显示列 x 对应的字符下标（上下移动光标用）。"""
    used = 0
    i = start
    while i < end:
        cw = char_width(text[i])
        if used + cw > x:
            break
        used += cw
        i += 1
    return i


def auto_split_index(text: str) -> int:
    """自动挑切分点：优先靠近正中间的标点之后，否则取正中间。

    返回切分位置（左段字符数）；text 少于 2 个字符时返回 0。
    """
    n = len(text)
    if n < 2:
        return 0
    target = n // 2
    best_pos = None
    best_score = None
    for i, ch in enumerate(text[:-1]):  # 最后一个字符后面不能切，否则答案为空
        if ch in PUNCT:
            pos = i + 1
            score = abs(pos - target)
            if best_score is None or score < best_score:
                best_score = score
                best_pos = pos
    return best_pos if best_pos is not None else target