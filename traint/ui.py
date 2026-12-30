"""curses 终端界面：主菜单 / 预训练拆句 / 后训练问答 / 语料库 / 导出。"""
from __future__ import annotations

import curses
import locale
import time
from collections import deque
from pathlib import Path

from . import __version__
from . import textutil as tu
from .formats import FORMATS, ExportError, count_for, export_format
from .store import TYPE_LABELS, Entry, Store, StoreError
from .tinymodel import (
    TinyModelError,
    answer as tiny_answer,
    load_model,
    model_path_for,
    save_model,
    train_model,
    train_rl,
)

PAIR_ACCENT = 1
PAIR_OK = 2
PAIR_WARN = 3
PAIR_ERR = 4
PAIR_TITLE = 5
_HAS_COLOR = False

MIN_H = 16
MIN_W = 56


def setup_colors() -> None:
    global _HAS_COLOR
    try:
        if not curses.has_colors():
            return
        curses.start_color()
        try:
            curses.use_default_colors()
            bg = -1
        except curses.error:
            bg = curses.COLOR_BLACK
        curses.init_pair(PAIR_ACCENT, curses.COLOR_CYAN, bg)
        curses.init_pair(PAIR_OK, curses.COLOR_GREEN, bg)
        curses.init_pair(PAIR_WARN, curses.COLOR_YELLOW, bg)
        curses.init_pair(PAIR_ERR, curses.COLOR_RED, bg)
        curses.init_pair(PAIR_TITLE, curses.COLOR_MAGENTA, bg)
        _HAS_COLOR = True
    except curses.error:
        _HAS_COLOR = False


def col(pair: int) -> int:
    if _HAS_COLOR:
        return curses.color_pair(pair)
    return 0


_ESC_LETTER_KEYS = {
    "A": curses.KEY_UP,
    "B": curses.KEY_DOWN,
    "C": curses.KEY_RIGHT,
    "D": curses.KEY_LEFT,
    "H": curses.KEY_HOME,
    "F": curses.KEY_END,
}
_ESC_TILDE_KEYS = {
    "1": curses.KEY_HOME,
    "2": curses.KEY_IC,
    "3": curses.KEY_DC,
    "4": curses.KEY_END,
    "5": curses.KEY_PPAGE,
    "6": curses.KEY_NPAGE,
    "7": curses.KEY_HOME,
    "8": curses.KEY_END,
}


def decode_escape(buf: str):
    """把 ESC 后面的字符解析成功能键（兼容 \x1b[C 与 \x1bOC 两种方向键序列）。"""
    if not buf:
        return None
    if buf[0] == "O" and len(buf) == 2 and buf[1] in _ESC_LETTER_KEYS:
        return _ESC_LETTER_KEYS[buf[1]]
    if buf[0] == "[":
        body = buf[1:]
        if not body:
            return None
        if body[-1] == "~":
            return _ESC_TILDE_KEYS.get(body[:-1].split(";")[0])
        if body[-1] in _ESC_LETTER_KEYS:
            return _ESC_LETTER_KEYS[body[-1]]
    return None


def is_enter(key) -> bool:
    if isinstance(key, str):
        return key in ("\r", "\n")
    return key in (curses.KEY_ENTER, 10, 13)


# ---------------------------------------------------------------------------
# 绘制小工具
# ---------------------------------------------------------------------------


def put(win, y: int, x: int, text: str, attr: int = 0) -> None:
    """在 (y, x) 绘制文字（按显示宽度裁剪，越界不报错）。"""
    h, w = win.getmaxyx()
    if y < 0 or y >= h or x < 0 or x >= w or not text:
        return
    text = tu.clip_text(text, w - x)
    if not text:
        return
    try:
        win.addstr(y, x, text, attr)
    except curses.error:
        pass


def put_row(win, y: int, text: str, attr: int = 0) -> None:
    """整行绘制并用属性填充到行尾（用于选中高亮）。"""
    h, w = win.getmaxyx()
    if y < 0 or y >= h:
        return
    text = tu.pad_text(text, w)
    try:
        win.addstr(y, 0, text, attr)
    except curses.error:
        pass


def flush_keys() -> None:
    """丢弃终端里排队但还没处理的按键（防止训练完成后把连按的回车当成新一轮训练）。"""
    try:
        curses.flushinp()
    except curses.error:
        pass


def put_runs(
    win,
    y: int,
    x: int,
    max_width: int,
    runs: list[tuple[str, int]],
    max_y: int | None = None,
) -> int:
    """按显示宽度折行绘制多段带样式文本，返回最后落在的行号。"""
    h, w = win.getmaxyx()
    if max_y is None or max_y > h:
        max_y = h
    cx, cy = x, y
    limit_x = min(w, x + max(1, max_width))
    for text, attr in runs:
        for ch in text:
            if ch == "\n":
                cy += 1
                cx = x
                continue
            cw = tu.char_width(ch)
            if cx > x and cx + cw > limit_x:
                cy += 1
                cx = x
            if cy >= max_y:
                return max_y - 1
            try:
                win.addstr(cy, cx, ch, attr)
            except curses.error:
                pass
            cx += cw
    return cy


def draw_labeled(
    win,
    y: int,
    x: int,
    width: int,
    label: str,
    label_attr: int,
    text: str,
    text_attr: int,
    max_y: int | None = None,
) -> int:
    """画「标签 + 折行文本」，返回下一行可用的 y。"""
    put(win, y, x, label, label_attr)
    tx = x + tu.display_width(label) + 1
    end_y = put_runs(win, y, tx, width - tx, [(text, text_attr)], max_y=max_y)
    return end_y + 1


# ---------------------------------------------------------------------------
# 输入控件
# ---------------------------------------------------------------------------


class LineInput:
    """单行输入：光标可左右移动，支持中文。"""

    def __init__(self, text: str = ""):
        self.text = text
        self.pos = len(text)

    def set_text(self, text: str) -> None:
        self.text = text
        self.pos = len(text)

    def backspace(self) -> None:
        if self.pos > 0:
            self.text = self.text[: self.pos - 1] + self.text[self.pos :]
            self.pos -= 1

    def delete(self) -> None:
        if self.pos < len(self.text):
            self.text = self.text[: self.pos] + self.text[self.pos + 1 :]

    def on_key(self, key):
        """返回 'submit' / 'cancel' / None。"""
        if isinstance(key, str):
            if key in ("\n", "\r"):
                return "submit"
            if key == "\x1b":
                return "cancel"
            if key in ("\x7f", "\b"):
                self.backspace()
                return None
            if key == "\x15":  # Ctrl+U 清空
                self.text = ""
                self.pos = 0
                return None
            if key == "\x01":  # Ctrl+A 行首
                self.pos = 0
                return None
            if key == "\x05":  # Ctrl+E 行尾
                self.pos = len(self.text)
                return None
            if key == "\x04":  # Ctrl+D 也可提交
                return "submit"
            if key.isprintable():
                self.text = self.text[: self.pos] + key + self.text[self.pos :]
                self.pos += len(key)
            return None
        if key == curses.KEY_LEFT:
            self.pos = max(0, self.pos - 1)
        elif key == curses.KEY_RIGHT:
            self.pos = min(len(self.text), self.pos + 1)
        elif key == curses.KEY_HOME:
            self.pos = 0
        elif key == curses.KEY_END:
            self.pos = len(self.text)
        elif key == curses.KEY_BACKSPACE:
            self.backspace()
        elif key == curses.KEY_DC:
            self.delete()
        elif key in (curses.KEY_ENTER, 10, 13):
            return "submit"
        return None


def draw_line_input(
    win,
    y: int,
    x: int,
    width: int,
    inp: LineInput,
    attr: int = 0,
    placeholder: str = "",
) -> tuple[int, int]:
    """绘制单行输入框，返回光标 (y, x)。"""
    if width <= 2:
        return (y, x)
    if not inp.text and placeholder:
        put(win, y, x, placeholder, curses.A_DIM)
    avail = width - 1
    start = 0
    while start < inp.pos and tu.display_width(inp.text[start : inp.pos]) > avail:
        start += 1
    put(win, y, x, tu.clip_text(inp.text[start:], width), attr)
    cx = x + tu.display_width(inp.text[start : inp.pos])
    cx = min(cx, x + width - 1)
    return (y, cx)


class MultiLineInput:
    """多行输入（答案用）：Enter 换行、Ctrl+D 保存、Esc 取消。"""

    def __init__(self, text: str = ""):
        self.text = text
        self.pos = len(text)

    def insert(self, s: str) -> None:
        self.text = self.text[: self.pos] + s + self.text[self.pos :]
        self.pos += len(s)

    def backspace(self) -> None:
        if self.pos > 0:
            self.text = self.text[: self.pos - 1] + self.text[self.pos :]
            self.pos -= 1

    def delete(self) -> None:
        if self.pos < len(self.text):
            self.text = self.text[: self.pos] + self.text[self.pos + 1 :]

    def line_home(self) -> None:
        self.pos = self.text.rfind("\n", 0, self.pos) + 1

    def line_end(self) -> None:
        idx = self.text.find("\n", self.pos)
        self.pos = len(self.text) if idx == -1 else idx

    def move_vertical(self, delta: int, width: int) -> None:
        lines = tu.visual_layout(self.text, width)
        line_no, x = tu.locate(self.text, self.pos, width)
        target = line_no + delta
        if target < 0 or target >= len(lines):
            return
        start, end, _ = lines[target]
        self.pos = tu.index_at_x(self.text, start, end, x)

    def on_key(self, key, wrap_width: int):
        """返回 'submit' / 'cancel' / None。"""
        if isinstance(key, str):
            if key in ("\n", "\r"):
                self.insert("\n")
                return None
            if key == "\x1b":
                return "cancel"
            if key == "\x04":  # Ctrl+D 保存
                return "submit"
            if key in ("\x7f", "\b"):
                self.backspace()
                return None
            if key == "\x01":
                self.line_home()
                return None
            if key == "\x05":
                self.line_end()
                return None
            if key == "\x15":  # Ctrl+U 删除到行首
                start = self.text.rfind("\n", 0, self.pos) + 1
                self.text = self.text[:start] + self.text[self.pos :]
                self.pos = start
                return None
            if key.isprintable():
                self.insert(key)
            return None
        if key == curses.KEY_LEFT:
            self.pos = max(0, self.pos - 1)
        elif key == curses.KEY_RIGHT:
            self.pos = min(len(self.text), self.pos + 1)
        elif key == curses.KEY_UP:
            self.move_vertical(-1, wrap_width)
        elif key == curses.KEY_DOWN:
            self.move_vertical(1, wrap_width)
        elif key == curses.KEY_HOME:
            self.line_home()
        elif key == curses.KEY_END:
            self.line_end()
        elif key == curses.KEY_PPAGE:
            self.move_vertical(-4, wrap_width)
        elif key == curses.KEY_NPAGE:
            self.move_vertical(4, wrap_width)
        elif key == curses.KEY_BACKSPACE:
            self.backspace()
        elif key == curses.KEY_DC:
            self.delete()
        elif key in (curses.KEY_ENTER, 10, 13):
            self.insert("\n")
        return None


# ---------------------------------------------------------------------------
# 屏幕基类与应用
# ---------------------------------------------------------------------------


class Screen:
    title = ""
    hints = ""

    def __init__(self, app: "App"):
        self.app = app
        self.cursor: tuple[int, int] | None = None

    def draw(self, win, top: int, bottom: int, width: int) -> None:
        raise NotImplementedError

    def on_key(self, key) -> None:
        raise NotImplementedError


class App:
    def __init__(self, store: Store, data_path: Path, out_dir: Path):
        self.store = store
        self.data_path = data_path
        self.out_dir = out_dir
        self.screen: Screen = MenuScreen(self)
        self.message: tuple[str, str] | None = None
        self.running = True
        self.stdscr = None
        self._pending: deque = deque()

    # -- 屏幕切换 / 提示 --
    def switch(self, screen: Screen) -> None:
        self.store.load()
        self.screen = screen

    def back_to_menu(self) -> None:
        self.store.load()
        self.screen = MenuScreen(self)

    def flash(self, text: str, kind: str = "ok") -> None:
        self.message = (text, kind)

    def show_busy(self, text: str) -> None:
        """阻塞训练开始前先刷新一行提示，避免界面像卡死一样没反应。"""
        try:
            h, _w = self.stdscr.getmaxyx()
            put_row(self.stdscr, h - 2, " ● " + text, curses.A_BOLD | col(PAIR_WARN))
            self.stdscr.refresh()
        except curses.error:
            pass

    def quit(self) -> None:
        self.running = False

    # -- 主循环 --
    def run(self) -> None:
        self.stdscr = curses.initscr()
        try:
            curses.raw()
            self.stdscr.keypad(True)
            try:
                curses.set_escdelay(25)
            except Exception:  # noqa: BLE001
                pass
            try:
                curses.curs_set(0)
            except curses.error:
                pass
            setup_colors()
            while self.running:
                self.draw()
                if self._pending:
                    key = self._pending.popleft()
                else:
                    try:
                        key = self.stdscr.get_wch()
                    except curses.error:
                        continue
                    except KeyboardInterrupt:
                        break
                self.message = None
                if isinstance(key, str) and key == "\x03":
                    break
                if key == curses.KEY_RESIZE:
                    continue
                if isinstance(key, str) and key == "\x1b":
                    key = self._resolve_escape()
                self.screen.on_key(key)
        finally:
            self._shutdown()

    def _resolve_escape(self):
        """收到单独的 ESC 后，再快速看后面有没有 curses 没识别的转义序列。

        有的终端方向键发 \x1b[C / \x1b[A，而 curses 只认 \x1bOC / \x1bOA；
        这里统一兜底，普通 ESC（如返回、取消）不受影响。
        """
        win = self.stdscr
        buf = ""
        try:
            win.nodelay(True)
            deadline = time.monotonic() + 0.04
            while time.monotonic() < deadline and len(buf) < 8:
                try:
                    ch = win.get_wch()
                except curses.error:
                    continue
                if isinstance(ch, str):
                    buf += ch
                    if ch.isalpha() or ch == "~":
                        break
                else:
                    if ch == curses.KEY_RESIZE:
                        continue
                    self._pending.append(ch)
                    break
        finally:
            try:
                win.nodelay(False)
            except curses.error:
                pass
        if not buf:
            return "\x1b"
        mapped = decode_escape(buf)
        if mapped is not None:
            return mapped
        # 不是转义序列：把字符还回去，ESC 当独立按键
        self._pending.extend(buf)
        return "\x1b"

    def _shutdown(self) -> None:
        for fn in (
            lambda: self.stdscr.keypad(False),
            lambda: curses.curs_set(1),
            lambda: curses.noraw(),
            lambda: curses.endwin(),
        ):
            try:
                fn()
            except Exception:  # noqa: BLE001
                pass

    # -- 绘制整帧 --
    def draw(self) -> None:
        win = self.stdscr
        win.erase()
        try:
            win.clearok(True)
        except curses.error:
            pass
        h, w = win.getmaxyx()
        self.screen.cursor = None
        if h < MIN_H or w < MIN_W:
            put(win, max(0, h // 2), max(0, (w - 30) // 2), "窗口太小啦，请放大到至少 56×16", curses.A_BOLD)
            try:
                win.refresh()
            except curses.error:
                pass
            return

        st = self.store.stats()
        title = f" 训练终端 · 语料工坊 v{__version__}"
        right = f" 预训练 {st.pretrain_count} 条 · 后训练 {st.sft_count} 条 "
        put_row(win, 0, title, curses.A_BOLD | curses.A_REVERSE)
        put(win, 0, max(0, w - tu.display_width(right)), right, curses.A_REVERSE)
        put(win, 1, 0, "─" * w, curses.A_DIM)

        bottom = h - 2
        self.screen.draw(win, 2, bottom, w)

        if self.message:
            text, kind = self.message
            attr = {
                "ok": col(PAIR_OK),
                "err": col(PAIR_ERR) | curses.A_BOLD,
                "warn": col(PAIR_WARN),
                "info": col(PAIR_ACCENT),
            }.get(kind, 0)
            put_row(win, h - 2, " ● " + text, attr)
        put_row(win, h - 1, " " + self.screen.hints, curses.A_DIM)

        try:
            win.refresh()
        except curses.error:
            pass
        if self.screen.cursor:
            cy, cx = self.screen.cursor
            if 0 <= cy < h and 0 <= cx < w:
                try:
                    win.move(cy, cx)
                    curses.curs_set(1)
                except curses.error:
                    pass
        else:
            try:
                curses.curs_set(0)
            except curses.error:
                pass


# ---------------------------------------------------------------------------
# 主菜单
# ---------------------------------------------------------------------------


class MenuScreen(Screen):
    title = "主菜单"
    hints = "↑↓/jk 选择 · Enter（回车）打开 · 数字键 1-7 直达 · Esc 返回 · q 退出"
    ITEMS = [
        ("1", "预训练 · 拆句", "输入一句话，拆成「题目 → 答案」，练模型接着往下写"),
        ("2", "后训练 · 问答", "输入「问题 + 答案」，练模型一问一答"),
        ("3", "语料库", "查看、检查、删除已录入的语料"),
        ("4", "导出", "导出 mlx-lm / LLaMA-Factory 等框架能直接读的文件"),
        ("5", "训练模型（监督）", "从零训练神经网络：字符特征 → 隐藏层 → softmax"),
        ("6", "强化学习（RL）", "策略梯度微调：采样答案、按奖励更新，提升改写/漏字鲁棒性"),
        ("7", "试聊", "输入问题，看训练好的神经网络怎么回答、置信度多少"),
    ]

    def __init__(self, app):
        super().__init__(app)
        self.sel = 0

    def draw(self, win, top, bottom, width):
        put(win, top + 1, 3, "训练终端 · 语料工坊", curses.A_BOLD | col(PAIR_TITLE))
        put(win, top + 2, 3, "语言模型训练数据小工坊：录语料 · 拆句子 · 一键导出训练文件", curses.A_DIM)
        y = top + 4
        for i, (num, name, desc) in enumerate(self.ITEMS):
            text = f"  {num}  {name}"
            text += " " * max(1, 30 - tu.display_width(text))
            text += desc
            text = tu.truncate(text, width)
            put_row(win, y + i, text, curses.A_REVERSE if i == self.sel else 0)
        y += len(self.ITEMS) + 1
        if y >= bottom - 1:
            return
        put(win, y, 3, "数据文件", curses.A_DIM)
        put(win, y, 12, tu.truncate(str(self.app.data_path), max(8, width - 14)))
        y += 1
        st = self.app.store.stats()
        put(win, y, 3, "当前语料", curses.A_DIM)
        put(
            win,
            y,
            12,
            f"预训练 {st.pretrain_count} 条 · 后训练 {st.sft_count} 条 · 合计约 {st.total_tokens} tokens",
        )
        y += 1
        if self.app.store.warnings and y < bottom - 1:
            put(
                win,
                y,
                3,
                f"注意：有 {len(self.app.store.warnings)} 行语料无法解析，已跳过（{self.app.store.warnings[0]}）",
                col(PAIR_WARN),
            )

    def on_key(self, key):
        if isinstance(key, str):
            if key in ("q", "Q"):
                self.app.quit()
            elif key in ("1", "2", "3", "4", "5", "6", "7"):
                self.open(int(key) - 1)
            elif key == "j":
                self.sel = (self.sel + 1) % len(self.ITEMS)
            elif key == "k":
                self.sel = (self.sel - 1) % len(self.ITEMS)
            elif is_enter(key):
                self.open(self.sel)
            return
        if key == curses.KEY_UP:
            self.sel = (self.sel - 1) % len(self.ITEMS)
        elif key == curses.KEY_DOWN:
            self.sel = (self.sel + 1) % len(self.ITEMS)
        elif is_enter(key):
            self.open(self.sel)

    def open(self, index: int) -> None:
        app = self.app
        if index == 0:
            app.switch(PretrainScreen(app))
        elif index == 1:
            app.switch(SftScreen(app))
        elif index == 2:
            app.switch(LibraryScreen(app))
        elif index == 3:
            app.switch(ExportScreen(app))
        elif index == 4:
            app.switch(TrainScreen(app))
        elif index == 5:
            app.switch(RlScreen(app))
        elif index == 6:
            app.switch(ChatScreen(app))


# ---------------------------------------------------------------------------
# 预训练 · 拆句
# ---------------------------------------------------------------------------


class PretrainScreen(Screen):
    title = "预训练 · 拆句"
    HINT_INPUT = "Enter 进入切分 · Ctrl+U 清空 · Esc 返回主菜单"
    HINT_SPLIT = "← → 微调 1 字 · PgUp/PgDn 移动 4 字 · Home/End 到两端 · Enter 保存 · r 重输 · Esc 返回"

    def __init__(self, app):
        super().__init__(app)
        self.mode = "input"  # input | split
        self.inp = LineInput()
        self.sentence = ""
        self.split = 0
        self.saved_count = 0
        self.hints = self.HINT_INPUT

    def draw(self, win, top, bottom, width):
        y = top
        put(win, y, 2, "预训练 · 拆句", curses.A_BOLD | col(PAIR_ACCENT))
        put(win, y, 16, "（给模型练「接着往下写」）", curses.A_DIM)
        y += 2
        if self.mode == "input":
            put(win, y, 2, "输入一句话，程序会自动按标点或正中间拆成两段：")
            y += 1
            put(win, y, 2, "左段 = 题目（模型看到的输入），右段 = 答案（模型要学的下文）。", curses.A_DIM)
            y += 2
            label = "句子 ▸"
            input_x = 2 + tu.display_width(label) + 2
            put(win, y, 2, label, curses.A_BOLD | col(PAIR_WARN))
            self.cursor = draw_line_input(
                win,
                y,
                input_x,
                max(8, width - input_x - 2),
                self.inp,
                placeholder="在这里输入一句话，回车确认",
            )
            y += 1
            put(win, y, input_x, "回车后可以用 ← → 微调切分点", curses.A_DIM)
            if self.saved_count and y + 2 < bottom:
                put(win, y + 2, 2, f"本次已录入 {self.saved_count} 条，继续下一句吧。", col(PAIR_OK))
            return

        left = self.sentence[: self.split]
        right = self.sentence[self.split :]
        label = "整句 ▸"
        put(win, y, 2, label, curses.A_BOLD | col(PAIR_WARN))
        tx = 2 + tu.display_width(label) + 2
        y = put_runs(
            win,
            y,
            tx,
            width - tx - 2,
            [
                (left, col(PAIR_WARN)),
                ("┃", curses.A_REVERSE | curses.A_BOLD | col(PAIR_ERR)),
                (right, col(PAIR_OK)),
            ],
            max_y=bottom,
        )
        if y + 1 < bottom:
            y = draw_labeled(win, y + 1, 2, width - 4, "题目 ▸", curses.A_BOLD | col(PAIR_WARN), left, col(PAIR_WARN), max_y=bottom)
        if y + 1 < bottom:
            y = draw_labeled(win, y, 2, width - 4, "答案 ▸", curses.A_BOLD | col(PAIR_OK), right, col(PAIR_OK), max_y=bottom)
        y += 1
        if y < bottom - 1:
            info = f"切分点：第 {self.split} 字之后（左 {len(left)} 字 / 右 {len(right)} 字，共 {len(self.sentence)} 字）"
            if self.saved_count:
                info += f"    本次已录入 {self.saved_count} 条"
            put(win, y, 2, info, curses.A_DIM)

    def on_key(self, key):
        if self.mode == "input":
            ev = self.inp.on_key(key)
            if ev == "cancel":
                self.app.back_to_menu()
            elif ev == "submit":
                self.start_split()
            return
        if isinstance(key, str):
            if key == "\x1b":
                self.app.back_to_menu()
            elif key == "r":
                self.mode = "input"
                self.inp = LineInput(self.sentence)
                self.hints = self.HINT_INPUT
            elif key in ("\n", "\r") or key == "\x04":
                self.save()
            elif key == "h":
                self.adjust(-1)
            elif key == "l":
                self.adjust(1)
            return
        if key == curses.KEY_LEFT:
            self.adjust(-1)
        elif key == curses.KEY_RIGHT:
            self.adjust(1)
        elif key == curses.KEY_PPAGE:
            self.adjust(-4)
        elif key == curses.KEY_NPAGE:
            self.adjust(4)
        elif key == curses.KEY_HOME:
            self.split = 1
        elif key == curses.KEY_END:
            self.split = len(self.sentence) - 1
        elif is_enter(key):
            self.save()

    def start_split(self) -> None:
        text = self.inp.text.strip()
        if len(text) < 2:
            self.app.flash("至少输入 2 个字才能拆成两段", "warn")
            return
        self.sentence = text
        self.split = tu.auto_split_index(text)
        if not (1 <= self.split <= len(text) - 1):
            self.split = max(1, len(text) // 2)
        self.mode = "split"
        self.hints = self.HINT_SPLIT

    def adjust(self, delta: int) -> None:
        n = len(self.sentence)
        self.split = min(max(1, self.split + delta), n - 1)

    def save(self) -> None:
        left = self.sentence[: self.split]
        right = self.sentence[self.split :]
        try:
            entry = self.app.store.add("pretrain", left, right)
        except StoreError as exc:
            self.app.flash(f"保存失败：{exc}", "err")
            return
        self.saved_count += 1
        self.app.flash(
            f"已保存 #{entry.id}（预训练）：「{tu.truncate(left, 12)}」→「{tu.truncate(right, 12)}」",
            "ok",
        )
        self.mode = "input"
        self.inp = LineInput()
        self.sentence = ""
        self.split = 0
        self.hints = self.HINT_INPUT


# ---------------------------------------------------------------------------
# 后训练 · 问答
# ---------------------------------------------------------------------------


class SftScreen(Screen):
    title = "后训练 · 问答"
    Q_HINT = "Enter 下一步（写答案）· Ctrl+U 清空 · Esc 返回主菜单"
    A_HINT = "Enter 换行 · Ctrl+D 保存 · ↑↓←→ 移动光标 · Esc 取消"
    Q_X = 11
    A_X = 11

    def __init__(self, app):
        super().__init__(app)
        self.mode = "q"  # q | a
        self.q_inp = LineInput()
        self.a_inp = MultiLineInput()
        self.question = ""
        self.saved_count = 0
        self.hints = self.Q_HINT

    def _wrap_width(self, width: int) -> int:
        return max(4, width - self.A_X - 3)

    def draw(self, win, top, bottom, width):
        y = top
        put(win, y, 2, "后训练 · 问答", curses.A_BOLD | col(PAIR_ACCENT))
        put(win, y, 16, "（给模型练「一问一答」）", curses.A_DIM)
        y += 2
        if self.mode == "q":
            put(win, y, 2, "先输入一个问题，下一步再写模型应该给出的答案。")
            y += 2
            put(win, y, 2, "问题 ▸", curses.A_BOLD | col(PAIR_WARN))
            self.cursor = draw_line_input(
                win,
                y,
                self.Q_X,
                max(8, width - self.Q_X - 2),
                self.q_inp,
                placeholder="例如：为什么天空是蓝色的？",
            )
            y += 2
            if self.saved_count and y < bottom - 1:
                put(win, y, 2, f"本次已录入 {self.saved_count} 条，继续下一组吧。", col(PAIR_OK))
            return

        put(win, y, 2, "问题 ▸", curses.A_BOLD | col(PAIR_WARN))
        qy = put_runs(win, y, self.Q_X, max(8, width - self.Q_X - 2), [(self.question, 0)], max_y=bottom)
        y = qy + 2
        if y >= bottom - 1:
            self.cursor = None
            return
        put(win, y, 2, "答案 ▸", curses.A_BOLD | col(PAIR_OK))
        top_y = y + 1
        area_x = self.A_X
        area_w = max(12, width - area_x - 2)
        wrap_w = self._wrap_width(width)
        avail_h = max(1, bottom - top_y)
        if not self.a_inp.text:
            put(win, top_y, area_x, "在这里写答案，可以多行（Ctrl+D 保存）", curses.A_DIM)
        lines = tu.visual_layout(self.a_inp.text, wrap_w)
        line_no, cx = tu.locate(self.a_inp.text, self.a_inp.pos, wrap_w)
        start_line = 0
        if line_no >= avail_h:
            start_line = line_no - avail_h + 1
        for i, (_s, _e, seg) in enumerate(lines[start_line : start_line + avail_h]):
            put(win, top_y + i, area_x, seg, 0)
        self.cursor = (top_y + line_no - start_line, min(width - 1, area_x + cx))

    def on_key(self, key):
        if self.mode == "q":
            ev = self.q_inp.on_key(key)
            if ev == "cancel":
                self.app.back_to_menu()
            elif ev == "submit":
                question = self.q_inp.text.strip()
                if not question:
                    self.app.flash("问题不能为空", "warn")
                    return
                self.question = question
                self.a_inp = MultiLineInput()
                self.mode = "a"
                self.hints = self.A_HINT
            return
        _, w = self.app.stdscr.getmaxyx()
        ev = self.a_inp.on_key(key, self._wrap_width(w))
        if ev == "cancel":
            self.mode = "q"
            self.hints = self.Q_HINT
            self.q_inp.set_text(self.question)
            self.app.flash("已取消，问题已保留在输入框里", "info")
            return
        if ev == "submit":
            answer = self.a_inp.text.strip()
            if not answer:
                self.app.flash("答案不能为空，写完再按 Ctrl+D", "warn")
                return
            try:
                entry = self.app.store.add("sft", self.question, answer)
            except StoreError as exc:
                self.app.flash(f"保存失败：{exc}", "err")
                return
            self.saved_count += 1
            self.app.flash(
                f"已保存 #{entry.id}（后训练）· 问题「{tu.truncate(self.question, 14)}」· 答案 {len(answer)} 字",
                "ok",
            )
            self.mode = "q"
            self.q_inp = LineInput()
            self.question = ""
            self.hints = self.Q_HINT


# ---------------------------------------------------------------------------
# 语料库
# ---------------------------------------------------------------------------


class LibraryScreen(Screen):
    title = "语料库"
    HINTS = "↑↓ / j k 选择 · Enter 查看全文 · d 或 Delete 删除 · Esc 返回主菜单"

    def __init__(self, app):
        super().__init__(app)
        app.store.load()
        entries = app.store.entries
        self.sel = max(0, len(entries) - 1) if entries else 0
        self.scroll = 0
        self.viewing: Entry | None = None
        self.pending_delete: int | None = None
        self.hints = self.HINTS

    def _clamp(self, entries) -> None:
        if not entries:
            self.sel = 0
            self.scroll = 0
        else:
            self.sel = min(max(0, self.sel), len(entries) - 1)

    def draw(self, win, top, bottom, width):
        entries = self.app.store.entries
        self._clamp(entries)
        if self.viewing is not None:
            self._draw_detail(win, top, bottom, width, self.viewing)
            return
        st = self.app.store.stats()
        put(win, top, 2, "语料库", curses.A_BOLD | col(PAIR_ACCENT))
        put(
            win,
            top,
            12,
            f"共 {st.total_count} 条 · 预训练 {st.pretrain_count} · 后训练 {st.sft_count}",
            curses.A_DIM,
        )
        if entries:
            pos = f" {self.sel + 1}/{len(entries)} "
            put(win, top, max(0, width - tu.display_width(pos) - 1), pos, curses.A_DIM)
        y = top + 2
        if not entries:
            put(win, y + 1, 2, "还没有语料。回主菜单选「预训练 · 拆句」或「后训练 · 问答」开始录入吧。", curses.A_DIM)
            return
        list_h = max(1, bottom - y - 1)
        if self.sel < self.scroll:
            self.scroll = self.sel
        if self.sel >= self.scroll + list_h:
            self.scroll = self.sel - list_h + 1
        self.scroll = max(0, min(self.scroll, max(0, len(entries) - list_h)))
        for row_i in range(list_h):
            idx = self.scroll + row_i
            if idx >= len(entries):
                break
            e = entries[idx]
            label = TYPE_LABELS.get(e.type, e.type)
            prefix = f" #{e.id:<3} [{label}] "
            prompt = e.prompt.replace("\n", " ")
            answer = e.answer.replace("\n", " ")
            if e.type == "pretrain":
                body = f"{prompt}  ┃  {answer}"
            else:
                body = f"问：{prompt}  ┃  答：{answer}"
            remain = max(4, width - tu.display_width(prefix) - 2)
            line = prefix + tu.truncate(body, remain)
            selected = idx == self.sel
            if selected:
                attr = curses.A_REVERSE | curses.A_BOLD
            elif e.type == "pretrain":
                attr = col(PAIR_WARN)
            else:
                attr = 0
            put_row(win, y + row_i, line, attr)

    def _draw_detail(self, win, top, bottom, width, e: Entry):
        put(win, top, 2, f"语料 #{e.id} · {TYPE_LABELS.get(e.type, e.type)}", curses.A_BOLD | col(PAIR_ACCENT))
        if e.created_at:
            stamp = f"录入时间 {e.created_at.replace('T', ' ').split('+')[0]}"
            put(win, top, max(26, width - tu.display_width(stamp) - 2), stamp, curses.A_DIM)
        y = top + 2
        if e.type == "pretrain":
            labels = ("题目（前段）", "答案（后段）")
        else:
            labels = ("问题", "答案")
        y = draw_labeled(
            win, y, 2, width - 4, labels[0] + " ▸", curses.A_BOLD | col(PAIR_WARN), e.prompt, col(PAIR_WARN), max_y=bottom - 1
        )
        if y < bottom - 1:
            draw_labeled(
                win, y, 2, width - 4, labels[1] + " ▸", curses.A_BOLD | col(PAIR_OK), e.answer, col(PAIR_OK), max_y=bottom - 1
            )
        put(win, bottom - 1, 2, "按 Esc 或 Enter 返回列表", curses.A_DIM)

    def on_key(self, key):
        entries = self.app.store.entries
        if self.pending_delete is not None:
            eid = self.pending_delete
            self.pending_delete = None
            if isinstance(key, str) and key.lower() == "y":
                try:
                    self.app.store.delete(eid)
                    self.app.flash(f"已删除 #{eid}", "ok")
                    self._clamp(self.app.store.entries)
                except StoreError as exc:
                    self.app.flash(f"删除失败：{exc}", "err")
            else:
                self.app.flash("已取消删除", "info")
            return
        if self.viewing is not None:
            if key == "\x1b" or is_enter(key) or (isinstance(key, str) and key in ("q", "b")):
                self.viewing = None
            return
        if key == "\x1b" or (isinstance(key, str) and key == "q"):
            self.app.back_to_menu()
            return
        if not entries:
            return
        if isinstance(key, str):
            if key == "j":
                self.sel = min(len(entries) - 1, self.sel + 1)
            elif key == "k":
                self.sel = max(0, self.sel - 1)
            elif key == "d":
                self.pending_delete = entries[self.sel].id
                self.app.flash(f"确定删除 #{self.pending_delete} 吗？按 y 确认，其他键取消", "warn")
            elif is_enter(key):
                self.viewing = entries[self.sel]
            return
        if key == curses.KEY_UP:
            self.sel = max(0, self.sel - 1)
        elif key == curses.KEY_DOWN:
            self.sel = min(len(entries) - 1, self.sel + 1)
        elif key == curses.KEY_PPAGE:
            self.sel = max(0, self.sel - 8)
        elif key == curses.KEY_NPAGE:
            self.sel = min(len(entries) - 1, self.sel + 8)
        elif key == curses.KEY_HOME:
            self.sel = 0
        elif key == curses.KEY_END:
            self.sel = len(entries) - 1
        elif is_enter(key):
            self.viewing = entries[self.sel]
        elif key == curses.KEY_DC:
            self.pending_delete = entries[self.sel].id
            self.app.flash(f"确定删除 #{self.pending_delete} 吗？按 y 确认，其他键取消", "warn")


# ---------------------------------------------------------------------------
# 监督训练、强化学习 & 试聊（从零训练的神经网络）
# ---------------------------------------------------------------------------


class TrainScreen(Screen):
    title = "训练模型"
    HINTS = "Enter 开始训练 · Esc 返回主菜单"

    def __init__(self, app):
        super().__init__(app)
        self.model_path = model_path_for(app.data_path)
        self.model = None
        self.error = None
        self._reload()
        self.hints = self.HINTS

    def _reload(self):
        try:
            self.model = load_model(self.model_path)
            self.error = None
        except TinyModelError as exc:
            self.model = None
            self.error = str(exc)

    def draw(self, win, top, bottom, width):
        y = top
        put(win, y, 2, "训练模型 · 从零训练神经网络（监督学习）", curses.A_BOLD | col(PAIR_ACCENT))
        y += 2
        put(win, y, 2, "不用下载底座模型：直接拿当前语料训练一个小型神经网络（字符特征 → 隐藏层 → softmax）。", curses.A_DIM)
        y += 1
        put(win, y, 2, "训练用反向传播和梯度下降，不是查表；置信度不够时会老实说没学过。", curses.A_DIM)
        y += 2
        st = self.app.store.stats()
        put(win, y, 2, f"当前语料：共 {st.total_count} 条（预训练 {st.pretrain_count} · 后训练 {st.sft_count}）")
        y += 1
        put(win, y, 2, f"模型文件：{tu.truncate(str(self.model_path), max(10, width - 14))}", curses.A_DIM)
        y += 2
        if self.error:
            put(win, y, 2, f"模型文件有问题：{tu.truncate(self.error, max(10, width - 20))}", col(PAIR_ERR))
        elif self.model:
            m = self.model
            put(win, y, 2, f"上次训练：{m.get('trained_at', '').replace('T', ' ')}", col(PAIR_OK))
            y += 1
            put(
                win,
                y,
                2,
                f"学到 {len(m.get('pairs', []))} 个问答对 · 隐藏层 {m.get('hidden_dim', 0)} 个神经元"
                f" · 参数 {m.get('params', 0)} 个 · 训练集准确率 {m.get('train_accuracy', 0):.0%}",
            )
            rl = m.get("rl")
            if rl and y + 2 < bottom - 1:
                put(
                    win,
                    y + 1,
                    2,
                    f"强化学习：扰动题 {rl.get('aug_before', 0):.0%} → {rl.get('aug_after', 0):.0%}"
                    f" · 原题 {rl.get('orig_after', 0):.0%}",
                    col(PAIR_OK),
                )
        else:
            put(win, y, 2, "还没有训练过。按 Enter 开始训练（一般几秒完成）。", col(PAIR_WARN))
        y += 2
        if y < bottom - 1:
            put(win, y, 2, "按 Enter（回车键）开始训练", curses.A_BOLD | col(PAIR_TITLE))
            y += 1
            put(win, y, 2, "训练完回主菜单选「6 强化学习」微调，再选「7 试聊」问它。", curses.A_DIM)

    def on_key(self, key):
        if isinstance(key, str) and key in ("q", "b"):
            self.app.back_to_menu()
            return
        if key == "\x1b":
            self.app.back_to_menu()
            return
        if is_enter(key):
            flush_keys()
            self.app.store.load()
            self.app.show_busy("正在训练神经网络（约 6 秒），请稍候，不要连续按回车...")
            try:
                self.model = train_model(self.app.store, self.model_path)
                self.error = None
            except TinyModelError as exc:
                self.error = str(exc)
                self.app.flash(f"训练失败：{exc}", "err")
                flush_keys()
                return
            flush_keys()
            self.app.flash(f"训练完成：学到 {len(self.model['pairs'])} 个问答对，模型已保存", "ok")


class RlScreen(Screen):
    title = "强化学习"
    HINTS = "Enter 开始强化学习 · Esc 返回主菜单"

    def __init__(self, app):
        super().__init__(app)
        self.model_path = model_path_for(app.data_path)
        self.model = None
        self.error = None
        self._reload()
        self.hints = self.HINTS

    def _reload(self):
        try:
            self.model = load_model(self.model_path)
            self.error = None
        except TinyModelError as exc:
            self.model = None
            self.error = str(exc)

    def draw(self, win, top, bottom, width):
        y = top
        put(win, y, 2, "强化学习 · GRPO 风格策略梯度", curses.A_BOLD | col(PAIR_ACCENT))
        y += 2
        put(win, y, 2, "先监督训练出神经网络，再用强化学习微调：随机生成同义改写、漏字的扰动题，", curses.A_DIM)
        y += 1
        put(win, y, 2, "按概率采样答案，答对奖励 +1、答错 0，用组内相对优势做策略梯度更新。", curses.A_DIM)
        y += 2
        if self.error:
            put(win, y, 2, f"模型文件有问题：{tu.truncate(self.error, max(10, width - 20))}", col(PAIR_ERR))
        elif self.model is None:
            put(win, y, 2, "还没有监督训练好的模型。", col(PAIR_WARN))
            y += 1
            put(win, y, 2, "请先回主菜单选「5 训练模型」按 Enter，再回来做强化学习。", curses.A_DIM)
        else:
            m = self.model
            put(
                win,
                y,
                2,
                f"当前模型：{len(m.get('pairs', []))} 个问答对 · 参数 {m.get('params', 0)} 个"
                f" · 监督准确率 {m.get('train_accuracy', 0):.0%}",
            )
            y += 2
            rl = m.get("rl")
            if rl:
                put(
                    win,
                    y,
                    2,
                    f"上次强化学习：扰动题 {rl.get('aug_before_detail', '')} → {rl.get('aug_after_detail', '')}"
                    f"（{rl.get('aug_before', 0):.0%} → {rl.get('aug_after', 0):.0%}）",
                    col(PAIR_OK),
                )
                y += 1
                put(
                    win,
                    y,
                    2,
                    f"原题 {rl.get('orig_after_detail', '')} · 采样 {rl.get('samples', 0)} 条"
                    f" · 最后一轮平均奖励 {rl.get('last_epoch_reward', 0):.3f}",
                    col(PAIR_OK),
                )
            else:
                put(win, y, 2, "还没做过强化学习。按 Enter 开始。", col(PAIR_WARN))
            y += 2
            if y < bottom - 1:
                put(win, y, 2, "按 Enter（回车键）开始强化学习（一般几秒完成）", curses.A_BOLD | col(PAIR_TITLE))
                y += 1
                put(win, y, 2, "训练完可以回主菜单选「7 试聊」直接问它。", curses.A_DIM)
            return
        y += 2
        if y < bottom - 1:
            put(win, y, 2, "回主菜单选「5 训练模型」→「6 强化学习」→「7 试聊」", curses.A_DIM)

    def on_key(self, key):
        if isinstance(key, str) and key in ("q", "b"):
            self.app.back_to_menu()
            return
        if key == "\x1b":
            self.app.back_to_menu()
            return
        if not is_enter(key):
            return
        self.app.store.load()
        try:
            model = load_model(self.model_path)
        except TinyModelError as exc:
            self.app.flash(f"读取模型失败：{exc}", "err")
            return
        if model is None:
            self.app.flash("还没有监督训练好的模型，请先回主菜单选 5 训练模型", "warn")
            return
        if len(model.get("pairs", [])) != len(self.app.store.entries):
            self.app.flash("语料有变化，请先回主菜单选 5 训练模型 重新做监督训练", "warn")
            return
        flush_keys()
        self.app.show_busy("正在进行强化学习（约 4 秒），请稍候，不要连续按回车...")
        try:
            stats = train_rl(model)
            save_model(model, self.model_path)
        except TinyModelError as exc:
            self.app.flash(f"强化学习失败：{exc}", "err")
            flush_keys()
            return
        flush_keys()
        self.model = model
        self.error = None
        self.app.flash(
            f"强化学习完成：扰动题 {stats['aug_before']:.0%} → {stats['aug_after']:.0%}，原题 {stats['orig_after']:.0%}",
            "ok",
        )


class ChatScreen(Screen):
    title = "试聊"
    HINTS = "输入问题 · Enter（回车）发送 · Esc 返回主菜单"
    X = 10

    def __init__(self, app):
        super().__init__(app)
        self.model_path = model_path_for(app.data_path)
        self.model = None
        self.error = None
        self.inp = LineInput()
        self.last: tuple[str, dict] | None = None
        self._reload()
        self.hints = self.HINTS

    def _reload(self):
        try:
            self.model = load_model(self.model_path)
            self.error = None
        except TinyModelError as exc:
            self.model = None
            self.error = str(exc)

    def draw(self, win, top, bottom, width):
        y = top
        put(win, y, 2, "试聊 · 和训练好的神经网络一问一答", curses.A_BOLD | col(PAIR_ACCENT))
        y += 2
        if self.error:
            put(win, y, 2, f"模型文件有问题：{tu.truncate(self.error, max(10, width - 20))}", col(PAIR_ERR))
            return
        if self.model is None:
            put(win, y, 2, "还没有训练好的模型。", col(PAIR_WARN))
            y += 1
            put(win, y, 2, "先按 Esc 回主菜单，选「5 训练模型」按 Enter 练一下，再回来问它。", curses.A_DIM)
            return
        input_y = bottom - 1
        if self.last is None:
            put(win, y, 2, "它已经学会了下面这些问题，可以照着问，也可以换种说法：", curses.A_DIM)
            y += 1
            prompts = [p["prompt"] for p in self.model.get("pairs", [])]
            while y < input_y - 1 and prompts:
                p = prompts.pop(0).replace("\n", " ")
                put(win, y, 4, tu.truncate("· " + p, max(10, width - 8)), col(PAIR_WARN))
                y += 1
        else:
            q, res = self.last
            put(win, y, 2, "你 ▸", curses.A_BOLD | col(PAIR_WARN))
            y = put_runs(win, y, self.X, max(8, width - self.X - 2), [(q, 0)], max_y=input_y - 1) + 1
            if y >= input_y - 1:
                y = max(top + 4, input_y - 3)
            put(win, y, 2, "模型 ▸", curses.A_BOLD | col(PAIR_OK))
            y = put_runs(win, y, self.X, max(8, width - self.X - 2), [(res["answer"], col(PAIR_OK))], max_y=input_y) + 1
            if y <= input_y:
                info = f"模型：{res['mode']} · 置信度 {res['score']:.0%}"
                if res.get("matched_prompt") and res["mode"] == "神经网络预测":
                    mp = res["matched_prompt"].replace("\n", " ")
                    info += f" · 最像：{tu.truncate(mp, 24)}"
                put(win, min(y, input_y - 1), 2, tu.truncate(info, max(10, width - 4)), curses.A_DIM)
        put(win, input_y, 2, "问 ▸", curses.A_BOLD | col(PAIR_TITLE))
        self.cursor = draw_line_input(
            win,
            input_y,
            self.X,
            max(8, width - self.X - 2),
            self.inp,
            placeholder="输入问题，按 Enter（回车）发送；Esc 返回",
        )

    def on_key(self, key):
        ev = self.inp.on_key(key)
        if ev == "cancel":
            self.app.back_to_menu()
            return
        if ev != "submit":
            return
        q = self.inp.text.strip()
        if not q:
            self.app.flash("先输入一个问题", "warn")
            return
        self._reload()
        if self.model is None:
            self.app.flash(self.error or "还没有训练好的模型，请先回主菜单选 5 训练模型", "warn")
            return
        res = tiny_answer(self.model, q)
        self.last = (q, res)
        self.inp = LineInput()


# ---------------------------------------------------------------------------
# 导出
# ---------------------------------------------------------------------------


class ExportScreen(Screen):
    title = "导出"
    HINTS = "↑↓ / j k 选择格式 · Enter 导出 · Esc 返回主菜单"

    def __init__(self, app):
        super().__init__(app)
        app.store.load()
        self.sel = 0
        self.hints = self.HINTS

    def draw(self, win, top, bottom, width):
        y = top
        put(win, y, 2, "导出训练文件", curses.A_BOLD | col(PAIR_ACCENT))
        y += 2
        st = self.app.store.stats()
        rows = [
            ("预训练（拆句）", f"{st.pretrain_count} 条 · {st.pretrain_chars} 字 · 约 {st.pretrain_tokens} tokens"),
            ("后训练（问答）", f"{st.sft_count} 条 · {st.sft_chars} 字 · 约 {st.sft_tokens} tokens"),
            ("合计", f"{st.total_count} 条 · {st.total_chars} 字 · 约 {st.total_tokens} tokens"),
        ]
        for label, value in rows:
            put(win, y, 3, label, curses.A_DIM)
            put(win, y, 20, value)
            y += 1
        put(win, y, 3, "数据文件", curses.A_DIM)
        put(win, y, 20, tu.truncate(str(self.app.data_path), max(10, width - 22)))
        y += 1
        put(win, y, 3, "导出目录", curses.A_DIM)
        put(win, y, 20, tu.truncate(str(self.app.out_dir), max(10, width - 22)))
        y += 2
        if y >= bottom - 1:
            return
        put(win, y, 2, "选择导出格式（Enter 立即导出）：", curses.A_BOLD)
        y += 1
        for i, fmt in enumerate(FORMATS):
            if y >= bottom - 1:
                break
            cnt = count_for(fmt, self.app.store.entries)
            selected = i == self.sel
            head = f" {fmt.title}"
            pad = max(1, 28 - tu.display_width(head))
            row = head + " " * pad + f"{fmt.detail} · {cnt} 条"
            row = tu.truncate(row, width)
            attr = curses.A_REVERSE | curses.A_BOLD if selected else 0
            put_row(win, y, row, attr)
            y += 1

    def on_key(self, key):
        if isinstance(key, str):
            if key == "\x1b" or key == "q":
                self.app.back_to_menu()
            elif key == "j":
                self.sel = (self.sel + 1) % len(FORMATS)
            elif key == "k":
                self.sel = (self.sel - 1) % len(FORMATS)
            elif is_enter(key):
                self._export()
            return
        if key == curses.KEY_UP:
            self.sel = (self.sel - 1) % len(FORMATS)
        elif key == curses.KEY_DOWN:
            self.sel = (self.sel + 1) % len(FORMATS)
        elif is_enter(key):
            self._export()

    def _export(self) -> None:
        fmt = FORMATS[self.sel]
        try:
            path, count = export_format(self.app.store, fmt.key, self.app.out_dir)
        except ExportError as exc:
            self.app.flash(f"导出失败：{exc}", "err")
            return
        self.app.flash(f"已导出 {count} 条 → {path}", "ok")


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------


def run_tui(store: Store, data_path: Path, out_dir: Path) -> int:
    locale.setlocale(locale.LC_ALL, "")
    app = App(store, data_path, out_dir)
    try:
        app.run()
    except KeyboardInterrupt:
        pass
    return 0