"""语料存储：data/dataset.jsonl（每行一条 JSON）。"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

TYPE_LABELS = {"pretrain": "预训练", "sft": "后训练"}


class StoreError(Exception):
    """语料读写错误。"""


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def estimate_tokens(text: str) -> int:
    """粗略估算 token 数：CJK 字符约 1 token，其余约 4 字符 1 token。"""
    cjk = sum(1 for ch in text if ch.isprintable() and ord(ch) > 0x2E7F)
    other = len(text) - cjk
    return int(round(cjk + other / 4))


@dataclass
class Entry:
    id: int
    type: str  # "pretrain" | "sft"
    prompt: str
    answer: str
    created_at: str = ""

    @property
    def full_text(self) -> str:
        return self.prompt + self.answer

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "type": self.type,
            "prompt": self.prompt,
            "answer": self.answer,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Entry":
        if not isinstance(data, dict):
            raise ValueError("不是 JSON 对象")
        entry_type = data.get("type")
        if entry_type not in TYPE_LABELS:
            raise ValueError(f"未知类型 {entry_type!r}")
        prompt = data.get("prompt")
        answer = data.get("answer")
        if (
            not isinstance(prompt, str)
            or not isinstance(answer, str)
            or not prompt.strip()
            or not answer.strip()
        ):
            raise ValueError("缺少 prompt / answer")
        eid = data.get("id")
        if not isinstance(eid, int):
            raise ValueError("缺少数字 id")
        created = data.get("created_at", "")
        if not isinstance(created, str):
            created = ""
        return cls(id=eid, type=entry_type, prompt=prompt, answer=answer, created_at=created)


@dataclass
class Stats:
    pretrain_count: int = 0
    sft_count: int = 0
    pretrain_chars: int = 0
    sft_chars: int = 0
    pretrain_tokens: int = 0
    sft_tokens: int = 0

    @property
    def total_count(self) -> int:
        return self.pretrain_count + self.sft_count

    @property
    def total_chars(self) -> int:
        return self.pretrain_chars + self.sft_chars

    @property
    def total_tokens(self) -> int:
        return self.pretrain_tokens + self.sft_tokens


class Store:
    """语料库。每次 add / delete 都会立刻原子写回 JSONL。"""

    def __init__(self, path: str | os.PathLike):
        self.path = Path(path).expanduser()
        self.entries: list[Entry] = []
        self.warnings: list[str] = []
        self.load()

    def load(self) -> None:
        self.entries = []
        self.warnings = []
        if not self.path.exists():
            return
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                for lineno, raw in enumerate(f, 1):
                    line = raw.strip()
                    if not line:
                        continue
                    try:
                        entry = Entry.from_dict(json.loads(line))
                    except Exception as exc:  # noqa: BLE001
                        self.warnings.append(f"第 {lineno} 行已跳过：{exc}")
                        continue
                    self.entries.append(entry)
        except OSError as exc:
            raise StoreError(f"读取 {self.path} 失败：{exc}") from exc

    def next_id(self) -> int:
        return max((e.id for e in self.entries), default=0) + 1

    def add(self, entry_type: str, prompt: str, answer: str) -> Entry:
        if entry_type not in TYPE_LABELS:
            raise StoreError(f"未知类型：{entry_type}")
        prompt = prompt.strip()
        answer = answer.strip()
        if not prompt or not answer:
            raise StoreError("题目和答案都不能为空")
        # 写入前先从磁盘重读，避免界面开着时覆盖外部导入的数据
        self.load()
        entry = Entry(
            id=self.next_id(),
            type=entry_type,
            prompt=prompt,
            answer=answer,
            created_at=now_iso(),
        )
        self.entries.append(entry)
        try:
            self.save()
        except StoreError:
            self.entries.remove(entry)
            raise
        return entry

    def delete(self, entry_id: int) -> bool:
        # 删除前先从磁盘重读，避免界面开着时覆盖外部导入的数据
        self.load()
        for i, entry in enumerate(self.entries):
            if entry.id == entry_id:
                removed = self.entries.pop(i)
                try:
                    self.save()
                except StoreError:
                    self.entries.insert(i, removed)
                    raise
                return True
        return False

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(self.path.name + ".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                for entry in self.entries:
                    f.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")
            os.replace(tmp, self.path)
        except OSError as exc:
            raise StoreError(f"写入 {self.path} 失败：{exc}") from exc

    def stats(self) -> Stats:
        st = Stats()
        for entry in self.entries:
            chars = len(entry.full_text)
            tokens = estimate_tokens(entry.full_text)
            if entry.type == "pretrain":
                st.pretrain_count += 1
                st.pretrain_chars += chars
                st.pretrain_tokens += tokens
            else:
                st.sft_count += 1
                st.sft_chars += chars
                st.sft_tokens += tokens
        return st