"""导出：把语料转成各训练框架可直接读取的格式。

格式说明（均来自公开框架的通用约定）：
- prompt/completion：mlx-lm completions 格式 {"prompt": ..., "completion": ...}
- messages：OpenAI / mlx-lm chat 格式 {"messages": [{"role": ..., "content": ...}]}
- Alpaca：LLaMA-Factory 等 {"instruction": ..., "input": "", "output": ...}
- ShareGPT：{"conversations": [{"from": "human", "value": ...}, {"from": "gpt", "value": ...}]}
- 纯文本 TXT：预训练完整句子，一行一条
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable


class ExportError(Exception):
    """导出失败（如没有可导出的条目、写入失败）。"""


def _jsonl(rows: list[dict]) -> list[str]:
    return [json.dumps(row, ensure_ascii=False) for row in rows]


def scope_entries(entries, scope: str):
    if scope == "pretrain":
        return [e for e in entries if e.type == "pretrain"]
    if scope == "sft":
        return [e for e in entries if e.type == "sft"]
    return list(entries)


def empty_hint(scope: str) -> str:
    return {
        "sft": "还没有后训练问答，请先录入问答对",
        "pretrain": "还没有预训练句子，请先拆句录入",
    }.get(scope, "还没有语料")


def build_prompt_completion(entries) -> list[str]:
    return _jsonl([{"prompt": e.prompt, "completion": e.answer} for e in entries])


def build_chat(entries) -> list[str]:
    rows = []
    for e in entries:
        rows.append(
            {
                "messages": [
                    {"role": "user", "content": e.prompt},
                    {"role": "assistant", "content": e.answer},
                ]
            }
        )
    return _jsonl(rows)


def build_alpaca(entries) -> list[str]:
    rows = []
    for e in entries:
        rows.append({"instruction": e.prompt, "input": "", "output": e.answer})
    return _jsonl(rows)


def build_sharegpt(entries) -> list[str]:
    rows = []
    for e in entries:
        rows.append(
            {
                "conversations": [
                    {"from": "human", "value": e.prompt},
                    {"from": "gpt", "value": e.answer},
                ]
            }
        )
    return _jsonl(rows)


def build_txt(entries) -> list[str]:
    return [e.full_text.replace("\n", " ") for e in entries]


@dataclass(frozen=True)
class ExportFormat:
    key: str
    title: str
    detail: str
    ext: str
    scope: str  # "all" | "pretrain" | "sft"
    builder: Callable[[list], list[str]]


FORMATS: tuple[ExportFormat, ...] = (
    ExportFormat(
        "prompt",
        "prompt / completion JSONL",
        "续写补全训练（mlx-lm completions 等）· 全部条目",
        "jsonl",
        "all",
        build_prompt_completion,
    ),
    ExportFormat(
        "chat",
        "messages 对话 JSONL",
        "对话微调（mlx-lm chat / OpenAI 格式）· 仅后训练",
        "jsonl",
        "sft",
        build_chat,
    ),
    ExportFormat(
        "alpaca",
        "Alpaca JSONL",
        "指令微调（LLaMA-Factory 等）· 仅后训练",
        "jsonl",
        "sft",
        build_alpaca,
    ),
    ExportFormat(
        "sharegpt",
        "ShareGPT JSONL",
        "conversations human/gpt · 仅后训练",
        "jsonl",
        "sft",
        build_sharegpt,
    ),
    ExportFormat(
        "txt",
        "预训练纯文本 TXT",
        "完整句子，一行一条（文本续训）· 仅预训练",
        "txt",
        "pretrain",
        build_txt,
    ),
)
FORMAT_MAP = {f.key: f for f in FORMATS}


def count_for(fmt: ExportFormat, entries) -> int:
    return len(scope_entries(entries, fmt.scope))


def export_format(
    store, key: str, out_dir: os.PathLike | str, out_path: os.PathLike | str | None = None
) -> tuple[Path, int]:
    """导出指定格式，返回 (文件路径, 导出条数)。"""
    fmt = FORMAT_MAP.get(key)
    if fmt is None:
        raise ExportError(f"未知导出格式：{key}")
    entries = scope_entries(store.entries, fmt.scope)
    if not entries:
        raise ExportError(empty_hint(fmt.scope))
    lines = fmt.builder(entries)
    if out_path:
        path = Path(out_path).expanduser()
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        path = Path(out_dir).expanduser() / f"{fmt.key}-{stamp}.{fmt.ext}"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except OSError as exc:
        raise ExportError(f"写入 {path} 失败：{exc}") from exc
    return path, len(entries)