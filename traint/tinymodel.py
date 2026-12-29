"""从零训练的微型问答模型（不依赖底座模型、不依赖第三方库）。

训练内容：
1. 问答记忆：把每条语料整理成「问题 → 答案」，问原题时直接答；
2. 字符 3-gram 语言模型：在「问题+答案」文本上统计相邻字符的概率，可用于演示续写。

对 40 条语料这种小数据来说，它只能记住学过的问答，不会像大模型那样举一反三。
"""
from __future__ import annotations

import difflib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from .store import Store

MODEL_KIND = "tiny-ngram-qa"
MODEL_VERSION = 1
BOS = "\x02"
EOS = "\x03"
MODEL_FILENAME = "tiny-model.json"

_PUNCT_RE = re.compile(r"[\s\u3000]+|[？?！!。，,；;：:、“”\"'‘’（）()【】\[\]《》<>…·~～]+")


class TinyModelError(Exception):
    """微型模型读写或使用错误。"""


def normalize_question(text: str) -> str:
    """去掉空白和标点、转小写，用于判断两个问题是不是同一个。"""
    return _PUNCT_RE.sub("", text.strip().lower())


def model_path_for(data_path: Path) -> Path:
    return Path(data_path).expanduser().parent / MODEL_FILENAME


def train_model(store: Store, model_path: Path | None = None) -> dict:
    """从当前语料从零训练一个微型模型，写入 model_path。"""
    pairs: list[dict] = []
    tri: dict[str, Counter] = defaultdict(Counter)
    bi: dict[str, Counter] = defaultdict(Counter)
    uni: Counter = Counter()

    for entry in store.entries:
        prompt = entry.prompt.strip()
        answer = entry.answer.strip()
        if not prompt or not answer:
            continue
        pairs.append({"prompt": prompt, "answer": answer, "norm": normalize_question(prompt), "id": entry.id})
        text = BOS + BOS + prompt + answer + EOS
        for i in range(2, len(text)):
            nxt = text[i]
            tri[text[i - 2 : i]][nxt] += 1
            bi[text[i - 1]][nxt] += 1
            uni[nxt] += 1

    if not pairs:
        raise TinyModelError("语料库是空的，先在「预训练」或「后训练」里录入内容再训练。")

    model = {
        "kind": MODEL_KIND,
        "version": MODEL_VERSION,
        "trained_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "pairs": pairs,
        "tri": {ctx: dict(cnt) for ctx, cnt in tri.items()},
        "bi": {ch: dict(cnt) for ch, cnt in bi.items()},
        "uni": dict(uni),
        "vocab_size": len(uni) + (1 if EOS not in uni else 0),
        "ngram_contexts": len(tri),
        "source_count": len(store.entries),
    }
    path = Path(model_path) if model_path else model_path_for(store.path)
    save_model(model, path)
    model["_path"] = str(path)
    return model


def save_model(model: dict, path: Path) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        clean = {k: v for k, v in model.items() if not k.startswith("_")}
        tmp.write_text(json.dumps(clean, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
    except OSError as exc:
        raise TinyModelError(f"保存模型失败：{exc}") from exc


def load_model(path: Path) -> dict | None:
    """读取模型文件；不存在返回 None，损坏则报错。"""
    if not path.exists():
        return None
    try:
        model = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise TinyModelError(f"读取模型失败：{exc}") from exc
    if not isinstance(model, dict) or model.get("kind") != MODEL_KIND or model.get("version") != MODEL_VERSION:
        raise TinyModelError("模型文件格式不对，请重新训练一次。")
    model["_path"] = str(path)
    return model


def answer(model: dict, question: str) -> dict:
    """回答一个问题：原题直接答，相近问题找最像的，没学过就明说。"""
    norm = normalize_question(question)
    if not norm:
        return {"answer": "请先输入一个问题。", "mode": "空问题", "matched_prompt": None, "score": 1.0}
    for pair in model.get("pairs", []):
        if pair["norm"] == norm:
            return {
                "answer": pair["answer"],
                "mode": "精确命中",
                "matched_prompt": pair["prompt"],
                "score": 1.0,
            }
    best = None
    best_score = 0.0
    for pair in model.get("pairs", []):
        pn = pair["norm"]
        if not pn:
            continue
        # 包含关系也算相近（例如问「为什么登录不了小红书」对上「帮我看一下，为什么我登录不了小红书」）
        if norm in pn or pn in norm:
            score = 0.9
        else:
            score = difflib.SequenceMatcher(None, norm, pn).ratio()
        if score > best_score:
            best_score, best = score, pair
    if best is not None and best_score >= 0.55:
        return {
            "answer": best["answer"],
            "mode": "最相近的问题",
            "matched_prompt": best["prompt"],
            "score": round(best_score, 2),
        }
    return {
        "answer": "我还没学过这个问题。可以先用「后训练 · 问答」教我一条，再从「训练模型」开始重训；或者换一种说法问问训练过的问题。",
        "mode": "没学过",
        "matched_prompt": None,
        "score": round(best_score, 2),
    }


def generate(model: dict, seed: str, max_new: int = 60) -> str:
    """用字符 3-gram 从 seed 后面续写（模型小，主要用来演示）。"""
    tri = model.get("tri", {})
    bi = model.get("bi", {})
    uni = model.get("uni", {})
    if not uni:
        return ""
    text = seed
    if len(text) >= 2:
        ctx = text[-2:]
    elif len(text) == 1:
        ctx = BOS + text
    else:
        ctx = BOS + BOS
    added = 0
    while added < max_new:
        candidates = tri.get(ctx) or bi.get(ctx[-1]) or uni
        if not candidates:
            break
        # 按概率加权随机，结果更自然；同分时顺序稳定
        items = sorted(candidates.items(), key=lambda kv: (-kv[1], kv[0]))
        total = sum(c for _, c in items)
        pick = (sum(ord(ch) for ch in text) + added * 7) % total  # 简单确定性取样，方便复现
        for ch, cnt in items:
            if pick < cnt:
                nxt = ch
                break
            pick -= cnt
        else:
            nxt = items[0][0]
        if nxt == EOS:
            break
        text += nxt
        ctx = (ctx + nxt)[-2:]
        added += 1
    return text