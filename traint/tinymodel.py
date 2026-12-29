"""从零训练的微型神经网络问答模型（纯标准库，不依赖底座模型）。

结构（前馈神经网络，监督学习）：
  字符 1-gram / 2-gram 特征哈希  →  隐层（tanh）  →  输出层（softmax，每个问答对一个类别）
训练：反向传播 + 小批量梯度下降（带交叉熵损失和 L2 正则）。
没有 if-else 查表，答案由网络前向计算得到；置信度低于阈值时承认“没学过”。
"""
from __future__ import annotations

import json
import math
import random
import re
from datetime import datetime
from pathlib import Path

from .store import Store

MODEL_KIND = "tiny-neural-qa"
MODEL_VERSION = 2
MODEL_FILENAME = "tiny-model.json"

# 超参数（小语料够用，纯 Python 也能几秒训练完）
FEATURE_DIM = 144
HIDDEN_DIM = 40
EPOCHS = 260
LEARNING_RATE = 0.25
MOMENTUM = 0.85
L2 = 2e-4
CONFIDENCE_THRESHOLD = 0.55

_PUNCT_RE = re.compile(r"[\s\u3000]+|[？?！!。，,；;：:、“”\"'‘’（）()【】\[\]《》<>…·~～]+")

# 训练“未知”类用的负样本：让网络学会什么时候该说“没学过”
NEGATIVE_PROMPTS = [
    "今天天气怎么样",
    "明天会下雨吗",
    "晚饭吃什么",
    "火星上有几个人",
    "帮我写一首诗",
    "讲个笑话吧",
    "地球到月球有多远",
    "如何做红烧肉",
    "推荐一部好看的电影",
    "为什么要睡觉",
    "世界上最高的山是什么",
    "你好呀",
    "你喜欢什么颜色",
    "帮我订一张机票",
    "股票明天会涨吗",
]


class TinyModelError(Exception):
    """微型模型读写或使用错误。"""


def normalize_question(text: str) -> str:
    """去掉空白和标点、转小写，用于提取字符特征。"""
    return _PUNCT_RE.sub("", text.strip().lower())


def model_path_for(data_path: Path) -> Path:
    return Path(data_path).expanduser().parent / MODEL_FILENAME


def _hash32(text: str) -> int:
    h = 2166136261
    for ch in text:
        h ^= ord(ch)
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def features_of(text: str) -> list[tuple[int, float]]:
    """把一句话变成稀疏特征向量：字符 1-gram 和 2-gram 做带符号哈希。"""
    norm = normalize_question(text)
    acc: dict[int, float] = {}
    for i, ch in enumerate(norm):
        h = _hash32(ch)
        idx = h % FEATURE_DIM
        sign = 1.0 if (h >> 31) & 1 else -1.0
        acc[idx] = acc.get(idx, 0.0) + sign
    for i in range(len(norm) - 1):
        h = _hash32(norm[i : i + 2])
        idx = h % FEATURE_DIM
        sign = 1.0 if (h >> 31) & 1 else -1.0
        acc[idx] = acc.get(idx, 0.0) + 0.7 * sign
    vec = [(i, v) for i, v in acc.items() if abs(v) > 1e-9]
    norm_len = math.sqrt(sum(v * v for _, v in vec)) or 1.0
    return [(i, v / norm_len) for i, v in vec]


def _zero_matrix(rows: int, cols: int) -> list[list[float]]:
    return [[0.0] * cols for _ in range(rows)]


def _init_weights(n_classes: int, seed: int = 42) -> dict:
    rng = random.Random(seed)
    scale1 = math.sqrt(2.0 / (FEATURE_DIM + HIDDEN_DIM))
    scale2 = math.sqrt(2.0 / (HIDDEN_DIM + n_classes))
    w1 = [[rng.gauss(0.0, scale1) for _ in range(FEATURE_DIM)] for _ in range(HIDDEN_DIM)]
    w2 = [[rng.gauss(0.0, scale2) for _ in range(HIDDEN_DIM)] for _ in range(n_classes)]
    return {
        "w1": w1,
        "b1": [0.0] * HIDDEN_DIM,
        "w2": w2,
        "b2": [0.0] * n_classes,
    }


def _hidden(params: dict, feats: list[tuple[int, float]]) -> list[float]:
    w1, b1 = params["w1"], params["b1"]
    h = []
    for j in range(HIDDEN_DIM):
        row = w1[j]
        z = b1[j]
        for i, v in feats:
            z += row[i] * v
        h.append(math.tanh(z))
    return h


def _softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    total = sum(exps) or 1.0
    return [x / total for x in exps]


def _logits(params: dict, h: list[float]) -> list[float]:
    w2, b2 = params["w2"], params["b2"]
    out = []
    for k, row in enumerate(w2):
        z = b2[k]
        for j in range(HIDDEN_DIM):
            z += row[j] * h[j]
        out.append(z)
    return out


def _forward(params: dict, feats: list[tuple[int, float]]) -> tuple[list[float], list[float]]:
    h = _hidden(params, feats)
    probs = _softmax(_logits(params, h))
    return h, probs


def train_model(store: Store, model_path: Path | None = None) -> dict:
    """用当前语料从零训练一个小型前馈神经网络，并写入 model_path。"""
    pairs: list[dict] = []
    for entry in store.entries:
        prompt = entry.prompt.strip()
        answer = entry.answer.strip()
        if not prompt or not answer:
            continue
        pairs.append({"prompt": prompt, "answer": answer, "norm": normalize_question(prompt), "id": entry.id})

    if not pairs:
        raise TinyModelError("语料库是空的，先在「预训练」或「后训练」里录入内容再训练。")

    n_pairs = len(pairs)
    real_norms = {p["norm"] for p in pairs}
    negatives = [n for n in (normalize_question(x) for x in NEGATIVE_PROMPTS) if n and n not in real_norms]
    # 类别 0..n_pairs-1 是真实问答；最后一个类别是“未知”
    unknown_class = n_pairs
    n_classes = n_pairs + 1
    feats_list = [features_of(p["norm"]) for p in pairs] + [features_of(n) for n in negatives]
    targets = list(range(n_pairs)) + [unknown_class] * len(negatives)
    params = _init_weights(n_classes)

    # 动量梯度下降用的速度项
    vw1 = _zero_matrix(HIDDEN_DIM, FEATURE_DIM)
    vb1 = [0.0] * HIDDEN_DIM
    vw2 = _zero_matrix(n_classes, HIDDEN_DIM)
    vb2 = [0.0] * n_classes

    final_loss = 0.0
    for epoch in range(EPOCHS):
        gw1 = _zero_matrix(HIDDEN_DIM, FEATURE_DIM)
        gb1 = [0.0] * HIDDEN_DIM
        gw2 = _zero_matrix(n_classes, HIDDEN_DIM)
        gb2 = [0.0] * n_classes
        loss = 0.0

        inv_n = 1.0 / len(feats_list)
        for target, feats in zip(targets, feats_list):
            h, probs = _forward(params, feats)
            loss += -math.log(max(probs[target], 1e-12))

            dlogits = probs[:]
            dlogits[target] -= 1.0
            for k in range(n_classes):
                dk = dlogits[k]
                if dk == 0.0:
                    continue
                gb2[k] += dk
                row = gw2[k]
                w2row = params["w2"][k]
                for j in range(HIDDEN_DIM):
                    row[j] += dk * h[j]

            dh = [0.0] * HIDDEN_DIM
            for k in range(n_classes):
                dk = dlogits[k]
                if dk == 0.0:
                    continue
                w2row = params["w2"][k]
                for j in range(HIDDEN_DIM):
                    dh[j] += dk * w2row[j]
            dz = [0.0] * HIDDEN_DIM
            for j in range(HIDDEN_DIM):
                dz[j] = dh[j] * (1.0 - h[j] * h[j])
                gb1[j] += dz[j]
                row = gw1[j]
                for i, v in feats:
                    row[i] += dz[j] * v

        inv_n = 1.0 / len(feats_list)
        lr = LEARNING_RATE
        for j in range(HIDDEN_DIM):
            vb1[j] = MOMENTUM * vb1[j] - lr * gb1[j] * inv_n
            params["b1"][j] += vb1[j]
            wrow, grow, vrow = params["w1"][j], gw1[j], vw1[j]
            for i in range(FEATURE_DIM):
                g = grow[i] * inv_n + L2 * wrow[i]
                vrow[i] = MOMENTUM * vrow[i] - lr * g
                wrow[i] += vrow[i]
        for k in range(n_classes):
            vb2[k] = MOMENTUM * vb2[k] - lr * gb2[k] * inv_n
            params["b2"][k] += vb2[k]
            wrow, grow, vrow = params["w2"][k], gw2[k], vw2[k]
            for j in range(HIDDEN_DIM):
                g = grow[j] * inv_n + L2 * wrow[j]
                vrow[j] = MOMENTUM * vrow[j] - lr * g
                wrow[j] += vrow[j]
        final_loss = loss * inv_n

    # 训练集准确率
    correct = 0
    for idx in range(n_pairs):
        _, probs = _forward(params, feats_list[idx])
        if max(range(n_classes), key=lambda k: probs[k]) == idx:
            correct += 1
    unknown_correct = 0
    for idx in range(n_pairs, len(feats_list)):
        _, probs = _forward(params, feats_list[idx])
        if max(range(n_classes), key=lambda k: probs[k]) == unknown_class:
            unknown_correct += 1

    model = {
        "kind": MODEL_KIND,
        "version": MODEL_VERSION,
        "trained_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "pairs": pairs,
        "negatives": negatives,
        "feature_dim": FEATURE_DIM,
        "hidden_dim": HIDDEN_DIM,
        "epochs": EPOCHS,
        "final_loss": round(final_loss, 4),
        "train_accuracy": round(correct / n_pairs, 3),
        "unknown_accuracy": round(unknown_correct / len(negatives), 3) if negatives else 1.0,
        "params": HIDDEN_DIM * FEATURE_DIM + HIDDEN_DIM + n_classes * HIDDEN_DIM + n_classes,
        "vocab_size": len({ch for p in pairs for ch in p["norm"]}),
        "source_count": len(store.entries),
        **params,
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
    if (
        not isinstance(model, dict)
        or model.get("kind") != MODEL_KIND
        or model.get("version") != MODEL_VERSION
        or model.get("feature_dim") != FEATURE_DIM
        or model.get("hidden_dim") != HIDDEN_DIM
        or not model.get("w1")
        or not model.get("w2")
    ):
        raise TinyModelError("模型文件格式不对（可能是旧版统计模型），请重新训练一次。")
    model["_path"] = str(path)
    return model


def answer(model: dict, question: str) -> dict:
    """用神经网络前向计算回答一个问题；置信度不足时回答没学过。"""
    norm = normalize_question(question)
    if not norm:
        return {"answer": "请先输入一个问题。", "mode": "空问题", "matched_prompt": None, "score": 1.0}

    pairs = model.get("pairs", [])
    feats = features_of(norm)
    _, probs = _forward(model, feats)
    best_idx = max(range(len(probs)), key=lambda k: probs[k])
    confidence = probs[best_idx]

    if best_idx >= len(pairs) or confidence < CONFIDENCE_THRESHOLD:
        return {
            "answer": "我还没学过这个问题。可以先用「后训练 · 问答」教我一条，再从「训练模型」开始重训；或者换一种说法问问训练过的问题。",
            "mode": "没学过",
            "matched_prompt": None,
            "score": round(confidence, 2),
        }
    pair = pairs[best_idx]
    return {
        "answer": pair["answer"],
        "mode": "神经网络预测",
        "matched_prompt": pair["prompt"],
        "score": round(confidence, 2),
        "confidence": round(confidence, 2),
    }