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
        # 保存监督训练刚结束时的权重，强化学习每次都从这份基线出发（重复训练结果稳定）
        "sft_baseline": {
            "w1": [row[:] for row in params["w1"]],
            "b1": params["b1"][:],
            "w2": [row[:] for row in params["w2"]],
            "b2": params["b2"][:],
        },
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

# ---------------------------------------------------------------------------
# 强化学习微调：GRPO 风格的策略梯度（组内采样 + 相对优势）
# ---------------------------------------------------------------------------

RL_EPOCHS = 50
RL_GROUP_SIZE = 12
RL_LEARNING_RATE = 0.08
RL_ANCHOR = 0.002
RL_DROP_CHARS = 6
RL_EVAL_PER_QUESTION = 5
RL_SEED = 7
RL_EVAL_SEED = 1

RL_SYNONYMS = [
    ("为什么", "为啥"),
    ("为什么", "为何"),
    ("怎么", "怎样"),
    ("怎么", "如何"),
    ("什么", "啥"),
    ("能", "可以"),
    ("你", "您"),
    ("可以", "能"),
    ("帮我看一下", "帮我看下"),
    ("用一句话回答：", ""),
    ("是不是", "是否"),
    ("多少", "几"),
]
RL_PREFIXES = ["", "请问", "我想问下，", "问一下，"]
RL_SUFFIXES = ["", "呢", "吗", "呀"]


def augment_question(prompt: str, rng: random.Random, drop: int = RL_DROP_CHARS) -> str:
    """生成一道扰动题：同义替换 + 加称呼/语气词 + 随机漏几个字（模拟不规范的提问）。"""
    q = prompt.strip()
    for old, new in RL_SYNONYMS:
        if old in q and rng.random() < 0.5:
            q = q.replace(old, new, 1)
    q = rng.choice(RL_PREFIXES) + q + rng.choice(RL_SUFFIXES)
    if drop and len(q) > 8:
        for _ in range(min(drop, len(q) - 6)):
            i = rng.randrange(1, len(q) - 1)
            q = q[:i] + q[i + 1 :]
    return q


def _greedy_class(model: dict, feats: list[tuple[int, float]]) -> int:
    _, probs = _forward(model, feats)
    return max(range(len(probs)), key=lambda k: probs[k])


def evaluate_augmented(model: dict, pairs: list[dict], per_question: int = RL_EVAL_PER_QUESTION) -> tuple[int, int]:
    """在固定随机种子的扰动题上评估贪心策略准确率。"""
    rng = random.Random(RL_EVAL_SEED)
    correct = 0
    total = 0
    for idx, pair in enumerate(pairs):
        for _ in range(per_question):
            q = augment_question(pair["prompt"], rng)
            feats = features_of(q)
            if _greedy_class(model, feats) == idx:
                correct += 1
            total += 1
    return correct, total


def evaluate_original(model: dict, pairs: list[dict]) -> tuple[int, int]:
    correct = 0
    for idx, pair in enumerate(pairs):
        if _greedy_class(model, features_of(pair["norm"])) == idx:
            correct += 1
    return correct, len(pairs)


def train_rl(
    model: dict,
    epochs: int = RL_EPOCHS,
    group_size: int = RL_GROUP_SIZE,
    seed: int = RL_SEED,
    lr: float = RL_LEARNING_RATE,
    anchor: float = RL_ANCHOR,
) -> dict:
    """用强化学习（GRPO 风格策略梯度）微调已训练好的神经网络。

    - 环境：每轮随机生成扰动题（同义替换、加请问/呢、随机漏字）
    - 策略：现有网络对答案类别输出 softmax 概率，按概率采样一个答案
    - 奖励：答对 +1，答错 0；同一题采样 group_size 次，组内标准化得到优势
    - 更新：策略梯度上升 + 锚点正则（防止忘掉原来的问答），不使用标准答案做交叉熵
    """
    pairs = model.get("pairs") or []
    if not pairs:
        raise TinyModelError("还没有可微调的模型，请先做一次监督训练。")
    n_pairs = len(pairs)
    n_classes = len(model.get("w2") or [])
    if n_classes < n_pairs:
        raise TinyModelError("模型文件结构不对，请重新做一次监督训练。")

    # 每次都回到监督训练刚结束的基线权重再开始 RL，重复点击结果稳定、不会越训越漂
    baseline = model.get("sft_baseline")
    if baseline and baseline.get("w1") and baseline.get("w2"):
        model["w1"] = [row[:] for row in baseline["w1"]]
        model["b1"] = baseline["b1"][:]
        model["w2"] = [row[:] for row in baseline["w2"]]
        model["b2"] = baseline["b2"][:]
    else:
        model["sft_baseline"] = {
            "w1": [row[:] for row in model["w1"]],
            "b1": model["b1"][:],
            "w2": [row[:] for row in model["w2"]],
            "b2": model["b2"][:],
        }

    before_ok, before_total = evaluate_augmented(model, pairs)
    before_orig_ok, before_orig_total = evaluate_original(model, pairs)

    ref_w1 = [row[:] for row in model["w1"]]
    ref_b1 = model["b1"][:]
    ref_w2 = [row[:] for row in model["w2"]]
    ref_b2 = model["b2"][:]

    rng = random.Random(seed)
    last_mean_reward = 0.0
    for _epoch in range(epochs):
        gw1 = _zero_matrix(HIDDEN_DIM, FEATURE_DIM)
        gb1 = [0.0] * HIDDEN_DIM
        gw2 = _zero_matrix(n_classes, HIDDEN_DIM)
        gb2 = [0.0] * n_classes
        epoch_reward = 0.0
        epoch_samples = 0

        for target, pair in enumerate(pairs):
            prompt = augment_question(pair["prompt"], rng)
            feats = features_of(prompt)
            h, probs = _forward(model, feats)

            sampled = []
            rewards = []
            for _ in range(group_size):
                u = rng.random()
                running = 0.0
                action = n_classes - 1
                for a, p in enumerate(probs):
                    running += p
                    if u <= running:
                        action = a
                        break
                sampled.append(action)
                rewards.append(1.0 if action == target else 0.0)
                epoch_reward += rewards[-1]
                epoch_samples += 1

            mean = sum(rewards) / group_size
            variance = sum((r - mean) ** 2 for r in rewards) / group_size
            std = math.sqrt(variance) + 1e-6

            # 策略梯度：逐样本累加 (onehot(action) - probs) * advantage / K
            for action, reward in zip(sampled, rewards):
                adv = (reward - mean) / std
                dlogits = [0.0] * n_classes
                for k in range(n_classes):
                    dlogits[k] = ((1.0 if k == action else 0.0) - probs[k]) * adv / group_size
                for k in range(n_classes):
                    dk = dlogits[k]
                    gb2[k] += dk
                    row = gw2[k]
                    for j in range(HIDDEN_DIM):
                        row[j] += dk * h[j]
                dh = [0.0] * HIDDEN_DIM
                for k in range(n_classes):
                    dk = dlogits[k]
                    for j in range(HIDDEN_DIM):
                        dh[j] += dk * model["w2"][k][j]
                for j in range(HIDDEN_DIM):
                    dz = dh[j] * (1.0 - h[j] * h[j])
                    gb1[j] += dz
                    row = gw1[j]
                    for i, v in feats:
                        row[i] += dz * v

        inv_n = 1.0 / n_pairs
        for j in range(HIDDEN_DIM):
            model["b1"][j] += lr * gb1[j] * inv_n - anchor * (model["b1"][j] - ref_b1[j])
            wrow = model["w1"][j]
            for i in range(FEATURE_DIM):
                wrow[i] += lr * gw1[j][i] * inv_n - anchor * (wrow[i] - ref_w1[j][i])
        for k in range(n_classes):
            model["b2"][k] += lr * gb2[k] * inv_n - anchor * (model["b2"][k] - ref_b2[k])
            wrow = model["w2"][k]
            for j in range(HIDDEN_DIM):
                wrow[j] += lr * gw2[k][j] * inv_n - anchor * (wrow[j] - ref_w2[k][j])
        last_mean_reward = epoch_reward / max(1, epoch_samples)

    after_ok, after_total = evaluate_augmented(model, pairs)
    after_orig_ok, after_orig_total = evaluate_original(model, pairs)
    stats = {
        "algorithm": "GRPO 风格策略梯度（组采样 + 组内相对优势）",
        "trained_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "epochs": epochs,
        "group_size": group_size,
        "learning_rate": lr,
        "samples": epochs * n_pairs * group_size,
        "aug_before": round(before_ok / before_total, 3) if before_total else 0.0,
        "aug_after": round(after_ok / after_total, 3) if after_total else 0.0,
        "aug_before_detail": f"{before_ok}/{before_total}",
        "aug_after_detail": f"{after_ok}/{after_total}",
        "orig_before": round(before_orig_ok / before_orig_total, 3) if before_orig_total else 0.0,
        "orig_after": round(after_orig_ok / after_orig_total, 3) if after_orig_total else 0.0,
        "orig_after_detail": f"{after_orig_ok}/{after_orig_total}",
        "last_epoch_reward": round(last_mean_reward, 3),
    }
    model["rl"] = stats
    return stats
