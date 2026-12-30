"""命令行入口：终端界面（TUI）与脚本子命令。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from . import textutil as tu
from .formats import FORMATS, FORMAT_MAP, ExportError, count_for, empty_hint, export_format
from .store import TYPE_LABELS, Store, StoreError
from .tinymodel import (
    MODEL_FILENAME,
    TinyModelError,
    answer as tiny_answer,
    load_model,
    model_path_for,
    save_model,
    train_model,
    train_rl,
)


def _root_dir() -> Path:
    return Path(__file__).resolve().parent.parent


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--data",
        default=argparse.SUPPRESS,
        help="语料文件路径（默认 data/dataset.jsonl）",
    )
    common.add_argument(
        "--out-dir",
        default=argparse.SUPPRESS,
        help="导出目录（默认 exports/）",
    )
    common.add_argument(
        "--model",
        default=argparse.SUPPRESS,
        help="神经网络模型文件路径（默认 data/tiny-model.json）",
    )

    parser = argparse.ArgumentParser(
        prog="train-terminal",
        description=(
            "训练终端 · 语料工坊 —— 在终端里给语言模型准备训练数据："
            "预训练拆句 + 后训练问答，支持导出多种训练格式。"
        ),
        parents=[common],
    )
    parser.add_argument("--version", action="version", version=f"训练终端 {__version__}")
    sub = parser.add_subparsers(dest="cmd", metavar="命令")

    sub.add_parser("tui", parents=[common], help="打开终端界面（不带命令时的默认行为）")

    p = sub.add_parser("add-pretrain", parents=[common], help="录入一条预训练拆句")
    p.add_argument("sentence", help="完整的一句话")
    p.add_argument("--split", type=int, default=None, help="切分位置（第 N 个字之后）；不填则自动切分")

    p = sub.add_parser("add-sft", parents=[common], help="录入一条后训练问答")
    p.add_argument("question", help="问题")
    p.add_argument("answer", help="答案")

    sub.add_parser("list", parents=[common], help="列出全部语料")
    sub.add_parser("stats", parents=[common], help="查看语料统计")

    p = sub.add_parser("export", parents=[common], help="导出训练文件")
    p.add_argument(
        "--format",
        "-f",
        default="prompt",
        choices=[f.key for f in FORMATS] + ["all"],
        help="导出格式（默认 prompt；all 表示能导的都导）",
    )
    p.add_argument("--out", "-o", default=None, help="输出文件路径（仅单格式时可用）")

    sub.add_parser("formats", parents=[common], help="查看支持的导出格式")

    sub.add_parser("train", parents=[common], help="监督训练：用当前语料从零训练神经网络（不下载底座模型）")
    sub.add_parser("rl", parents=[common], help="强化学习：用 GRPO 风格策略梯度微调已训练模型")
    p = sub.add_parser("chat", parents=[common], help="和训练好的神经网络聊一句")
    p.add_argument("question", nargs="?", help="直接问一个问题；不填则进入连续问答")

    return parser


def _load_store(path: Path) -> Store:
    store = Store(path)
    for warning in store.warnings:
        print(f"提示：{warning}", file=sys.stderr)
    return store


def _print_stats(store: Store) -> None:
    st = store.stats()
    print("语料统计")
    print(
        f"  预训练（拆句）  {st.pretrain_count} 条 · {st.pretrain_chars} 字 · 约 {st.pretrain_tokens} tokens"
    )
    print(
        f"  后训练（问答）  {st.sft_count} 条 · {st.sft_chars} 字 · 约 {st.sft_tokens} tokens"
    )
    print(
        f"  合计            {st.total_count} 条 · {st.total_chars} 字 · 约 {st.total_tokens} tokens"
    )
    print(f"  数据文件：{store.path}")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass

    parser = build_parser()
    ns = parser.parse_args(argv)
    cmd = ns.cmd or "tui"

    root = _root_dir()
    data_path = Path(getattr(ns, "data", None) or (root / "data" / "dataset.jsonl")).expanduser()
    out_dir = Path(getattr(ns, "out_dir", None) or (root / "exports")).expanduser()
    model_path = Path(getattr(ns, "model", None) or model_path_for(data_path)).expanduser()

    if cmd == "formats":
        print("支持的导出格式：")
        for fmt in FORMATS:
            print(f"  {fmt.key:<9} {fmt.title} —— {fmt.detail}（.{fmt.ext}）")
        print("\n用法：train_terminal.py export -f <格式> [-o 输出文件]")
        return 0

    if cmd == "tui":
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            print(
                "终端界面需要在交互式终端里运行。可以先运行 train_terminal.py --help 查看命令用法。",
                file=sys.stderr,
            )
            return 2
        try:
            store = _load_store(data_path)
        except StoreError as exc:
            print(f"错误：{exc}", file=sys.stderr)
            return 1
        from .ui import run_tui

        return run_tui(store, data_path, out_dir)

    try:
        store = _load_store(data_path)
    except StoreError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1

    if cmd == "add-pretrain":
        sentence = ns.sentence.strip()
        if len(sentence) < 2:
            print("错误：句子至少要 2 个字才能拆成两段。", file=sys.stderr)
            return 2
        split = tu.auto_split_index(sentence) if ns.split is None else ns.split
        if not (1 <= split <= len(sentence) - 1):
            print(
                f"错误：切分位置要在 1 到 {len(sentence) - 1} 之间（共 {len(sentence)} 字）。",
                file=sys.stderr,
            )
            return 2
        left, right = sentence[:split], sentence[split:]
        try:
            entry = store.add("pretrain", left, right)
        except StoreError as exc:
            print(f"错误：{exc}", file=sys.stderr)
            return 1
        print(f"已保存 #{entry.id}（预训练）：题目「{left}」→ 答案「{right}」")
        return 0

    if cmd == "add-sft":
        try:
            entry = store.add("sft", ns.question, ns.answer)
        except StoreError as exc:
            print(f"错误：{exc}", file=sys.stderr)
            return 1
        print(f"已保存 #{entry.id}（后训练）：问题「{entry.prompt}」→ 答案「{tu.truncate(entry.answer, 40)}」")
        return 0

    if cmd == "list":
        if not store.entries:
            print("还没有语料。用 add-pretrain / add-sft 录入，或直接运行 train_terminal.py 打开终端界面。")
            return 0
        for entry in store.entries:
            label = TYPE_LABELS.get(entry.type, entry.type)
            prompt = tu.truncate(entry.prompt.replace("\n", " "), 36)
            answer = tu.truncate(entry.answer.replace("\n", " "), 36)
            if entry.type == "pretrain":
                print(f"#{entry.id:<4} [{label}] 题目：{prompt}  ┃  答案：{answer}")
            else:
                print(f"#{entry.id:<4} [{label}] 问题：{prompt}  ┃  答案：{answer}")
        return 0

    if cmd == "stats":
        _print_stats(store)
        return 0

    if cmd == "train":
        try:
            model = train_model(store, model_path)
        except TinyModelError as exc:
            print(f"错误：{exc}", file=sys.stderr)
            return 1
        print("训练完成（从零训练的小型神经网络，未下载任何底座模型）")
        print(
            f"  语料 {model['source_count']} 条 → 问答对 {len(model['pairs'])} 个"
            f" · 隐藏层 {model['hidden_dim']} 个神经元 · 参数 {model['params']} 个"
            f" · 训练集准确率 {model['train_accuracy']:.0%}"
        )
        print(f"  模型文件：{model_path}")
        print("  下一步：运行 train_terminal.py rl 做强化学习微调（或在界面选「6 强化学习」）")
        return 0

    if cmd == "rl":
        try:
            model = load_model(model_path)
        except TinyModelError as exc:
            print(f"错误：{exc}", file=sys.stderr)
            return 1
        if model is None:
            print("还没有监督训练好的模型。先运行：train_terminal.py train", file=sys.stderr)
            return 1
        try:
            stats = train_rl(model)
            save_model(model, model_path)
        except TinyModelError as exc:
            print(f"错误：{exc}", file=sys.stderr)
            return 1
        print("强化学习完成（GRPO 风格策略梯度：采样答案 → 答对 +1 / 答错 0 → 组内相对优势更新策略）")
        print(
            f"  扰动题准确率 {stats['aug_before_detail']} ({stats['aug_before']:.1%})"
            f" → {stats['aug_after_detail']} ({stats['aug_after']:.1%})"
        )
        print(
            f"  原题准确率 {stats['orig_after_detail']} ({stats['orig_after']:.1%})"
            f" · 采样 {stats['samples']} 条 · 最后一轮平均奖励 {stats['last_epoch_reward']:.3f}"
        )
        print(f"  模型文件：{model_path}")
        return 0

    if cmd == "chat":
        try:
            model = load_model(model_path)
        except TinyModelError as exc:
            print(f"错误：{exc}", file=sys.stderr)
            return 1
        if model is None:
            print(f"还没有训练好的模型（{MODEL_FILENAME}）。先运行：train_terminal.py train", file=sys.stderr)
            return 1

        def _show(q: str) -> None:
            res = tiny_answer(model, q)
            print(f"模型 [{res['mode']} {res['score']:.0%}] ▸ {res['answer']}")
            if res["matched_prompt"] and res["mode"] == "神经网络预测":
                print(f"  （网络认为最像的问题：{res['matched_prompt']}）")

        if ns.question:
            _show(ns.question)
            return 0
        if not sys.stdin.isatty():
            print("请把问题直接跟在 chat 后面，例如：train_terminal.py chat \"你的名字叫什么\"", file=sys.stderr)
            return 2
        print("和神经网络试聊：输入问题后按回车（Enter），输入 q 退出。")
        while True:
            try:
                q = input("你 ▸ ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if q in ("q", "quit", "exit", "退出"):
                break
            if not q:
                continue
            _show(q)
        return 0

    if cmd == "export":
        if ns.format == "all":
            if ns.out:
                print("错误：--format all 时不能同时指定 -o。", file=sys.stderr)
                return 2
            done = 0
            for fmt in FORMATS:
                if count_for(fmt, store.entries) == 0:
                    print(f"跳过 {fmt.key:<9}：{empty_hint(fmt.scope)}")
                    continue
                try:
                    path, count = export_format(store, fmt.key, out_dir)
                except ExportError as exc:
                    print(f"导出 {fmt.key} 失败：{exc}", file=sys.stderr)
                    return 1
                print(f"已导出 {count} 条 → {path}（{fmt.title}）")
                done += 1
            if done == 0:
                print("错误：还没有任何可导出的语料。", file=sys.stderr)
                return 1
            return 0
        try:
            path, count = export_format(store, ns.format, out_dir, ns.out)
        except ExportError as exc:
            print(f"错误：{exc}", file=sys.stderr)
            return 1
        print(f"已导出 {count} 条 → {path}（{FORMAT_MAP[ns.format].title}）")
        return 0

    parser.print_help()
    return 0