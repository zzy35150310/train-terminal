"""核心逻辑测试：文本工具、语料存储、导出格式。"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from traint import textutil as tu  # noqa: E402
from traint.formats import FORMATS, FORMAT_MAP, ExportError, count_for, export_format  # noqa: E402
from traint.store import Store, StoreError  # noqa: E402
from traint.tinymodel import (  # noqa: E402
    TinyModelError,
    answer as tiny_answer,
    load_model,
    train_model,
    train_rl,
)


class TextUtilTest(unittest.TestCase):
    def test_width_and_clip(self):
        self.assertEqual(tu.display_width("你好ab"), 6)
        self.assertEqual(tu.clip_text("你好世界", 5), "你好")
        self.assertEqual(tu.truncate("你好世界", 5), "你好…")
        self.assertEqual(tu.display_width(tu.pad_text("ab", 6)), 6)

    def test_auto_split_prefers_punct_near_middle(self):
        self.assertEqual(tu.auto_split_index("今天天气真好，我们去公园吧。"), 7)
        self.assertEqual(tu.auto_split_index("abcde"), 2)
        self.assertEqual(tu.auto_split_index("你好"), 1)
        self.assertEqual(tu.auto_split_index("a"), 0)
        # 句末标点不能作为切分点（否则答案为空）
        self.assertEqual(tu.auto_split_index("你好。"), 1)
        self.assertEqual(tu.auto_split_index("你好。世界！"), 3)

    def test_visual_layout_and_locate(self):
        lines = tu.visual_layout("abcde", 3)
        self.assertEqual([seg for _, _, seg in lines], ["abc", "de"])
        self.assertEqual(tu.locate("abcde", 4, 3), (1, 1))
        self.assertEqual(tu.index_at_x("abcde", 3, 5, 3), 5)

        cjk = tu.visual_layout("你好世界", 4)
        self.assertEqual([seg for _, _, seg in cjk], ["你好", "世界"])
        self.assertEqual(tu.locate("你好世界", 2, 4), (0, 4))
        self.assertEqual(tu.locate("你好世界", 3, 4), (1, 2))

        multi = tu.visual_layout("你好\n世界", 8)
        self.assertEqual([seg for _, _, seg in multi], ["你好", "世界"])
        self.assertEqual(tu.locate("你好\n世界", 3, 8), (1, 0))


class StoreTest(unittest.TestCase):
    def test_add_reload_delete(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "data" / "dataset.jsonl"
            store = Store(path)
            e1 = store.add("pretrain", "今天天气真好，", "我们去公园吧。")
            e2 = store.add("sft", "为什么天空是蓝色的？", "因为蓝光更容易被散射。")
            self.assertEqual((e1.id, e2.id), (1, 2))
            self.assertTrue(path.exists())

            again = Store(path)
            self.assertEqual([e.to_dict() for e in again.entries], [e1.to_dict(), e2.to_dict()])
            self.assertEqual(again.next_id(), 3)

            self.assertTrue(again.delete(1))
            self.assertFalse(again.delete(99))
            self.assertEqual([e.id for e in Store(path).entries], [2])

            st = again.stats()
            self.assertEqual((st.sft_count, st.pretrain_count, st.total_count), (1, 0, 1))
            self.assertGreater(st.total_tokens, 0)

    def test_two_store_instances_do_not_overwrite_each_other(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "dataset.jsonl"
            first = Store(path)
            first.add("sft", "问题一", "答案一")
            stale = Store(path)
            # 另一个实例在 stale 读取之后写入了一条
            first.add("sft", "问题二", "答案二")
            # stale 再写入时不能把刚写入的「问题二」覆盖掉
            stale.add("sft", "问题三", "答案三")
            self.assertEqual([e.prompt for e in Store(path).entries], ["问题一", "问题二", "问题三"])
            first.add("sft", "问题四", "答案四")
            stale.delete(1)
            self.assertEqual([e.id for e in Store(path).entries], [2, 3, 4])

    def test_empty_and_corrupted(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "dataset.jsonl"
            store = Store(path)
            with self.assertRaises(StoreError):
                store.add("sft", "  ", "答案")
            with self.assertRaises(StoreError):
                store.add("unknown", "a", "b")
            path.write_text('{"id": 1, "type": "sft", "prompt": "q", "answer": "a"}\nnot json\n', encoding="utf-8")
            reloaded = Store(path)
            self.assertEqual(len(reloaded.entries), 1)
            self.assertEqual(len(reloaded.warnings), 1)


class FormatsTest(unittest.TestCase):
    def _store(self, td):
        store = Store(Path(td) / "dataset.jsonl")
        store.add("pretrain", "今天天气真好，", "我们去公园吧。")
        store.add("pretrain", "小明很早就起床了，", "他背上书包去上学。")
        store.add("sft", "为什么天空是蓝色的？", "因为阳光进入大气后，蓝光更容易被散射。")
        return store

    def test_counts_and_exports(self):
        with tempfile.TemporaryDirectory() as td:
            store = self._store(td)
            out = Path(td) / "exports"
            self.assertEqual(count_for(FORMAT_MAP["prompt"], store.entries), 3)
            self.assertEqual(count_for(FORMAT_MAP["chat"], store.entries), 1)
            self.assertEqual(count_for(FORMAT_MAP["txt"], store.entries), 2)

            path, count = export_format(store, "prompt", out, Path(td) / "p.jsonl")
            self.assertEqual(count, 3)
            rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(rows[0], {"prompt": "今天天气真好，", "completion": "我们去公园吧。"})
            self.assertEqual(len(rows), 3)

            path, count = export_format(store, "chat", out, Path(td) / "c.jsonl")
            self.assertEqual(count, 1)
            row = json.loads(path.read_text(encoding="utf-8").strip())
            self.assertEqual(
                row,
                {
                    "messages": [
                        {"role": "user", "content": "为什么天空是蓝色的？"},
                        {"role": "assistant", "content": "因为阳光进入大气后，蓝光更容易被散射。"},
                    ]
                },
            )

            path, _ = export_format(store, "alpaca", out, Path(td) / "a.jsonl")
            row = json.loads(path.read_text(encoding="utf-8").strip())
            self.assertEqual(row["instruction"], "为什么天空是蓝色的？")
            self.assertEqual(row["output"], "因为阳光进入大气后，蓝光更容易被散射。")
            self.assertEqual(row["input"], "")

            path, _ = export_format(store, "sharegpt", out, Path(td) / "s.jsonl")
            row = json.loads(path.read_text(encoding="utf-8").strip())
            self.assertEqual(row["conversations"][0], {"from": "human", "value": "为什么天空是蓝色的？"})
            self.assertEqual(row["conversations"][1]["from"], "gpt")

            path, count = export_format(store, "txt", out, Path(td) / "t.txt")
            self.assertEqual(count, 2)
            self.assertEqual(
                path.read_text(encoding="utf-8").splitlines(),
                ["今天天气真好，我们去公园吧。", "小明很早就起床了，他背上书包去上学。"],
            )

    def test_default_out_dir_and_errors(self):
        with tempfile.TemporaryDirectory() as td:
            store = self._store(td)
            out = Path(td) / "exports"
            path, _ = export_format(store, "chat", out)
            self.assertTrue(path.exists())
            self.assertEqual(path.parent, out)
            self.assertTrue(path.name.startswith("chat-") and path.name.endswith(".jsonl"))

            empty = Store(Path(td) / "empty.jsonl")
            with self.assertRaises(ExportError):
                export_format(empty, "prompt", out)
            with self.assertRaises(ExportError):
                export_format(store, "nope", out)


class TinyModelTest(unittest.TestCase):
    def test_train_answer_and_reload(self):
        with tempfile.TemporaryDirectory() as td:
            store = Store(Path(td) / "dataset.jsonl")
            store.add("sft", "你的名字叫什么", "我的名字叫小模型")
            store.add("sft", "为什么天空是蓝色的？", "因为蓝光更容易被散射。")
            model_path = Path(td) / "tiny-model.json"
            model = train_model(store, model_path)
            self.assertTrue(model_path.exists())
            self.assertEqual(len(model["pairs"]), 2)
            self.assertGreater(model["vocab_size"], 0)
            self.assertGreater(model["params"], 0)
            self.assertEqual(model["train_accuracy"], 1.0)
            self.assertTrue(model.get("w1") and model.get("w2"))

            hit = tiny_answer(model, "你的名字叫什么")
            self.assertEqual(hit["mode"], "神经网络预测")
            self.assertEqual(hit["answer"], "我的名字叫小模型")

            near = tiny_answer(model, "你叫什么名字")
            self.assertEqual(near["mode"], "神经网络预测")
            self.assertEqual(near["answer"], "我的名字叫小模型")

            miss = tiny_answer(model, "今天晚饭吃什么")
            self.assertEqual(miss["mode"], "没学过")

            loaded = load_model(model_path)
            self.assertEqual(loaded["pairs"][0]["prompt"], "你的名字叫什么")
            self.assertEqual(len(loaded["w1"]), loaded["hidden_dim"])

            # 强化学习微调：GRPO 风格策略梯度，保存统计信息
            stats = train_rl(model, epochs=3, group_size=4)
            self.assertEqual(stats["epochs"], 3)
            self.assertEqual(stats["samples"], 3 * 2 * 4)
            self.assertIn("aug_before", stats)
            self.assertIn("aug_after", stats)
            self.assertEqual(stats["orig_after"], 1.0)
            self.assertIn("rl", model)

            empty = Store(Path(td) / "empty.jsonl")
            with self.assertRaises(TinyModelError):
                train_model(empty, Path(td) / "empty-model.json")


if __name__ == "__main__":
    unittest.main()