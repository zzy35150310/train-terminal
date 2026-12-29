"""终端界面冒烟测试：用伪终端真实驱动一遍完整流程。"""
import fcntl
import json
import os
import pty
import select
import struct
import subprocess
import sys
import tempfile
import termios
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENTRY = ROOT / "train_terminal.py"


class TuiProc:
    def __init__(self, data_path: Path, out_dir: Path, rows: int = 30, cols: int = 100):
        env = os.environ.copy()
        env.update({"TERM": "xterm-256color", "LANG": "en_US.UTF-8", "LC_ALL": "en_US.UTF-8"})
        self.master, slave = pty.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
        self.proc = subprocess.Popen(
            [sys.executable, str(ENTRY), "--data", str(data_path), "--out-dir", str(out_dir)],
            stdin=slave,
            stdout=slave,
            stderr=slave,
            env=env,
            close_fds=True,
            cwd=str(ROOT),
        )
        os.close(slave)
        self.chunks: list[bytes] = []
        self._stop = False
        self._thread = threading.Thread(target=self._pump, daemon=True)
        self._thread.start()

    def _pump(self) -> None:
        while not self._stop:
            try:
                ready, _, _ = select.select([self.master], [], [], 0.05)
                if ready:
                    data = os.read(self.master, 65536)
                    if not data:
                        break
                    self.chunks.append(data)
            except OSError:
                break

    def send(self, data: str, delay: float = 0.15) -> None:
        os.write(self.master, data.encode("utf-8"))
        time.sleep(delay)

    def wait(self, timeout: float = 20) -> int:
        rc = self.proc.wait(timeout=timeout)
        time.sleep(0.15)
        self._stop = True
        self._thread.join(timeout=1)
        try:
            os.close(self.master)
        except OSError:
            pass
        return rc

    def output(self) -> str:
        return b"".join(self.chunks).decode("utf-8", "replace")


class TuiSmokeTest(unittest.TestCase):
    def test_full_flow(self):
        with tempfile.TemporaryDirectory() as td:
            data_path = Path(td) / "dataset.jsonl"
            out_dir = Path(td) / "exports"
            tui = TuiProc(data_path, out_dir)
            time.sleep(0.6)

            # 1) 预训练：输入句子 → 自动切分 → l / h 微调 → 保存
            tui.send("1", 0.25)
            tui.send("今天天气真好，我们去公园吧。", 0.35)
            tui.send("\r", 0.3)
            tui.send("l", 0.15)  # 切分点右移 1 字
            tui.send("h", 0.15)  # 再左移回来
            tui.send("\x1bOC", 0.2)  # 应用模式方向键 → 也能右移
            tui.send("\x1bOD", 0.2)  # 应用模式方向键 ← 移回来
            tui.send("\r", 0.3)
            tui.send("\x1b", 0.3)  # 回主菜单

            # 2) 后训练：问题 → 多行答案（Enter 换行）→ Ctrl+D 保存
            tui.send("2", 0.25)
            tui.send("为什么天空是蓝色的？", 0.35)
            tui.send("\r", 0.25)
            tui.send("因为阳光进入大气后，", 0.3)
            tui.send("\r", 0.25)
            tui.send("蓝光更容易被散射。", 0.3)
            tui.send("\x04", 0.35)  # Ctrl+D 保存
            tui.send("\x1b", 0.3)

            # 3) 导出：prompt 与 chat 各导一份
            tui.send("4", 0.25)
            tui.send("\r", 0.4)
            tui.send("j", 0.2)
            tui.send("\r", 0.4)
            tui.send("\x1b", 0.3)

            # 4) 语料库：查看详情再返回
            tui.send("3", 0.25)
            tui.send("\r", 0.25)
            tui.send("\x1b", 0.3)
            tui.send("\x1b", 0.3)

            # 5) 退出
            tui.send("q", 0.4)
            rc = tui.wait()
            out = tui.output()
            self.assertEqual(rc, 0, msg="退出码非 0，输出尾部：\n" + out[-3000:])
            self.assertNotIn("Traceback", out)

            entries = [
                json.loads(line)
                for line in data_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(entries), 2, msg=entries)
            self.assertEqual(entries[0]["type"], "pretrain")
            self.assertEqual(entries[0]["prompt"], "今天天气真好，")
            self.assertEqual(entries[0]["answer"], "我们去公园吧。")
            self.assertEqual(entries[1]["type"], "sft")
            self.assertEqual(entries[1]["prompt"], "为什么天空是蓝色的？")
            self.assertEqual(entries[1]["answer"], "因为阳光进入大气后，\n蓝光更容易被散射。")

            prompt_files = list(out_dir.glob("prompt-*.jsonl"))
            chat_files = list(out_dir.glob("chat-*.jsonl"))
            self.assertEqual(len(prompt_files), 1)
            self.assertEqual(len(chat_files), 1)
            self.assertEqual(len(prompt_files[0].read_text(encoding="utf-8").splitlines()), 2)
            self.assertEqual(len(chat_files[0].read_text(encoding="utf-8").splitlines()), 1)

    def test_arrows_menu_and_library_delete(self):
        with tempfile.TemporaryDirectory() as td:
            data_path = Path(td) / "dataset.jsonl"
            out_dir = Path(td) / "exports"
            # 先用命令行子命令准备两条语料（顺带验证 CLI）
            cli_cases = [
                ["add-pretrain", "今天天气真好，我们去公园吧。"],
                ["add-sft", "为什么天空是蓝色的？", "因为蓝光更容易被散射。"],
            ]
            for args in cli_cases:
                res = subprocess.run(
                    [sys.executable, str(ENTRY), *args, "--data", str(data_path)],
                    capture_output=True,
                    text=True,
                    cwd=str(ROOT),
                )
                self.assertEqual(res.returncode, 0, msg=res.stderr)
                self.assertIn("已保存", res.stdout)

            tui = TuiProc(data_path, out_dir)
            time.sleep(0.6)
            tui.send("\x1b[B", 0.2)  # ↓ 选中「后训练 · 问答」
            tui.send("\r", 0.3)  # Enter 打开
            tui.send("\x1b", 0.3)  # Esc 回主菜单（菜单选中项会回到第一项）
            tui.send("\x1b[B", 0.2)  # ↓ 选中「后训练 · 问答」
            tui.send("\x1b[B", 0.2)  # ↓ 选中「语料库」
            tui.send("\r", 0.3)  # 打开语料库
            tui.send("\r", 0.3)  # 查看默认选中的最后一条（#2）
            tui.send("\x1b", 0.3)  # 关闭详情
            tui.send("d", 0.2)  # 触发删除确认
            tui.send("y", 0.3)  # 确认删除
            tui.send("\x1b", 0.3)  # 回主菜单
            tui.send("q", 0.3)
            rc = tui.wait()
            out_text = tui.output()
            self.assertEqual(rc, 0, msg=out_text[-2000:])
            self.assertNotIn("Traceback", out_text)
            entries = [
                json.loads(line)
                for line in data_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual([e["id"] for e in entries], [1])

    def test_train_and_chat_in_tui(self):
        with tempfile.TemporaryDirectory() as td:
            data_path = Path(td) / "dataset.jsonl"
            out_dir = Path(td) / "exports"
            res = subprocess.run(
                [sys.executable, str(ENTRY), "add-sft", "你的名字叫什么", "我的名字叫小模型", "--data", str(data_path)],
                capture_output=True,
                text=True,
                cwd=str(ROOT),
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            tui = TuiProc(data_path, out_dir)
            time.sleep(0.6)
            tui.send("5", 0.3)  # 训练模型（监督学习）
            tui.send("\r", 0.8)  # 开始训练
            tui.send("\x1b", 0.3)  # 回主菜单
            tui.send("6", 0.3)  # 强化学习
            tui.send("\r", 1.2)  # 开始强化学习
            tui.send("\x1b", 0.3)  # 回主菜单
            tui.send("7", 0.3)  # 试聊
            tui.send("你的名字叫什么", 0.3)
            tui.send("\r", 0.5)
            self.assertTrue((Path(td) / "tiny-model.json").exists())
            tui.send("\x1b", 0.3)
            tui.send("q", 0.3)
            rc = tui.wait()
            out = tui.output()
            self.assertEqual(rc, 0, msg=out[-2000:])
            self.assertNotIn("Traceback", out)
            self.assertIn("我的名字叫小模型", out)

    def test_quit_with_ctrl_c(self):
        with tempfile.TemporaryDirectory() as td:
            tui = TuiProc(Path(td) / "dataset.jsonl", Path(td) / "exports")
            time.sleep(0.5)
            tui.send("\x03", 0.3)
            rc = tui.wait()
            out = tui.output()
            self.assertEqual(rc, 0, msg=out[-2000:])
            self.assertNotIn("Traceback", out)


if __name__ == "__main__":
    unittest.main()