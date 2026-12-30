# 训练终端 · 语料工坊（TrainTerm）

在终端里给语言模型准备训练数据的小工具：**预训练拆句**（输入一句话拆成「题目 → 答案」）+ **后训练问答**（输入「问题 + 答案」），录完一键导出成 mlx-lm、LLaMA-Factory 等训练框架能直接读取的文件。

纯 Python 标准库实现，**零依赖、不用 pip install**，中文界面。

## 功能一览

- **预训练 · 拆句**：输入一句话，程序按「靠近正中间的标点之后」自动切两段；左段是**题目**（模型输入），右段是**答案**（模型要学的下文）。切分点可用 `← →` 逐字微调、`PgUp/PgDn` 大步移动、`Home/End` 到两端。
- **后训练 · 问答**：输入一个问题，再写答案（支持多行，`Enter` 换行、`Ctrl+D` 保存），组成一条 SFT 问答对。
- **语料库**：列表浏览、`Enter` 查看全文、`d` / `Delete` 删除。
- **导出**：一键导出 5 种格式（见下文），带语料统计和估算 token 数。
- **训练模型（从零神经网络）**：不下载底座模型，直接用当前语料训练一个小型前馈神经网络（字符 1-gram/2-gram 哈希特征 → 隐藏层 tanh → softmax），用反向传播 + 梯度下降更新权重，保存到 `data/tiny-model.json`，训练一般几秒完成。
- **强化学习（GRPO 风格策略梯度）**：在监督训练好的模型上继续做强化学习微调——随机生成同义改写、加称呼、漏字的扰动题，按概率采样答案，答对奖励 +1、答错 0，用组内相对优势更新策略；训练后显示扰动题准确率提升和原题保持情况。
- **试聊**：在终端界面里直接向训练好的神经网络提问，显示答案和置信度；置信度不够时会回答「没学过」。
- **命令行子命令**：不想开界面时，也可以一行命令录入 / 导出 / 训练 / 试聊，方便写脚本批量灌语料。
- **数据都在本地**：`data/dataset.jsonl` 一行一条 JSON，随时能看、能备份、能直接进 Git。

## 界面预览

```
 训练终端 · 语料工坊 v1.3.1                         预训练 2 条 · 后训练 1 条
────────────────────────────────────────────────────────────────────────────
  预训练 · 拆句 （给模型练「接着往下写」）

  整句 ▸  今天天气真好，┃我们去公园吧。
  题目 ▸ 今天天气真好，
  答案 ▸ 我们去公园吧。

  切分点：第 7 字之后（左 7 字 / 右 7 字，共 14 字）
 ● 已保存 #1（预训练）：「今天天气真好，」→「我们去公园吧。」
 ← → 微调 1 字 · PgUp/PgDn 移动 4 字 · Home/End 到两端 · Enter 保存 · r 重输 · Esc 返回
```

## 快速开始

**方式一：双击启动（macOS）**

双击项目里的 `启动训练终端.command`，会自动打开终端并进入界面。

**方式二：命令行**

```bash
cd train-terminal
python3 train_terminal.py        # 进入终端界面（主菜单）
```

主菜单操作：`↑↓` 或 `j/k` 选择，`Enter` 打开，数字键 `1-7` 直达，`q` 退出；任何界面按 `Esc` 返回主菜单，`Ctrl+C` 随时退出。

## 操作说明

### 1 预训练 · 拆句

1. 输入一整句话，回车 → 程序自动切分，显示彩色预览（题目黄色、答案绿色、`┃` 是切分线）。
2. 用 `← →` 微调切分位置；`PgUp/PgDn` 每次 4 字；`Home/End` 到两端。
3. `Enter` 保存；`r` 重新输入；`Esc` 回主菜单。

### 2 后训练 · 问答

1. 输入问题，回车 → 进入答案编辑。
2. 答案支持多行：`Enter` 换行，`Ctrl+D` 保存，`Esc` 取消（问题会保留）。
3. 方向键可在答案里移动光标，`Ctrl+U` 删除到行首。

### 5 训练模型

按 `Enter` 用当前全部语料从零训练一个小型神经网络（不需要下载底座模型），结果保存到 `data/tiny-model.json`。训练完成后显示隐藏层规模、参数数量和训练集准确率。

### 6 强化学习

先完成「5 训练模型」，再按 `Enter` 做强化学习微调：随机生成同义改写、加称呼、随机漏字的扰动题，按策略网络输出的概率采样答案，答对奖励 +1、答错 0，用 GRPO 风格的组内相对优势做策略梯度更新（带锚点正则，避免忘掉原题）。完成后显示扰动题准确率和原题准确率。

### 7 试聊

输入问题回车发送，模型会显示答案、置信度和网络认为最像的问题；置信度不够时会回答「没学过」。没学过的问题可以先回「2 后训练 · 问答」教它一条，再去「5 训练模型」重训。

## 命令行子命令

```bash
# 预训练拆句（不填 --split 就自动切分）
python3 train_terminal.py add-pretrain "今天天气真好，我们去公园吧。"
python3 train_terminal.py add-pretrain "小明很早就起床了他背上书包去上学。" --split 8

# 后训练问答
python3 train_terminal.py add-sft "为什么天空是蓝色的？" "因为阳光进入大气后，蓝光更容易被散射。"

# 查看
python3 train_terminal.py list
python3 train_terminal.py stats
python3 train_terminal.py formats

# 导出（-f all 一次导出所有能导的格式）
python3 train_terminal.py export -f all
python3 train_terminal.py export -f chat -o exports/train.jsonl

# 监督训练神经网络，再做强化学习微调，然后试聊
python3 train_terminal.py train
python3 train_terminal.py rl
python3 train_terminal.py chat "为什么天空是蓝色的？"
python3 train_terminal.py chat        # 不带问题时进入连续问答，输入 q 退出
```

全局参数：`--data 语料文件路径`（默认 `data/dataset.jsonl`）、`--out-dir 导出目录`（默认 `exports/`）、`--model 微型模型路径`（默认与数据文件同目录的 `tiny-model.json`），放在子命令前后都可以。

## 数据文件

`data/dataset.jsonl`，每行一条：

```json
{"id": 1, "type": "pretrain", "prompt": "今天天气真好，", "answer": "我们去公园吧。", "created_at": "2026-12-29T23:30:00+08:00"}
{"id": 2, "type": "sft", "prompt": "为什么天空是蓝色的？", "answer": "因为阳光进入大气后，蓝光更容易被散射。", "created_at": "2026-12-29T23:31:00+08:00"}
```

- `type`：`pretrain`（预训练拆句）或 `sft`（后训练问答）
- `prompt`：题目 / 问题；`answer`：答案
- 每次新增 / 删除都会立刻原子写回文件；坏行会被跳过并提示，不影响其他语料

想试玩可以先用示例数据：

```bash
cp examples/sample-dataset.jsonl data/dataset.jsonl
```

## 导出格式

| 格式 | 文件 | 内容 | 适用 |
| --- | --- | --- | --- |
| `prompt` | `prompt-时间.jsonl` | `{"prompt": "...", "completion": "..."}`，**全部条目** | 续写 / 补全训练，如 mlx-lm completions |
| `chat` | `chat-时间.jsonl` | `{"messages": [{"role": "user", ...}, {"role": "assistant", ...}]}`，**仅后训练** | 对话微调，如 mlx-lm chat、OpenAI 格式 |
| `alpaca` | `alpaca-时间.jsonl` | `{"instruction": "...", "input": "", "output": "..."}`，**仅后训练** | 指令微调，如 LLaMA-Factory |
| `sharegpt` | `sharegpt-时间.jsonl` | `{"conversations": [{"from": "human", ...}, {"from": "gpt", ...}]}`，**仅后训练** | 多框架通用对话格式 |
| `txt` | `txt-时间.txt` | 预训练完整句子，一行一条，**仅预训练** | 纯文本续训 |

> 为什么对话类格式只导后训练？预训练拆出来的「题目」常常是半句话，不适合当作“用户提问”喂给对话模板。

### 接到训练框架

**mlx-lm（Mac 本地 LoRA 微调）**：它的 `--data` 需要一个目录，里面放 `train.jsonl`（和可选的 `valid.jsonl`）。把导出的 `chat-*.jsonl` 复制过去改名即可：

```bash
mkdir -p mydata
cp exports/chat-时间.jsonl mydata/train.jsonl
mlx_lm.lora --model <你的模型> --train --data ./mydata
```

预训练 / 续写数据用 `prompt-*.jsonl`，同样是放进目录改名 `train.jsonl`。

**LLaMA-Factory**：用 `alpaca-*.jsonl` 或 `sharegpt-*.jsonl`，在 `data/dataset_info.json` 里登记对应 `file_name` 和格式即可。

格式依据：[mlx-lm 的 LoRA 数据格式（messages / prompt+completion）](https://pypi.org/project/mlx-lm-lora/)、[mlxtuner 格式说明（alpaca / sharegpt）](https://pypi.org/project/mlxtuner/)。

## 项目结构

```
train_terminal.py         入口（直接运行进入终端界面）
启动训练终端.command      macOS 双击启动
traint/
  textutil.py             中文宽度计算、折行、光标定位、自动切分
  store.py                语料读写（JSONL，原子写入）
  formats.py              5 种导出格式
  ui.py                   curses 终端界面（主菜单 / 拆句 / 问答 / 语料库 / 训练 / 试聊 / 导出）
  tinymodel.py            从零训练的小型前馈神经网络 + GRPO 风格强化学习微调
  cli.py                  命令行参数与子命令
tests/
  test_core.py            文本工具 / 存储 / 导出单元测试
  test_tui_smoke.py       伪终端里真实驱动界面跑完整流程
examples/sample-dataset.jsonl
scripts/release_github.sh 发版脚本（打 tag、上传 GitHub Release）
```

## 开发与测试

```bash
python3 -m unittest discover -s tests -v
```

需要 Python 3.9+（自带 curses 即可，macOS / Linux 终端均可运行）。

## 版本发布

```bash
bash scripts/release_github.sh 1.0.0 "更新说明"
```

会打包源码 zip、生成 SHA256、推送代码、打 `v1.0.0` 标签并创建 GitHub Release；本地 `dist/` 只保留最新版，旧版永久留在 GitHub Releases。

## 后续计划

- 多轮对话录入与编辑已有条目
- 导入外部 JSONL / TXT 语料
- 训练集 / 验证集自动切分导出
- 在 SkyFree 等本地智能体里调用本工具做增量语料

## 开源协议

[MIT](LICENSE)