# DW_AgenticRL

记录 Datawhale Agentic RL Lab 的学习过程、代码理解和 HTC GPU 实验。当前已完成最小 GRPO 教学实验、真实 GSM8K GRPO，以及 OPD 训练流程检查。

这是个人学习仓库，课程来源为 [datawhalechina/agentic-rl-lab](https://github.com/datawhalechina/agentic-rl-lab)。本仓库使用 HTC GPU 和缓存的 Qwen2.5-1.5B-Instruct，与课程默认模型及 PyTRIO 后端有差别。

## 学习笔记

- [Task06：学习复盘与 Search-R1 拓展](notes/Task06_学习复盘与Search-R1拓展.md)（课程回顾、代码解读与标准库合成轨迹演示）

- [Task05：General OPD 训练实战与对比分析](notes/Task05_General_OPD训练实战与对比分析.md)（4次真实更新、892 tokens、重载验证与负结果分析）
- [Task04：General OPD 原理与代码解读](notes/Task04_General_OPD原理与代码解读.md)（配套可运行数学演示）

- [Task03：GRPO 训练实战与实验分析](notes/Task03_GRPO训练实战与实验分析.md)（真实训练记录、逐步指标与可复算 CSV）

- [Task02：GRPO 原理与代码解读](notes/Task02_GRPO原理与代码解读.md)（配套无 GPU 数学演示，适合 Windows 学习）

- [Task01：从最小 GRPO 闭环到 GSM8K 完整回答训练](notes/Task01_学习笔记.md)
- [结合 Betty 钱包题的一条真实回答，逐步理解 reward、advantage、token mask 和 loss](notes/GSM8K_真实回答代码导读.md)

## 已完成的实验

| 实验 | 实际执行 | 结果与边界 |
| --- | --- | --- |
| [单数字最小实验](experiments/task01/) | 160 次采样，4 次 LoRA 更新 | 验证组内优势和真实参数更新；没有独立测试集 |
| [GSM8K 完整回答实验](experiments/gsm8k/) | 8 道训练题、32 条回答，4 steps 中实际更新 3 次 | 固定 4 道测试题，训练前后均为 4/4；不足以判断泛化提升 |
| [General OPD 最小实验](experiments/task05/) | 1.5B学生 + 冻结7B老师，4次LoRA更新，892 tokens | 512-token诊断前后2/4→1/4，老师3/4；未显示能力提升 |

GSM8K 生成 5,491 个回答 token，4,017 个参与优化，训练 reward 为 18/32。4 条回答未提取到 boxed 答案，其中两条最终数值正确，说明奖励也受格式约束影响。两轮都验证了非零梯度、LoRA 参数变化，以及适配器保存后重载的概率一致性。

详细证据：[GSM8K 汇总](experiments/gsm8k/results/summary.json)、[逐步训练指标](experiments/gsm8k/results/steps.json)、[全部采样回答](experiments/gsm8k/results/groups.json)、[前测](experiments/gsm8k/results/eval_before.json)、[后测](experiments/gsm8k/results/eval_after.json)。

## 如何运行

原始运行环境为 Linux、Python 3.12.3、CUDA 13.0，GPU 分别为 H100 PCIe / H100 NVL。软件版本记录在 [requirements-observed.txt](requirements-observed.txt)；它是已运行环境的记录，不是经过新环境安装验证的跨平台锁文件。

1. 准备 CUDA GPU 与 PyTorch、Transformers、PEFT、Accelerate 环境。
2. 准备本地 Qwen2.5-1.5B-Instruct 模型 snapshot。记录的模型 revision 为 `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`。
3. 下载官方 GSM8K 数据并校验哈希：

```bash
python experiments/gsm8k/download_data.py
```

4. 在已分配的 GPU 环境运行：

```bash
export MODEL_PATH=/path/to/local/model/snapshot
cd experiments/gsm8k
python train_gsm8k_htc.py --output my_run \
  --steps 4 --batch-size 2 --group-size 4 --max-tokens 512 --eval-size 4
```

使用 Slurm 时，按集群规则配置账号/分区和 Python 环境，再提交示例脚本：

```bash
export PYTHON_BIN=/path/to/python
export MODEL_PATH=/path/to/local/model/snapshot
mkdir -p logs
sbatch run.sbatch
```

模型权重和 LoRA 权重不随仓库发布。完整数据集按需从官方来源下载，不放入 Git。

## 实验记录的完整性

- 结果的回答、奖励、优势、指标和数据哈希保留原始数值。
- 服务器用户名、节点名及内部路径已去除或替换。
- 公开训练脚本只调整了环境/路径入口，尚未在新的环境中重新运行；结果中的 `original_execution_source_sha256` 是原始集群脚本的来源记录，不是公开修改版的哈希。
- 不将训练 reward 曲线当作测试准确率，不将 4 道测试题的结果当作完整 GSM8K 基准成绩。
- 平台最近核对：Task01、Task02 已通过；Task03 已补交、待审核；Task04 已正常提交、待审核。Task05 已正常提交、待审核；Task06 材料已完成，提交与审核状态以活动页面为准。

课程代码和数据来源见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
