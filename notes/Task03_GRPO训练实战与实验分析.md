# Task03：GRPO 训练实战与实验分析

本次交付是对已完成真实 GPU 训练的系统分析。原始运行于 2026-12-14，Slurm 作业 9678884，状态 COMPLETED、退出码 0:0。本阶段重新核对逐条记录并生成分析文件，没有新增 GPU 训练，也没有将旧实验写成新运行。

## 1. 实验要验证什么

本实验验证 GSM8K 完整文本的采样、课程规则判分、组内相对优势、completion-only 损失、LoRA 更新及保存重载能否连通。输入为数学题，模型生成解题过程和 boxed 最终答案，程序依据答案评分。本次规模只适合训练流程检查，不能建立模型泛化提升或方法优劣的结论。

课程 Task03 的公开要求是有训练记录并公开发布；本页将实际运行配置、完整日志和分析关联起来。与 Task02 的公式解读不同，这里所有训练统计均从真实执行记录复算。

## 2. 实际运行配置

| 项目 | 配置 |
| --- | --- |
| 后端 / GPU | HTC Linux / NVIDIA H100 NVL，单 GPU |
| 模型 | Qwen2.5-1.5B-Instruct，从原始模型重新开始 |
| 模型 revision | 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 |
| 数据 | GSM8K train 前 8 题；固定 test 前 4 题作前后检查 |
| 预算 | 4 steps，batch size=2，group size=4，最多 512 新 tokens |
| 采样 | temperature=1，top_p=1，top_k=0，完整词表 |
| 奖励 | 最后一个 boxed 数值与标准答案轻量归一化后匹配，正确 1，否则 0 |
| advantage | reward - 同题组内均值；不除以标准差 |
| LoRA | q_proj/v_proj，rank=32，alpha=64，dropout=0 |
| 优化 | importance_sampling，AdamW lr=4e-5，betas=(0.9,0.95)，梯度裁剪阈值 1 |
| 损失归约 | 整个 step 非退化组 completion token 的目标求和，再除以 token 总数 |
| 软件 | Python 3.12.3、Torch 2.14.1、Transformers 5.19.0、PEFT 0.21.2 |

课程默认模型和 PyTRIO 后端与本次不同；本次属于课程 GSM8K 流程的 HTC 适配运行，不是课程默认设置的精确复现。本次只训练 importance_sampling，没有执行 PPO/CISPO 对照。

## 3. 怎样复现和查看记录

在仓库根目录下载并校验官方数据，准备本地模型 snapshot 后，在已分配的 CUDA GPU 环境执行：

```bash
python experiments/gsm8k/download_data.py
export MODEL_PATH=/path/to/local/model/snapshot
cd experiments/gsm8k
python train_gsm8k_htc.py --output my_run \
  --steps 4 --batch-size 2 --group-size 4 --max-tokens 512 --eval-size 4
```

原始运行使用 HTC 已有环境。公开脚本将私有路径改为环境变量入口，尚未在另一台机器重跑验证。Slurm 使用本目录的 run.sbatch，需要按自己集群的规则准备 Python、账号和分区；Windows 用户可以通过 SSH 连接集群。完整数据集、基础模型与 LoRA 权重不随仓库发布。

只想复算这次已保存结果，不需要 GPU、模型或新环境安装，在仓库根目录运行：

```powershell
python experiments/task03/analyze_run.py
```

分析脚本读取已有 JSON，逐项核对奖励均值、优势、token 长度和汇总，并生成 [分析汇总](../experiments/task03/analysis/summary.json)、[逐题统计](../experiments/task03/analysis/questions.csv)、[逐回答统计](../experiments/task03/analysis/answers.csv)、[逐 step 指标](../experiments/task03/analysis/steps.csv)。该脚本是日志分析，不是重新训练。

## 4. 四个 step 实际发生了什么

| step | 训练 reward | 退化组比例 | 平均回答长度 | 优化 token 数 | 是否更新 | 梯度范数 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.500 | 100% | 123.000 | 0 | 否 | 无 |
| 1 | 0.500 | 0% | 160.125 | 1281 | 是 | 0.13314 |
| 2 | 0.375 | 0% | 255.875 | 2047 | 是 | 0.11014 |
| 3 | 0.875 | 50% | 147.375 | 689 | 是 | 0.12515 |

配置了 4 个 step，实际只更新 3 次。第一个 step 两道题的奖励分别为 `[1,1,1,1]`、`[0,0,0,0]`，每组优势都为零。平均奖励 0.5 并没有提供可用的组内相对信号，因此没有更新。这也说明日志中的 step 数和优化器实际执行次数需要分别统计。

后续三个 step 的梯度范数非零且低于裁剪阈值 1。LoRA 参数整体 L2 变化约为 0.117966，说明确实发生更新；保存并重新加载 adapter 后，在一个固定提示上，下一 token 概率的最大绝对误差为 0，支持保存和重载链条可用。

每个 step 用的是不同题目，所以不能把 reward 从 0.5 变成 0.875 直接解释为训练提升。loss 也不要求单调下降；它来自不断改变的题目与采样轨迹，符号和大小不能单独作为任务效果指标。

## 5. 生成预算有多少真正用于更新

32 条回答共生成 5,491 个 completion token，平均每条约 171.59 tokens；其中 4,017 个进入优化，利用比例为 73.16%。8 个题目组中有 3 个退化组，占 37.5%；这些组消耗了生成预算，但未提供本实现需要的相对优势信号。

这个比例是“优化 token 数 / 所有生成的 completion token 数”，不等于 GPU 利用率，也不等于模型效率的普遍结论。分子、分母均不包括提示 token。回答结束符在本次实现中计入 completion，padding 不计入。

本次没有达到 512-token 上限而截断的回答。因而这里观察到的无 boxed 情况不能归因于长度上限截断。

## 6. reward=0 需要结合回答内容分析

严格判分得到 18/32 的训练奖励，即 0.5625。14 条零分回答中，10 条提取到 boxed 但数值不匹配，4 条没有提取到 boxed。

人工阅读这四条无 boxed 回答，两个最终数值正确，两个不正确。典型正确例子是时薪 12 美元、工作 50 分钟，模型算出 10 美元但直接写成 `$10.00`，没有 boxed，因此原奖励仍为 0。另一个正确例子给出 42 页，同样因格式不满足被记为 0。

这说明本奖励同时约束答案和格式。不能将所有零奖励都解释为数学推理错误，也不能将无 boxed 回答全部当成仅格式错误。人工复核只检查这些最终数值，没有验证全部推理步骤，也没有更改用于实际训练的 reward。

Betty 钱包题则展示了有效组：最终数字为 `[0,5,10,95]`，目标为 5，优势为 `[-0.25,+0.75,-0.25,-0.25]`。正确回答共 108 tokens，它们共用 +0.75；这种 outcome reward 不能精确定位哪一步推理值得奖励。细节见 [真实回答代码导读](GSM8K_真实回答代码导读.md)。

## 7. 独立测试检查没有显示正确数变化

固定 test split 前四题使用相同 greedy 解码设置，训练前为 4/4，训练后也为 4/4。这些题没有参与本次梯度更新；这不代表它们不可能出现在模型预训练材料中。

四题检查前已经全部答对，样本也极少，无法检验细微能力变化。不能把 4/4 写成整个 GSM8K 测试集的 100% 准确率，也没有证据说明本轮训练改善或损害了泛化能力。

后续若做效果研究，应预先固定更大的独立评测集和预算，并按相同模型、数据、种子与采样设置进行对照。PPO/CISPO 的公式区别已在 Task02 讨论，本次没有用实证比较它们。

## 8. 时间、显存和可核对证据

Slurm 总耗时 9 分 32 秒。训练脚本记录总时长约 522.92 秒，含导入依赖、模型加载、前后测试、训练、保存与重载。四个 step 的采样与优化合计约 64 秒，不是整个作业时间，也不是纯 backward 时间。PyTorch 峰值 allocated 显存约 5.23 GiB，不包含所有 GPU 上下文开销。

公开记录保留原始回答、token、old logprob、奖励、优势和数值，内部用户名/路径已去除。环境中的 original_execution_source_sha256 是原始集群脚本的哈希；公开入口调整版有差异。本次还修复了公开 config.json 中被路径脱敏误替换的两个官方数据 URL，数据哈希和实验数值不变。

核心证据：

- [原始运行汇总](../experiments/gsm8k/results/summary.json)
- [运行配置和数据哈希](../experiments/gsm8k/results/config.json)
- [逐条回答与奖励、优势](../experiments/gsm8k/results/groups.json)
- [逐 step 训练记录](../experiments/gsm8k/results/steps.json)
- [训练前测试回答](../experiments/gsm8k/results/eval_before.json)、[训练后测试回答](../experiments/gsm8k/results/eval_after.json)
- [无 boxed 回答人工复核](../experiments/gsm8k/results/unboxed_manual_review.json)
- [标准输出日志](../experiments/gsm8k/results/logs/gsm8k_9678884.out)、[标准错误日志](../experiments/gsm8k/results/logs/gsm8k_9678884.err)
- [Slurm COMPLETED / 0:0 记录](../experiments/gsm8k/results/slurm_9678884.txt)

## 9. 本阶段交付与结论

本页将实际 GPU 训练记录整理为可复算的实战分析：解释了为什么四个 step 只更新三次、哪些生成预算没有进入优化、为什么数值正确也可能得零分，以及小测试不能支持哪些效果结论。它验证训练流程可用，未建立 GRPO 的方法优势。

Task03 当前尚未提交。核对平台时，前两项显示已通过，第三项显示补交将消耗一次补做机会，剩余 2/2；这与群内提醒的时间口径有差异，不能仅凭提醒判断是否属于按时提交。准备好公开材料后，再确认是否使用补做机会。

参考：[课程 GRPO 实战](https://datawhalechina.github.io/agentic-rl-lab/experiments/grpo/run.html)、[官方 GSM8K 数据](https://github.com/openai/grade-school-math)、[活动页面](https://teamlearning.datawhale.cn/activities/14)。
