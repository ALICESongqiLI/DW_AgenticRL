# Task01 学习笔记：从最小 GRPO 闭环到 GSM8K 完整回答训练

日期：2026-12-14。课程：Datawhale Agentic RL Lab。

更新：已完成真实 GSM8K 数据上的完整回答训练，见第 9 节。4 个 step 中发生 3 次有效更新，固定 4 题测试前后均为 4/4；模型与后端和课程默认配置不同。

这次我先理解“模型如何根据自己生成的回答学习”，再使用 HTC 的 GPU 跑通一个真实参数更新实验。实验使用 Qwen2.5-1.5B-Instruct 和 LoRA，完成了采样、奖励计算、组内优势、反向传播、参数更新、保存与重载验证。它是经过简化的训练闭环实验，尚不是课程 GSM8K 实验的完整复现。

## 1. 为什么先检查环境

我的 Mac 是 Apple Silicon，当前终端使用 Python 3.9.6，未找到 uv，磁盘可用空间约 1.5 GiB。课程原仓库要求 Python >=3.13，完整依赖包含 PyTorch，因此选择复用 HTC 现有环境与离线模型。

HTC 使用 Slurm 管理计算资源。登录节点用于查看文件和提交作业，训练通过 sbatch 在分配到的 GPU 节点运行。本次未安装新依赖，未下载新模型，未调用 PyTRIO，也没有使用 SwanLab；实验记录保存在本地 JSON 和 Slurm 日志中。

| 项目 | 本次实际配置 |
| --- | --- |
| Slurm 作业 | 9678574，COMPLETED，ExitCode 0:0 |
| 计算节点 / GPU | compute-node-1 / NVIDIA H100 PCIe |
| Python / CUDA runtime | 3.12.3 / 13.0 |
| PyTorch / Transformers | 2.14.1 / 5.19.0 |
| PEFT / Accelerate | 0.21.2 / 1.15.0 |
| 模型 | Qwen/Qwen2.5-1.5B-Instruct |
| 模型 revision | 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 |
| 精度 | 基础模型 float16 |
| LoRA | q_proj、v_proj；r=8，alpha=16，dropout=0 |
| 可训练参数 | 1,089,536；模型含适配器共 1,544,803,840 参数 |
| 资源申请 | 1 GPU、2 CPU、24 GiB 主机内存、15 分钟时限 |

课程 Python >=3.13 的要求对应原仓库；本次自写的 HTC 实现实际使用 Python 3.12.3，两者环境并不等同。

## 2. 从一个具体问题理解训练

题目是“17 + 25 的最后一位数字是什么？”正确答案是 2。模型根据题目生成数字，程序只负责判断这个数字是否正确，再根据这一组回答的相对表现更新模型。

- **策略（policy）**：给定上下文时，模型选择动作的概率分布。完整语言模型是在全部 token 上的分布；本实验只允许十个数字，对其概率重新归一化。
- **采样轨迹（rollout）**：从当前策略实际抽样得到的回答。本实验每条轨迹只有一个数字动作，没有长推理过程。
- **奖励（reward）**：答对为 1，答错为 0。标准答案只用于评分，没有作为模型生成的回答，也没有做 SFT 热启动。
- **优势（advantage）**：当前回答的奖励相对于同题组内平均奖励高多少。本实验沿用课程 demo 的 `reward - mean_reward`，没有除以组内标准差。
- **LoRA**：冻结基础模型，更新额外加入的低秩适配参数。它决定训练哪些参数；GRPO 则决定如何利用奖励更新这些参数。

SFT 通常让模型拟合给定的目标回答；这里的 RL 先让模型采样回答，再利用奖励产生更新方向。PyTRIO 是课程使用的远程训练后端，不是 GRPO 算法本身，所以也可以在 HTC 直接完成计算。

## 3. 采样、奖励与优势的真实记录

本次配置固定随机种子 20261214，每组采样 32 个数字，temperature=2，学习率 1e-4。较高温度增加探索。采样和计算损失使用同一个十数字受限、温度为 2 的策略。

第一组真实采样中，32 个回答有 18 个正确，14 个错误：

```python
mean_reward = 18 / 32           # 0.5625
correct_advantage = 1 - 0.5625  # +0.4375
wrong_advantage = 0 - 0.5625    # -0.5625
```

所以优化目标会鼓励正确动作，抑制采到的错误动作。第一次更新后，正确数字 2 的概率由 58.88% 变为 77.49%。这是同一道训练题、同一个受限策略中的概率变化。

有一组题目是“7 × 8 的最后一位数字是什么？”，32 次采样全部错误。此时平均奖励是 0，每个回答的优势都是 `0 - 0 = 0`，脚本跳过更新。

全对时也一样：奖励全是 1，平均奖励为 1，每个优势都是 `1 - 1 = 0`。因此，优势全零意味着组内没有相对差异；可能全对，也可能全错，必须同时看 reward。

| 采样组 | 正确次数 / 32 | 正确回答优势 | 错误回答优势 | 处理 |
| --- | --- | --- | --- | --- |
| 0：17+25 的末位 | 18 | +0.4375 | -0.5625 | 更新 1 |
| 1：7×8 的末位 | 0 | 本组未采到正确动作 | 0 | 跳过 |
| 2：9+4 的末位 | 1 | +0.96875 | -0.03125 | 更新 2 |
| 3：3×3 的末位 | 1 | +0.96875 | -0.03125 | 更新 3 |
| 4：17+25 的末位 | 30 | +0.0625 | -0.9375 | 更新 4 |

这也说明，模型必须先探索到有差别的结果，组内相对奖励才能提供训练信号。

## 4. 更新究竟发生在哪里

每组样本来自更新前的当前模型；更新后，下一组重新采样。这就是本实验中的 on-policy。采样时的 logprob 固定下来，随后重新前向计算同一动作在当前策略下的 logprob：

```python
advantages = rewards - rewards.mean()
ratio = (current_logprob - old_logprob).exp()
loss = -(ratio * advantages).mean()
loss.backward()
optimizer.step()
```

`logprob` 是动作概率的对数；两者相减后取指数，就是新旧动作概率之比。采样时的 logprob 和 advantage 不接收梯度。本实验每组只做一次更新，新旧策略在更新前相同，因此 ratio=1，但 ratio 对当前模型参数仍有导数。采用的是 importance-sampling 策略梯度目标，没有 PPO clipping、额外 critic 或 reference KL 惩罚。

本次日志里 loss 恰好为 0。这是因为 ratio=1，且组内 advantage 的均值为 0。**loss 数值为 0 不等于梯度为 0。** 四次更新记录的裁剪前梯度范数约为 9.517、0.634、0.453、2.188，梯度裁剪阈值为 1；LoRA 参数的整体 L2 变化为 0.213774。参数确实发生了更新。

代码中 `model.eval()` 关闭 dropout 以保持采样与打分一致，它不会关闭自动求导；只有 `no_grad()` 中的采样和评估不记录梯度。

## 5. 运行结果与验证

共处理 5 组，采样 160 个数字，完成 4 次有效更新，跳过 1 个退化组。PyTorch 记录的峰值 allocated GPU memory 约 3.10 GiB；这不是 nvidia-smi 中包含上下文等开销的总显存。

Slurm 作业总运行时间为 9 分 51 秒。脚本在完成 Python 依赖导入后开始的计时为 155.93 秒，包含模型加载、评估、采样、更新、保存和重载，因此不能把它当作纯训练计算时间。启动阶段观察到共享文件系统读取等待。

四道训练题在全部更新前后的正确动作概率如下。这些概率是在“只允许十个数字、temperature=2”的策略下计算的，不是原模型自然语言作答的正确率。

| 题目 | 正确数字 | 更新前概率 | 更新后概率 |
| --- | --- | --- | --- |
| What is the last digit of 17 + 25? | 2 | 58.88% | 96.82% |
| What is the last digit of 7 times 8? | 6 | 1.73% | 3.03% |
| What is the last digit of 9 + 4? | 3 | 6.97% | 24.12% |
| What is the last digit of 3 times 3? | 9 | 8.44% | 10.84% |

四题平均正确动作概率从 19.00% 变为 33.70%。第二题没有直接产生更新，但共享参数仍会受到其他题目的更新影响。该题最终正确数字概率仍只有约 3.03%，也提示不能把这次结果描述为模型已经学会算术。

LoRA adapter 已保存，重新加载到同一基础模型上后，第一道题的十数字概率与保存前完全一致，最大绝对误差为 0。这项检查验证了本次 checkpoint 的保存与加载；未保存优化器状态，因此不是完整的断点续训 checkpoint。

证据文件：

- `../experiments/task01/results/config.json`：任务、训练预算和限制。
- `../experiments/task01/results/environment.json`：软件版本、GPU、作业 ID 和运行脚本 SHA-256。
- `../experiments/task01/results/groups.json`：每组的动作、reward、advantage、梯度和概率变化。
- `../experiments/task01/results/before.json`、`after.json`：四题的完整概率分布。
- `../experiments/task01/results/summary.json`：完成状态与汇总指标。
- `../experiments/task01/results/adapter/`：LoRA 适配器，约 4.38 MB。
- `logs/task01_9678574.out`、`.err` 和 `slurm_9678574.txt`：原始日志与调度退出记录。

本地运行脚本的 SHA-256 与作业记录一致。原课程仓库基线 commit 为 `6065110c457832bf37b2a205c89cabba9bffb7b7`；HTC 实验脚本独立存放，没有修改原课程代码。

## 6. 遇到的问题与解决方式

本机空间不足、Python 版本不符合课程要求，因此使用 HTC 已有的 Python/模型资源。登录节点做 PyTorch 导入检查时出现共享库映射错误，同时查到虚拟内存上限为 2 GiB；该限制可能导致错误，但没有通过单独改变限制重试来确证因果。GPU 计算节点的虚拟内存限制为 unlimited，最终成功完成实验。

作业启动时依赖读取较慢，进程检查显示等待共享文件系统。以最终 COMPLETED、退出码 0、非零梯度、参数变化和 checkpoint 重载结果为依据确认闭环成功，而不是以“作业已提交”或“模型开始加载”作为成功标志。

## 7. 与课程原实验的关系和边界

课程原例使用 PyTRIO、Qwen3.5-4B、GSM8K 完整回答和 SwanLab。本次使用 HTC、Qwen2.5-1.5B、四道合成单数字任务与本地日志。共有的学习点是当前策略采样、可验证奖励、组内相对优势与参数更新。

本次支持的结论是：我跑通了一个真实语言模型在 GPU 上的简化 GRPO 训练闭环，并能解释奖励、优势、梯度与参数更新的关系。因为动作受限、题目极少、训练与评估题相同、只跑一个 seed 且没有基线对照，本次结果不支持数学泛化能力提升、Agent 工具使用能力提升或 GRPO 优于其他算法的结论。

后续已接入 GSM8K 完整回答并完成固定测试题检查，见第 9 节。进一步讨论任务效果仍需要更大的独立评测集和受控对比。

## 8. 打卡交付说明

活动页 Task01 的评审要点是“有学习笔记，发布至任一社交媒体即可”。发布后向平台提交笔记链接。本笔记已发布到 GitHub 学习仓库；第一阶段已于 2026-12-15 提交，提交后显示待审核。页面显示 Task01 截止 2026/12/15 20:00，但没有标注时区。

如果后续发布，需将本文及希望公开的实验证据上传到自己选定的平台；本文中的本地相对路径不会自动成为公开链接。本次没有 SwanLab 在线记录链接；公开页面中未看到 Task01 必须使用 PyTRIO 或 SwanLab 的要求，若组织者另有群内说明，应再核对。

参考：

- [活动任务与评审要求](https://teamlearning.datawhale.cn/activities/14)
- [课程环境配置与基础概念](https://datawhalechina.github.io/agentic-rl-lab/experiments/getting-started/)
- [课程 GRPO 原理](https://datawhalechina.github.io/agentic-rl-lab/experiments/grpo/)
- [课程 GRPO 代码](https://github.com/datawhalechina/agentic-rl-lab/blob/main/experiments/grpo/01-demo-sync.py)
- [PEFT LoRA 说明](https://huggingface.co/docs/peft/en/package_reference/lora)


## 9. 续篇：跑通真实 GSM8K 完整回答训练

上一轮单数字实验帮助我理解训练闭环；这一轮改用 GSM8K 的真实数学应用题，让模型生成完整回答，在 HTC 上跑通课程的采样、判分和 GRPO 更新流程。

### 9.1 保留了哪些课程设计，调整了什么

课程提示模板、few-shot 示例、最后一个 boxed 答案提取、轻量归一化和 0/1 判分函数直接从原脚本提取，函数 AST 已核对一致。使用 OpenAI 官方 GSM8K JSONL，训练集 7,473 条，测试集 1,319 条；记录了文件 SHA-256。标准答案只用于判分，不进入 prompt。

后端仍为 HTC，模型仍为离线缓存的 Qwen2.5-1.5B-Instruct，而非课程默认 Qwen3.5-4B。这一轮从原始基础模型重新开始，没有加载上一轮单数字实验训练出的 adapter。软件版本与前文相同。因模型、预算、训练后端和损失归约选择存在差异，应称为“课程 GSM8K 流程的 HTC 适配版”，不是精确复现课程结果。

| 配置 | 本轮实际设置 |
| --- | --- |
| 作业 / 节点 / GPU | 9678884 / compute-node-2 / NVIDIA H100 NVL |
| 训练数据 | train split 索引 0–7，共 8 道题 |
| 测试检查 | test split 索引 0–3，固定 4 题，不用于本次更新 |
| 预算 | 4 steps；每步 2 题，每题 4 个回答；最多 512 新 tokens |
| 训练采样 | 完整词表，temperature=1、top_p=1、top_k=0 |
| 测试解码 | greedy，每次选概率最高的下一个 token；前后设置相同 |
| LoRA | q_proj/v_proj，r=32，alpha=64，dropout=0；4,358,144 个可训练参数 |
| 优化器 | AdamW，lr=4e-5，betas=(0.9,0.95)，weight decay=0，梯度裁剪阈值 1 |
| 日志 | JSON 和 Slurm 日志，未使用 SwanLab |

`batch_size=2` 与 `group_size=4` 不同：每步是两道不同题，每道题各采四份回答。组内平均奖励分别按题计算，不能将两道题合在一起算平均优势。

### 9.2 从完整回答到 token 损失

以记录中的一条回答为例，prompt 有 197 个 token，completion 有 176 个 token（包括结束 token）。自回归训练用前面的内容预测下一个 token：

```text
输入： P0  P1  P2  C0  C1
目标： P1  P2  C0  C1  C2
掩码：  0   0   1   1   1
```

P 是提示，C 是回答。实际例子中，最后一个 prompt token 位于索引 196，它所在位置的 logits 预测第一个回答 token。前 196 个 prompt 内部预测位置不进入损失，176 个 completion 目标位置进入损失，padding 不进入损失。这就是 completion mask 的作用。提示仍影响回答，也参与相应计算；被排除的是提示位置的直接预测目标。

采样时保存实际生成的 token 及其 old logprob。更新前再用完整前缀逐位置计算同一回答的 current logprob，构造：

```python
advantage = reward - same_question_mean_reward
ratio = exp(current_logprob - old_logprob)
loss = -sum(ratio * advantage) / completion_token_count
```

每条回答只有一个最终奖励，因此同一回答的各 token 使用同一个 advantage。这是序列级奖励的分配方式，并不意味着程序知道每一步推理是否正确。本例没有额外 critic、reference KL、PPO clipping 或 advantage 标准差归一化。

本实现的归约方式是：对一个 step 所有非退化组的 completion token 目标求和，再除以这些 token 的总数；各回答依次反向传播累积梯度，整个 batch 最后更新一次。这个选择显式记录在配置中，未核实与 PyTRIO 内置归约逐项相同。由于不同回答长度不同，loss 数值也不必像单数字例子那样为 0。

### 9.3 真实采样解释了为什么有些 step 不更新

第一个 step 的两道题，一题四次都得 1 分，另一题四次都得 0 分。平均 reward 是 0.5，但每道题组内的优势都为 0，所以没有更新。

第二个 step 中，“Betty 买钱包还差多少钱”的标准答案是 5，四次回答最后分别给出 `0、5、10、95`，奖励为 `[0,1,0,0]`。组内均值为 0.25，正确回答的优势是 +0.75，其余三条为 -0.25。正确回答有 108 个 token，这 108 个 token 共用 +0.75 的优势；不是只训练最后的数字 5。

| step（从 0 开始） | 平均训练 reward | 退化组比例 | 参与优化的回答 token 数 | 实际更新 |
| --- | --- | --- | --- | --- |
| 0 | 0.500 | 100% | 0 | 否 |
| 1 | 0.500 | 0% | 1281 | 是 |
| 2 | 0.375 | 0% | 2047 | 是 |
| 3 | 0.875 | 50% | 689 | 是 |

共采样 32 条回答、5,491 个 completion token，其中 4,017 个 token 进入优化；8 个组中 3 个是退化组。4 个配置 step 实际发生 3 次更新。有效更新的梯度范数约为 0.133、0.110、0.125，LoRA 参数 L2 变化约为 0.117966。

训练 reward 随 step 变化时，题目也在变化，因此不能把表中从 0.5 到 0.875 的变化直接解释为模型能力提升。

### 9.4 零 reward 可能是格式失败，也可能是数值错误

32 条训练回答中，18 条获得 1 分，整体训练 reward 为 0.5625；有 4 条没有提取到 boxed 答案，均为 0 分。所有回答都在结束符处停止，没有达到 512-token 上限的截断。

人工阅读这 4 条未提取到 boxed 答案的回答，发现其中两条最终数值正确：

- 时薪 12 美元、工作 50 分钟的问题，模型计算出 10 美元，最后写成 `$10.00`，没有使用 boxed，奖励仍为 0。
- 阅读页数问题，模型计算出正确的 42 页，但同样没有 boxed，奖励为 0。

另外两条无 boxed 回答的最终数值也错误，分别给出了 36,000 和 17。因此不能将“未使用 boxed”等同于“只有格式问题”，也不能将所有 0 分等同于数学计算错误。

这轮没有改动课程判分器或重算训练奖励。人工复核只用于解释反馈边界，记录于 `unboxed_manual_review.json`，不是对全部推理步骤正确性的验证。课程的轻量归一化也不覆盖所有数值等价写法，后续若调整 grader，应作为独立实验记录。

### 9.5 测试与保存验证结果

固定的 4 道测试题，训练前与训练后都为 **4/4**。前后没有观察到这 4 题最终答案正确数的变化。它们只提供很小的独立测试检查，不能报告为 GSM8K 全测试集准确率，也不能说明训练提升了泛化能力。

采样时保存的概率与更新前重新前向计算的概率接近：有效 step 的 `abs(ratio-1)` 平均约 0.0011–0.0012，最大约 0.030。采样与训练使用相同温度和完整词表设置，但实际数值路径不同；本次记录这些差异，没有验证与 PyTRIO 的数值等价性。

Slurm 最终状态为 COMPLETED，退出码 0:0，作业耗时 9 分 32 秒。脚本从开始到完成记录约 522.92 秒，其中依赖导入约 317 秒；四个训练 step（含采样和优化）合计约 64 秒。PyTorch 记录的峰值 allocated 显存约 5.23 GiB，不包含所有 GPU 上下文开销。

LoRA adapter 已保存。在同一个固定提示上，重载后的下一 token 概率分布与保存前最大绝对差为 0。本次保存的是适配器，不含优化器状态。

这一轮可以确认完整 GSM8K 文本采样、课程规则判分、completion-only 损失、非零梯度与参数更新、适配器保存与重载均已跑通。仍不能据此建立算法优劣或能力提升的结论。

### 9.6 代码与证据位置

新增实验位于 `../experiments/gsm8k/`，完整复现说明见 `../experiments/gsm8k/README.md`：

- `train_gsm8k_htc.py`：HTC 训练和测试循环。
- `course_logic.py`：从课程提取的提示与判分函数，许可证见 `COURSE_LICENSE`。
- `../experiments/gsm8k/results/config.json`、`environment.json`：配置、数据哈希、软件/GPU 信息、脚本哈希。
- `../experiments/gsm8k/results/groups.json`：每条训练回答、答案、奖励、优势、token 和 old logprob。
- `../experiments/gsm8k/results/steps.json`：每步实际更新、梯度与 token 统计。
- `../experiments/gsm8k/results/alignment_example.json`：prompt/completion 的右移对齐实例。
- `../experiments/gsm8k/results/eval_before.json`、`eval_after.json`：固定测试题前后回答。
- `../experiments/gsm8k/results/unboxed_manual_review.json`：四条无 boxed 回答的人工阅读记录。
- `../experiments/gsm8k/results/summary.json`、`adapter/`：完成汇总与适配器。
- `logs/gsm8k_9678884.out`、`.err`、`slurm_9678884.txt`：执行日志与退出证据。

运行脚本与课程辅助函数的本地 SHA-256 均与作业记录一致。数据来自 [OpenAI 官方 GSM8K 仓库](https://github.com/openai/grade-school-math)；课程流程对照 [GRPO 原理与代码说明](https://datawhalechina.github.io/agentic-rl-lab/experiments/grpo/)。本轮日志已保存，笔记已发布到 GitHub 学习仓库；第一阶段已于 2026-12-15 提交，提交后显示待审核。


## 公开版本说明

服务器用户名、节点名及内部环境路径已替换。模型和 LoRA 权重、API Key、完整数据集及其他研究项目不随仓库发布。环境中的 source hash 保留为原始运行来源记录；公开脚本仅调整环境入口，尚未在新机器上重新运行验证。原始数值、回答、奖励和指标未改动。
