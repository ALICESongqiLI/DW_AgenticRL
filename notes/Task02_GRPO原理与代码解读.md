# Task02：GRPO 原理与代码解读

日期：2026-12-15。对应 Datawhale 第二阶段任务。本页是结合真实运行记录整理的学习材料，可在后续讨论中修订；尚未提交 Task02。第一阶段已于 12 月 15 日提交，提交后平台显示待审核。

## 1. 这一阶段要解释什么

第一阶段验证了训练能执行；这一阶段要把“回答得分”与“模型参数如何改变”连起来。输入是一批题目、当前模型和判分规则；输出是新参数以及可核对的采样、奖励、优势和梯度记录。训练 reward 上升不自动等于独立测试能力提升。

以实际 GSM8K 的 Betty 钱包题为例：钱包 100 美元，已有 50，父母给 15，祖父母给 30，还差 5。四条采样回答的最终数值分别为 0、5、10、95，奖励为 `[0,1,0,0]`。正确回答并不是程序预先写进去的；模型生成之后才用标准答案评分。详细逐条执行过程见 [真实回答导读](GSM8K_真实回答代码导读.md)。

## 2. 为什么对同一道题生成一组回答

绝对奖励只描述单条回答的得分，相对优势则为这一组回答提供不同的更新方向。本例组内平均奖励为 0.25，因此正确回答优势 +0.75，其余回答优势 -0.25。

```python
mean_reward = sum(rewards) / len(rewards)
advantages = [reward - mean_reward for reward in rewards]
```

典型 PPO actor–critic 实现借助 value/critic 估计状态价值；GRPO 利用同题组内分数构造参照，从而省去单独训练 critic 的开销。这个参照受有限采样影响，不能被当作精确的题目难度或未来收益估计。原始设计见 [DeepSeekMath 第 4.1 节](https://arxiv.org/html/2402.03300v1#S4.SS1)。

需要区分三件事：critic 估计价值，reward model 或规则给回答评分，LoRA 决定哪些参数可训练。没有 critic 不等于没有评分器；本实验通过规则评分，不需要另训 reward model。LoRA 与 GRPO 的目标函数也不是同一层面的概念。

全对、全零分、group size=1 时，`reward - mean_reward` 都是零，没有组内相对信号。我们实际运行的第一个 step，平均 reward 为 0.5，但一组全 1 分、另一组全 0 分，所以没有更新。这里“全 0 分”不一定意味着数学全错，也可能有输出格式问题。

## 3. 论文、课程和我们运行的版本有什么不同

原论文 outcome-supervision 的优势会进一步除以组内标准差；课程 demo 为了便于阅读只减均值。本例 `[0,1,0,0]` 的总体标准差约为 0.4330：

| 计算方式 | 正确回答的优势 | 其他回答的优势 |
| --- | --- | --- |
| 课程与 HTC 实验：减均值 | +0.75 | -0.25 |
| 再除以总体标准差的示意 | +1.7321 | -0.5774 |

全同分组的标准差为零，不能直接除以零；本实验直接跳过该组。具体实现也可能通过 epsilon 处理数值边界，需要看实际代码。

原论文的目标还包含 clipped surrogate、参考策略 KL 项及序列内平均等设计。课程允许在同一组相对优势数据上切换 importance_sampling、ppo、cispo；我们实际跑的是 importance_sampling，并采用整个 step 有效 completion token 的全局平均，没有额外 reference KL、PPO clip 或标准差归一化。因此这里讨论的是课程的教学简化与 HTC 适配，不是原论文配置的精确复现。

| 对象 | 作用 | 本次是否出现 |
| --- | --- | --- |
| 当前策略 | 计算可求导的 current logprob，接收更新 | 是 |
| 采样时的旧策略 | 为已采样 token 提供固定 old logprob | 是，每个新采样 batch 刷新 |
| 参考策略 | 常用于 KL 正则，约束相对某个参考模型的偏离 | 本次未使用 |
| critic/value model | 估计价值或 baseline | 本次未使用 |

旧策略与参考策略不能混为一谈。

## 4. 为什么要保存 old logprob

每个 token 的概率都依赖题目和此前已生成的 token。我们需要比较同一个 token、同一个前缀在当前和采样时策略下的概率，而不是比较两次重新生成的不同回答。

设 `ell_t` 是当前 logprob，`ell_old_t` 是采样时保存的 logprob：

```python
ratio = exp(ell_t - ell_old_t)
objective = ratio * advantage
loss = -objective
```

最小化 loss 等价于最大化 objective。采样的 token、old logprob 与 advantage 都作为固定数据；梯度只沿当前模型的概率计算传播。这个 surrogate 并不需要对不可微的 boxed 判分器求导。

采样之后尚未更新权重，ratio 通常接近 1，但不应把它在代码里替换成常数 1，否则会切断本来需要的梯度。在我们的完整回答运行中，采样与重新前向的计算路径不同，观察到 `abs(ratio-1)` 平均约 0.0011–0.0012；记录这种数值差异，不声称完全等价。

一个 batch 的所有回答都采样完、累积完梯度后，才执行一次参数更新。下一批重新用更新后的策略采样。这是本例 on-policy 工作流的关键，而不是要求程序里永远不出现 old logprob。

## 5. loss=0 为什么仍然可以更新

下面是合成的二动作数学例子，不是新的模型训练记录。正确动作概率 `p=sigmoid(theta)`，旧策略的两动作概率均为 0.5。固定采样为“对、错、对、错”，优势为 `[0.5,-0.5,0.5,-0.5]`。

把概率比值代入平均损失，可以化简为：

```text
L(theta) = 0.5 - sigmoid(theta)
```

在 theta=0 时，p=0.5，loss=0。但导数为：

```text
dL/dtheta = -p*(1-p) = -0.25
```

用学习率 0.1 做一次教学用标量 SGD，theta 从 0 变为 0.025，正确动作概率变为约 0.50625。可见“函数值为零”和“斜率为零”是两件事。脚本用中心有限差分得到约 -0.25，与解析导数相符。

实际模型使用 AdamW 和共享 LoRA 参数，不能把这个标量 SGD 的数字当作真实模型效果；它只解释梯度为何存在。

## 6. token mask 为什么要和右移一起看

Betty 正确回答的 prompt 有 219 tokens，completion 有 108 tokens，包括 EOS。输入是 `(prompt + completion)[:-1]`，长度 326。最后一个 prompt token 的输出位置（索引 218）预测第一个 completion token，之后依次预测剩余回答。

```text
输入： P0  P1  P2  C0  C1
目标： P1  P2  C0  C1  C2
mask：  0   0   1   1   1
```

课程通过 prompt 部分的 advantage=0 排除其直接损失；HTC 代码通过切片只保留 completion 预测位置。`attention_mask` 控制输入能否被注意到，loss mask 控制哪些目标参与目标函数，两者不同。prompt 仍作为上下文影响回答，相关计算也会受到回答损失的梯度影响。

reward 是整条回答的分数，advantage 也来自整条回答。在当前 outcome-reward 实现中，108 个 token 共用 +0.75，这不代表每个推理步骤都被验证正确。

这个 step 有两题八条回答，共 1,281 个有效 completion token。我们对所有有效 token 的目标求和再除以 1,281。回答长度会影响这种归约下的权重；它不同于先对每条回答平均、再对回答平均，不能忽略这个实现选择。

## 7. 三种 loss 的差别在梯度，而不只是数值

下面为便于理解省略 token 汇总与 KL 项。令 A 为固定 advantage，rho 为概率比，ell 为当前 logprob。

| 目标 | 要最大化的单 token 项 | 主要机制 |
| --- | --- | --- |
| importance_sampling | `rho * A` | 直接使用概率比加权 |
| PPO clipped surrogate | `min(rho*A, clip(rho,1-eps,1+eps)*A)` | 根据优势符号和概率比，对有利方向的过度变化截断目标 |
| 课程 CISPO | `stop_gradient(clip(rho,low,high))*ell*A` | 把裁剪后的比值当固定权重，梯度从 ell 传播 |

PPO clipping 不是每次更新都把真实概率强制限制在区间，也不是任何 rho 超界都停止梯度。以 eps=0.2 的教学例子为例：A>0 且 rho>1.2 时该项梯度会停止；A<0 且 rho<0.8 时也会停止；但 A<0、rho=2 时，仍需要压低错误动作，梯度不停止。此处 eps 不是对 PyTRIO 默认值的承诺。

CISPO 的关键不是把所有东西 detach，而是 `clipped_ratio.detach() * current_logprob * advantage`。detach 的只是权重，current logprob 仍可求导。课程代码的默认裁剪区间为 [0,4]。

以“最大化目标对 current logprob 的导数系数”比较（loss 的导数符号相反）：

| 合成条件 | IS | PPO（eps=0.2） | CISPO（边界 0、4） |
| --- | --- | --- | --- |
| A=+1，rho=5 | +5 | 0 | +4 |
| A=-1，rho=0.5 | -0.5 | 0 | -0.5 |
| A=-1，rho=2 | -2 | -2 | -2 |

这些是公式示意，不是三种算法训练效果比较。我们尚未用相同模型、数据、种子和预算跑 PPO/CISPO 对照，不能声称谁更好。

## 8. 对照课程代码读一次完整循环

以下链接固定到我们阅读时的课程 commit，避免后续更新导致行号漂移。

| 执行阶段 | 课程同步脚本 | 要读懂的问题 |
| --- | --- | --- |
| 构造 prompt | [build_prompt](https://github.com/datawhalechina/agentic-rl-lab/blob/6065110c457832bf37b2a205c89cabba9bffb7b7/experiments/grpo/01-demo-sync.py#L328) | 标准答案是否进入输入？ |
| 从当前权重创建 sampler | [主循环](https://github.com/datawhalechina/agentic-rl-lab/blob/6065110c457832bf37b2a205c89cabba9bffb7b7/experiments/grpo/01-demo-sync.py#L595) | sampler 与当前训练权重是否同步？ |
| 采样、判分、算优势 | [run_rollout_group](https://github.com/datawhalechina/agentic-rl-lab/blob/6065110c457832bf37b2a205c89cabba9bffb7b7/experiments/grpo/01-demo-sync.py#L360) | 为什么必须同题比较？ |
| 对齐和 mask | [build_grpo_datum](https://github.com/datawhalechina/agentic-rl-lab/blob/6065110c457832bf37b2a205c89cabba9bffb7b7/experiments/grpo/01-demo-sync.py#L416) | 哪个位置预测第一个回答 token？ |
| 计算梯度、更新参数 | [forward/backward 入口](https://github.com/datawhalechina/agentic-rl-lab/blob/6065110c457832bf37b2a205c89cabba9bffb7b7/experiments/grpo/01-demo-sync.py#L630) | 哪一步算梯度，哪一步改参数？ |
| CISPO 自定义目标 | [make_cispo_loss_fn](https://github.com/datawhalechina/agentic-rl-lab/blob/6065110c457832bf37b2a205c89cabba9bffb7b7/experiments/grpo/01-demo-sync.py#L187) | detach 究竟切断哪条路径？ |

课程远程调用对应 HTC 版本中 [重新前向、ratio、loss 和 optimizer.step](../experiments/gsm8k/train_gsm8k_htc.py#L181)。本地需要等待 PyTRIO 返回结果，而 HTC 版本直接在 GPU 上计算；后端差别不改变这些概念，但具体数值和归约不保证一致。

课程 CISPO 的实际优化 loss 是求和，日志里另计算 loss_mean；我们 HTC 版本优化的是 completion-token 全局平均。因此不能直接用两种日志的 loss 大小判断哪个更好。

## 9. 无 GPU 的学习练习：Windows 也能运行

只需要普通 Python，无需 CUDA、Linux、模型下载或 API Key。从仓库根目录运行：

```powershell
python experiments/task02/grpo_math_demo.py
```

脚本会演示组内减均值、总体标准差归一化、全同分与 group size=1、零 loss 的非零有限差分梯度，以及三种目标的梯度系数。结果保存在 [math_demo_result.json](../experiments/task02/math_demo_result.json)。

本次运行得到：loss=-0.0，有限差分导数约 -0.25；标量 SGD 后正确动作概率从 0.5 变为约 0.50625。该脚本不是 autograd，也不是语言模型训练，数值只用于解释公式。

## 10. 用已有证据回答几个问题

实际 GSM8K 记录是 4 个配置 step、3 次有效更新、32 条回答；第一个 step reward=0.5 但不更新，说明全同分组缺乏相对信号。未 boxed 的四条回答中，两条最终数值正确，说明评分规则不等同于完整数学正确性。固定四题测试前后均为 4/4，未建立泛化提升证据。

对应证据：[steps.json](../experiments/gsm8k/results/steps.json)、[groups.json](../experiments/gsm8k/results/groups.json)、[无 boxed 回答复核](../experiments/gsm8k/results/unboxed_manual_review.json)。这些都来自前一轮真实 GPU 运行，本阶段没有新增 GPU 训练，也没有三种 loss 的实证比较。

接下来共同检查理解：

1. 为什么不同题目的回答不能直接合成一组算 advantage？
2. 全对为什么也可能不更新？
3. old logprob 为什么固定，current logprob 为什么必须保留梯度？
4. ratio=1 为什么不能在代码中直接写成常数？
5. prompt 不计直接损失，是否就不影响梯度计算？
6. `backward()` 和 `optimizer.step()` 的区别是什么？
7. 为什么 PPO clipping 不等于硬性限制模型变化？
8. 为什么完成这轮实验还不能说 GRPO 比其他方法强？

## 来源与交付

- [本期课程：GRPO 原理与代码](https://datawhalechina.github.io/agentic-rl-lab/experiments/grpo/)
- [DeepSeekMath 原论文，第 4.1 节](https://arxiv.org/html/2402.03300v1#S4.SS1)
- [课程同步脚本固定版本](https://github.com/datawhalechina/agentic-rl-lab/blob/6065110c457832bf37b2a205c89cabba9bffb7b7/experiments/grpo/01-demo-sync.py)

Task02 要求学习笔记公开发布；本页可作为笔记入口。后续还需继续讨论、按实际理解修订，并在平台提交第二阶段链接。本页不表示第二阶段已经提交或审核通过。
