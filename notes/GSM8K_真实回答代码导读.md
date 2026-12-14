# 一条真实回答如何变成模型更新

选取 [groups.json](../experiments/gsm8k/results/groups.json) 中 train index=2、sample index=1 的回答，按 [训练代码](../experiments/gsm8k/train_gsm8k_htc.py) 的执行顺序理解。

## 1. 题目与采样

Betty 买钱包需要 100 美元，已有一半，父母给 15 美元，祖父母给父母的两倍，问还差多少。标准答案 5 仅用于判分，不进入模型提示。模型每题采样四条完整回答。

选中回答的实际内容为：

> Betty has $50, plus her parents' and grandparents' gifts. Her grandparents gave her twice as much as her parents, so they gave her $15 \times 2 = $30 from her grandparents. That makes the total from her parents and grandparents: $15 + $30 = $45. Betty has a total of $50 + $45 = $95. That still means she lacks $100 - $95 = $5. \boxed{5}

生成时保存实际 token 和每个 token 的 old logprob。

## 2. reward

判分器取最后一个 boxed，轻量归一化后与标准答案比较。该条提取出 5，标准答案也是 5，因此 reward=1。这里没有逐步验证推理；评分是固定数值，不通过 grader 求梯度。

## 3. advantage

| 四条回答的最终数值 | token 数 | reward | advantage |
| --- | --- | --- | --- |
| 0 | 218 | 0 | -0.25 |
| 5（选中） | 108 | 1 | +0.75 |
| 10 | 7 | 0 | -0.25 |
| 95 | 196 | 0 | -0.25 |

组内平均奖励是 0.25，advantage=reward-mean_reward。选中回答得到 +0.75。如果四条全对或全得 0 分，优势都会为零，这组就不更新。

## 4. token mask 与右移

这条 prompt 有 219 tokens，回答有 108 tokens（包括 EOS）。模型用前面的内容预测下一个 token：

```text
输入： P0  P1  P2  C0  C1
目标： P1  P2  C0  C1  C2
掩码：  0   0   1   1   1
```

实际代码使用 `(prompt + completion)[:-1]` 作为输入，从 logits 的索引 218 开始取 108 个位置，对齐回答的 108 个目标 token。前 218 个提示内部预测目标被排除，回答的 EOS 计入损失，padding 不计入。

这是 loss mask，通过切片实现；代码中的 attention_mask 控制哪些输入可被注意到，二者不同。模型仍读取提示，回答损失的梯度也会经过相关上下文计算。

## 5. loss

重新前向计算同一条采样回答在当前策略下的 logprob：

```python
ratio = (current_logprob - old_logprob).exp()
loss = -(ratio * advantage).sum() / denominator
```

这里分母不是 108，而是该 step 两题八条回答的 1,281 个有效 completion tokens。把所有 ratio 暂按 1 近似，选中回答贡献约 `-108 * 0.75 / 1281 = -0.06323`；这不是保存的精确单条 loss。整个 step 实际 loss 为 -0.009216，包含其他七条回答的贡献。

采样后还未更新权重，ratio 应接近 1。正优势鼓励该采样轨迹的 token 概率，负优势给出相反方向。108 个 token 共用 +0.75，不代表程序知道哪一步推理更重要。不同回答长度不同，按 token 求平均时，loss 也不必为零。

## 6. 参数更新

每条回答执行 `loss.backward()` 累积梯度，八条回答结束后只执行一次 `optimizer.step()`。该 step 梯度范数为 0.13314，低于裁剪阈值 1，未被缩小。AdamW 更新 LoRA 参数，基础模型权重冻结。

共享参数受到整个 batch 的梯度共同影响，不能保证每个正优势 token 的概率都单独上升。下一轮采样使用更新后的权重。

**这条回答算对了。** 同题另外三条回答答错；另一个“最终数值正确但 reward=0”的保姆时薪例子，是因为没有 boxed 格式。两者应分开理解。
