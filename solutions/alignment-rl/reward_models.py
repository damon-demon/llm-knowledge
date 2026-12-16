"""reward model 的打分头、Bradley-Terry loss、把排序拆成比较对，以及 rubric 奖励（PyTorch）。"""

from itertools import combinations

import torch
import torch.nn.functional as F


# @region:main
def last_token_reward(hidden, mask, w, b=0.0):
    # hidden: (B, T, d) 是 Transformer 最后一层的输出；mask: (B, T)，真实 token 为 1、右侧 padding 为 0；w: (d,)
    # @step:1 取每条序列最后一个真实 token 的隐状态，过一个线性层得到标量分
    last = mask.sum(dim=1).long() - 1  # (B,) 最后一个真实 token 的位置 @hl:last
    # ⚠️ 这个下标只对右侧 padding 成立；左侧 padding 时最后一个真实 token 总在 T − 1，先确认 tokenizer 往哪边补
    h = hidden[torch.arange(hidden.size(0)), last]  # (B, d)
    return h @ w + b  # (B,)


def bt_loss(r_chosen, r_rejected):
    # @step:2 Bradley-Terry：p(y_w ≻ y_l) = σ(r_w − r_l)，最大化它的 log
    # 💡 loss 只依赖差值：所有分数加同一个常数，loss 不变，所以单个 reward 的绝对值没有意义
    return -F.logsigmoid(r_chosen - r_rejected).mean()  # @hl:bt


def ranking_pairs(order):
    # order：同一个 prompt 的 K 个回答的下标，按标注员的排序从好到坏
    # @step:3 一组排序拆成 C(K, 2) 对比较，排在前面的是 chosen
    return list(combinations(order, 2))


def ranking_loss(rewards, order):
    # rewards: (K,) 同一个 prompt 的 K 个回答的分数；这个 prompt 的所有比较一起算、取平均
    # 💡 InstructGPT 把同一个 prompt 的比较放进同一个 batch 元素：K 个回答各前向一次，打散成独立样本训练一个 epoch 就过拟合
    pairs = torch.tensor(ranking_pairs(order))  # (C(K, 2), 2)
    return bt_loss(rewards[pairs[:, 0]], rewards[pairs[:, 1]])


def rubric_reward(passed, weights):
    # passed: (N, M)，N 个回答在 M 条细则上是否满足（0/1，一般由 LLM 逐条判断）；weights: (M,)
    # @step:4 加权通过率，落在 [0, 1]
    # ⚠️ 判断「满足」的是另一个模型：细则写得含糊时，policy 会学会只满足细则的字面
    return (passed.float() @ weights) / weights.sum()  # (N,) @hl:rubric
# @endregion
