"""采样策略：温度、top-k、top-p、min-p，截断以后重新归一化再采样。NumPy。
顺序和 Hugging Face transformers 一样：温度 → top-k → top-p → min-p，后一步在前一步重新归一化以后的分布上算；
被截掉的 token 的 logit 记成 -inf，softmax 以后概率是 0。和 sampling-strategies 页的图是同一套算法。"""
import numpy as np


# @region:main
def softmax(logits):
    e = np.exp(logits - np.max(logits))
    return e / e.sum()


def apply_temperature(logits, temperature):
    # @step:1 温度：logit 除以 T；T < 1 分布变尖，T > 1 变平，T → 0 趋向 argmax
    return logits / temperature  # @hl:temp


def top_k_filter(logits, k):
    # @step:2 top-k：留下 logit 不小于第 k 大的；k ≤ 0 或不小于词表大小时不截
    if k <= 0 or k >= logits.size:
        return logits
    kth = np.sort(logits)[-k]
    # ⚠️ 用 >=：和第 k 个并列的都留下（Hugging Face 的做法），留下的可能多于 k 个
    return np.where(logits >= kth, logits, -np.inf)  # @hl:topk


def top_p_filter(logits, p):
    # @step:3 top-p：按概率从大到小累加（并列的按下标），留下累计概率第一次达到 p 时的那些
    if p >= 1:
        return logits
    probs = softmax(logits)
    order = np.argsort(-probs, kind="stable")
    cum = np.cumsum(probs[order])
    # 💡 越过 p 的那一个也留下，所以至少留 1 个
    n = int(np.searchsorted(cum, p)) + 1  # @hl:topp
    keep = np.zeros(logits.size, dtype=bool)
    keep[order[:n]] = True
    return np.where(keep, logits, -np.inf)


def min_p_filter(logits, min_p):
    # @step:4 min-p：阈值是 min_p 乘以最大的概率，模型越确定截得越狠；min_p ≤ 0 时不截
    if min_p <= 0:
        return logits
    probs = softmax(logits)
    return np.where(probs >= min_p * probs.max(), logits, -np.inf)  # @hl:minp


def sampling_probs(logits, temperature=1.0, top_k=0, top_p=1.0, min_p=0.0):
    # @step:5 依次做四步，每一步都在上一步重新归一化以后的分布上算
    z = apply_temperature(np.asarray(logits, dtype=float), temperature)
    z = min_p_filter(top_p_filter(top_k_filter(z, top_k), top_p), min_p)
    return softmax(z)  # @hl:renorm


def sample(logits, rng, temperature=1.0, top_k=0, top_p=1.0, min_p=0.0):
    # @step:6 温度 0 当作 greedy；否则按截断、重新归一化以后的分布抽一个
    if temperature == 0:
        return int(np.argmax(logits))
    probs = sampling_probs(logits, temperature, top_k, top_p, min_p)
    return int(rng.choice(probs.size, p=probs))
# @endregion
