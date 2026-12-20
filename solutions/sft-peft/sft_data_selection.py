"""SFT 数据的两种挑法（sft-data-selection 那一页的手撕）。

IFD：同一个模型给回答算两次平均负对数概率，一次接在指令后面、一次单独算，取比值。这里的「模型」是加一平滑的二元语法，
只为把公式落到能手算的数上；论文用的是要训的语言模型。k-center：在嵌入空间里每次挑离已选的点最远的那个。
NumPy，结果是确定的。
"""
import numpy as np

BOS = '<s>'


# @region:main
def bigram_counts(docs, vocab):
    # @step:1 数二元语法，docs 里每篇是一串 token，开头补一个 <s>
    index = {t: i for i, t in enumerate(vocab)}
    counts = np.zeros((len(vocab), len(vocab)))
    for doc in docs:
        seq = [BOS] + list(doc)
        for a, b in zip(seq, seq[1:]):
            counts[index[a], index[b]] += 1
    return counts, index


def answer_nll(counts, index, context, answer):
    # @step:2 回答里每个 token 的负对数概率的平均，前一个 token 是上下文的最后一个，加一平滑
    if len(answer) == 0:
        raise ValueError('the answer needs at least one token')
    seq = [context[-1]] + list(answer)
    v = counts.shape[1]
    nll = [-np.log((counts[index[a], index[b]] + 1) / (counts[index[a]].sum() + v))
           for a, b in zip(seq, seq[1:])]
    return float(np.mean(nll))


def ifd(counts, index, instruction, answer):
    # @step:3 有指令时回答的平均负对数概率除以没有指令时的，小于 1 说明指令帮上了忙
    if len(instruction) == 0:
        raise ValueError('the instruction needs at least one token')
    with_x = answer_nll(counts, index, [BOS] + list(instruction), answer)
    return with_x / answer_nll(counts, index, [BOS], answer)


def select_by_ifd(scores, k):
    # @step:4 去掉 IFD 大于 1 的样本，其余按 IFD 从大到小取 k 条，IFD 相同时下标小的在前
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise ValueError(f'k {k} must be a non-negative integer')
    # ⚠️ IFD 大于 1 是指令和回答对不上，论文把这些样本先去掉
    kept = [i for i, s in enumerate(scores) if s <= 1]
    return sorted(kept, key=lambda i: (-scores[i], i))[:k]


def kcenter_greedy(emb, k, first=0):
    # @step:5 先放 first，之后每次在没选过的点里挑离已选的点最近距离最大的那个，距离相同时下标小的在前
    emb = np.asarray(emb, dtype=np.float64)
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= len(emb):
        raise ValueError(f'k {k} must be an integer between 1 and {len(emb)}')
    if isinstance(first, bool) or not isinstance(first, int) or not 0 <= first < len(emb):
        raise ValueError(f'first {first} must be an index between 0 and {len(emb) - 1}')
    chosen = [first]
    dist = np.linalg.norm(emb - emb[first], axis=1)
    dist[first] = -np.inf
    while len(chosen) < k:
        # 💡 np.argmax 在最大值相同时返回第一个，也就是下标小的
        nxt = int(np.argmax(dist))
        chosen.append(nxt)
        dist = np.minimum(dist, np.linalg.norm(emb - emb[nxt], axis=1))
        dist[nxt] = -np.inf
    return chosen
# @endregion


def coverage_radius(emb, chosen):
    """每个点到最近的已选点的距离里最大的那个，k-center 要它小。"""
    emb = np.asarray(emb, dtype=np.float64)
    d = np.linalg.norm(emb[:, None, :] - emb[None, chosen, :], axis=2)
    return float(d.min(axis=1).max())


# 计算题里三条样本的两个分数（有指令时、没有指令时的平均负对数概率）
CALC = {'A': (1.0, 2.5), 'B': (1.8, 2.0), 'C': (2.2, 2.0)}
