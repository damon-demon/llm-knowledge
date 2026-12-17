"""Medusa 的候选树：每个头取前几名，各层的候选两两组合成一棵树；树形 attention mask 让每个节点只看前缀、树根、自己和
自己的祖先，整棵树放进目标模型的一次前向；按目标模型的 greedy 结果从树根往下走，接受最长的一条路径。NumPy。
candidate_tree 和 medusa-eagle-mtp 页的图（src/lib/draft-heads.ts 的 candidateTree）是同一个编号规则。"""
import numpy as np


# @region:main
def candidate_tree(sizes):
    # @step:1 第 d 层每个节点有 sizes[d] 个孩子（第 d + 1 个头的前几名），节点按层编号，-1 是树根（目标模型写出的 token）
    parents = []
    level = [-1]
    for s in sizes:
        nxt = []
        for p in level:
            for _ in range(s):
                nxt.append(len(parents))
                parents.append(p)  # @hl:tree
        level = nxt
    return parents


def tree_attention_mask(parents):
    # @step:2 树里的 n 个节点之间的 mask：节点 i 看得见 j，当且仅当 j 是 i 自己或 i 的祖先；前缀和树根每个节点都看得见，不在这张表里
    n = len(parents)
    mask = np.zeros((n, n), dtype=bool)
    for i in range(n):
        j = i
        while j != -1:
            mask[i, j] = True
            j = parents[j]
    return mask


def verify_tree_greedy(tree_tokens, parents, target_argmax):
    # @step:3 target_argmax[0] 是目标模型在树根后面的 greedy 结果，target_argmax[i + 1] 是在节点 i 后面的，带树形 mask 的一次前向全部算出
    out = []
    node = -1
    while True:
        want = int(target_argmax[node + 1])
        # 💡 目标模型自己的结果总是写出：一个候选都没接受，这一轮也写出 1 个 token
        out.append(want)
        # @step:4 孩子里有和目标模型一样的，就沿它往下走；没有就停
        # ⚠️ 比的是 greedy 结果，只在温度 0 时和逐个解码一样；采样时要逐个子节点做拒绝采样
        kids = [i for i, p in enumerate(parents) if p == node]
        child = next((i for i in kids if tree_tokens[i] == want), None)
        if child is None:
            return out
        node = child
# @endregion
