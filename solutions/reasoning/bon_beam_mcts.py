"""推理时的搜索：Best-of-N、PRM 引导的 beam search，以及 MCTS 的 UCT 选择、估值和回传（纯 Python）。"""

import math

from prm_orm import prm_aggregate


def path_scores(node, scores):
    # 节点名的每个前缀是它的一个祖先：'b1x' 依次经过 'b'、'b1'、'b1x'
    return [scores[node[:i]] for i in range(1, len(node) + 1)]


# @region:main
def best_of_n(candidates, scores):
    # @step:1 Best-of-N：N 条完整解答，每条把步级分聚合成一个分（这里取 min），取最高的
    # path_scores(c, scores)：从第一步到 c 每一步的 PRM 分（节点名的前缀就是祖先，函数定义在这段代码之外）
    return max(candidates, key=lambda c: prm_aggregate(path_scores(c, scores), "min"))  # @hl:score


def beam_search(children, scores, width):
    # children[node]：node 之后的候选步骤（根是 ""）；scores[node]：PRM 给这一步的分
    # @step:2 beam search：每一层展开所有保留前缀的候选，按前缀的分（到这一步为止取 min）排序，只留前 width 个
    beam = [""]
    # 💡 这里假设所有解答一样长（`beam[0]` 没有子节点就停）；长短不一时，写完的解答要单独留下，最后和其他候选一起比
    while children.get(beam[0]):
        cands = [c for node in beam for c in children[node]]
        cands.sort(key=lambda c: prm_aggregate(path_scores(c, scores), "min"), reverse=True)  # @hl:keep
        beam = cands[:width]
    # 💡 width = 1 就是贪心；width 不小于一层的候选总数时等于穷举。搜得越宽，越容易找到 PRM 打高分的错解
    return beam[0]


def uct_score(q, n, parent_n, c=1.0):
    # @step:3 UCT：平均价值 Q 加上探索项，访问得越少探索项越大；没访问过的子节点是无穷大，先被选
    if n == 0:
        return math.inf
    return q + c * math.sqrt(math.log(parent_n) / n)  # @hl:uct


def mcts(children, scores, iters, c=1.0):
    # @step:4 MCTS：每次从根按 UCT 往下选，到第一个没访问过的节点停下（扩展），给它估值，再沿路回传
    n, w = {"": 0}, {}

    def q(v):
        return w[v] / n[v] if n.get(v) else 0.0

    for _ in range(iters):
        node, path = "", []
        while children.get(node):
            parent = node
            node = max(children[parent], key=lambda ch: uct_score(q(ch), n.get(ch, 0), n[parent], c))
            path.append(node)
            if n.get(node, 0) == 0:
                break
        # 💡 这里用前缀的分当估值；也可以用一个 value 模型，或者往下续写到底再看答案对不对（rollout）
        value = prm_aggregate(path_scores(node, scores), "min")
        n[""] += 1
        for v in path:
            n[v] = n.get(v, 0) + 1  # @hl:backup
            w[v] = w.get(v, 0.0) + value  # @hl:backup
    return n, w
# @endregion
