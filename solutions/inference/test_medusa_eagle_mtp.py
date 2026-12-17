import itertools

import numpy as np

from medusa_eagle_mtp import candidate_tree, tree_attention_mask, verify_tree_greedy

V = 4


def greedy_next(seq):
    # 玩具目标模型：greedy 结果只由整个前缀决定，固定种子，重复调用结果一样
    return int(np.random.default_rng([7, len(seq), *seq]).integers(V))


def greedy_decode(prefix, n):
    seq = list(prefix)
    for _ in range(n):
        seq.append(greedy_next(seq))
    return seq[len(prefix):]


def path_to(parents, i):
    path = []
    while i != -1:
        path.append(i)
        i = parents[i]
    return path[::-1]


def target_argmax(prefix, tokens, parents):
    # 带树形 mask 的那一次前向：树根后面一个，加上每个节点后面一个（节点只看前缀、树根和自己的祖先）
    rows = [greedy_next(list(prefix))]
    for i in range(len(parents)):
        rows.append(greedy_next(list(prefix) + [tokens[j] for j in path_to(parents, i)]))
    return rows


def test_candidate_tree_numbers_nodes_level_by_level_like_the_figure():
    assert candidate_tree([2, 2]) == [-1, -1, 0, 0, 1, 1]
    assert candidate_tree([1, 1]) == [-1, 0]
    assert candidate_tree([3]) == [-1, -1, -1]
    assert candidate_tree([2, 1, 2]) == [-1, -1, 0, 1, 2, 2, 3, 3]
    assert candidate_tree([]) == []
    # 路径数（叶子数）是各层候选数的乘积
    for sizes in ([2, 2], [3, 2], [2, 3, 2], [1, 4]):
        parents = candidate_tree(sizes)
        leaves = len(parents) - len({p for p in parents if p >= 0})
        assert leaves == int(np.prod(sizes))


def test_a_chain_gives_the_causal_mask():
    for n in (1, 2, 5):
        assert np.array_equal(tree_attention_mask(candidate_tree([1] * n)), np.tril(np.ones((n, n), dtype=bool)))


def test_each_node_sees_exactly_itself_and_its_ancestors():
    for sizes in ([2, 2], [2, 3, 2], [3, 1, 2]):
        parents = candidate_tree(sizes)
        mask = tree_attention_mask(parents)
        assert mask.dtype == bool and mask.shape == (len(parents), len(parents))
        for i in range(len(parents)):
            assert set(np.flatnonzero(mask[i])) == set(path_to(parents, i))
    # 两个头各取前 2 名：节点 2 的父节点是 0，看不见兄弟 3 和另一枝的 1、4、5
    mask = tree_attention_mask([-1, -1, 0, 0, 1, 1])
    assert mask[2].tolist() == [True, False, True, False, False, False]


def test_greedy_tree_verification_writes_what_greedy_decoding_writes():
    rng = np.random.default_rng(0)
    for trial in range(300):
        sizes = [int(s) for s in rng.integers(1, 4, size=int(rng.integers(1, 4)))]
        parents = candidate_tree(sizes)
        prefix = [int(t) for t in rng.integers(V, size=3)]
        # 同一个头的前几名互不相同：兄弟节点的 token 不重复
        tokens = [0] * len(parents)
        for p in sorted(set(parents)):
            kids = [i for i, q in enumerate(parents) if q == p]
            for i, t in zip(kids, rng.permutation(V)):
                tokens[i] = int(t)
        out = verify_tree_greedy(tokens, parents, target_argmax(prefix, tokens, parents))
        assert out == greedy_decode(prefix, len(out))
        # 接受的是最长的一条：没有哪条从树根出发的路径和 greedy 结果对得更长
        best = max(
            (len(p) for i in range(len(parents)) for p in [path_to(parents, i)] if [tokens[j] for j in p] == greedy_decode(prefix, len(p))),
            default=0,
        )
        assert len(out) == best + 1


def test_nothing_accepted_writes_only_the_target_token():
    prefix = [1, 2, 3]
    first = greedy_next(prefix)
    other = [t for t in range(V) if t != first]
    parents = candidate_tree([3, 2])
    tokens = other + list(itertools.islice(itertools.cycle(range(V)), 6))
    assert verify_tree_greedy(tokens, parents, target_argmax(prefix, tokens, parents)) == [first]


def test_a_chain_of_the_target_greedy_tokens_is_accepted_whole_plus_one():
    prefix = [0, 3]
    chain = greedy_decode(prefix, 4)
    parents = candidate_tree([1, 1, 1, 1])
    out = verify_tree_greedy(chain, parents, target_argmax(prefix, chain, parents))
    assert out == greedy_decode(prefix, 5)


def test_the_matching_branch_is_followed_even_when_it_is_not_the_first_child():
    # 第二名才对：树根下面是 [错, 对]，「对」下面也是 [错, 对]
    prefix = [2, 2]
    g = greedy_decode(prefix, 3)
    wrong = [(t + 1) % V for t in g]
    parents = candidate_tree([2, 2])
    tokens = [wrong[0], g[0], 0, 0, wrong[1], g[1]]
    out = verify_tree_greedy(tokens, parents, target_argmax(prefix, tokens, parents))
    assert out == g
