import math

import pytest

from bon_beam_mcts import beam_search, best_of_n, mcts, path_scores, uct_score
from prm_orm import prm_aggregate

# 和 bon-beam-mcts 页「图示」同一棵树：三层，每步两个候选；最终答案正确的是 b1x 和 b2x
CHILDREN = {
    "": ["a", "b"],
    "a": ["a1", "a2"],
    "b": ["b1", "b2"],
    "a1": ["a1x", "a1y"],
    "a2": ["a2x", "a2y"],
    "b1": ["b1x", "b1y"],
    "b2": ["b2x", "b2y"],
}
SCORES = {
    "a": 0.9, "b": 0.7,
    "a1": 0.8, "a2": 0.5, "b1": 0.85, "b2": 0.3,
    "a1x": 0.3, "a1y": 0.4, "a2x": 0.6, "a2y": 0.2, "b1x": 0.9, "b1y": 0.5, "b2x": 0.7, "b2y": 0.1,
}
LEAVES = ["a1x", "a1y", "a2x", "a2y", "b1x", "b1y", "b2x", "b2y"]


def greedy(children, scores):
    node = ""
    while children.get(node):
        node = max(children[node], key=lambda c: prm_aggregate(path_scores(c, scores), "min"))
    return node


def test_best_of_n_picks_the_highest_min_aggregate():
    samples = ["a1x", "a2y", "b1x", "b2y"]
    assert [prm_aggregate(path_scores(c, SCORES), "min") for c in samples] == [0.3, 0.2, 0.7, 0.1]
    assert best_of_n(samples, SCORES) == "b1x"
    assert best_of_n(["a1y", "b2x"], SCORES) == "a1y"  # 分别是 0.4 和 0.3：答对的 b2x 第二步只有 0.3，取 min 以后输给答错的 a1y
    assert best_of_n(["a1y", "a2x"], SCORES) == "a2x"  # min：0.4 对 0.5；乘积会选 a1y（0.288 对 0.27）


def test_beam_of_width_one_is_greedy_and_ends_on_a_wrong_answer():
    assert beam_search(CHILDREN, SCORES, 1) == greedy(CHILDREN, SCORES) == "a1y"


def test_a_wide_enough_beam_is_exhaustive():
    best = best_of_n(LEAVES, SCORES)
    assert best == "b1x"
    assert beam_search(CHILDREN, SCORES, 2) == best
    assert beam_search(CHILDREN, SCORES, 8) == best


def test_uct_prefers_unvisited_children():
    assert uct_score(0.9, 0, 5) == math.inf
    assert uct_score(0.5, 1, 1) == pytest.approx(0.5)  # log 1 = 0：父节点只访问过一次时没有探索项


def test_a_larger_c_explores_the_less_visited_child():
    qa, qb = 2.2 / 3, 1.4 / 2  # 图里第 6 次迭代之前：a 访问 3 次，b 访问 2 次，根 5 次
    assert uct_score(qa, 3, 5, c=0) > uct_score(qb, 2, 5, c=0)
    assert uct_score(qa, 3, 5, c=1) < uct_score(qb, 2, 5, c=1)
    assert uct_score(qa, 3, 5, c=1) == pytest.approx(1.4658, abs=1e-4)
    assert uct_score(qb, 2, 5, c=1) == pytest.approx(1.5971, abs=1e-4)
    visits = [mcts(CHILDREN, SCORES, 200, c=c)[0]["a"] for c in (0.0, 1.0, 3.0)]
    assert visits[0] < visits[1] < visits[2]  # c 越大，较差的 a 分到的访问越多（6、37、83）


def test_the_sixth_iteration_expands_b2_and_backs_up_its_value():
    n, w = mcts(CHILDREN, SCORES, 5)
    assert n == {"": 5, "a": 3, "b": 2, "a1": 1, "a2": 1, "b1": 1}
    n, w = mcts(CHILDREN, SCORES, 6)
    assert n["b2"] == 1 and w["b2"] == pytest.approx(0.3)
    assert n["b"] == 3 and w["b"] / n["b"] == pytest.approx(1.7 / 3)
    assert n[""] == 6


def test_many_iterations_concentrate_on_the_best_solution():
    n, _ = mcts(CHILDREN, SCORES, 1000)
    assert n["b"] > n["a"]
    assert max(LEAVES, key=lambda leaf: n.get(leaf, 0)) == "b1x"


def test_beam_ranks_prefixes_by_their_weakest_step():
    # 第二步只有 0.3 的 b2 一支，最后一步分再高（0.95），前缀的 min 也只有 0.3，排不上
    scores = {**SCORES, "b2x": 0.95}
    assert beam_search(CHILDREN, scores, 4) == "b1x"
    assert prm_aggregate(path_scores("b2x", scores), "min") == 0.3
    assert beam_search(CHILDREN, {**SCORES, "b": 0.4}, 2) == "a2x"  # 乘积会选 a1y，只看最后一步会选 b1x
