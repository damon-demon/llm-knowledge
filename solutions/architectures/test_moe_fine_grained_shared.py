from itertools import combinations
from math import comb

import pytest

from moe_fine_grained_shared import isolate_shared, layer_params, routing_combinations, split_experts

# 本页「图示」一节的常规配置：8 个 expert、每个 token 选 2 个；d、d_ff 是随手取的
COARSE = {"d": 64, "d_ff": 256, "routed": 8, "k": 2, "shared": 0}


def test_routing_combinations_count_unordered_choices():
    assert routing_combinations(COARSE) == 28
    assert routing_combinations(COARSE) == len(list(combinations(range(8), 2)))  # 无序：e1、e6 和 e6、e1 是同一种
    assert routing_combinations({**COARSE, "routed": 6, "k": 3}) == comb(6, 3) == 20


def test_the_three_panels_of_the_figure():
    fine = split_experts(COARSE, 4)
    shared = isolate_shared(fine, 1)
    assert (fine["routed"], fine["k"], fine["d_ff"]) == (32, 8, 64)
    assert (shared["routed"], shared["k"], shared["shared"]) == (31, 7, 1)
    assert [routing_combinations(c) for c in (COARSE, fine, shared)] == [28, 10_518_300, 2_629_575]


def test_deepseekmoe_example_16_top2_against_64_top8():
    # 2401.06066 §3.1：16 个 expert 选 2 个有 120 种；每个切成 4 份、64 个选 8 个有 4,426,165,368 种
    cfg = {"d": 64, "d_ff": 256, "routed": 16, "k": 2, "shared": 0}
    assert routing_combinations(cfg) == 120
    assert routing_combinations(split_experts(cfg, 4)) == 4_426_165_368


def test_splitting_keeps_total_and_active_parameters():
    fine = split_experts(COARSE, 4)
    assert layer_params(fine) == layer_params(COARSE)
    assert layer_params(split_experts(isolate_shared(COARSE, 1), 4)) == layer_params(isolate_shared(COARSE, 1))  # 先隔离再切：共享 expert 也切成 4 份
    total, active = layer_params(COARSE)
    assert total == 8 * 3 * 64 * 256
    assert active == 2 * 3 * 64 * 256
    with pytest.raises(ValueError):
        split_experts(COARSE, 3)  # 256 不能被 3 整除


def test_a_shared_expert_counts_for_every_token_and_not_in_the_combinations():
    fine = split_experts(COARSE, 4)
    shared = isolate_shared(fine, 1)
    small = 3 * 64 * 64
    assert layer_params(shared) == (32 * small, 8 * small)  # 激活的 8 份里 1 份是共享的
    assert layer_params(shared) == layer_params(fine)
    assert routing_combinations(shared) == comb(31, 7)  # 不是 C(32, 8)，也不是 C(31, 8)
    two = isolate_shared(fine, 2)
    assert (two["routed"], two["k"], two["shared"]) == (30, 6, 2)
    assert layer_params(two) == layer_params(fine)
    with pytest.raises(ValueError):
        isolate_shared(fine, 9)  # 每个 token 只选 8 个


def test_deepseek_v3_moe_layer():
    # 2412.19437：隐藏维度 7168，每层 1 个共享 + 256 个路由 expert，每个 token 选 8 个，expert 的中间维度 2048
    v3 = {"d": 7168, "d_ff": 2048, "routed": 256, "k": 8, "shared": 1}
    per_expert = 3 * 7168 * 2048  # 按 SwiGLU 的三个矩阵算
    assert per_expert == 44_040_192
    assert layer_params(v3) == (257 * per_expert, 9 * per_expert)
    assert routing_combinations(v3) == 409_663_695_276_000
