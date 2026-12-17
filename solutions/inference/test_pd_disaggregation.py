import math

import pytest

from pd_disaggregation import kv_transfer_time, pd_ratio, prefill_ttft

# pd-disaggregation 页的计算题：8B 的 GQA 模型（32 层，每个 token 的 KV 128 KiB），prompt 2048 个 token，
# 假设的 GPU 600 TFLOPs/s 上 prefill 约 56.4 毫秒
KV, L, T = 131072, 32, 2048
PREFILL = (2 * 8e9 * T + 4 * 4096 * 32 * T * (T + 1) / 2) / 600e12


def test_whole_transfer_waits_for_the_whole_kv():
    assert kv_transfer_time(T, KV, 50e9, L, PREFILL, layerwise=False) == pytest.approx(T * KV / 50e9)
    assert kv_transfer_time(T, KV, 50e9, L, PREFILL, layerwise=False) == pytest.approx(5.369e-3, rel=1e-3)


def test_layerwise_transfer_hides_behind_compute_when_each_layer_sends_faster_than_it_computes():
    # 400 Gbps：每层传 0.168 毫秒、算 1.76 毫秒，只露出最后一层
    x = T * KV / 50e9 / L
    assert x < PREFILL / L
    assert kv_transfer_time(T, KV, 50e9, L, PREFILL) == pytest.approx(x)


def test_layerwise_transfer_queues_up_when_each_layer_sends_slower_than_it_computes():
    # 25 Gbps：每层传 2.68 毫秒，比算一层的 1.76 毫秒慢，每层多出来的都攒到最后
    bw = 25e9 / 8
    total, c = T * KV / bw, PREFILL / L
    x = total / L
    assert x > c
    assert kv_transfer_time(T, KV, bw, L, PREFILL) == pytest.approx(x + (L - 1) * (x - c))
    assert kv_transfer_time(T, KV, bw, L, PREFILL) == pytest.approx(31.2e-3, rel=1e-2)
    assert kv_transfer_time(T, KV, bw, L, PREFILL, layerwise=False) == pytest.approx(85.9e-3, rel=1e-2)


def test_layerwise_is_never_worse_than_whole_and_never_better_than_one_layer():
    for bw in [1e9, 3.125e9, 12.5e9, 50e9, 400e9]:
        whole = kv_transfer_time(T, KV, bw, L, PREFILL, layerwise=False)
        layered = kv_transfer_time(T, KV, bw, L, PREFILL)
        assert whole / L <= layered + 1e-15
        assert layered <= whole + 1e-15


def test_prefill_ttft_is_the_md1_queue_plus_the_prefill():
    d = 0.1
    assert prefill_ttft(0, d) == d
    assert prefill_ttft(5, d) == pytest.approx(d + 5 * d * d / (2 * (1 - 5 * d)))
    assert prefill_ttft(5, d) == pytest.approx(0.15)
    waits = [prefill_ttft(r, d) for r in [0, 2, 4, 6, 8, 9, 9.9]]
    assert waits == sorted(waits)
    assert prefill_ttft(10, d) == math.inf
    assert prefill_ttft(12, d) == math.inf


def test_pd_ratio_matches_distserve_two_prefill_and_one_decode():
    # DistServe 的例子：13B 模型，输入 512、输出 64；一张卡单独做 prefill 能到 5.6 个请求每秒，单独做 decode 能到 10
    assert pd_ratio(10, 512, 64, 5.6 * 512, 10 * 64) == (2, 1)


def test_pd_ratio_rounds_up_and_follows_the_prompt_to_output_ratio():
    assert pd_ratio(1, 1000, 100, 1000, 100) == (1, 1)
    assert pd_ratio(1.01, 1000, 100, 1000, 100) == (2, 2)
    # 长 prompt、短输出要更多 prefill 卡；反过来要更多 decode 卡
    assert pd_ratio(20, 8000, 200, 40000, 2000) == (4, 2)
    assert pd_ratio(20, 500, 2000, 40000, 2000) == (1, 20)
