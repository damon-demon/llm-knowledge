import numpy as np
import pytest

from attention_basics import causal_mask, sdpa
from prefill_decode import decode_arithmetic_intensity, decode_step, decode_step_time, incremental_decode, kv_cache_bytes, prefill

# 和 src/lib/prefill-decode.ts 同一个配置：8B 级的稠密 GQA 模型（32 层、hidden 4096、8 个 KV head、head 维度 128、BF16），假设的 GPU 4 TB/s、600 TFLOPs/s
P, L, HIDDEN, KVH, DH = 8e9, 32, 4096, 8, 128
BW, PEAK = 4e12, 600e12


def make(T=10, d=8, dh=6, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((T, d))
    wq, wk, wv = (rng.standard_normal((d, dh)) / np.sqrt(d) for _ in range(3))
    return x, wq, wk, wv


def full(x, wq, wk, wv):
    return sdpa(x @ wq, x @ wk, x @ wv, causal_mask(len(x)))


@pytest.mark.parametrize("n_prompt", [1, 4, 10])
def test_incremental_decode_equals_recomputing_the_whole_sequence(n_prompt):
    x, wq, wk, wv = make()
    out, (k, v) = incremental_decode(x, wq, wk, wv, n_prompt)
    assert out.shape == (10, 6)
    np.testing.assert_allclose(out, full(x, wq, wk, wv), atol=1e-12)
    np.testing.assert_allclose(k, x @ wk, atol=1e-12)
    np.testing.assert_allclose(v, x @ wv, atol=1e-12)


def test_the_cache_grows_by_one_token_per_decode_step():
    x, wq, wk, wv = make()
    _, cache = prefill(x[:4], wq, wk, wv)
    assert cache[0].shape == (4, 6)
    for t in range(4, 10):
        o, cache = decode_step(x[t:t + 1], cache, wq, wk, wv)
        assert o.shape == (1, 6)
        assert cache[0].shape == cache[1].shape == (t + 1, 6)


def test_a_decode_step_does_not_see_later_tokens_and_does_not_redo_the_prompt():
    x, wq, wk, wv = make()
    out, _ = incremental_decode(x, wq, wk, wv, 4)
    y = x.copy()
    y[7:] += 5.0
    out2, _ = incremental_decode(y, wq, wk, wv, 4)
    np.testing.assert_allclose(out2[:7], out[:7], atol=1e-12)
    # decode 只用 cache 里的 K、V：把 cache 换掉，输出跟着变
    _, cache = prefill(x[:4], wq, wk, wv)
    o1, _ = decode_step(x[4:5], cache, wq, wk, wv)
    o2, _ = decode_step(x[4:5], (cache[0], cache[1] * 0), wq, wk, wv)
    assert not np.allclose(o1, o2)


def test_kv_bytes_match_the_attention_variants_example():
    # 「MHA / MQA / GQA / MLA」那一页的计算题：32 层、8 个 KV head、head 维度 128、BF16、4096 个 token、batch 1
    assert kv_cache_bytes(32, 8, 128, 4096, 1, 2) == 512 * 2**20
    assert kv_cache_bytes(32, 32, 128, 4096, 1, 2) == 2 * 2**30
    assert kv_cache_bytes(32, 8, 128, 1, 1, 2) == 128 * 1024


def test_decode_arithmetic_intensity_tends_to_the_batch_size():
    for B in [1, 8, 64]:
        assert abs(decode_arithmetic_intensity(B, 2**16, 2**16) - B) / B < 0.01
        # 方阵时正好是 B·d / (d + 2B)
        assert decode_arithmetic_intensity(B, 128, 128) == pytest.approx(B * 128 / (128 + 2 * B))
    assert decode_arithmetic_intensity(64, 128, 128) == pytest.approx(32)
    # FP32 的权重多一倍字节，强度减半
    assert decode_arithmetic_intensity(8, 2**16, 2**16, 4) == pytest.approx(decode_arithmetic_intensity(8, 2**16, 2**16, 2) / 2)


def step(B, T):
    return decode_step_time(P, B, kv_cache_bytes(L, KVH, DH, T, B, 2), 4 * HIDDEN * L * T * B, BW, PEAK)


def test_decode_step_time_matches_the_figure():
    # 和 tests/unit/prefill-decode.test.tsx 的数一样（毫秒）
    assert round(step(16, 4096) * 1e3, 4) == 6.1475
    assert round(step(1, 1024) * 1e3, 4) == 4.0336
    assert round(step(256, 1024) * 1e3, 4) == 15.4166
    assert round(step(1, 131072) * 1e3, 4) == 8.295
    # attention 也取大者（MLA 这类结构可以受算力限制）；权重换成 1 字节时读权重减半
    assert decode_step_time(P, 1, 2**30, 2.4e12, BW, PEAK) == pytest.approx(4e-3 + 2.4e12 / PEAK)
    assert decode_step_time(P, 1, 0, 0, BW, PEAK, 1) == pytest.approx(2e-3)


def test_small_batches_are_almost_free_but_the_kv_read_never_amortises():
    assert step(8, 1024) / step(1, 1024) < 1.06
    # 线性层的时间：读权重的 4 ms，batch 128 以内不变；过了拐点（150）随 batch 增长
    assert decode_step_time(P, 128, 0, 0, BW, PEAK) == decode_step_time(P, 1, 0, 0, BW, PEAK) == pytest.approx(4e-3)
    assert decode_step_time(P, 256, 0, 0, BW, PEAK) == pytest.approx(2 * P * 256 / PEAK)
    for T in [1024, 32768]:
        # attention 的时间：batch 翻倍就翻倍
        a1 = step(16, T) - decode_step_time(P, 16, 0, 0, BW, PEAK)
        a2 = step(32, T) - decode_step_time(P, 32, 0, 0, BW, PEAK)
        assert a2 == pytest.approx(2 * a1)
