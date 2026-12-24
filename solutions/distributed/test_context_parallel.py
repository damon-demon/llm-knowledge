"""context_parallel.py 的测试：两种切法，因果的 Ring Attention 每张卡的输出和每行的 lse 和不切的因果 attention 一样（N = 1 到 8，两种切法，
也测了不加 mask、一个 head 的二维输入和分数很大时，本页「手撕」题答案里的代码也和不切的一样），ring 的记录（第 j 轮 GPU r 手里是 GPU (r − j) mod N 的 K、V，发给 r + 1，N 轮传 N − 1 次，对角线上和以下的块
各算一次，上面的一块也不算，V 和 K 宽度不同时发出的元素数），按 lse 合并和整段的 softmax 一样、和顺序无关，和 flash-attention 页的 merge_partials、torch 的 _SDPAMerger
的写法一样；Ulysses 的 all-to-all 把序列换成 head、再换回来，和不切的一样（MHA、GQA、MQA，加不加 mask 都逐位相等），head 数的条件；每卡的块数、(query, key) 对数
和通信量的闭式，计算题和对比题里的数；守卫的两侧，不改调用者的输入；图的孪生和 src/lib/cp-ring.ts、tests/unit/cp-ring.test.tsx 逐个对上，
守卫和错误信息一样。merge_partials 用 importlib 按文件路径读 solutions/inference/flash_attention.py（私有的模块名，不改 sys.path）。
torch 只用来读 2.12.0 和 2.15.0 的 context parallel 的默认值和源码里的几行（inspect），调用私有的 _HeadTailLoadBalancer 的 _generate_indices，
和用 torch 的 sigmoid、logsigmoid 算 _SDPAMerger 的式子；不起进程组（前后 torch.distributed.is_initialized() 都是 False）。
在 torch 2.12.0、numpy 2.4.6 和 torch 2.15.0、numpy 2.5.5 上跑过。"""
import copy
import importlib.util
import inspect
import math
import os
import re
import textwrap
from fractions import Fraction

import numpy as np
import pytest
import torch

from context_parallel import (
    FIG_KINDS,
    FIG_LAYOUTS,
    FIG_N,
    FIG_STEP_COUNT,
    Log,
    _js,
    all_to_all,
    attention,
    block_attention,
    block_kind,
    causal_pairs,
    contiguous_layout,
    figure_chunks,
    figure_cum,
    figure_kind,
    figure_list,
    figure_owner,
    figure_readouts,
    figure_round,
    figure_src,
    figure_state,
    figure_time,
    figure_work,
    head_tail_layout,
    merge,
    overlap_block,
    ring_attention,
    ring_kv_elements,
    ulysses_all_to_all,
    ulysses_all_to_all_inverse,
    ulysses_attention,
    ulysses_elements,
    unshard,
)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LAYOUTS = {'contig': contiguous_layout, 'headtail': head_tail_layout}
# 每卡的输出、lse 和不切的比：float64，实测最多差 2.2e-15（N = 1 到 8、每块 1 或 3 个 token），给 10 倍以上的余量
ATOL = 3e-14
BAD_INTS = (0, -1, 1.5, float('nan'), float('inf'), True, np.True_, '2')


@pytest.fixture(autouse=True)
def _raise_on_float_errors():
    # 正常的路径上没有溢出、没有 0/0：整块被 mask 掉的块不算，exp(−inf) = 0 不算错
    with np.errstate(divide='raise', over='raise', invalid='raise'):
        yield


def _qkv(s, heads=2, d=4, dv=3, seed=0, scale=1.0):
    r = np.random.default_rng(seed)
    return scale * r.standard_normal((heads, s, d)), r.standard_normal((heads, s, d)), r.standard_normal((heads, s, dv))


def _positions(layout, c):
    return [np.concatenate([np.arange(x * c, (x + 1) * c) for x in cs]) for cs in layout]


def test_the_two_layouts_and_torch_head_tail_order():
    for n in range(1, 9):
        assert contiguous_layout(n) == [[2 * r, 2 * r + 1] for r in range(n)]
        assert head_tail_layout(n) == [[r, 2 * n - 1 - r] for r in range(n)]
        for lay in (contiguous_layout(n), head_tail_layout(n)):
            assert sorted(c for cs in lay for c in cs) == list(range(2 * n))
        # 头尾配对的两块编号加起来都是 2N − 1
        assert {sum(cs) for cs in head_tail_layout(n)} == {2 * n - 1}
    # torch 2.12.0 和 2.15.0 的私有类 _HeadTailLoadBalancer 的 _generate_indices 给 (16, 4) 和 (8, 2) 的排列，这里写成常数；
    # 下面 test_torch_context_parallel_defaults_read_from_the_source 把两个都调一次核对
    assert np.concatenate(_positions(head_tail_layout(4), 2)).tolist() == [0, 1, 14, 15, 2, 3, 12, 13, 4, 5, 10, 11, 6, 7, 8, 9]
    assert np.concatenate(_positions(head_tail_layout(2), 2)).tolist() == [0, 1, 6, 7, 2, 3, 4, 5]


@pytest.mark.parametrize('name', ['contig', 'headtail'])
def test_every_gpu_gets_what_unsplit_causal_attention_gives_its_tokens(name):
    worst = 0.0
    for n in range(1, 9):
        for c in (1, 3):
            s = 2 * n * c
            q, k, v = _qkv(s, seed=n * 10 + c)
            want, want_lse = attention(q, k, v)
            lay = LAYOUTS[name](n)
            outs, lses = ring_attention(q, k, v, lay)
            for r, p in enumerate(_positions(lay, c)):
                # 每张卡上是它自己那几块 token 的输出和 lse，顺序和它的块一样
                assert outs[r].shape == (2, 2 * c, 3) and lses[r].shape == (2, 2 * c)
                worst = max(worst, np.abs(outs[r] - want[:, p]).max(), np.abs(lses[r] - want_lse[:, p]).max())
            np.testing.assert_allclose(unshard(outs, lay), want, rtol=0, atol=ATOL)
            np.testing.assert_allclose(unshard(lses, lay, axis=-1), want_lse, rtol=0, atol=ATOL)
            # 不加 mask 时每一块都是整块，也和不切的一样
            outs, lses = ring_attention(q, k, v, lay, causal=False)
            np.testing.assert_allclose(unshard(outs, lay), attention(q, k, v, causal=False)[0], rtol=0, atol=ATOL)
    assert worst < ATOL
    # 一个 head 时 q、k、v 可以是二维的（手撕题的写法）
    q, k, v = (x[0] for x in _qkv(8, heads=1, seed=6))
    lay = LAYOUTS[name](2)
    outs, _ = ring_attention(q, k, v, lay)
    np.testing.assert_allclose(unshard(outs, lay), attention(q, k, v)[0], rtol=0, atol=ATOL)
    # 本页「手撕」题答案里的代码（单个 head、头尾配对）：每张卡上它那两块 token 的输出也和不切的一样
    if name == 'headtail':
        mdx = _read('src/content/topics/distributed/context-parallel.mdx')
        qa = mdx[mdx.index('  - id: cp-handwrite'):mdx.index('\npapers:')]
        ns = {}
        exec(compile(textwrap.dedent(re.search(r'```python\n(.*?)\n *```', qa, re.S).group(1)), 'cp-handwrite', 'exec'), ns)
        for n in range(1, 9):
            for c in (1, 3):
                q, k, v = (x[0] for x in _qkv(2 * n * c, heads=1, seed=n * 10 + c))
                outs = ns['ring_attention'](q, k, v, n)
                want = attention(q, k, v)[0]
                assert len(outs) == n
                for r, p in enumerate(_positions(head_tail_layout(n), c)):
                    np.testing.assert_allclose(outs[r], want[p], rtol=0, atol=ATOL)
    # 分数很大（q 放大 300 倍，lse 到 861，e^861 超出 float64）时也不溢出：每块先减去自己的最大值，合并用 logaddexp
    q, k, v = _qkv(16, seed=3, scale=300.0)
    lay = LAYOUTS[name](4)
    want, want_lse = attention(q, k, v)
    # 实测 861.095（numpy 2.4.6 和 2.5.5 一样），离四舍五入的边界远
    assert round(float(np.abs(want_lse).max())) == 861
    outs, lses = ring_attention(q, k, v, lay)
    # 分数大了，exp 的自变量的舍入误差跟着变大：输出实测差 4.3e-14，给 5e-13；lse 这组数实测差 0，换 300 组随机数最多差 1.1e-15 的相对误差（两种写法舍入不同），给 1e-14
    np.testing.assert_allclose(unshard(outs, lay), want, rtol=0, atol=5e-13)
    np.testing.assert_allclose(unshard(lses, lay, axis=-1), want_lse, rtol=1e-14, atol=0)


def test_the_ring_log_blocks_sends_and_the_figure():
    for n in range(1, 9):
        for name, fn in LAYOUTS.items():
            lay = fn(n)
            log = Log()
            q, k, v = _qkv(2 * n * 2, seed=n, dv=4)
            ring_attention(q, k, v, lay, log=log)
            owner = {x: r for r, cs in enumerate(lay) for x in cs}
            # 图的孪生说的每块归哪张卡，在别的卡数上也和切法一样
            assert [figure_owner(name, x, n) for x in range(2 * n)] == [owner[x] for x in range(2 * n)]
            # 每轮每卡算它的 2 块 query 对手里的 2 块 key，共 4n² 块；手里的 K、V 是 GPU (r − j) mod n 的
            assert len(log.blocks) == 4 * n * n
            for j, r, src, qc, kc, kind in log.blocks:
                assert src == (r - j) % n and owner[qc] == r and owner[kc] == src
                assert kind == ('full' if kc < qc else 'diag' if kc == qc else 'skip')
            # 对角线上和以下的块恰好各算一次，上三角的一块也不算
            done = [(qc, kc) for *_, qc, kc, kind in log.blocks if kind != 'skip']
            assert sorted(done) == sorted((x, y) for x in range(2 * n) for y in range(x + 1))
            # 传 n − 1 轮，每轮每卡发给 r + 1 一次：两块 K 和两块 V，每块 2 个 token × 2 个 head × 4 维
            assert log.sends == [(j, r, (r + 1) % n, 2 * 2 * (2 * 2 * 4)) for j in range(n - 1) for r in range(n)]
            per_gpu = sum(x for _, r, _, x in log.sends if r == 0)
            assert per_gpu == ring_kv_elements(4 * n, 2 * 4, n)
            # 每卡一共算的块：按顺序切 4r + 1 个整块，头尾配对 2n − 1 个，都有 2 个对角块
            for r in range(n):
                mine = [kind for _, g, *_, kind in log.blocks if g == r]
                full = 4 * r + 1 if name == 'contig' else 2 * n - 1
                assert (mine.count('full'), mine.count('diag')) == (full, 2)
                for j in range(n):
                    got = [kind for jj, g, *_, kind in log.blocks if (jj, g) == (j, r)]
                    # 图的孪生按同样的规则数出来的一样
                    assert {x: got.count(x) for x in FIG_KINDS} == figure_round(name, r, j, n)
            # 每轮等最忙的卡：按顺序切 4n − 2，头尾配对 2n（对角块记半块）
            work = lambda kinds: kinds.count('full') + kinds.count('diag') / 2
            t = sum(max(work([kind for jj, g, *_, kind in log.blocks if (jj, g) == (j, r)]) for r in range(n)) for j in range(n))
            assert t == figure_time(name, n - 1, n) == (4 * n - 2 if name == 'contig' else 2 * n)
            assert figure_time('contig', n - 1, n) / figure_time('headtail', n - 1, n) == 2 - 1 / n
            # 头尾配对时第 2 轮起（j ≥ 1）每卡每轮算 2 个整块（4 块里的一半）：传输要藏住，每卡的块要大一倍（本页推的）
            if name == 'headtail':
                for j in range(1, n):
                    assert all(figure_round(name, r, j, n) == {'full': 2, 'diag': 0, 'skip': 2} for r in range(n))
    # V 和 K 宽度不同（d = 4，d_v = 3）时，每次发出的是两块 K 和两块 V 的元素数
    log = Log()
    q, k, v = _qkv(8, d=4, dv=3, seed=7)
    ring_attention(q, k, v, head_tail_layout(2), log=log)
    assert {x for *_, x in log.sends} == {2 * 4 * 4 + 2 * 4 * 3}


def test_the_merge_is_exact_and_any_order_works():
    r = np.random.default_rng(7)
    q, k, v = r.standard_normal((3, 4)), r.standard_normal((12, 4)), r.standard_normal((12, 5))
    want, want_lse = block_attention(q, k, v)
    # 按 lse 合并和整段的一样：实测最多差 4.4e-16，给 5e-15
    for cuts in ([0, 6, 12], [0, 3, 8, 12], [0, 1, 2, 7, 12], [0, 5, 6, 9, 12]):
        parts = [block_attention(q, k[a:b], v[a:b]) for a, b in zip(cuts, cuts[1:])]
        # 从左往右一段一段合并、反过来合并、两两分组合并，都和整段的一样
        for order in (parts, parts[::-1], parts[1:] + parts[:1]):
            o, l = order[0]
            for o2, l2 in order[1:]:
                o, l = merge(o, l, o2, l2)
            np.testing.assert_allclose(o, want, rtol=0, atol=5e-15)
            np.testing.assert_allclose(l, want_lse, rtol=0, atol=5e-15)
        if len(parts) == 4:
            o, l = merge(*merge(*parts[0], *parts[1]), *merge(*parts[2], *parts[3]))
            np.testing.assert_allclose(o, want, rtol=0, atol=5e-15)
        # 每段的权重 e^(lse_段 − lse) 按行加起来是 1
        w = np.exp(np.stack([p[1] for p in parts]) - want_lse)
        np.testing.assert_allclose(w.sum(axis=0), 1, rtol=0, atol=5e-15)
    # 和 flash-attention 页的 merge_partials（按文件路径读，私有的模块名）一样：两种写法舍入不同，这组数实测输出差 5.6e-17、lse 差 0，换 3000 组随机数最多差 2.7e-15、1.8e-15，给 1e-14
    spec = importlib.util.spec_from_file_location('_cp_flash_attention', os.path.join(ROOT, 'solutions', 'inference', 'flash_attention.py'))
    flash = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(flash)
    parts = [block_attention(q, k[a:b], v[a:b]) for a, b in ((0, 4), (4, 9), (9, 12))]
    o, l = merge(*merge(*parts[0], *parts[1]), *parts[2])
    fo, fl = flash.merge_partials([p[0] for p in parts], [p[1] for p in parts])
    np.testing.assert_allclose(o, fo, rtol=0, atol=1e-14)
    np.testing.assert_allclose(l, fl, rtol=0, atol=1e-14)
    # torch 2.12.0 和 2.15.0 的 _SDPAMerger 的写法：out − σ(lse_b − lse)(out − o_b)，lse − log σ(lse − lse_b)；用 torch 的函数在 float64 上算，实测输出差 1.1e-16、lse 差 0，给 2e-15
    (o1, l1), (o2, l2) = parts[0], parts[1]
    to, tl, tb, tbl = (torch.from_numpy(x) for x in (o1, l1, o2, l2))
    t_out = to - torch.sigmoid(tbl - tl)[:, None] * (to - tb)
    t_lse = tl - torch.nn.functional.logsigmoid(tl - tbl)
    mo, ml = merge(o1, l1, o2, l2)
    np.testing.assert_allclose(t_out.numpy(), mo, rtol=0, atol=2e-15)
    np.testing.assert_allclose(t_lse.numpy(), ml, rtol=0, atol=2e-15)


def test_a_fully_masked_block_cannot_be_merged_so_the_ring_skips_it():
    q, k, v = _qkv(4, heads=1)
    with np.errstate(invalid='ignore'):
        # 一块里每个 key 都在 query 后面：每行都看不见 key，softmax 是 0/0
        o, l = block_attention(q[0, :2], k[0, 2:], v[0, 2:], np.arange(2), np.arange(2, 4))
        assert np.isnan(o).all() and np.isnan(l).all()
        # (0, −inf) 是单位元，和一块真的合并时不改它；两块都是 (0, −inf) 时合并出 nan
        z, zl = np.zeros((2, 3)), np.full(2, -np.inf)
        o1, l1 = block_attention(q[0, :2], k[0, :2], v[0, :2])
        mo, ml = merge(z, zl, o1, l1)
        assert np.array_equal(mo, o1) and np.array_equal(ml, l1)
        mo, ml = merge(z, zl, z, zl)
        assert np.isnan(mo).all() and np.isneginf(ml).all()
    assert block_kind(2, 3) == 'skip' and block_kind(3, 3) == 'diag' and block_kind(3, 2) == 'full' and block_kind(2, 3, causal=False) == 'full'


def test_ulysses_swaps_sequence_for_heads_and_back():
    r = np.random.default_rng(1)
    for n in (1, 2, 4, 8):
        a, s, d = 8, 16, 3
        shards = [r.standard_normal((a, s // n, d)) for _ in range(n)]
        log = Log()
        parts = ulysses_all_to_all(shards, log)
        g = a // n
        for i, p in enumerate(parts):
            # GPU i 拿到整条序列、第 i 组 head：第 r 段序列来自 GPU r
            assert p.shape == (g, s, d)
            for src in range(n):
                assert np.array_equal(p[:, src * (s // n):(src + 1) * (s // n)], shards[src][i * g:(i + 1) * g])
        back = ulysses_all_to_all_inverse(parts, log)
        assert all(np.array_equal(x, y) for x, y in zip(back, shards))
        # 每张卡发出自己那一份的 (n − 1)/n，另外的 1/n 留给自己
        assert log.a2a == [[shards[0].size * (n - 1) // n] * n] * 2
    with pytest.raises(ValueError, match=r'^the head count must be divisible by the GPU count, got 6 heads on 4 GPUs$'):
        ulysses_all_to_all([np.zeros((6, 2, 1))] * 4)
    with pytest.raises(ValueError, match=r'^the sequence length must be divisible by the GPU count, got 6 on 4 GPUs$'):
        ulysses_all_to_all_inverse([np.zeros((2, 6, 1))] * 4)
    with pytest.raises(ValueError, match=r'^needs a non-empty list of finite arrays shaped \(heads, sequence, d\), the same on every GPU$'):
        ulysses_all_to_all([np.zeros((2, 2, 1)), np.zeros((2, 3, 1))])
    with pytest.raises(ValueError, match=r'^needs a non-empty list of finite arrays shaped \(heads, sequence, d\), the same on every GPU$'):
        ulysses_all_to_all([np.full((2, 2, 1), np.nan)] * 2)
    # all-to-all：recv[i][r] 是 send[r][i]
    send = [[np.full((1,), 10 * r + i) for i in range(3)] for r in range(3)]
    recv = all_to_all(send)
    assert [[int(x[0]) for x in row] for row in recv] == [[0, 10, 20], [1, 11, 21], [2, 12, 22]]
    # 收到的是拷贝，不和发出的共用内存
    assert not any(np.shares_memory(recv[i][r], send[r][i]) for r in range(3) for i in range(3))


@pytest.mark.parametrize('a, a_kv, n', [(8, 8, 1), (8, 8, 2), (8, 8, 8), (8, 2, 2), (8, 2, 4), (8, 2, 8), (8, 1, 4), (12, 4, 2), (6, 3, 3)])
def test_ulysses_attention_matches_unsplit_with_mha_gqa_and_mqa(a, a_kv, n):
    r = np.random.default_rng(a * 100 + a_kv * 10 + n)
    s, d = 12 * n, 4
    q, k, v = r.standard_normal((a, s, d)), r.standard_normal((a_kv, s, d)), r.standard_normal((a_kv, s, 5))
    g = a // a_kv
    want = attention(q, np.repeat(k, g, axis=0), np.repeat(v, g, axis=0))[0]
    log = Log()
    outs = ulysses_attention(q, k, v, n, log=log)
    # 每个 head 的乘法和不切的一样，逐位相等（实测差 0）
    assert all(np.array_equal(o, want[:, i * (s // n):(i + 1) * (s // n)]) for i, o in enumerate(outs))
    # 不加 mask 时也逐位相等
    want = attention(q, np.repeat(k, g, axis=0), np.repeat(v, g, axis=0), causal=False)[0]
    outs = ulysses_attention(q, k, v, n, causal=False)
    assert all(np.array_equal(o, want[:, i * (s // n):(i + 1) * (s // n)]) for i, o in enumerate(outs))
    # Q、K、V、输出各一次 all-to-all；a_kv 小于 n 时每个 K、V 的 head 复制 n/a_kv 份，发出去的 K、V 跟着变多（本页推的）
    kv = max(a_kv, n)
    assert len(log.a2a) == 4
    sent = sum(x[0] for x in log.a2a)
    want_sent = (n - 1) / n * (s / n) * (a * d + kv * d + kv * 5 + a * 5)
    assert sent == want_sent
    assert ulysses_elements(s, a * d, kv * d, n) == (n - 1) / n * (s / n) * (2 * a * d + 2 * kv * d)


def test_ulysses_head_conditions():
    q, k, v = np.zeros((8, 12, 2)), np.zeros((2, 12, 2)), np.zeros((2, 12, 2))
    with pytest.raises(ValueError, match=r'^the head count must be divisible by the GPU count, got 8 heads on 3 GPUs$'):
        ulysses_attention(np.zeros((8, 12, 2)), np.zeros((8, 12, 2)), np.zeros((8, 12, 2)), 3)
    with pytest.raises(ValueError, match=r'^the KV heads and the GPU count must divide one another, got 2 KV heads on 3 GPUs$'):
        ulysses_attention(np.zeros((6, 12, 2)), k, v, 3)
    with pytest.raises(ValueError, match=r'^the KV heads and the GPU count must divide one another, got 4 KV heads on 6 GPUs$'):
        ulysses_attention(np.zeros((12, 12, 2)), np.zeros((4, 12, 2)), np.zeros((4, 12, 2)), 6)
    with pytest.raises(ValueError, match=r'^the query heads must be a multiple of the KV heads, got 8 and 3$'):
        ulysses_attention(q, np.zeros((3, 12, 2)), np.zeros((3, 12, 2)), 1)
    with pytest.raises(ValueError, match=r'^the sequence length must be divisible by the GPU count, got 12 on 8 GPUs$'):
        ulysses_attention(q, k, v, 8)
    with pytest.raises(ValueError, match=r'^q must be \(a, s, d\), k \(a_kv, s, d\) and v \(a_kv, s, d_v\)$'):
        ulysses_attention(q, np.zeros((2, 6, 2)), v, 2)
    with pytest.raises(ValueError, match=r'^q, k and v must be finite$'):
        ulysses_attention(q, np.full((2, 12, 2), np.nan), v, 2)
    for bad in BAD_INTS:
        with pytest.raises(ValueError, match=rf'^the GPU count must be a positive integer, got {re.escape(_js(bad))}$'):
            ulysses_attention(q, k, v, bad)


def test_block_counts_pairs_and_the_calc_answer():
    # 每卡的 (query, key) 对数：头尾配对每卡正好是 s(s + 1)/2 的 1/N，按顺序切 GPU r 是 (4r + 2)c² + c（c 是每块的 token 数）
    for n in range(1, 9):
        for c in (1, 2, 5):
            s = 2 * n * c
            assert causal_pairs(head_tail_layout(n), c) == [s * (s + 1) // (2 * n)] * n
            assert causal_pairs(contiguous_layout(n), c) == [(4 * r + 2) * c * c + c for r in range(n)]
    # 2405.07719 v5 §3 的例子：16 个 token 按顺序放在 4 张卡上，GPU 3 和 GPU 0 是 58 和 10 对（5.8 倍）；按块数、对角块记半块是 3.5 比 0.5（7 倍，本页算的）
    assert causal_pairs([[0], [1], [2], [3]], 4) == [10, 26, 42, 58]
    # 每卡一块，ring 记下的块：GPU 3 是 3 个整块和 1 个对角块，GPU 0 只有 1 个对角块
    log = Log()
    q, k, v = _qkv(16, seed=4)
    ring_attention(q, k, v, [[0], [1], [2], [3]], log=log)
    work = [sum({'full': 1, 'diag': 0.5, 'skip': 0}[kind] for _, g, *_, kind in log.blocks if g == r) for r in range(4)]
    assert (work[3], work[0], work[3] / work[0]) == (3.5, 0.5, 7)
    assert [figure_work(figure_cum('contig', r, 3)) for r in (0, 3)] == [2, 14]
    # 头尾配对后 16 个 token、4 张卡每卡 34 对（2405.07719 v5 算法 2 的切法；正文写的 GPU 3 拿 5、6、11、12 号 token 是 38 对，和算法 2 的 6、7、8、9 号不一样）
    assert causal_pairs(head_tail_layout(4), 2) == [34] * 4
    assert sum(p + 1 for p in (5, 6, 11, 12)) == 38 and sum(p + 1 for p in (6, 7, 8, 9)) == 34
    # 计算题，2407.21783 v3 表 4 的 CP = 16、序列 131,072：32 块，每块 4,096 个 token，每卡 8,192 个
    n, s = 16, 131072
    c = s // (2 * n)
    assert (c, s // n) == (4096, 8192)
    cc = [figure_cum('contig', r, n - 1, n) for r in range(n)]
    ch = [figure_cum('headtail', r, n - 1, n) for r in range(n)]
    assert (cc[0], cc[-1]) == ({'full': 1, 'diag': 2, 'skip': 61}, {'full': 61, 'diag': 2, 'skip': 1})
    assert all(x == {'full': 31, 'diag': 2, 'skip': 31} for x in ch)
    assert (figure_work(cc[0]), figure_work(cc[-1]), figure_work(ch[0])) == (2, 62, 32)
    assert (figure_time('contig', n - 1, n), figure_time('headtail', n - 1, n)) == (62, 32)
    assert 62 / 32 == 1.9375 == 2 - 1 / n
    pc, ph = causal_pairs(contiguous_layout(n), c), causal_pairs(head_tail_layout(n), c)
    assert (pc[0], pc[-1], ph[0]) == (33558528, 1040191488, 536875008)
    assert ph[0] * n == s * (s + 1) // 2
    assert round(pc[-1] / pc[0], 1) == 31.0 and round(pc[-1] / ph[0], 3) == 1.937
    # ring 上每轮等最忙的卡：按 (query, key) 对数算也是 1,040,191,488 对 536,875,008（按顺序切时最忙的总是 GPU 15）
    pairs = lambda qc, kc: c * c if kc < qc else c * (c + 1) // 2 if kc == qc else 0
    for lay, want in ((contiguous_layout(n), pc[-1]), (head_tail_layout(n), ph[0])):
        rounds = [max(sum(pairs(x, y) for x in lay[r] for y in lay[(r - j) % n]) for r in range(n)) for j in range(n)]
        assert sum(rounds) == want


def test_overlap_condition_and_volumes():
    # 2310.01889 v4 §3、表 2：c ≥ F/B（本页写作 c ≥ Fβ）；A100 的 312 TFLOPS，NVLink 300 GB/s 时 1,040 个 token，每卡最少 6c = 6,240；
    # InfiniBand 12.5 GB/s 时 24,960 和 149,760（v4 的表 2 印的是 24.5K 和 149.5K）
    assert overlap_block(312e12, 300e9) == 1040 and 6 * overlap_block(312e12, 300e9) == 6240
    assert overlap_block(312e12, 12.5e9) == 24960 and 6 * overlap_block(312e12, 12.5e9) == 149760
    for bad in (0, -1, float('nan'), True):
        with pytest.raises(ValueError, match=rf'^FLOPS and bandwidth must be positive, got {re.escape(_js(bad))} and 1$'):
            overlap_block(bad, 1)
        with pytest.raises(ValueError, match=rf'^FLOPS and bandwidth must be positive, got 1 and {re.escape(_js(bad))}$'):
            overlap_block(1, bad)
    # 对比题：一层的前向、每张卡发出的元素数，以 sh 为单位（一条序列，b = 1）；N = t = 8
    t = n = 8
    sp = 4 * (t - 1) / t  # Megatron 的序列并行：2 次 all-gather 加 2 次 reduce-scatter，按 ring 每次 (t − 1)/t
    ul = ulysses_elements(1, 1, 1, n)  # Ulysses，MHA
    ring = ring_kv_elements(1, 1, n)  # Ring Attention，MHA
    assert (sp, ul, ring) == (3.5, 0.4375, 1.75)
    assert sp / ul == n  # 正好是 N 倍，2309.14509 v2 §3.2 说的 P 倍
    # GQA、K、V 是 h/8（a_kv = a/8）时 Ring 是 0.21875sh
    assert ring_kv_elements(1, 1 / 8, n) == 0.21875
    # Ulysses 随 N 变小、Ring 不随 N 变小：N 从 2 到 64，Ring 一直在 1sh 到 2sh 之间
    assert [ring_kv_elements(1, 1, m) for m in (2, 4, 64)] == [1, 1.5, 1.96875]
    assert [ulysses_elements(1, 1, 1, m) for m in (2, 4, 64)] == [1, 0.75, 0.0615234375]


def test_guards_on_both_sides():
    q, k, v = _qkv(8)
    for bad in BAD_INTS:
        for fn in (contiguous_layout, head_tail_layout):
            with pytest.raises(ValueError, match=rf'^the GPU count must be a positive integer, got {re.escape(_js(bad))}$'):
                fn(bad)
        with pytest.raises(ValueError, match=rf'^the GPU count must be a positive integer, got {re.escape(_js(bad))}$'):
            ring_kv_elements(1, 1, bad)
        with pytest.raises(ValueError, match=rf'^the GPU count must be a positive integer, got {re.escape(_js(bad))}$'):
            ulysses_elements(1, 1, 1, bad)
        with pytest.raises(ValueError, match=rf'^the chunk size must be a positive integer, got {re.escape(_js(bad))}$'):
            causal_pairs(head_tail_layout(2), bad)
    lay_msg = r'^the layout must give every GPU the same number of chunks and each chunk to exactly one GPU, got '
    for bad in ([], [[]], [[0, 1], [2]], [[0, 1], [1, 2]], [[0, 2], [3, 4]], [[0, 1.5]], [[0, True]], 'contig', None):
        with pytest.raises(ValueError, match=lay_msg + re.escape(repr(bad)) + '$'):
            ring_attention(q, k, v, bad)
    with pytest.raises(ValueError, match=r'^the sequence length 8 must be divisible by the 6 chunks$'):
        ring_attention(q, k, v, head_tail_layout(3))
    with pytest.raises(ValueError, match=r'^q, k and v must be arrays shaped \(\.\.\., s, d\), \(\.\.\., s, d\) and \(\.\.\., s, d_v\)$'):
        ring_attention(q, k[:, :4], v, head_tail_layout(2))
    with pytest.raises(ValueError, match=r'^q, k and v must be arrays shaped'):
        ring_attention(q[0, 0], k[0, 0], v[0, 0], head_tail_layout(1))
    with pytest.raises(ValueError, match=r'^q, k and v must be finite$'):
        ring_attention(q, k, np.full_like(v, np.inf), head_tail_layout(2))
    # 边上的都收：一张卡、每块一个 token
    outs, _ = ring_attention(q[:, :2], k[:, :2], v[:, :2], head_tail_layout(1))
    np.testing.assert_allclose(outs[0], attention(q[:, :2], k[:, :2], v[:, :2])[0], rtol=0, atol=ATOL)
    assert causal_pairs(head_tail_layout(1), 1) == [3] and contiguous_layout(1) == [[0, 1]]


def test_the_inputs_are_not_changed():
    q, k, v = _qkv(16, heads=4)
    q0, k0, v0 = q.copy(), k.copy(), v.copy()
    lay = head_tail_layout(4)
    lay0 = copy.deepcopy(lay)
    outs, _ = ring_attention(q, k, v, lay)
    assert np.array_equal(q, q0) and np.array_equal(k, k0) and np.array_equal(v, v0) and lay == lay0
    # 输出是新的数组，改它不改输入
    outs[0][...] = 0
    assert np.array_equal(q, q0) and np.array_equal(k, k0) and np.array_equal(v, v0)
    shards = [x.copy() for x in np.split(q, 4, axis=1)]
    before = [x.copy() for x in shards]
    parts = ulysses_all_to_all(shards)
    parts[0][...] = 0
    assert all(np.array_equal(x, y) for x, y in zip(shards, before))
    q8, k2, v2 = np.random.default_rng(0).standard_normal((8, 8, 2)), np.ones((2, 8, 2)), np.ones((2, 8, 3))
    saved = [x.copy() for x in (q8, k2, v2)]
    ulysses_attention(q8, k2, v2, 4)
    assert all(np.array_equal(x, y) for x, y in zip((q8, k2, v2), saved))


def _read(rel):
    with open(os.path.join(ROOT, rel), encoding='utf-8') as f:
        return f.read()


def test_figure_settings_and_tables_match_the_typescript():
    ts = _read('src/lib/cp-ring.ts')
    assert re.search(r'^export const CR_N = (\d+);$', ts, re.M).group(1) == str(FIG_N)
    assert re.search(r"^export const CR_LAYOUTS: readonly CrLayout\[\] = \[([^\]]*)\];$", ts, re.M).group(1) == ', '.join(f"'{x}'" for x in FIG_LAYOUTS)
    assert re.search(r"^export const CR_KINDS: readonly CrKind\[\] = \[([^\]]*)\];$", ts, re.M).group(1) == ', '.join(f"'{x}'" for x in FIG_KINDS)
    assert re.search(r'^export const CR_STEP_COUNT = CR_N \+ 1;$', ts, re.M) and FIG_STEP_COUNT == FIG_N + 1
    unit = _read('tests/unit/cp-ring.test.tsx')
    table = re.findall(r"'([^']*)'", re.search(r'const TABLE = \[\n(.*?)\n\];', unit, re.S).group(1))
    assert len(table) == FIG_STEP_COUNT
    for step, row in enumerate(table):
        assert '|'.join(f'{k}={x}' for k, x in figure_readouts(step).items()) == row
    states = re.search(r'const STATES: Record<CrLayout, string\[\]> = \{\n(.*?)\n\};', unit, re.S).group(1)
    for layout in FIG_LAYOUTS:
        rows = re.findall(r"'([^']*)'", re.search(rf'  {layout}: \[\n(.*?)\n  \],', states, re.S).group(1))
        assert len(rows) == FIG_STEP_COUNT
        for step, row in enumerate(rows):
            assert ' '.join(''.join(figure_state(layout, q, k, step)[0] for k in range(8)) for q in range(8)) == row
    # 守卫的错误信息：Python 的每一条在 TypeScript 里都有（TypeScript 的写成模板字符串）
    for msg in ('the GPU count must be a positive integer, got ', 'the layout is contig or headtail, got ', 'is an integer in [0, ', 'the step is an integer in [0, ', 'the counts are non-negative safe integers, got '):
        assert msg in ts
    for what in ('the GPU index', 'the round', 'the chunk index', 'the query chunk', 'the key chunk'):
        assert f"'{what}'" in ts


def test_figure_twins_with_the_same_numbers_and_guards():
    assert [figure_readouts(s)['src'] for s in range(1, 5)] == ['0 / 1 / 2 / 3', '3 / 0 / 1 / 2', '2 / 3 / 0 / 1', '1 / 2 / 3 / 0']
    assert figure_readouts(0)['full-c-sum'] == '1 / 5 / 9 / 13' and figure_readouts(0)['time-c'] == '14' and figure_readouts(0)['time-h'] == '8'
    assert [figure_chunks('contig', 3), figure_src(3, 3), figure_owner('headtail', 7), figure_kind(7, 7), figure_chunks('headtail', 0, 1)] == [[6, 7], 0, 0, 'diag', [0, 1]]
    for bad in (0, -1, 1.5, float('nan'), float('inf'), True):
        for fn in (lambda b: figure_chunks('contig', 0, b), lambda b: figure_src(0, 0, b), lambda b: figure_time('contig', 0, b)):
            with pytest.raises(ValueError, match=rf'^the GPU count must be a positive integer, got {re.escape(_js(bad))}$'):
                fn(bad)
    for bad in ('ring', '', 'Contig'):
        for fn in (lambda b: figure_chunks(b, 0), lambda b: figure_owner(b, 0)):
            with pytest.raises(ValueError, match=rf'^the layout is contig or headtail, got {bad}$'):
                fn(bad)
    for bad in (-1, 4, 0.5, float('nan')):
        cases = (
            ('the GPU index', lambda b: figure_chunks('headtail', b)),
            ('the GPU index', lambda b: figure_src(b, 0)),
            ('the round', lambda b: figure_src(0, b)),
            ('the round', lambda b: figure_cum('contig', 0, b)),
            ('the round', lambda b: figure_time('headtail', b)),
        )
        for what, fn in cases:
            with pytest.raises(ValueError, match=rf'^{what} is an integer in \[0, 3\], got {re.escape(_js(bad))}$'):
                fn(bad)
    for bad in (-1, 8, 2.5, float('nan')):
        for what, fn in (('the chunk index', lambda b: figure_owner('contig', b)), ('the query chunk', lambda b: figure_kind(b, 0)), ('the key chunk', lambda b: figure_kind(0, b))):
            with pytest.raises(ValueError, match=rf'^{what} is an integer in \[0, 7\], got {re.escape(_js(bad))}$'):
                fn(bad)
    for bad in (-1, 5, 0.5, float('nan')):
        with pytest.raises(ValueError, match=rf'^the step is an integer in \[0, 4\], got {re.escape(_js(bad))}$'):
            figure_state('contig', 0, 0, bad)
        with pytest.raises(ValueError, match=rf'^the step is an integer in \[0, 4\], got {re.escape(_js(bad))}$'):
            figure_readouts(bad)
    # crList 只收非负的安全整数：0 和 2⁵³ − 1 收，−1、2⁵³、1.5 和空的都不收
    assert [figure_list([0]), figure_list([2 ** 53 - 1, 3])] == ['0', '9007199254740991 / 3']
    for bad, shown in (([-1], '-1'), ([2 ** 53], '9007199254740992'), ([1.5], '1.5'), ([], ''), ([float('nan')], 'NaN'), ([2, float('inf')], '2, Infinity')):
        with pytest.raises(ValueError, match=rf'^the counts are non-negative safe integers, got {re.escape(shown)}$'):
            figure_list(bad)


def test_js_prints_numbers_as_typescript_does():
    assert [_js(x) for x in (float('nan'), float('inf'), float('-inf'), 1e21, 1e-7, True, False, 2.0, -0.5, 1.5, 999999, 'contig')] == [
        'NaN', 'Infinity', '-Infinity', '1e+21', '1e-7', 'true', 'false', '2', '-0.5', '1.5', '999999', 'contig']
    assert [_js(x) for x in (9007199254740992, 1e20, 0.000001, -2.5e-7, np.True_)] == ['9007199254740992', '100000000000000000000', '0.000001', '-2.5e-7', 'true']


def test_torch_context_parallel_defaults_read_from_the_source():
    import torch.distributed as dist
    from torch.distributed.tensor import experimental
    from torch.distributed.tensor.experimental import _attention as cp
    from torch.distributed.tensor.experimental._context_parallel import _attention as impl

    assert not dist.is_initialized()
    # 公开的只有 context_parallel；set_rotate_method 收 "allgather"（默认）和 "alltoall"，默认开着按头尾配对重排（序列长度是 2 × 卡数的整数倍时）
    assert 'context_parallel' in experimental.__all__ and experimental.context_parallel is cp.context_parallel
    assert cp._cp_options.enable_load_balance is True and cp._cp_options.rotate_method is cp._RotateMethod.ALL_GATHER
    src = inspect.getsource(cp.set_rotate_method)
    assert 'if rotate_method == "allgather":' in src and '"alltoall"' in src
    # "alltoall" 是用 all-to-all 的调用把每卡的 K、V 发给下一张卡（rank r 发给 r + 1），反向总是这样传 dK、dV；合并写成 sigmoid 和 logsigmoid
    body = inspect.getsource(impl)
    for line in (
        'dsts = list(range(1, size)) + [0]',
        'dkv_rotater = _create_rotater(group, 2, method=_RotateMethod.ALL_TO_ALL)',
        'out = out - F.sigmoid(block_lse - lse) * (out - block_out)',
        'lse = lse - F.logsigmoid(lse - block_lse)',
        'raise RuntimeError("Load balancing requires `is_causal=True`.")',
    ):
        assert line in body, line
    # 私有的 _HeadTailLoadBalancer：16 个 token、4 张卡，和本页的头尾配对一样（每块 2 个 token）
    got = cp._HeadTailLoadBalancer(16, 4, 'cpu')._generate_indices().tolist()
    assert got == [np.concatenate(_positions(head_tail_layout(4), 2)).tolist()]
    # 8 个 token、2 张卡：上面写成常数的排列
    assert cp._HeadTailLoadBalancer(8, 2, 'cpu')._generate_indices().tolist() == [[0, 1, 6, 7, 2, 3, 4, 5]]
    assert not dist.is_initialized()
