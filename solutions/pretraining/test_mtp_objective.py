import pytest
import torch
import torch.nn.functional as F

from mtp_objective import (
    FIG_DEPTH,
    FIG_N,
    FIG_T,
    IGNORE,
    ParallelMTP,
    SequentialMTP,
    mtp_targets,
    parallel_backward_one_head_at_a_time,
    parallel_loss,
    peak_logit_bytes,
    rms_norm,
    sequential_loss,
)

# 两条 7 个 token 的序列，词表 11；模型都是 float64、固定种子
TOKENS = torch.tensor([[3, 1, 4, 1, 5, 9, 2], [6, 5, 3, 5, 8, 9, 7]])
V, DIM = 11, 8
# 下面的比较都用 rtol=0、atol=1e-12：全是 float64，同样的运算换一种顺序，舍入在 1e-15 量级，
# 1e-12 留足余量，又远小于写错的版本差出的量


def parallel_model(n, seed=0):
    torch.manual_seed(seed)
    return ParallelMTP(V, DIM, n).double()


def sequential_model(depth, seed=0):
    torch.manual_seed(seed)
    return SequentialMTP(V, DIM, depth).double()


def close(a, b):
    torch.testing.assert_close(a, b, rtol=0, atol=1e-12)


def test_head_i_at_position_t_targets_the_token_i_steps_ahead():
    tg = mtp_targets(torch.tensor([[10, 11, 12, 13, 14, 15]]), 3)
    assert tg[:, 0].tolist() == [
        [11, 12, 13, 14, 15, IGNORE],
        [12, 13, 14, 15, IGNORE, IGNORE],
        [13, 14, 15, IGNORE, IGNORE, IGNORE],
    ]
    # 本页图里的数：6 个位置、3 个头，18 格里 12 格有目标；只预测下一个 token 时 5 个
    fig = mtp_targets(torch.arange(FIG_T).view(1, -1), FIG_N)
    assert (fig != IGNORE).sum().item() == 12 and fig.numel() == 18
    assert (mtp_targets(torch.arange(FIG_T).view(1, -1), 1) != IGNORE).sum().item() == 5
    # 和 mtp-objective.ts 的 mtpTargets 一样：1 ≤ n < 序列长度
    for n in (0, 6, 1.5):
        with pytest.raises(ValueError, match=f"n = {n} needs 1 ≤ n < 6"):
            mtp_targets(torch.arange(FIG_T).view(1, -1), n)
    # n = 5 是 6 个 token 时最大的 n：5 个头各 5、4、3、2、1 个目标
    assert (mtp_targets(torch.arange(FIG_T).view(1, -1), 5) != IGNORE).sum().item() == 15


def test_the_stand_in_layer_is_causal():
    # 改最后一个 token，前面各个位置的主干输出不变，最后一个位置变
    m = parallel_model(2)
    a = m.trunk(m.emb(TOKENS))
    t2 = TOKENS.clone()
    t2[:, -1] = 0
    b = m.trunk(m.emb(t2))
    close(a[:, :-1], b[:, :-1])
    assert (a[:, -1] - b[:, -1]).abs().max().item() > 1e-6


def test_one_head_is_next_token_prediction():
    m = parallel_model(1)
    z = m.trunk(m.emb(TOKENS))
    logits = m.unembed(m.heads[0](z))
    want = F.cross_entropy(logits[:, :-1].flatten(0, 1), TOKENS[:, 1:].flatten())
    close(parallel_loss(m, TOKENS), want)


def test_the_parallel_loss_sums_the_heads_each_averaged_over_its_own_positions():
    m = parallel_model(3)
    z = m.trunk(m.emb(TOKENS))
    want = 0.0
    for i in range(3):
        # 第 i + 1 个头：位置 0 … T − i − 2 预测往后第 i + 1 个 token，用 log_softmax 和 gather 手算
        lp = m.unembed(m.heads[i](z)).log_softmax(-1)[:, : 7 - (i + 1)]
        want = want - lp.gather(-1, TOKENS[:, i + 1 :].unsqueeze(-1)).mean()
    close(parallel_loss(m, TOKENS), want)


def test_the_heads_share_one_unembedding_and_each_has_its_own_layer():
    m = parallel_model(4)
    names = [n for n, _ in m.named_parameters()]
    assert [n for n in names if n.startswith("unembed")] == ["unembed.weight"]
    assert len({id(h.lin.weight) for h in m.heads}) == 4
    # 参数量：嵌入 V·d、主干 2 层、4 个头各一层、一个 V·d 的 unembedding
    layer = 2 * DIM * DIM + DIM
    assert sum(p.numel() for p in m.parameters()) == V * DIM + 2 * layer + 4 * layer + V * DIM
    # 主干的层数是参数：3 层的主干多一层的参数
    assert len(ParallelMTP(V, DIM, 4, trunk_layers=3).trunk) == 3
    assert sum(p.numel() for p in ParallelMTP(V, DIM, 4, trunk_layers=3).parameters()) == V * DIM + 3 * layer + 4 * layer + V * DIM
    # 每个头的损失都有梯度流到同一个 unembedding
    for i in range(4):
        m.zero_grad()
        z = m.trunk(m.emb(TOKENS))
        tg = mtp_targets(TOKENS, 4)
        F.cross_entropy(m.head_logits(z, i).flatten(0, 1), tg[i].flatten(), ignore_index=IGNORE).backward()
        assert m.unembed.weight.grad.abs().sum().item() > 0
        assert m.heads[i].lin.weight.grad.abs().sum().item() > 0
        assert all(m.heads[j].lin.weight.grad is None or m.heads[j].lin.weight.grad.abs().sum().item() == 0 for j in range(4) if j != i)


def test_backward_one_head_at_a_time_gives_the_same_loss_and_gradients_down_to_the_embedding():
    a, b = parallel_model(3), parallel_model(3)
    la = parallel_loss(a, TOKENS)
    la.backward()
    lb = parallel_backward_one_head_at_a_time(b, TOKENS)
    assert abs(la.item() - lb) < 1e-12
    for (name, pa), (_, pb) in zip(a.named_parameters(), b.named_parameters()):
        close(pb.grad, pa.grad)
    # 主干的第一层和嵌入也收到了梯度（主干反传到了底）
    assert b.emb.weight.grad.abs().sum().item() > 0
    assert b.trunk[0].lin.weight.grad.abs().sum().item() > 0


def test_the_sequential_module_joins_h_with_the_embedding_of_the_next_token_and_predicts_two_ahead():
    m = sequential_model(1)
    h = m.trunk(m.emb(TOKENS))
    main = F.cross_entropy(m.out(h[:, :-1]).flatten(0, 1), TOKENS[:, 1:].flatten())
    # 位置 i = 0 … 4：h_i 拼上 x_{i+1} 的嵌入，预测 x_{i+2}（7 个 token 有 5 个这样的位置）
    pos = [i for i in range(7) if i + 2 < 7]
    assert len(pos) == 5
    hk = torch.cat([rms_norm(h[:, pos]), rms_norm(m.emb(TOKENS[:, [i + 1 for i in pos]]))], -1)
    lp = m.out(m.blocks[0](m.proj[0](hk))).log_softmax(-1)
    mtp = -lp.gather(-1, TOKENS[:, [i + 2 for i in pos]].unsqueeze(-1)).mean()
    for lam in (0.3, 0.1):
        close(sequential_loss(m, TOKENS, lam), main + lam * mtp)
    close(sequential_loss(m, TOKENS, 0.0), main)
    # 本页图里的数：6 个 token、深度 1，主模型 5 个目标、MTP 模块 4 个
    assert FIG_DEPTH == 1 and len([i for i in range(FIG_T) if i + 2 < FIG_T]) == 4
    # 和 mtpSeqWeights、mtpSeq 一样：λ 是有限的非负数，深度小于序列长度减 1（7 个 token 时小于 6）
    for lam in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="must be non-negative and finite"):
            sequential_loss(m, TOKENS, lam)
    with pytest.raises(ValueError, match="depth 6 needs 1 ≤ depth < 6"):
        sequential_loss(sequential_model(6), TOKENS, 0.3)
    # 7 个 token 时最大的深度是 5（第 5 个模块只有 1 个位置）；深度 0 也拒绝
    assert torch.isfinite(sequential_loss(sequential_model(5), TOKENS, 0.3))
    with pytest.raises(ValueError, match="depth 0 needs 1 ≤ depth < 6"):
        sequential_loss(sequential_model(0), TOKENS, 0.3)


def test_two_modules_chain_and_the_weight_is_lambda_over_the_depth():
    m = sequential_model(2)
    h = m.trunk(m.emb(TOKENS))
    main = F.cross_entropy(m.out(h[:, :-1]).flatten(0, 1), TOKENS[:, 1:].flatten())
    losses = []
    for k in (1, 2):
        # 第 k 个模块在位置 i 上用上一深度的 h_i 和 x_{i+k}，预测 x_{i+k+1}
        pos = [i for i in range(7) if i + k + 1 < 7]
        hk = torch.cat([rms_norm(h[:, pos]), rms_norm(m.emb(TOKENS[:, [i + k for i in pos]]))], -1)
        h = m.blocks[k - 1](m.proj[k - 1](hk))
        lp = m.out(h).log_softmax(-1)
        losses.append(-lp.gather(-1, TOKENS[:, [i + k + 1 for i in pos]].unsqueeze(-1)).mean())
    close(sequential_loss(m, TOKENS, 0.4), main + 0.4 / 2 * (losses[0] + losses[1]))
    # 深度不同的两个模块参数不共享，嵌入和输出头只有一份
    names = [n for n, _ in m.named_parameters()]
    assert [n for n in names if n.startswith(("emb", "out"))] == ["emb.weight", "out.weight"]
    assert len({id(p.weight) for p in m.proj}) == 2
    assert len(SequentialMTP(V, DIM, 2, trunk_layers=1).trunk) == 1


def test_the_mtp_module_gets_no_gradient_at_lambda_zero_and_the_shared_head_gets_both():
    m = sequential_model(1)
    sequential_loss(m, TOKENS, 0.0).backward()
    assert m.proj[0].weight.grad.abs().sum().item() == 0
    g_main = m.out.weight.grad.clone()
    m.zero_grad()
    sequential_loss(m, TOKENS, 0.3).backward()
    assert m.proj[0].weight.grad.abs().sum().item() > 0
    assert (m.out.weight.grad - g_main).abs().sum().item() > 1e-6


def test_rms_norm_scales_each_vector_to_unit_root_mean_square():
    x = torch.tensor([[3.0, 4.0], [1.0, -1.0]], dtype=torch.float64)
    close(rms_norm(x, eps=0.0).pow(2).mean(-1), torch.ones(2, dtype=torch.float64))
    with pytest.raises(AssertionError):
        close(rms_norm(x, eps=1.0).pow(2).mean(-1), torch.ones(2, dtype=torch.float64))


def test_the_memory_numbers_of_the_page():
    # 「面试追问」的计算题：V = 32000、T = 4096、n = 4、d = 4096、2 字节
    one_head = 2 * 4096 * 32000 * 2
    assert one_head == 524_288_000
    trunk = 4096 * 4096 * 2
    assert trunk == 33_554_432
    assert peak_logit_bytes(4096, 32000, 4, 4096, one_at_a_time=False) == 4 * one_head + trunk == 2_130_706_432
    assert peak_logit_bytes(4096, 32000, 4, 4096, one_at_a_time=True) == one_head + trunk == 557_842_432
    # 页面上写到三位有效数字：524 MB、2.10 GB、33.6 MB、2.13 GB、558 MB
    assert [f"{x:.3g}" for x in (one_head, 4 * one_head, trunk, 4 * one_head + trunk, one_head + trunk)] == ["5.24e+08", "2.1e+09", "3.36e+07", "2.13e+09", "5.58e+08"]
    # bytes_per 和 n 都用到了
    assert peak_logit_bytes(10, 7, 3, 5, False, bytes_per=4) == 3 * 2 * 10 * 7 * 4 + 10 * 5 * 4
    # 和 mtpPeak 一样：n 是正整数，一个头一个头地反传时也检查
    with pytest.raises(ValueError, match="n = 0 must be a positive integer"):
        peak_logit_bytes(10, 7, 0, 5, True)
    assert peak_logit_bytes(10, 7, 1, 5, False) == 2 * 10 * 7 * 2 + 10 * 5 * 2
    with pytest.raises(ValueError, match="n = 1.5 must be a positive integer"):
        peak_logit_bytes(10, 7, 1.5, 5, False)
