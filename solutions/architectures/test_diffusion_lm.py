import pytest
import torch
import torch.nn.functional as F

from diffusion_lm import commit_count, mask_tokens, mdlm_loss, remask_sample

MASK = 9
# 和 src/lib/remask.ts 同一个玩具：回答「我们明天去公园。」是 token 0–7，「今」是 8，提示的 6 个字是 10–15
PROMPT = torch.arange(10, 16)
ANSWER = list(range(8))
WRONG = 8
# 回答里已经揭开 2r 个 token 时每个位置的置信度
CONF = [
    [0.62, 0.41, 0.35, 0.3, 0.38, 0.33, 0.45, 0.9],
    [0.99, 0.85, 0.4, 0.55, 0.48, 0.52, 0.7, 0.99],
    [0.99, 0.99, 0.58, 0.8, 0.62, 0.88, 0.75, 0.95],
    [0.99, 0.99, 0.75, 0.99, 0.93, 0.99, 0.9, 0.99],
]


class ToyModel:
    """按回答里已经揭开的 token 数查置信度表：预测的 token 拿 conf 的概率，其余 15 个 token 平分剩下的；每一行再加一个常数（softmax 看不见），所以必须过 softmax 才是概率；记下每次喂进来的序列"""

    def __init__(self):
        self.seen = []

    def __call__(self, x):
        self.seen.append(x.clone())
        ans = x[len(PROMPT):]
        r = int((ans != MASK).sum()) // 2
        probs = torch.full((len(x), 16), 1 / 16, dtype=torch.float64)
        for p in range(len(ans)):
            c = CONF[r][p]
            tok = WRONG if (r, p) == (0, 2) else ANSWER[p]
            probs[len(PROMPT) + p] = (1 - c) / 15
            probs[len(PROMPT) + p, tok] = c
        return probs.log() + torch.arange(len(x), dtype=torch.float64)[:, None]


def oracle(x0, seed=0):
    """知道原文的模型：每个位置都预测原文，置信度随机"""
    g = torch.Generator().manual_seed(seed)

    def model(x):
        logits = torch.randn(len(x), 16, generator=g, dtype=torch.float64)
        target = torch.cat([PROMPT, x0])[: len(x)]
        logits[torch.arange(len(x)), target] = 10.0 + torch.rand(len(x), generator=g, dtype=torch.float64)
        return logits

    return model


def test_t_one_masks_everything_and_t_zero_nothing():
    x0 = torch.randint(0, 8, (3, 50), generator=torch.Generator().manual_seed(0))
    xt, masked = mask_tokens(x0, torch.ones(3), MASK, torch.Generator().manual_seed(1))
    assert masked.all() and (xt == MASK).all()
    xt, masked = mask_tokens(x0, torch.zeros(3), MASK, torch.Generator().manual_seed(1))
    assert not masked.any() and torch.equal(xt, x0)


def test_each_token_is_masked_with_probability_t_and_the_rest_are_kept():
    x0 = torch.randint(0, 8, (4, 20000), generator=torch.Generator().manual_seed(0))
    t = torch.tensor([0.1, 0.3, 0.5, 0.9])
    xt, masked = mask_tokens(x0, t, MASK, torch.Generator().manual_seed(2))
    assert torch.allclose(masked.double().mean(dim=1), t.double(), atol=0.01)
    assert torch.equal(xt[~masked], x0[~masked])
    assert (xt[masked] == MASK).all()


def test_the_loss_comes_only_from_masked_positions():
    g = torch.Generator().manual_seed(3)
    x0 = torch.randint(0, 16, (2, 6), generator=g)
    masked = torch.tensor([[1, 0, 1, 0, 0, 1], [0, 1, 1, 1, 0, 0]], dtype=torch.bool)
    t = torch.tensor([0.5, 0.5])
    logits = torch.randn(2, 6, 16, generator=g, dtype=torch.float64)
    other = logits.clone()
    other[~masked] = torch.randn(int((~masked).sum()), 16, generator=g, dtype=torch.float64) * 5
    assert mdlm_loss(other, x0, masked, t).item() == pytest.approx(mdlm_loss(logits, x0, masked, t).item(), rel=1e-12)
    # −(1/(t·L)) Σ 被遮住的位置的 log p，再对 batch 求平均
    logp = F.log_softmax(logits, dim=-1).gather(-1, x0[..., None])[..., 0]
    want = sum(-logp[b][masked[b]].sum().item() / (0.5 * 6) for b in range(2)) / 2
    assert mdlm_loss(logits, x0, masked, t).item() == pytest.approx(want, rel=1e-12)


def test_the_loss_is_weighted_by_one_over_t_and_divided_by_the_length():
    g = torch.Generator().manual_seed(4)
    x0 = torch.randint(0, 16, (1, 8), generator=g)
    masked = torch.zeros(1, 8, dtype=torch.bool)
    masked[0, [1, 4]] = True
    logits = torch.randn(1, 8, 16, generator=g, dtype=torch.float64)
    one = mdlm_loss(logits, x0, masked, torch.tensor([1.0])).item()
    # 同一组被遮住的位置，t 减半，损失加倍
    assert mdlm_loss(logits, x0, masked, torch.tensor([0.5])).item() == pytest.approx(2 * one, rel=1e-12)
    ce = F.cross_entropy(logits[0], x0[0], reduction="none")
    assert one == pytest.approx((ce[1] + ce[4]).item() / 8, rel=1e-12)


def test_the_commit_schedule_adds_up_to_the_length():
    assert [commit_count(k, 4, 8) for k in range(1, 5)] == [2, 2, 2, 2]
    assert [commit_count(k, 3, 8) for k in range(1, 4)] == [2, 3, 3]
    assert [commit_count(k, 4, 10) for k in range(1, 5)] == [2, 3, 2, 3]
    for L, N in [(7, 3), (256, 64), (5, 5)]:
        assert sum(commit_count(k, N, L) for k in range(1, N + 1)) == L


@pytest.mark.parametrize("block", [None, 4, 2])
def test_an_oracle_recovers_the_text(block):
    x0 = torch.tensor([3, 1, 4, 1, 5, 2, 6, 5])
    out, trace = remask_sample(oracle(x0), PROMPT, 8, 4, MASK, block=block)
    assert torch.equal(out, x0)
    assert sorted(p for _, keep in trace for p in keep) == list(range(8))


def test_the_toy_of_the_figure_unmasks_the_same_positions():
    out, trace = remask_sample(ToyModel(), PROMPT, 8, 4, MASK)
    assert out.tolist() == ANSWER
    assert trace == [(8, [0, 7]), (8, [1, 6]), (8, [3, 5]), (8, [2, 4])]
    out, trace = remask_sample(ToyModel(), PROMPT, 8, 4, MASK, block=4)
    assert out.tolist() == ANSWER
    assert trace == [(4, [0, 1]), (4, [2, 3]), (8, [5, 7]), (8, [4, 6])]


def test_a_committed_token_never_changes_and_the_wrong_first_guess_is_remasked():
    model = ToyModel()
    out, _ = remask_sample(model, PROMPT, 8, 4, MASK)
    # 第 2 轮喂进来的序列：只揭开了第 1 轮留下的 0 和 7，「今」被重新遮住
    assert model.seen[1][len(PROMPT):].tolist() == [0, MASK, MASK, MASK, MASK, MASK, MASK, 7]
    for x in model.seen:
        ans = x[len(PROMPT):]
        known = ans != MASK
        assert torch.equal(ans[known], out[known])


def test_block_mode_feeds_only_up_to_the_current_block_and_leaves_finished_blocks_alone():
    model = ToyModel()
    out, _ = remask_sample(model, PROMPT, 8, 4, MASK, block=4)
    P = len(PROMPT)
    assert [len(x) for x in model.seen] == [P + 4, P + 4, P + 8, P + 8]
    # 第 2 块开始时第 1 块已经全部揭开，之后不变
    for x in model.seen[2:]:
        assert x[P:P + 4].tolist() == ANSWER[:4]
    assert all(torch.equal(x[:P], PROMPT) for x in model.seen)
    assert out.tolist() == ANSWER


def test_full_mode_sees_the_whole_answer_every_round():
    model = ToyModel()
    remask_sample(model, PROMPT, 8, 4, MASK)
    assert [len(x) for x in model.seen] == [len(PROMPT) + 8] * 4


def test_lengths_that_do_not_divide_are_rejected():
    with pytest.raises(ValueError):
        remask_sample(ToyModel(), PROMPT, 8, 4, MASK, block=3)
    with pytest.raises(ValueError):
        remask_sample(ToyModel(), PROMPT, 8, 3, MASK, block=4)
