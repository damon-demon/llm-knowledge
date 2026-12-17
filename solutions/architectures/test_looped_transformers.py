import pytest
import torch

from looped_transformers import mor_forward

# 和 src/lib/looped.ts 的 LP_SCORES 同一张打分表（sigmoid 以后）：第 s 行是第 s + 1 遍
SCORES = [
    [0.8, 0.3, 0.6, 0.9, 0.7, 0.4],
    [0.85, 0.2, 0.55, 0.8, 0.6, 0.35],
    [0.9, 0.3, 0.4, 0.75, 0.5, 0.95],
]
T, D = 6, 4


class TableRouter:
    """玩具 router：第 s 次调用返回打分表第 s 行的 logit，和输入无关"""

    def __init__(self):
        self.calls = 0

    def __call__(self, h):
        p = torch.tensor(SCORES[self.calls], dtype=h.dtype)
        self.calls += 1
        return torch.logit(p)[:, None]


class RecordingBlock:
    """逐个 token 的循环块（没有 attention，每个 token 的状态只看自己），记下每次送进来的状态"""

    def __init__(self, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.W = torch.randn(D, D, generator=g, dtype=torch.float64) / D**0.5
        self.inputs = []

    def __call__(self, h):
        self.inputs.append(h.clone())
        return torch.tanh(h @ self.W)


def make(seed=1):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(T, D, generator=g, dtype=torch.float64)
    P = torch.randn(D, D, generator=g, dtype=torch.float64)
    return x, (lambda z: z @ P)


def identity(z):
    return z


def run(capacities, block=None):
    x, prelude = make()
    return mor_forward(prelude, block or RecordingBlock(), identity, TableRouter(), x, capacities)


def test_every_token_kept_every_pass_is_the_plain_loop():
    x, prelude = make()
    w = torch.randn(D, 1, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    router = lambda h: h @ w  # noqa: E731
    block = RecordingBlock()
    out, depth = mor_forward(prelude, block, torch.tanh, router, x, [T, T, T])
    h = prelude(x)
    for _ in range(3):
        h = h + torch.sigmoid(router(h)) * torch.tanh(h @ block.W)
    torch.testing.assert_close(out, torch.tanh(h), rtol=1e-12, atol=1e-12)
    assert depth.tolist() == [3] * T


def test_the_toy_of_the_figure():
    _, depth = run([6, 4, 2])
    assert depth.tolist() == [3, 1, 2, 3, 2, 1]
    assert [int((depth >= k).sum()) for k in (1, 2, 3)] == [6, 4, 2]


def test_a_token_that_exited_never_comes_back():
    # 第 3 遍 token 5 的打分最高，可它第 2 遍已经退出
    assert SCORES[2][5] == max(SCORES[2])
    _, depth = run([6, 4, 2])
    assert depth[5].item() == 1


def test_exited_tokens_keep_their_state():
    out, depth = run([6, 4, 2])
    after1, _ = run([6])
    after2, _ = run([6, 4])
    for t in range(T):
        if depth[t] == 1:
            torch.testing.assert_close(out[t], after1[t], rtol=0, atol=0)
        if depth[t] == 2:
            torch.testing.assert_close(out[t], after2[t], rtol=0, atol=0)
    assert not torch.allclose(out[0], after2[0])  # token 0 走了第 3 遍，状态变了


def test_the_block_sees_only_the_kept_tokens_in_order_and_the_work_is_the_sum_of_depths():
    block = RecordingBlock()
    _, depth = run([6, 4, 2], block)
    assert [h.shape[0] for h in block.inputs] == [6, 4, 2]
    assert sum(h.shape[0] for h in block.inputs) == depth.sum().item() == 12
    after1, _ = run([6])
    # 第 2 遍送进循环块的是 token 0、2、3、4 第 1 遍之后的状态，按位置排好（循环块里的 attention 要按原来的顺序）
    torch.testing.assert_close(block.inputs[1], after1[[0, 2, 3, 4]], rtol=0, atol=0)


def test_the_router_score_scales_the_block_output():
    x, prelude = make()
    out, _ = mor_forward(prelude, lambda h: torch.ones_like(h), identity, TableRouter(), x, [T])
    g = torch.tensor(SCORES[0], dtype=torch.float64)[:, None]
    torch.testing.assert_close(out, prelude(x) + g, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("caps", [[6, 4, 5], [7], [6, 0, 1]])
def test_capacities_must_not_grow(caps):
    x, prelude = make()
    with pytest.raises(ValueError):
        mor_forward(prelude, RecordingBlock(), identity, TableRouter(), x, caps)
