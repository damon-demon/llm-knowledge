import torch

from latent_reasoning import continuous_thoughts, looped_forward, soft_token


def test_one_hot_probabilities_give_the_discrete_embedding():
    torch.manual_seed(0)
    emb = torch.randn(10, 4)
    ids = torch.tensor([3, 7])
    probs = torch.nn.functional.one_hot(ids, 10).float()
    assert torch.allclose(soft_token(probs, emb), emb[ids])
    assert torch.allclose(soft_token(probs, emb, top_n=3), emb[ids])


def test_the_soft_token_is_the_probability_weighted_mixture():
    torch.manual_seed(0)
    emb = torch.randn(5, 3)
    probs = torch.softmax(torch.randn(2, 5), dim=-1)
    out = soft_token(probs, emb)
    assert out.shape == (2, 3)
    manual = torch.stack([sum(probs[b, v] * emb[v] for v in range(5)) for b in range(2)])
    assert torch.allclose(out, manual, atol=1e-6)


def test_top_n_keeps_the_n_most_likely_tokens_and_renormalises():
    emb = torch.eye(4)  # 嵌入是单位阵时，输出就是用到的概率
    probs = torch.tensor([[0.1, 0.5, 0.3, 0.1]])
    out = soft_token(probs, emb, top_n=2)
    assert torch.allclose(out, torch.tensor([[0.0, 0.625, 0.375, 0.0]]))
    assert torch.allclose(out.sum(dim=-1), torch.ones(1))
    # top_n 等于词表大小时不改变结果
    assert torch.allclose(soft_token(probs, emb, top_n=4), probs)


def test_continuous_thoughts_feed_the_last_hidden_state_back_and_grow_the_sequence():
    torch.manual_seed(0)
    lin = torch.nn.Linear(4, 4)
    model = lambda x: torch.tanh(lin(x.cumsum(dim=1)))  # 因果的玩具模型：每个位置只看它和它前面的位置
    x0 = torch.randn(2, 3, 4)
    with torch.no_grad():
        x, thoughts = continuous_thoughts(model, x0, n=3)
        assert x.shape == (2, 6, 4) and thoughts.shape == (2, 3, 4)
        assert torch.equal(x[:, :3], x0)
        assert torch.equal(x[:, 3:], thoughts)
        # 第 i 个思维就是只看前 3 + i 个位置时最后一个位置的输出
        for i in range(3):
            assert torch.allclose(thoughts[:, i], model(x[:, : 3 + i])[:, -1])


def test_zero_thoughts_leave_the_input_unchanged():
    x0 = torch.randn(1, 2, 4)
    x, thoughts = continuous_thoughts(lambda x: x, x0, n=0)
    assert torch.equal(x, x0) and thoughts.shape == (1, 0, 4)


def _loop_parts(d=4):
    torch.manual_seed(0)
    prelude, block, coda = torch.nn.Linear(d, d), torch.nn.Linear(2 * d, d), torch.nn.Linear(d, d)
    return prelude, block, coda


def test_the_loop_keeps_the_sequence_length_and_matches_the_unrolled_computation():
    prelude, block, coda = _loop_parts()
    x = torch.randn(2, 5, 4)
    torch.manual_seed(1)
    out = looped_forward(prelude, block, coda, x, r=3, k=3, sigma=0.5)
    assert out.shape == x.shape
    torch.manual_seed(1)
    e = prelude(x)
    s = 0.5 * torch.randn_like(e)
    for _ in range(3):
        s = block(torch.cat([e, s], dim=-1))
    assert torch.allclose(out, coda(s))


def test_only_the_last_k_passes_record_gradients():
    prelude, block, coda = _loop_parts()
    seen = []
    def recording_block(z):
        seen.append(torch.is_grad_enabled())
        return block(z)
    out = looped_forward(prelude, recording_block, coda, torch.randn(1, 2, 4), r=5, k=2)
    assert seen == [False, False, False, True, True]
    out.sum().backward()
    assert block.weight.grad is not None and prelude.weight.grad is not None
    # 外面关了梯度时，每一遍都不记梯度
    seen.clear()
    with torch.no_grad():
        looped_forward(prelude, recording_block, coda, torch.randn(1, 2, 4), r=3, k=2)
    assert seen == [False, False, False]
