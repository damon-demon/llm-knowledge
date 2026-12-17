import pytest
import torch

from linear_attention import chunkwise_form, decay_mask, elu_feature, parallel_form, recurrent_form


def make(T=10, d=4, dv=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = elu_feature(torch.randn(T, d, generator=g, dtype=torch.float64))
    k = elu_feature(torch.randn(T, d, generator=g, dtype=torch.float64))
    v = torch.randn(T, dv, generator=g, dtype=torch.float64)
    return q, k, v


def test_decay_mask_is_causal_and_geometric():
    D = decay_mask(4, 0.5)
    expected = torch.tensor([[1, 0, 0, 0], [0.5, 1, 0, 0], [0.25, 0.5, 1, 0], [0.125, 0.25, 0.5, 1]], dtype=torch.float64)
    assert torch.equal(D, expected)
    assert torch.equal(decay_mask(5), torch.tril(torch.ones(5, 5, dtype=torch.float64)))
    # γ 很小、序列很长时，看不见的位置也是精确的 0，不是 NaN（γ^(i−j) 在 j > i 时会溢出成 inf）
    D = decay_mask(200, 1e-3)
    assert not torch.isnan(D).any()
    assert torch.equal(torch.triu(D, 1), torch.zeros(200, 200, dtype=torch.float64))


@pytest.mark.parametrize("gamma", [1.0, 0.9, 0.5])
def test_the_three_forms_give_the_same_output(gamma):
    q, k, v = make()
    p = parallel_form(q, k, v, gamma)
    assert p.shape == (10, 3)
    torch.testing.assert_close(recurrent_form(q, k, v, gamma), p)
    torch.testing.assert_close(chunkwise_form(q, k, v, 4, gamma), p)


@pytest.mark.parametrize("chunk", [1, 3, 4, 7, 10, 16])
def test_chunk_sizes_that_do_not_divide_the_length(chunk):
    q, k, v = make(T=10)
    torch.testing.assert_close(chunkwise_form(q, k, v, chunk, 0.8), parallel_form(q, k, v, 0.8))


def test_no_decay_is_plain_causal_linear_attention():
    q, k, v = make(T=6)
    expected = torch.stack([sum((q[t] @ k[j]) * v[j] for j in range(t + 1)) for t in range(6)])
    torch.testing.assert_close(parallel_form(q, k, v), expected)
    torch.testing.assert_close(recurrent_form(q, k, v, 1.0), expected)


def test_a_decay_weights_older_tokens_by_powers_of_gamma():
    q, k, v = make(T=5)
    expected = torch.stack([sum(0.7 ** (t - j) * (q[t] @ k[j]) * v[j] for j in range(t + 1)) for t in range(5)])
    torch.testing.assert_close(chunkwise_form(q, k, v, 2, 0.7), expected)


@pytest.mark.parametrize("form", ["parallel", "recurrent", "chunkwise"])
def test_changing_future_tokens_does_not_change_past_outputs(form):
    run = {
        "parallel": lambda q, k, v: parallel_form(q, k, v, 0.9),
        "recurrent": lambda q, k, v: recurrent_form(q, k, v, 0.9),
        "chunkwise": lambda q, k, v: chunkwise_form(q, k, v, 3, 0.9),
    }[form]
    q, k, v = make(T=8)
    before = run(q, k, v)
    q2, k2, v2 = q.clone(), k.clone(), v.clone()
    q2[5:] += 1.0
    k2[5:] *= 3.0
    v2[5:] -= 2.0
    after = run(q2, k2, v2)
    torch.testing.assert_close(after[:5], before[:5])
    assert not torch.allclose(after[5:], before[5:])


def test_elu_feature_is_positive():
    x = torch.tensor([-20.0, -1.0, 0.0, 2.0], dtype=torch.float64)
    phi = elu_feature(x)
    assert torch.all(phi > 0)
    torch.testing.assert_close(phi, torch.tensor([torch.exp(torch.tensor(-20.0)).item(), torch.exp(torch.tensor(-1.0)).item(), 1.0, 3.0], dtype=torch.float64))
