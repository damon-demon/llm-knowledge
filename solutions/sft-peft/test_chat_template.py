import math

import pytest
import torch

from chat_template import (FIG_LENGTHS, FIG_MAX_LEN, IGNORE, MESSAGES, accumulate, block_causal_mask, build_labels,
                           make_vocab, pack, per_sample, render, sft_loss, token_nll)

TEXTS = ['<bos>', '<系统>', '简短', '回答', '<eot>', '<用户>', '法国', '首都', '？', '<eot>', '<助手>', '巴黎', '。', '<eot>',
         '<用户>', '德国', '呢', '？', '<eot>', '<助手>', '柏林', '。', '<eot>']
# 打包和单独算的矩阵形状不同，float64 上只差在最后几位，所以 rtol=0、atol=1e-12
CLOSE = dict(rtol=0, atol=1e-12)


class TinyLM(torch.nn.Module):
    """一层因果 attention 加学到的位置嵌入：只为检查打包以后每个位置的输出和单独算一样。"""

    def __init__(self, vocab, d=8, max_pos=16):
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, d)
        self.pos = torch.nn.Embedding(max_pos, d)
        self.qkv = torch.nn.Linear(d, 3 * d)
        self.out = torch.nn.Linear(d, vocab)

    def forward(self, ids, position_ids, mask):
        h = self.emb(ids) + self.pos(position_ids)
        q, k, v = self.qkv(h).chunk(3, -1)
        att = (q @ k.T / math.sqrt(q.shape[-1])).masked_fill(~mask, float('-inf')).softmax(-1)
        return self.out(h + att @ v)


def model(vocab=12):
    torch.manual_seed(0)
    return TinyLM(vocab).double()


def alone(m, ids):
    n = len(ids)
    return m(torch.tensor(ids), torch.arange(n), torch.ones(n, n, dtype=torch.bool).tril())


def packed(m, row, mask=None):
    lengths = row['lengths']
    return m(torch.tensor(row['input_ids']), torch.tensor(row['position_ids']),
             block_causal_mask(lengths) if mask is None else mask)


def test_render_puts_a_bos_first_and_wraps_every_message_in_its_header_and_eot():
    tokens, roles, parts = render(MESSAGES)
    assert tokens == TEXTS
    assert len(tokens) == 23
    assert parts.count('header') == 5 and parts.count('eot') == 5 and parts.count('content') == 12
    assert (tokens[0], roles[0], parts[0]) == ('<bos>', None, 'bos')
    assert (tokens[13], roles[13], parts[13]) == ('<eot>', 'assistant', 'eot')
    assert {r: roles.count(r) for r in ('system', 'user', 'assistant')} == {'system': 4, 'user': 10, 'assistant': 8}
    # 推理时末尾补一个助手的头，训练时不补
    g, gr, gp = render(MESSAGES[:2], add_generation_prompt=True)
    assert g == TEXTS[:10] + ['<助手>'] and (gr[-1], gp[-1]) == ('assistant', 'header')
    assert len(render(MESSAGES[:2])[0]) == 10
    with pytest.raises(ValueError, match='unknown role tool'):
        render([{'role': 'tool', 'content': 'x'}])


def test_only_the_assistant_content_and_its_eot_are_labelled():
    tokens, roles, parts = render(MESSAGES)
    vocab = make_vocab(tokens)
    ids = [vocab[t] for t in tokens]
    labels = build_labels(ids, roles, parts)
    kept = [i for i, y in enumerate(labels) if y != IGNORE]
    assert kept == [11, 12, 13, 20, 21, 22]
    assert [tokens[i] for i in kept] == ['巴黎', '。', '<eot>', '柏林', '。', '<eot>']
    assert all(labels[i] == ids[i] for i in kept)
    # 图里的读数：6 个有标签（26%），17 个是 -100
    assert (len(kept), f'{round(100 * len(kept) / len(tokens))}%', labels.count(IGNORE)) == (6, '26%', 17)
    # 助手的头（第 10、19 个）不算
    assert labels[10] == IGNORE and labels[19] == IGNORE
    # train_roles 也是参数
    assert sum(y != IGNORE for y in build_labels(ids, roles, parts, ('assistant', 'user'))) == 6 + 8
    assert [i for i, y in enumerate(build_labels(ids, roles, parts, ('system',))) if y != IGNORE] == [2, 3, 4]
    with pytest.raises(ValueError, match='same length'):
        build_labels(ids[:-1], roles, parts)


def test_pack_is_next_fit_in_order_and_resets_the_positions():
    samples = [([10 * k + j for j in range(n)], [10 * k + j for j in range(n)]) for k, n in enumerate(FIG_LENGTHS)]
    rows = pack(samples, FIG_MAX_LEN)
    assert [r['lengths'] for r in rows] == [[5, 3], [6, 2]]
    # 图里的读数：各补到 8 是 32 格、16 格 padding；打包 2 行，没有 padding
    assert (len(FIG_LENGTHS) * FIG_MAX_LEN, len(FIG_LENGTHS) * FIG_MAX_LEN - sum(FIG_LENGTHS)) == (32, 16)
    assert (len(rows), len(rows) * FIG_MAX_LEN - sum(FIG_LENGTHS)) == (2, 0)
    assert rows[0]['position_ids'] == [0, 1, 2, 3, 4, 0, 1, 2]
    assert rows[1]['position_ids'] == [0, 1, 2, 3, 4, 5, 0, 1]
    assert rows[0]['input_ids'] == [0, 1, 2, 3, 4, 10, 11, 12]
    # 每条样本的第一个标签换成 IGNORE，其余照抄
    assert rows[0]['labels'] == [IGNORE, 1, 2, 3, 4, IGNORE, 11, 12]
    one = lambda n: ([0] * n, [0] * n)
    assert [r['lengths'] for r in pack([one(5), one(4)], 8)] == [[5], [4]]
    assert [r['lengths'] for r in pack([one(5), one(4), one(3)], 8)] == [[5], [4, 3]]
    # 按顺序装，不回头：第 3 条放得进第 1 行也不回去
    assert [r['lengths'] for r in pack([one(5), one(6), one(3)], 8)] == [[5], [6], [3]]
    assert [r['lengths'] for r in pack([one(8)], 8)] == [[8]]
    assert [r['lengths'] for r in pack([one(1)], 1)] == [[1]]
    with pytest.raises(ValueError, match='a sample of 9 tokens does not fit in max_len 8'):
        pack([one(9)], 8)
    for bad in (0, 2.5, float('nan'), float('inf'), True):
        with pytest.raises(ValueError, match='must be a positive integer'):
            pack([one(1)], bad)
    for bad in ([], [1, 2]):
        with pytest.raises(ValueError, match='one label per token'):
            pack([([1], bad) if bad else ([], [])], 8)


def test_the_block_causal_mask_keeps_each_sample_to_itself():
    m = block_causal_mask([5, 3])
    full = torch.ones(8, 8, dtype=torch.bool).tril()
    # 图里的读数：21 格能看，普通的因果掩码多放 15 格跨样本的
    assert (int(m.sum()), int((full & ~m).sum())) == (21, 15)
    assert bool(m[4, 0]) and not bool(m[5, 4]) and bool(m[5, 5]) and bool(m[7, 5]) and not bool(m[2, 3])
    assert int(block_causal_mask([2, 2, 2]).sum()) == 9
    assert torch.equal(block_causal_mask([4]), torch.ones(4, 4, dtype=torch.bool).tril())
    assert torch.equal(block_causal_mask([1]), torch.ones(1, 1, dtype=torch.bool))
    for bad in ([], [0], [2, 1.5], [True]):
        with pytest.raises(ValueError, match='must be positive integers'):
            block_causal_mask(bad)


def test_a_packed_row_gives_every_token_the_same_output_as_its_sample_alone():
    m = model()
    a, b = [1, 5, 2, 7, 3], [4, 9, 6]
    row = pack([(a, a), (b, b)], 8)[0]
    out = packed(m, row)
    assert torch.allclose(out[:5], alone(m, a), **CLOSE)
    assert torch.allclose(out[5:], alone(m, b), **CLOSE)
    # 普通的因果掩码让 b 看到了 a；位置不重置让 b 的位置嵌入变了：两种都和单独算的不一样
    assert not torch.allclose(packed(m, row, torch.ones(8, 8, dtype=torch.bool).tril())[5:], alone(m, b), **CLOSE)
    shifted = dict(row, position_ids=list(range(8)))
    assert not torch.allclose(packed(m, shifted)[5:], alone(m, b), **CLOSE)


def test_the_loss_of_a_packed_row_has_no_term_across_the_boundary():
    m = model()
    a, b = [1, 5, 2, 7, 3], [4, 9, 6]
    row = pack([(a, a), (b, b)], 8)[0]
    nll, keep = token_nll(packed(m, row), torch.tensor(row['labels']))
    na, ka = token_nll(alone(m, a), torch.tensor(a))
    nb, kb = token_nll(alone(m, b), torch.tensor(b))
    # 预训练式的标签（每个 token 都算）：a 有 4 个预测、b 有 2 个，打包以后也是 6 个，b 的第一个 token 不算
    assert (int(keep.sum()), int(ka.sum()), int(kb.sum())) == (6, 4, 2)
    assert torch.allclose(nll.sum(), na.sum() + nb.sum(), **CLOSE)
    parts = per_sample(nll, keep, row['lengths'])
    for mode in ('token', 'sample'):
        assert torch.allclose(sft_loss(parts, mode), sft_loss([(na, ka), (nb, kb)], mode), **CLOSE)
    # 和 PyTorch 自己跳过 -100 的平均一样（打包的一行的标签里有 -100）
    ref = torch.nn.functional.cross_entropy(packed(m, row)[:-1], torch.tensor(row['labels'][1:]), ignore_index=IGNORE)
    assert IGNORE in row['labels'][1:] and torch.allclose(sft_loss([(nll, keep)]), ref, **CLOSE)


def test_token_and_sample_averages_weigh_long_and_short_samples_differently():
    one = torch.tensor([True])
    parts = [(torch.tensor([1.0, 1.0, 1.0]), torch.tensor([True, True, True])), (torch.tensor([4.0]), one)]
    # 按 token：(1 + 1 + 1 + 4) / 4；按样本：(1 + 4) / 2
    assert float(sft_loss(parts, 'token')) == 1.75
    assert float(sft_loss(parts, 'sample')) == 2.5
    with pytest.raises(ValueError, match='unknown reduction'):
        sft_loss(parts, 'mean')
    with pytest.raises(ValueError, match='a sample has no labelled token'):
        sft_loss(parts + [(torch.tensor([0.0]), torch.tensor([False]))], 'sample')
    with pytest.raises(ValueError, match='no samples'):
        sft_loss([], 'sample')
    with pytest.raises(ValueError, match='no labelled token'):
        sft_loss([(torch.tensor([0.0]), torch.tensor([False]))], 'token')


def test_gradient_accumulation_divides_by_the_tokens_of_the_whole_step():
    one = torch.tensor([True])
    mb1 = [(torch.tensor([1.0, 1.0, 1.0]), torch.tensor([True, True, True]))]
    mb2 = [(torch.tensor([4.0]), one)]
    losses = accumulate([mb1, mb2])
    assert [float(x) for x in losses] == [0.75, 1.0]
    assert float(sum(losses)) == float(sft_loss(mb1 + mb2, 'token')) == 1.75
    # 每个 micro-batch 各自平均再平均是 (1 + 4) / 2，不对
    assert float((sft_loss(mb1) + sft_loss(mb2)) / 2) == 2.5
    with pytest.raises(ValueError, match='no labelled token'):
        accumulate([[(torch.tensor([0.0]), torch.tensor([False]))]])
    # 在小模型上：两个 micro-batch 分别反传、梯度累加，等于整批一起反传
    m = model()
    samples = [[1, 5, 2, 7, 3], [4, 9], [6, 8, 2, 1]]
    parts = lambda ss: [token_nll(alone(m, s), torch.tensor(s)) for s in ss]
    m.zero_grad()
    sft_loss(parts(samples), 'token').backward()
    full = [p.grad.clone() for p in m.parameters()]
    m.zero_grad()
    for loss in accumulate([parts(samples[:1]), parts(samples[1:])]):
        loss.backward()
    assert all(torch.allclose(p.grad, g, **CLOSE) for p, g in zip(m.parameters(), full))
