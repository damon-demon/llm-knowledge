"""对话模板、loss mask 和 packing（chat-template 那一页的手撕）。

示意的模板，不是哪个模型的：开头一个 <bos>，每条消息是「角色头 + 内容 + <eot>」，内容按空格切成 token。
和 src/lib/chat-template.ts 的 ctRender、ctLabelled、ctPack、ctBlockMask、ctPositions 一一对应。
CPU 上的 PyTorch；测试里的小模型用 float64。
"""
import torch

IGNORE = -100  # PyTorch 的 cross_entropy 默认跳过的标签（ignore_index）
BOS, EOT = '<bos>', '<eot>'
HEADER = {'system': '<系统>', 'user': '<用户>', 'assistant': '<助手>'}


# @region:main
def render(messages, add_generation_prompt=False):
    # @step:1 开头一个 <bos>，每条消息渲染成角色头、内容和 <eot>，每个 token 记下角色和它是模板的哪一部分
    tokens, roles, parts = [], [], []

    def add(token, role, part):
        tokens.append(token)
        roles.append(role)
        parts.append(part)

    add(BOS, None, 'bos')
    for m in messages:
        if m['role'] not in HEADER:
            raise ValueError(f"unknown role {m['role']}")
        add(HEADER[m['role']], m['role'], 'header')  # @hl:header
        for t in m['content'].split():
            add(t, m['role'], 'content')
        add(EOT, m['role'], 'eot')  # @hl:eot
    if add_generation_prompt:
        # 💡 推理时在末尾补上助手的头，模型从这里接着写；训练时不补
        add(HEADER['assistant'], 'assistant', 'header')
    return tokens, roles, parts


def build_labels(ids, roles, parts, train_roles=('assistant',)):
    # @step:2 标签和 token 对齐，要训的角色的内容和 <eot> 是 token 自己，其余是 IGNORE
    if not len(ids) == len(roles) == len(parts):
        raise ValueError('ids, roles and parts must have the same length')
    # ⚠️ 角色头不算：推理时助手的头由模板补上，不用模型写
    return [i if r in train_roles and p != 'header' else IGNORE  # @hl:label
            for i, r, p in zip(ids, roles, parts)]


def pack(samples, max_len):
    # @step:3 按顺序把 (ids, labels) 装进长 max_len 的行，放不下就开新的一行，不拆样本；位置编号每条样本从 0 重来
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len < 1:
        raise ValueError(f'max_len {max_len} must be a positive integer')
    rows, cur, used = [], [], 0
    for ids, labels in samples:
        n = len(ids)
        if n == 0 or len(labels) != n:
            raise ValueError('a sample needs tokens and one label per token')
        if n > max_len:
            raise ValueError(f'a sample of {n} tokens does not fit in max_len {max_len}')
        if used + n > max_len:
            rows.append(cur)
            cur, used = [], 0
        cur.append((ids, labels))
        used += n
    if cur:
        rows.append(cur)
    out = []
    for row in rows:
        input_ids, labels, position_ids, lengths = [], [], [], []
        for ids, lab in row:
            input_ids += ids
            # ⚠️ 每条样本的第一个 token 不当作上一条样本的预测目标
            labels += [IGNORE] + lab[1:]
            position_ids += list(range(len(ids)))  # @hl:pos
            lengths.append(len(ids))
        out.append({'input_ids': input_ids, 'labels': labels,
                    'position_ids': position_ids, 'lengths': lengths})
    return out


def block_causal_mask(lengths):
    # @step:4 块对角的因果掩码，mask[i, j] 为 True 表示第 i 个位置能看第 j 个，要同一条样本、而且 j 不在 i 后面
    bad = [n for n in lengths if isinstance(n, bool) or not isinstance(n, int) or n < 1]
    if not lengths or bad:
        raise ValueError(f'lengths {lengths} must be positive integers')
    doc = torch.cat([torch.full((n,), d) for d, n in enumerate(lengths)])
    i = torch.arange(len(doc))
    return (doc[:, None] == doc[None, :]) & (i[None, :] <= i[:, None])  # @hl:mask


def token_nll(logits, labels):
    # @step:5 每个位置的负对数概率；logits 是 (T, V)，labels 和输入对齐，第 t 个位置的输出预测第 t + 1 个标签
    y = labels[1:]
    keep = y != IGNORE
    logp = logits[:-1].log_softmax(-1)
    nll = -logp.gather(-1, y.clamp_min(0)[:, None])[:, 0]
    return nll * keep, keep


def sft_loss(parts, reduction='token'):
    # @step:6 两种平均，token 是有标签的 token 一起平均，sample 是每条样本先平均、再对样本平均；parts 是每条样本的 (nll, keep)
    if reduction == 'token':
        total = sum(k.sum() for _, k in parts)
        if total == 0:
            raise ValueError('no labelled token')
        return sum(n.sum() for n, _ in parts) / total
    if reduction == 'sample':
        if not parts:
            raise ValueError('no samples')
        if any(k.sum() == 0 for _, k in parts):
            raise ValueError('a sample has no labelled token')
        return sum(n.sum() / k.sum() for n, k in parts) / len(parts)
    raise ValueError(f'unknown reduction {reduction}')


def accumulate(micro_batches):
    # @step:7 梯度累积时每个 micro-batch 的 nll 之和除以整个 step 里有标签的 token 总数，几个损失加起来等于整批一起算
    total = sum(k.sum() for mb in micro_batches for _, k in mb)
    if total == 0:
        raise ValueError('no labelled token')
    # ⚠️ 每个 micro-batch 各自平均再平均，micro-batch 的 token 数不一样时就和整批一起算不同
    return [sum(n.sum() for n, _ in mb) / total for mb in micro_batches]
# @endregion


def per_sample(nll, keep, lengths):
    """打包的一行算出的 (nll, keep) 按样本拆开：第 t 个位置预测的是第 t + 1 个 token，按它属于哪条样本分。"""
    doc = torch.cat([torch.full((n,), d) for d, n in enumerate(lengths)])[1:]
    return [(nll[doc == d], keep[doc == d]) for d in range(len(lengths))]


def make_vocab(*token_lists):
    """玩具的词表：出现过的 token 排好序编号。"""
    return {t: i for i, t in enumerate(sorted({t for ts in token_lists for t in ts}))}


MESSAGES = [
    {'role': 'system', 'content': '简短 回答'},
    {'role': 'user', 'content': '法国 首都 ？'},
    {'role': 'assistant', 'content': '巴黎 。'},
    {'role': 'user', 'content': '德国 呢 ？'},
    {'role': 'assistant', 'content': '柏林 。'},
]
FIG_LENGTHS, FIG_MAX_LEN = [5, 3, 6, 2], 8
