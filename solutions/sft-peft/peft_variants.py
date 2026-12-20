"""PEFT 变体（peft-variants 的手撕，可选）：rsLoRA 的缩放、DoRA 的幅度加方向和合并，以及 Llama 3 8B 上几种做法的可训练参数。
CPU 上的 PyTorch，测试里用 float64。LoRA 本身、Llama 3 8B 的形状和参数总数在同目录的 lora_layer.py 里。
"""
import copy
import math

import torch
import torch.nn as nn

from lora_layer import LLAMA3_8B, MODULES, _check_rank, shapes, total_params, trainable

ALL = (True,) * len(MODULES)
QV = (True, False, True, False, False, False, False)


def _check_count(name, n):
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f'{name} = {n} must be a positive integer')


# @region:main
def lora_scale(alpha, r, rank_stabilized=False):
    # @step:1 LoRA 的更新乘 α/r；rsLoRA 改成 α/√r，r 变大时更新不会跟着变小
    _check_rank(r)
    return alpha / math.sqrt(r) if rank_stabilized else alpha / r


class DoRALinear(nn.Module):
    # @step:2 冻结 W0（nn.Linear 的 weight 存成 d_out × d_in），旁边加 LoRA 的 B、A，再加一个可训练的幅度 m
    def __init__(self, base, r, alpha, rank_stabilized=False):
        super().__init__()
        self.base = base.requires_grad_(False)
        d_out, d_in = base.weight.shape
        self.scaling = lora_scale(alpha, r, rank_stabilized)
        self.A = nn.Parameter(torch.empty(r, d_in, dtype=base.weight.dtype))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(d_out, r, dtype=base.weight.dtype))
        # ⚠️ 论文写的是按列求范数；官方代码对 d_out × d_in 的 weight 按行（dim=1）求，每个输出一个，m 有 d_out 个
        self.m = nn.Parameter(base.weight.detach().norm(dim=1))

    def weight(self):
        # @step:3 方向是 W0 + scaling · BA，每一行除以自己的范数，再乘上这一行的幅度
        v = self.base.weight + self.scaling * (self.B @ self.A)
        # 💡 论文 §4.3 把范数当常数、不让梯度从它流过，省下反向的显存；m 的梯度不变
        norm = v.norm(dim=1, keepdim=True).detach()
        return self.m[:, None] * v / norm

    def forward(self, x):
        # @step:4 前向，用合成的权重乘，bias 照旧；开始时 B = 0，m 正好是 W0 每行的范数，输出和原模型一样
        return nn.functional.linear(x, self.weight(), self.base.bias)

    def merge(self):
        # @step:5 合并，把合成的权重写回一个普通的 nn.Linear，推理时和原模型一样大、一样快
        out = copy.deepcopy(self.base)
        with torch.no_grad():
            out.weight.copy_(self.weight())
        return out


def dora_extra(cfg, on):
    # @step:6 DoRA 比同样的 LoRA 多的参数，每个加了 DoRA 的矩阵多 d_out 个幅度
    return cfg['layers'] * sum(d_out for (_, _, d_out), o in zip(shapes(cfg), on) if o)
# @endregion


def vera_params(cfg, on, r):
    """VeRA：A、B 冻结、各层共享，每个加了 VeRA 的矩阵只训两个向量，β 有 d_out 个、δ 有 r 个"""
    _check_rank(r)
    return cfg['layers'] * sum(d_out + r for (_, _, d_out), o in zip(shapes(cfg), on) if o)


def adapter_params(cfg, k):
    """Houlsby 的 adapter：每层两个瓶颈，d → k → d，带偏置是 2kd + d + k 个；不算一起训的 LayerNorm"""
    _check_count('bottleneck k', k)
    d = cfg['d']
    return cfg['layers'] * 2 * (2 * k * d + d + k)


def prefix_params(cfg, n):
    """prefix tuning：每层 n 个位置各一个键和一个值；GQA 时按 peft 库的做法，宽度是 kv_heads · head_dim。不算训练时的 MLP"""
    _check_count('prefix length n', n)
    return n * cfg['layers'] * 2 * cfg['kv_heads'] * cfg['head_dim']


def prompt_params(cfg, n):
    """prompt tuning：只在输入的嵌入前面加 n 个可训练的向量，每个 d 维"""
    _check_count('prompt length n', n)
    return n * cfg['d']


def ia3_params(cfg):
    """(IA)³ 按 peft 库对 llama 的默认：k_proj、v_proj 的输出各乘一个向量，down_proj 的输入乘一个 d_ff 维的向量"""
    kv = cfg['kv_heads'] * cfg['head_dim']
    return cfg['layers'] * (kv + kv + cfg['d_ff'])


def share(n, cfg=LLAMA3_8B):
    """占 cfg（默认 Llama 3 8B）全部参数的百分比，两位有效数字；'#' 留住末尾的 0（0.0040%），15 这样的两位整数去掉 '#' 留下的小数点"""
    return f'{100 * n / total_params(cfg):#.2g}'.rstrip('.') + '%'


def compare_counts(cfg=LLAMA3_8B):
    """本页 Compare 的「可训练参数占比」一列（占比由 share 算）：LoRA、DoRA 是 7 个线性层都加 r = 16；VeRA 加在 q_proj、v_proj 上，r = 256；
    adapter 的瓶颈是 64；prefix tuning 10 个位置，prompt tuning 100 个 token"""
    lora = trainable(cfg, ALL, 16)
    return {
        'LoRA': lora,
        'DoRA': lora + dora_extra(cfg, ALL),
        'VeRA': vera_params(cfg, QV, 256),
        'adapter': adapter_params(cfg, 64),
        'prefix': prefix_params(cfg, 10),
        'prompt': prompt_params(cfg, 100),
        'IA3': ia3_params(cfg),
    }
