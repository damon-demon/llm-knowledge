"""LoRA（lora 的手撕）：冻结的 nn.Linear 旁边加秩 r 的 B 和 A，前向、合并回权重、数参数，以及只算模型状态的显存和每个 token 的训练 FLOPs。
CPU 上的 PyTorch，测试里用 float64。Llama 3 8B 的形状和 figure_readouts 是本页图的数据，TypeScript 孪生是 src/lib/lora-budget.ts。
"""
import copy
import math

import torch
import torch.nn as nn

MODULES = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')
# Llama 3 8B 的配置（Hugging Face 上的 config.json），和 params-flops 那一页一样
LLAMA3_8B = dict(d=4096, layers=32, vocab=128256, heads=32, kv_heads=8, head_dim=128, d_ff=14336)
BYTES_TRAIN = 16  # 混合精度 Adam：BF16 的权重和梯度各 2 字节，FP32 的主参数和 Adam 的两个矩各 4 字节
BYTES_FROZEN = 2  # 冻结的权重只存一份 BF16
RANKS = (1, 2, 4, 8, 16, 32, 64, 128, 256)  # 图的秩 r
ON_INIT = (True, False, True, False, False, False, False)  # 图的初值：q_proj 和 v_proj


def _check_rank(r):
    if isinstance(r, bool) or not isinstance(r, int) or r < 1:
        raise ValueError(f'rank r = {r} must be a positive integer')


# @region:main
class LoRALinear(nn.Module):
    # @step:1 冻结原来的 nn.Linear（weight 存成 d_out × d_in），旁边加 B（d_out × r）和 A（r × d_in）
    def __init__(self, base, r, alpha):
        super().__init__()
        _check_rank(r)
        self.base = base.requires_grad_(False)
        d_out, d_in = base.weight.shape
        self.A = nn.Parameter(torch.empty(r, d_in, dtype=base.weight.dtype))
        # 💡 A 像 nn.Linear 的 weight 一样用 Kaiming 均匀初始化（loralib 和 peft v0.22.0 都这样；论文写的是高斯）
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        # ⚠️ B 是 0、A 随机，开始时 BA = 0，输出和原模型一样；两个都是 0 的话梯度也都是 0，永远学不动
        self.B = nn.Parameter(torch.zeros(d_out, r, dtype=base.weight.dtype))
        self.scaling = alpha / r

    def forward(self, x):
        # @step:2 前向 h = W0 x + (α/r) B A x，先乘 A 降到 r 维，不拼出 d_out × d_in 的 BA
        # ⚠️ 缩放是 α/r，不是 α，也不是 r/α
        return self.base(x) + self.scaling * (x @ self.A.T @ self.B.T)

    def merge(self):
        # @step:3 合并成 W = W0 + (α/r) B A，得到和原来一样大的 nn.Linear，推理不多一次乘法
        out = copy.deepcopy(self.base)
        with torch.no_grad():
            # ⚠️ B @ A 才是 d_out × d_in，和 weight 一样；A.T @ B.T 是它的转置
            out.weight += self.scaling * (self.B @ self.A)
        return out


def lora_params(d_in, d_out, r):
    # @step:4 参数个数，B 有 d_out·r 个，A 有 r·d_in 个；GQA 的 k_proj、v_proj 输出只有 kv_heads·head_dim 维
    _check_rank(r)
    return r * (d_in + d_out)  # @hl:params


def memory(total, trainable):
    # @step:5 显存只算模型状态、不含激活，全量微调每个参数 16 字节；LoRA 冻结的权重每个 2 字节，A 和 B 每个参数 16 字节
    full = BYTES_TRAIN * total
    # ⚠️ 冻结的权重没有梯度、主参数和 Adam 的两个矩，按 16 字节算就把 LoRA 省下的全算回去了
    lora = BYTES_FROZEN * total + BYTES_TRAIN * trainable  # @hl:mem
    return full, lora


def flops_ratio(n_mm, trainable):
    # @step:6 只算矩阵乘时每个 token 的训练 FLOPs，全量微调是 6·N_mm；冻结的权重不求权重梯度，只剩 4·N_mm，A 和 B 自己是 6 倍
    return (4 * n_mm + 6 * trainable) / (6 * n_mm)  # @hl:flops
# @endregion


def shapes(cfg):
    """一层 7 个线性层的 (名字, d_in, d_out)：Q、O 是 heads·head_dim 宽，K、V 只有 kv_heads·head_dim（GQA）。没写 gated 的字典按门控算"""
    if not cfg.get('gated', True):
        raise ValueError('shapes expects a gated (SwiGLU) FFN with gate, up and down projections')
    d, q, kv, ff = cfg['d'], cfg['heads'] * cfg['head_dim'], cfg['kv_heads'] * cfg['head_dim'], cfg['d_ff']
    dims = [(d, q), (d, kv), (d, kv), (q, d), (d, ff), (d, ff), (ff, d)]
    return [(name, d_in, d_out) for name, (d_in, d_out) in zip(MODULES, dims)]


def trainable(cfg, on, r):
    """7 个开关（按 MODULES 的顺序），每层打开的矩阵都加秩 r 的 LoRA，乘上层数"""
    if len(on) != len(MODULES):
        raise ValueError(f'expected {len(MODULES)} switches, got {len(on)}')
    return cfg['layers'] * sum(lora_params(d_in, d_out, r) for (_, d_in, d_out), o in zip(shapes(cfg), on) if o)


def linear_params(cfg):
    return cfg['layers'] * sum(d_in * d_out for _, d_in, d_out in shapes(cfg))


def total_params(cfg):
    """嵌入、各层 7 个线性层和两个 RMSNorm、最后的 norm、输出矩阵；tied=True 时输出矩阵和嵌入共用一份，不再算"""
    d, V = cfg['d'], cfg['vocab']
    head = 0 if cfg.get('tied', False) else V * d
    return V * d + linear_params(cfg) + (2 * cfg['layers'] + 1) * d + head


def matmul_params(cfg):
    """参与矩阵乘的参数：各层的线性层加输出矩阵；输入嵌入是查表，不算"""
    return linear_params(cfg) + cfg['vocab'] * cfg['d']


def figure_readouts(on, r, cfg=LLAMA3_8B):
    """图的读数，和 lrReadouts 的字符串一样：占比两位有效数字，文件 MB、显存 GB 和 FLOPs 之比各一位小数"""
    n = trainable(cfg, on, r)
    total = total_params(cfg)
    full, lora = memory(total, n)
    return {
        'params': f'{n:,}',
        # '#' 留住末尾的 0（0.50%），和 toPrecision(2) 一样；15 这样的两位整数 '#' 会写成 '15.'，去掉小数点
        'share': '0%' if n == 0 else f'{100 * n / total:#.2g}'.rstrip('.') + '%',
        'file': f'{BYTES_FROZEN * n / 1e6:.1f} MB',
        'full': f'{full / 1e9:.1f} GB',
        'lora': f'{lora / 1e9:.1f} GB',
        'flops': f'{100 * flops_ratio(matmul_params(cfg), n):.1f}%',
    }
