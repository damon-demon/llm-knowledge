"""QLoRA（qlora 的手撕）：NF4 的 16 个值、分块量化和反量化、双重量化以后每个权重摊到的比特数，以及全量微调、LoRA、QLoRA 只算模型状态的显存。
NumPy；NF4 的分位数用标准库的 statistics.NormalDist。图的三个模型、样本和 figure_readouts 在同一个文件里，TypeScript 孪生是 src/lib/qlora-nf4.ts。
"""
from statistics import NormalDist

import numpy as np

from lora_layer import BYTES_FROZEN, BYTES_TRAIN, MODULES, linear_params, trainable
from mulberry32 import mulberry32
from params_flops import count_params

# bitsandbytes 写死的 NF4 表，也是 QLoRA 论文附录 E 的表（由 create_normal_map(offset=0.9677083) 生成，float32）
NF4_TABLE = np.array([
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
])
DQ_BLOCK = 256  # 双重量化时第二层的块大小
# 图的三个模型（和 params-flops 那一页的写法一样）；Llama 3 70B 的形状见 2407.21783 v3 表 3，词表和 8B 一样按 128256 算
LLAMA32_1B = dict(d=2048, layers=16, vocab=128256, heads=32, kv_heads=8, head_dim=64, d_ff=8192, gated=True, norm='rms', tied=True)
LLAMA3_8B = dict(d=4096, layers=32, vocab=128256, heads=32, kv_heads=8, head_dim=128, d_ff=14336, gated=True, norm='rms', tied=False)
LLAMA3_70B = dict(d=8192, layers=80, vocab=128256, heads=64, kv_heads=8, head_dim=128, d_ff=28672, gated=True, norm='rms', tied=False)
MODELS = (LLAMA32_1B, LLAMA3_8B, LLAMA3_70B)
RANKS = (8, 16, 32, 64, 128, 256)
BLOCKS = (32, 64, 128, 256)
N_SAMPLES, SEED = 4096, 1


def _check_block(block):
    if isinstance(block, bool) or not isinstance(block, int) or block < 1:
        raise ValueError(f'block size {block} must be a positive integer')


# @region:main
def nf4_levels(offset=0.9677083):
    # @step:1 NF4 的 16 个值，在 [0.5, offset] 里等间隔取概率，求标准正态的分位数；正的 8 个、负的 7 个，加上 0，再除以最大的那个
    ppf = NormalDist().inv_cdf
    pos = [ppf(p) for p in np.linspace(offset, 0.5, 9)[:-1]]
    neg = [-ppf(p) for p in np.linspace(offset, 0.5, 8)[:-1]]
    # ⚠️ 正的一边多一个值：16 个值用满 4 bit，又有一个精确的 0
    v = np.sort(np.array(pos + [0.0] + neg))
    return v / v.max()  # @hl:nf4


def int4_levels():
    # @step:2 对照用的对称 INT4，absmax 映到 7，格点是 −7 到 7 乘上 absmax/7，只用 15 个值
    return np.arange(-7, 8) / 7  # @hl:int4


def quantize_blockwise(w, levels, block=64):
    # @step:3 每 block 个权重一块，除以块里绝对值最大的数（absmax），落进 [−1, 1]，再存最近的格点的下标
    _check_block(block)
    blocks = w.reshape(-1, block)
    absmax = np.abs(blocks).max(axis=1)
    v = blocks / absmax[:, None]
    # 💡 argmin 在距离相等时取下标小的那个；absmax 本身落在 ±1 上，反量化以后一点不差
    codes = np.abs(v[:, :, None] - levels).argmin(axis=2)
    return codes.astype(np.uint8), absmax


def dequantize_blockwise(codes, absmax, levels):
    # @step:4 反量化是查表，再乘回这一块的 absmax
    return (levels[codes] * absmax[:, None]).ravel()


def const_bits(block, dq):
    # @step:5 每个权重摊到的量化常数，一块一个 FP32 的 absmax 时是 32/block bit
    _check_block(block)
    if not dq:
        return 32 / block
    # ⚠️ 双重量化：absmax 每 256 个一块存成 8 bit，每 256 个再有一个 FP32 的常数
    return 8 / block + 32 / (block * DQ_BLOCK)  # @hl:bits


def memory(cfg, r, block, dq):
    # @step:6 只算模型状态（不含激活），全量微调每个参数 16 字节；LoRA 冻结的参数 2 字节；QLoRA 的线性层是 4 bit 加常数，其余留在 BF16
    total, lin = count_params(cfg), linear_params(cfg)
    n_lora = trainable(cfg, (True,) * len(MODULES), r)
    full = BYTES_TRAIN * total
    lora = BYTES_FROZEN * total + BYTES_TRAIN * n_lora
    weights = (4 + const_bits(block, dq)) * lin / 8
    qlora = weights + BYTES_FROZEN * (total - lin) + BYTES_TRAIN * n_lora  # @hl:mem
    return full, lora, qlora
# @endregion


def samples(n=N_SAMPLES, seed=SEED):
    """n 个近似标准正态的数：12 个 mulberry32 均匀数之和减 6，和 qlSamples 逐位相同"""
    rnd = mulberry32(seed)
    out = []
    for _ in range(n):
        s = 0.0
        for _ in range(12):
            s += rnd()
        out.append(s - 6)
    return np.array(out)


def block_mse(x, levels, block):
    """分块量化再反量化，返回均方误差；没有数时没有定义，报错（和 qlBlockMse 一样）"""
    _check_block(block)  # 先查块大小：block = 0 时下面的 % 是 ZeroDivisionError
    if x.size == 0:
        raise ValueError('no samples')
    if x.size % block:
        raise ValueError(f'{x.size} samples do not split into blocks of {block}')
    codes, absmax = quantize_blockwise(x, levels, block)
    return float(np.mean((x - dequantize_blockwise(codes, absmax, levels)) ** 2))


def figure_readouts(cfg, r, block, dq):
    """图的读数，和 qlReadouts 的字符串一样：显存 GB 一位小数，比特数三位小数，均方误差乘 10³ 后两位小数"""
    full, lora, qlora = memory(cfg, r, block, dq)
    cb = const_bits(block, dq)
    x = samples()
    return {
        'full': f'{full / 1e9:.1f} GB',
        'lora': f'{lora / 1e9:.1f} GB',
        'qlora': f'{qlora / 1e9:.1f} GB',
        'bits': f'{4 + cb:.3f}',
        'consts': f'{cb:.3f}',
        'nf4': f'{block_mse(x, NF4_TABLE, block) * 1e3:.2f} × 10⁻³',
        'int4': f'{block_mse(x, int4_levels(), block) * 1e3:.2f} × 10⁻³',
    }
