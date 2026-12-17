"""激活量化：SmoothQuant 的平滑因子、INT8 对称量化，FP8 E4M3、MXFP4、NVFP4 的模拟量化（量化再还原），KIVI 的 KV cache 量化。CPU 上的 PyTorch。"""

import torch

E4M3_MAX = 448.0
# FP4 E2M1 能表示的非负值，下标就是去掉符号位的编码；相邻两个值的中点
E2M1_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64)
E2M1_MID = (E2M1_GRID[1:] + E2M1_GRID[:-1]) / 2


# @region:main
def smooth_quant_scales(x_absmax, w_absmax, alpha=0.5):
    # x_absmax[j]：校准集上激活第 j 列的最大绝对值；w_absmax[j]：权重第 j 行的最大绝对值
    # @step:1 SmoothQuant：X 的第 j 列除以 s_j、W 的第 j 行乘 s_j，XW 不变；α = 0.5 时这个通道两边的最大值相同
    return x_absmax ** alpha / w_absmax ** (1 - alpha)


def quant_int8(x, dim=-1):
    # @step:2 INT8 对称量化：dim=-1 时每个 token（每行）一个 scale，dim=0 时每列一个
    scale = x.abs().amax(dim=dim, keepdim=True) / 127  # @hl:scale
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))  # 全是 0 时 scale 取 1
    return torch.clamp(torch.round(x / scale), -127, 127) * scale  # @hl:int8


def fake_quant_fp8(x, scale=None):
    # @step:3 FP8 E4M3：默认整个张量一个 scale，把最大的值放到 448；转成 float8_e4m3fn 再转回来
    if scale is None:
        scale = x.abs().max() / E4M3_MAX  # @hl:scale
    # ⚠️ float8_e4m3fn 没有无穷：不截断时 2.12 把超过 464 的数转成 NaN，2.15 自己截到 ±448；先截断，不依赖版本
    q = torch.clamp(x / scale, -E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)  # @hl:e4m3
    return q.to(x.dtype) * scale


def e2m1(v):
    # @step:4 FP4 E2M1 只有 8 个非负值：就近舍入，恰在两个值中间取编码为偶数的那个，超过 6 截到 6
    a = v.abs().clamp(max=6.0)
    mid = E2M1_MID.to(v.dtype)
    i = torch.searchsorted(mid, a)  # 比 a 小的中点个数
    tie = (i < 7) & (a == mid[i.clamp(max=6)])
    i = i + (tie & (i % 2 == 1)).long()  # @hl:e2m1
    return torch.sign(v) * E2M1_GRID.to(v.dtype)[i]


def fake_quant_mx(x, block=32):
    # @step:5 MXFP4：每 block 个值一个 E8M0（2 的幂）的 scale 2^(⌊log2 amax⌋ − 2)，2 是 E2M1 最大值 6 的指数
    xb = x.reshape(-1, block)
    amax = xb.abs().amax(dim=1, keepdim=True)
    scale = torch.exp2(torch.floor(torch.log2(amax)) - 2)  # @hl:scale
    # 💡 OCP MX 没有强制 scale 怎么取，这是 §6.3 建议的做法；缩放后落在 6 和 8 之间的值截到 6，有的实现把 scale 往上取
    return (e2m1(xb / scale) * scale).reshape(x.shape)


def fake_quant_nvfp4(x, block=16):
    # @step:6 NVFP4：整个张量一个 FP32 的 s_enc = 6·448 / amax，让每块的 scale 落进 E4M3 的范围
    s_enc = 6 * E4M3_MAX / x.abs().max()
    xb = x.reshape(-1, block)
    # 每 block 个值一个 E4M3 的 scale：amax_b / 6 乘 s_enc，就近舍入成 E4M3
    amax_b = xb.abs().amax(dim=1, keepdim=True)
    s_b = (amax_b / 6 * s_enc).to(torch.float8_e4m3fn).to(x.dtype)  # @hl:scale
    return (e2m1(xb * s_enc / s_b) * s_b / s_enc).reshape(x.shape)


def avg_bits(elem_bits, scale_bits, block):
    # @step:7 平均每个值的比特数：MXFP4 是 4 + 8/32 = 4.25，NVFP4 是 4 + 8/16 = 4.5（另有整个张量一个 FP32）
    return elem_bits + scale_bits / block  # @hl:bits


def quant_asym(x, bits, dim):
    # 非对称量化：沿 dim 取最小、最大值，中间等分成 2^bits − 1 格
    lo = x.amin(dim=dim, keepdim=True)
    scale = (x.amax(dim=dim, keepdim=True) - lo) / (2 ** bits - 1)
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))  # 全是同一个值时 scale 取 1
    return torch.round((x - lo) / scale) * scale + lo


def kivi_quant(k, v, bits=2, group=32):
    # @step:8 KIVI：K 按通道量化（每个通道里每 group 个 token 一组），V 按 token 量化；k、v 的形状是（token 数，维度）
    T, d = k.shape
    k_hat = quant_asym(k.reshape(T // group, group, d), bits, dim=1).reshape(T, d)
    v_hat = quant_asym(v, bits, dim=-1)
    return k_hat, v_hat
# @endregion
