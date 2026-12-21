"""RoPE 插值（rope-interpolation 的手撕）：PI、NTK-aware、YaRN 三种缩放以后的频率，YaRN 的温度和 dynamic 缩放（NumPy）。

图的 TypeScript 孪生是 src/lib/rope-scaling.ts，figure_readouts 和它的 rsReadouts 逐个对上。
"""
import math

import numpy as np

D, BASE, L_TRAIN = 128, 10000.0, 4096  # 图的设定：每个头 128 维（64 对）、base 10⁴、训练长度 4096
ALPHA, BETA = 1.0, 32.0  # YaRN 论文给 Llama 系列的斜坡两端（论文说要按模型调）
SCALES = (2, 4, 8, 16, 32)
METHODS = ('PI', 'NTK-aware', 'YaRN')


def _check_d(d):
    if not (isinstance(d, int) and d >= 2 and d % 2 == 0):
        raise ValueError(f'd must be a positive even integer, got {d}')


def _check_s(s):
    if not s >= 1:
        raise ValueError(f'the scale s must be at least 1, got {s}')


def _check_len(L):
    if not L > 0:
        raise ValueError(f'the training length L must be positive, got {L}')


# @region:main
def inv_freq(d, base):
    # @step:1 原来的频率，第 i 对是 θ_i = base^(−2i/d)
    _check_d(d)
    return base ** (-np.arange(0, d, 2) / d)


def pi_inv_freq(d, base, s):
    # @step:2 PI 把位置 m 换成 m/s，等于每一对的频率都除以 s
    _check_s(s)
    return inv_freq(d, base) / s  # @hl:pi


def ntk_inv_freq(d, base, s):
    # @step:3 NTK-aware 不动位置，把 base 换成 b·s^(d/(d−2))
    _check_s(s)
    _check_d(d)
    if d < 4:
        raise ValueError(f'NTK-aware needs d >= 4, got {d}')
    # 💡 这样第 0 对不动，最后一对 i = d/2 − 1 正好除以 s
    return inv_freq(d, base * s ** (d / (d - 2)))  # @hl:ntk


def yarn_ramp(r, alpha, beta):
    # @step:4 YaRN 的斜坡，r < α 时为 0，r > β 时为 1，中间按 r 线性
    if not alpha < beta:
        raise ValueError(f'YaRN needs alpha < beta, got {alpha} and {beta}')
    return np.clip((np.asarray(r, dtype=float) - alpha) / (beta - alpha), 0.0, 1.0)  # @hl:ramp


def yarn_inv_freq(d, base, s, L, alpha=ALPHA, beta=BETA):
    # @step:5 按 r_i = L/λ_i 分段，γ = 0 的对除以 s，γ = 1 的对不动
    _check_s(s)
    _check_len(L)
    theta = inv_freq(d, base)
    # ⚠️ r 是训练长度里转的圈数 L·θ/(2π)，不是波长
    r = L * theta / (2 * math.pi)
    g = yarn_ramp(r, alpha, beta)
    return (1 - g) * theta / s + g * theta  # @hl:yarn


def yarn_mscale(s):
    # @step:6 温度，q 和 k 各乘上 √(1/t) = 0.1 ln s + 1，logits 就乘上 1/t
    if not s > 0:
        raise ValueError(f'the scale s must be positive, got {s}')
    # ⚠️ 0.1 ln s + 1 是 √(1/t)，logits 乘的是它的平方；s ≤ 1 时不改
    return 1.0 if s <= 1 else 0.1 * math.log(s) + 1.0  # @hl:temp


def dynamic_scale(T, L):
    # @step:7 dynamic 缩放，按当前长度 T 取 s = max(1, T/L)
    _check_len(L)
    if not T >= 0:
        raise ValueError(f'the current length T must be >= 0, got {T}')
    # ⚠️ 不到训练长度时 s = 1，频率不改
    return max(1.0, T / L)
# @endregion


def dynamic_ntk_inv_freq(d, base, T, L):
    """dynamic NTK：每次按当前长度 T 重新取 s，再按 NTK-aware 改 base。"""
    return ntk_inv_freq(d, base, dynamic_scale(T, L))


def yarn_logits(q, k, s):
    """q: (T, d)，k: (T, d)。q、k 各乘上 √(1/t) 以后的 q·kᵀ/√d（RoPE 的旋转略去，它不改模长）。"""
    m = yarn_mscale(s)
    q, k = np.asarray(q, dtype=float), np.asarray(k, dtype=float)
    return (q * m) @ (k * m).T / math.sqrt(q.shape[-1])


def yarn_inv_freq_index_ramp(d, base, s, L, alpha=ALPHA, beta=BETA):
    """transformers v5.27.1 的 `_compute_yarn_parameters` 的写法：斜坡在对的下标上线性，两端取整（truncate 默认 True）。"""
    def dim_at(turns):
        return d * math.log(L / (turns * 2 * math.pi)) / (2 * math.log(base))

    low, high = max(math.floor(dim_at(beta)), 0), min(math.ceil(dim_at(alpha)), d - 1)
    g = 1 - np.clip((np.arange(d // 2) - low) / (high - low), 0.0, 1.0)
    theta = inv_freq(d, base)
    return (1 - g) * theta / s + g * theta


def figure_readouts(method, s_idx):
    """RopeScaleExplorer 的读数（d = 128、b = 10⁴、L = 4096）：和 src/lib/rope-scaling.ts 的 rsReadouts 一样，
    method 是方法的档位 0 到 2，s_idx 是「倍数 s」的档位 0 到 4（SCALES 里的第几个），档位不合法时报一样的错。"""
    if not (isinstance(s_idx, int) and 0 <= s_idx < len(SCALES)):
        raise ValueError(f'scale index {s_idx} out of range')
    s = SCALES[s_idx]
    if not (isinstance(method, int) and 0 <= method <= 2):
        raise ValueError(f'method {method} out of range')
    theta = inv_freq(D, BASE)
    new = (pi_inv_freq(D, BASE, s), ntk_inv_freq(D, BASE, s), yarn_inv_freq(D, BASE, s, L_TRAIN))[method]
    ratio = new / theta
    # full（正好是 1/s 的对）按 base 算出来可能差几个末位，所以比较留 1e-12；
    # keep（正好是 1 的对）在 NTK-aware 的 i = 0 和 YaRN 的 γ = 1 时本来就精确等于 1，留不留都一样
    keep = int(np.sum(np.abs(ratio - 1) < 1e-12))
    full = int(np.sum(np.abs(ratio * s - 1) < 1e-12))
    # r < 1 和 r ≤ 1 在这个固定设定下分不出来（没有哪一对的 r 正好是 1），单元测试里用别的 L 钉的是 TS 那边
    incomplete = L_TRAIN * theta / (2 * math.pi) < 1
    oob = int(np.sum(incomplete & (s * ratio > 1 + 1e-12)))

    def frac(x):
        return '1' if abs(x - 1) < 1e-12 else f'1/{round(1 / x)}'

    m = yarn_mscale(s)
    return {
        'hi': frac(ratio[0]),
        'lo': frac(ratio[-1]),
        'keep': keep,
        'full': full,
        'mid': D // 2 - keep - full,
        'incomplete': int(incomplete.sum()),
        'oob': oob,
        'temp': (f'{m:.3f}', f'{m * m:.3f}') if method == 2 else None,
    }
