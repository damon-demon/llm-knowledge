"""partial RoPE（partial-rope 的解法，可选）：只给 q、k 的一部分维度加位置。NeoX 式、p-RoPE 和 MLA 的解耦三种做法，在训练长度内转不满一圈的对，cos/sin 表和 KV cache 的大小（PyTorch，CPU）。

NeoX 式照 GPT-NeoX v2.0 和 transformers v5.27.1 的 GPT-NeoX：每个 head 的前 rot_dims 维按 rotate_half 配对，频率按 rot_dims 重新排开；
p-RoPE 照 2410.06205 附录里的代码：整个 head 按 rotate_half 配对，保留原来最高的一部分频率，最低频的那几对不转；
MLA 的 RoPE 部分复用 rope.py 的 apply_rope（相邻两维配对）。
"""
import math

import torch

from rope import apply_rope


def _check_rot(D, rot_dims):
    if not (isinstance(D, int) and D >= 2 and D % 2 == 0):
        raise ValueError(f'the head dimension must be a positive even integer, got {D}')
    if not (isinstance(rot_dims, int) and 0 <= rot_dims <= D and rot_dims % 2 == 0):
        raise ValueError(f'rot_dims must be an even integer from 0 to {D}, got {rot_dims}')


def rotate_half(x):
    """第 j 维和第 j + n/2 维配对（GPT-NeoX v2.0、transformers v5.27.1 的写法）：(x1, x2) → (−x2, x1)。"""
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


# @region:main
def inv_freq(n, base=10000.0):
    # @step:1 在 n 维（n/2 对）上排开的频率 θ_j = b^(−2j/n)
    if not (isinstance(n, int) and n >= 2 and n % 2 == 0):
        raise ValueError(f'n must be a positive even integer, got {n}')
    return base ** (-torch.arange(0, n, 2, dtype=torch.float64) / n)


def p_rope_inv_freq(D, p, base=10000.0):
    # @step:2 p-RoPE 的频率，保留原来最高的 ⌊pD/2⌋ 对，其余几对的频率是 0
    if not 0 <= p <= 1:
        raise ValueError(f'p must be in [0, 1], got {p}')
    theta = inv_freq(D, base)
    keep = int(p * D // 2)
    # 💡 去掉的是最低频的那几对：频率是 0，转过的角度一直是 0，等于不转
    theta[keep:] = 0.0
    return theta


def rotate(x, pos, theta):
    # @step:3 按 rotate_half 的配对转 x 的最后一维，位置 m 的第 j 对转 m·θ_j
    ang = pos.to(torch.float64)[:, None] * theta[None, :]  # (T, n/2)
    cos = torch.cat((ang.cos(), ang.cos()), dim=-1)
    sin = torch.cat((ang.sin(), ang.sin()), dim=-1)
    return x * cos + rotate_half(x) * sin


def partial_rope(x, pos, rot_dims, base=10000.0):
    # @step:4 NeoX 式，前 rot_dims 维旋转，后面的维原样拼回去
    _check_rot(x.shape[-1], rot_dims)
    x_rot, x_pass = x[..., :rot_dims], x[..., rot_dims:]
    if rot_dims == 0:
        return x.clone()
    # ⚠️ 频率按 rot_dims 排开，不是取整个 head 的前 rot_dims/2 对
    return torch.cat((rotate(x_rot, pos, inv_freq(rot_dims, base)), x_pass), dim=-1)


def p_rope(x, pos, p, base=10000.0):
    # @step:5 p-RoPE，整个 head 按 rotate_half 配对转，频率是 0 的对不动
    return rotate(x, pos, p_rope_inv_freq(x.shape[-1], p, base))


def mla_decoupled(q_c, k_c, q_r, k_r, pos, base=10000.0):
    # @step:6 MLA 的解耦，每个 head 拼上自己的 RoPE query 和所有 head 共享的 RoPE key
    # q_c、k_c 是 (H, T, d_h)，不带位置；q_r 是 (H, T, d_h^R)
    # k_r 是 (T, d_h^R)，所有 head 共用一份
    ang = pos.to(torch.float64)[:, None] * inv_freq(q_r.shape[-1], base)[None, :]
    cos, sin = ang.cos(), ang.sin()
    q = torch.cat((q_c, apply_rope(q_r, cos, sin)), dim=-1)
    # ⚠️ 共享的 RoPE key 只转一次、只存一份，再广播到每个 head
    k_rope = apply_rope(k_r, cos, sin).expand(q_c.shape[0], -1, -1)
    return q, torch.cat((k_c, k_rope), dim=-1)
# @endregion


def incomplete_pairs(theta, L):
    """频率不是 0、波长 2π/θ_j 比训练长度 L 长的对（在 L 内转不满一圈）；频率是 0 的对不带位置，不算。"""
    if not L > 0:
        raise ValueError(f'the training length L must be positive, got {L}')
    lam = torch.where(theta > 0, 2 * math.pi / theta, torch.zeros_like(theta))
    return torch.nonzero(lam > L).flatten().tolist()


def rope_table_bytes(L_max, rot_dims, bytes_per=4):
    """预先算好的 cos/sin 表的大小：L_max × 被转的维数 × 每个数的字节数（2603.11611 附录 C 式 1，把每个 head 的维数换成被转的维数）。"""
    if not (isinstance(L_max, int) and L_max >= 1):
        raise ValueError(f'L_max must be a positive integer, got {L_max}')
    if not (isinstance(rot_dims, int) and rot_dims >= 0):
        raise ValueError(f'rot_dims must be a non-negative integer, got {rot_dims}')
    return L_max * rot_dims * bytes_per


def kv_per_token(n_h, d_h, d_c=None, d_r=None):
    """每个 token、每层缓存多少个数：MHA 是 2·n_h·d_h；MLA 是 d_c + d_h^R（DeepSeek-V2 §2.1.3）。"""
    if d_c is None:
        return 2 * n_h * d_h
    return d_c + d_r
