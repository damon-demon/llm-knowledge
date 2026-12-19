"""训练稳定性：输出层的 z-loss 和它的梯度、BF16 相邻两个数的间距，以及发现 loss spike 以后回到 checkpoint、跳过一段 batch 的训练循环，CPU 上的 PyTorch。"""
import math

import torch

# 和本页图里（src/lib/z-loss.ts 的 ZL_LOGITS）一样的 16 个 logit，正确的 token 是 logit 最大的第 2 个（从 0 数）
TOY_LOGITS = torch.tensor(
    [1.35, -0.6, 2.4, 0.15, -1.8, 0.9, -0.25, 1.1, -2.5, 0.4, -1.15, 1.9, -0.9, 0.65, -0.05, -1.45], dtype=torch.float64
)
TOY_TARGET = 2


# @region:main
def log_z(logits):
    # @step:1 log Z = log Σ_j exp(z_j)，沿最后一维算
    m = logits.max(dim=-1, keepdim=True).values
    # ⚠️ 先减掉最大值再取 exp：float32 的 exp 在 z 大于 88.7 左右时就溢出成 inf
    return m.squeeze(-1) + (logits - m).exp().sum(dim=-1).log()  # @hl:lse


def cross_entropy(logits, target):
    # @step:2 交叉熵 = log Z − z_y，按 batch 平均；每个 logit 加同一个数时不变
    z_y = logits.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    return (log_z(logits) - z_y).mean()  # @hl:ce


def z_loss(logits, c_z):
    # @step:3 z-loss = c_z · (log Z)²，按 batch 平均，把 log Z 往 0 拉
    return c_z * log_z(logits).pow(2).mean()  # @hl:zloss


def z_loss_grad(logits, c_z):
    # @step:4 对 logit 的解析梯度：2 c_z · log Z · softmax(z)，再除以行数（token 数）；每一行各分量之和是 2 c_z · log Z / 行数
    n = logits.numel() // logits.shape[-1]
    # 💡 交叉熵的梯度 softmax(z) − y 每行加起来是 0：一起平移的方向上只有 z-loss 有梯度
    return 2 * c_z * log_z(logits).unsqueeze(-1) * logits.softmax(dim=-1) / n  # @hl:grad


def bf16_spacing(x):
    # @step:5 x 是正规数、|x| 在 [2^e, 2^(e+1)) 里时 BF16 相邻两个数差 2^(e−7)：尾数只有 7 位
    # frexp 把 x 写成 m · 2^k，0.5 ≤ |m| < 1，所以 e = k − 1
    _, k = torch.frexp(torch.as_tensor(x, dtype=torch.float64))
    return torch.ldexp(torch.ones((), dtype=torch.float64), k - 8)  # @hl:bf16


class SpikeGuard:
    # @step:6 loss 超过它的指数移动平均的 ratio 倍就算 spike；spike 那一步的 loss 不进平均
    def __init__(self, beta=0.9, ratio=3.0):
        self.beta, self.ratio, self.avg = beta, ratio, None

    def is_spike(self, loss):
        # ⚠️ 和平均比，不和上一步比：上一步碰巧很低时，正常的一步也会被当成 spike
        if self.avg is not None and loss > self.ratio * self.avg:
            return True
        b = self.beta
        self.avg = loss if self.avg is None else b * self.avg + (1 - b) * loss
        return False


def train_with_rollback(targets, n_updates, lr, guard, ckpt_every, skip, max_rollbacks=3):
    # @step:7 玩具模型只有一个参数 w，第 i 个 batch 的 loss 是 (w − t_i)² / 2，用 autograd 求梯度、SGD 更新；真实的训练里 checkpoint 还要存优化器的状态
    w = torch.ones((), dtype=torch.float64, requires_grad=True)
    step, pos, ckpts, used, events = 0, 0, {}, [], []
    while step < n_updates:
        if step % ckpt_every == 0 and step not in ckpts:
            # 每 ckpt_every 次更新存一个 checkpoint：参数和读到了第几个 batch
            ckpts[step] = (w.detach().clone(), pos)
        loss = 0.5 * (w - targets[pos]) ** 2
        if guard.is_spike(loss.item()):
            # @step:8 回到最近的 checkpoint，从它读到的位置起跳过 skip 个 batch：盖住 spike 之前和 spike 时读到的 batch
            if len(events) == max_rollbacks:
                raise RuntimeError("回滚太多次：skip 太小，又碰上了同一段坏数据")
            back = max(ckpts)
            w0, p0 = ckpts[back]
            with torch.no_grad():
                w.copy_(w0)
            events.append((step, back, list(range(p0, p0 + skip))))
            step, pos = back, p0 + skip
            del used[back:]
            continue
        loss.backward()
        with torch.no_grad():
            w -= lr * w.grad
        w.grad = None
        used.append(pos)
        step, pos = step + 1, pos + 1
    return w.detach(), used, events
# @endregion


def figure_readouts(c, s, c_z):
    """本页图里的读数：log Z、交叉熵、z-loss、z-loss 梯度各分量之和、最大的 |z′|、它所在的区间和那里的 BF16 间距（和 src/lib/z-loss.ts 同样的格式）。"""
    z = (s * TOY_LOGITS + c).unsqueeze(0)
    lz = log_z(z).item()
    ce = cross_entropy(z, torch.tensor([TOY_TARGET])).item()
    big = z.abs().max().item()
    sp = bf16_spacing(big).item()
    e = round(math.log2(sp)) + 7
    return [_fix(lz, 2), _fix(ce, 3), _sci(z_loss(z, c_z).item()), _sci(2 * c_z * lz), _fix(big, 2), f"[{2 ** e}, {2 ** (e + 1)})", repr(sp)]


_SUP = dict(zip("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻"))


def _fix(v, d):
    t = f"{abs(v):.{d}f}"
    return "−" + t if v < 0 and float(t) != 0 else t


def _sci(v):
    if v == 0:
        return "0"
    a = abs(v)
    e = math.floor(math.log10(a))
    m = f"{a * 10 ** -e if e < 0 else a / 10 ** e:.2f}"
    if m == "10.00":
        e, m = e + 1, "1.00"
    return ("−" if v < 0 else "") + m + "×10" + "".join(_SUP[ch] for ch in str(e))
