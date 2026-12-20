"""分阶段的数据采样（纯 Python）：WSD 学习率（预热、恒定、最后一段线性降到 0）和对照用的单阶段余弦；
退火从某一步起换成退火的配比；按阶段算每个来源分到多少 token；每个来源不放回地取文档的采样器。
FIG_* 与 mid-training-annealing 页的图（src/lib/anneal-recipes.ts）一样：1000 步，预热 20 步、恒定 780 步、衰减 200 步，
余弦降到峰值的 10%，分叉的短退火从第 500 步开始、长 100 步。"""

import math
import random

FIG_WARMUP = 20
FIG_STABLE = 780
FIG_DECAY = 200
FIG_FLOOR = 0.1
FIG_BRANCH_AT = 500
FIG_BRANCH_LEN = 100


# @region:main
def wsd_lr(step, warmup, stable, decay, peak):
    # @step:1 WSD：前 warmup 步线性升到 peak，接着 stable 步不变，最后 decay 步线性降到 0（第 total 步是 0）
    total = warmup + stable + decay
    if not 0 <= step <= total:
        raise ValueError(f"step = {step} is not in [0, {total}]")
    if step < warmup:
        return peak * step / warmup
    if step < warmup + stable:
        return peak
    return peak * (total - step) / decay  # @hl:decay


def cosine_lr(step, total, warmup, peak, floor):
    # @step:2 对照：单阶段余弦，预热以后沿半个余弦从 peak 降到 floor；总步数 total 要事先定好
    if not 0 <= step <= total:
        raise ValueError(f"step = {step} is not in [0, {total}]")
    if step < warmup:
        return step / warmup * peak
    t = (step - warmup) / (total - warmup)
    return floor + (peak - floor) * 0.5 * (1 + math.cos(math.pi * t))  # @hl:cosine


def phase_mixture(step, boundary, mix_main, mix_anneal):
    # @step:3 退火从第 boundary 步开始：之前按预训练主体的配比 mix_main 取数据，从这一步起按退火的配比 mix_anneal
    for mix in (mix_main, mix_anneal):
        if min(mix.values()) < 0 or abs(sum(mix.values()) - 1) > 1e-9:
            raise ValueError(f"mixture {mix} must be non-negative and sum to 1")
    # ⚠️ 用 >=：第 boundary 步本身已经是退火
    return mix_anneal if step >= boundary else mix_main  # @hl:mix


def tokens_per_source(total_steps, boundary, mix_main, mix_anneal, tokens_per_step):
    # @step:4 每个来源一共分到多少 token：主体 boundary 步，退火 total_steps − boundary 步，每步 tokens_per_step 个
    if not 0 <= boundary <= total_steps:
        raise ValueError(f"boundary = {boundary} is not in [0, {total_steps}]")
    out = {}
    for mix, steps in ((mix_main, boundary), (mix_anneal, total_steps - boundary)):
        for source, w in mix.items():
            out[source] = out.get(source, 0.0) + w * steps * tokens_per_step
    return out


def staged_sample(docs, total_steps, boundary, mix_main, mix_anneal, seed):
    # @step:5 采样器：每一步按这一步的配比挑一个来源，再从这个来源里不放回地取一篇文档
    rng = random.Random(seed)
    # 💡 每个来源先洗一次牌、再从末尾一篇篇取，同一篇文档不会出现两次
    pools = {source: rng.sample(list(d), len(d)) for source, d in sorted(docs.items())}
    out = []
    for step in range(total_steps):
        mix = phase_mixture(step, boundary, mix_main, mix_anneal)
        names = sorted(mix)
        source = rng.choices(names, weights=[mix[n] for n in names])[0]
        if not pools[source]:
            raise ValueError(f"source {source!r} ran out at step {step}")
        out.append((source, pools[source].pop()))
    return out
# @endregion
