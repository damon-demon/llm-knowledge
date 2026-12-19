"""数据受限时重复的 token 值多少（纯 Python）：Muennighoff 等（2305.16264）的有效数据量
D′ = U_D + U_D·R_D*·(1 − e^(−R_D/R_D*))（式 5），U_D 是独有的 token 数，R_D 是第一遍之后又重复的次数（epoch 数 − 1），
R_D* 是拟合的常数（附录 A 的 15.387756）。另有最后一遍里一个 token 的价值、D′ 的上限，和反过来求要重复几次。
figure_readouts 与 data-constrained-scaling 页的图（src/lib/effective-data.ts）一样。"""

import math

R_D_STAR = 15.387756
R_N_STAR = 5.309743
FIGURE_EPOCHS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)
FIGURE_RSTARS = (5, 10, 15.4, 20, 30)


def _check_star(r_star):
    if not (r_star > 0 and math.isfinite(r_star)):  # 也挡住 nan 和 inf，和 effective-data.ts 的 checkStar 一样
        raise ValueError(f"R_D* = {r_star} must be positive")


# @region:main
def raw_tokens(u_d, epochs):
    # @step:1 训 epochs 遍：原始 token 数 D = U_D·epochs，重复的次数 R_D = epochs − 1（训一遍时 R_D = 0）
    if not (epochs >= 1 and math.isfinite(epochs)):
        raise ValueError(f"epochs = {epochs} must be at least 1")
    return u_d * epochs  # @hl:raw


def effective_data(u_d, r_d, r_star=R_D_STAR):
    # @step:2 每多重复一遍，这一遍的 token 的价值再乘上约 e^(−1/R_D*)，加起来是 D′
    _check_star(r_star)
    if not (r_d >= 0 and math.isfinite(r_d)):
        raise ValueError(f"R_D = {r_d} must be non-negative")
    return u_d + u_d * r_star * -math.expm1(-r_d / r_star)  # @hl:eff


def marginal_value(r_d, r_star=R_D_STAR):
    # @step:3 D′ 对 R_D 的导数除以 U_D：最后一遍里一个 token 值多少个新 token
    _check_star(r_star)
    if not (r_d >= 0 and math.isfinite(r_d)):
        raise ValueError(f"R_D = {r_d} must be non-negative")
    # 💡 它在 R_D = R_D*·ln 2（约 10.7）时降到一半，在 R_D = R_D* 时是 1/e
    return math.exp(-r_d / r_star)  # @hl:marg


def max_effective(u_d, r_star=R_D_STAR):
    # @step:4 重复无穷多遍，D′ 也到不了 (1 + R_D*)·U_D
    _check_star(r_star)
    return u_d * (1 + r_star)  # @hl:cap


def repetitions_for(ratio, r_star=R_D_STAR):
    # @step:5 反过来：要让 D′/U_D 到 ratio，要重复几次
    _check_star(r_star)
    # ⚠️ ratio 不小于 1 + R_D* 时，重复多少遍都到不了
    if not 1 <= ratio < 1 + r_star:
        raise ValueError(f"D'/U_D = {ratio} is not in [1, 1 + R_D*) = [1, {1 + r_star})")
    return -r_star * math.log1p(-(ratio - 1) / r_star)
# @endregion


def fmt_value(x):
    """边际价值：不小于 0.001 时三位小数，更小的写成 a.bc×10⁻ⁿ。"""
    if not 0 < x <= 1:
        raise ValueError(f"value {x} out of range")
    if x >= 0.001:
        return f"{x:.3f}"
    m, e = f"{x:.2e}".split("e")
    sup = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return f"{m}×10{str(int(e)).translate(sup)}"


def figure_readouts(epochs, r_star):
    """图里的读数（字符串），以 U_D = 1 为单位。"""
    r_d = epochs - 1
    eff = effective_data(1.0, r_d, r_star)
    return {
        "rep": str(r_d),
        "raw": str(raw_tokens(1, epochs)),
        "eff": f"{eff:.2f}",
        "ratio": f"{100 * eff / epochs:.1f}%",
        "marg": fmt_value(marginal_value(r_d, r_star)),
        "cap": f"{max_effective(1.0, r_star):.1f}",
    }
