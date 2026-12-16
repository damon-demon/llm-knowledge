"""ScaleRL 的 sigmoid 算力曲线（NumPy）：曲线本身、固定 A 时的线性化拟合、在 A 的网格上选最好的一组并外推，以及作对照的幂律拟合。"""

import numpy as np


# @region:main
def scaling_curve(c, a, b, c_mid, r0):
    # c: 训练算力（GPU 小时）；a: 渐近通过率；b: 指数（效率）；c_mid: 拿到一半提升的算力；r0: 起点的通过率
    # @step:1 ScaleRL 的式 1：R(C) = R0 + (A − R0) / (1 + (C_mid / C)^B)，通过率对 log C 是一条 S 形曲线
    return r0 + (a - r0) / (1 + (c_mid / c) ** b)  # @hl:curve


def fit_given_a(c, r, a, r0):
    # @step:2 固定 A 以后曲线可以拉直：log((A − R) / (R − R0)) = B·log C_mid − B·log C，对 log C 做最小二乘
    # ⚠️ 只用 R0 < R < A 的点：起步阶段带噪声的点可能不高于 R0，放进对数就是 nan
    ok = (r > r0) & (r < a)
    slope, intercept = np.polyfit(np.log(c[ok]), np.log((a - r[ok]) / (r[ok] - r0)), 1)
    b = -slope
    c_mid = np.exp(intercept / b)  # @hl:mid
    return b, c_mid


def fit_scaling_curve(c, r, r0, a_grid):
    # @step:3 在 A 的网格上逐个试，在原来的尺度上算残差平方和，选最小的一组
    best = None
    for a in a_grid:  # @hl:asym
        if a <= r.max():
            continue
        b, c_mid = fit_given_a(c, r, a, r0)
        if b <= 0:
            continue
        sse = np.sum((scaling_curve(c, a, b, c_mid, r0) - r) ** 2)
        if best is None or sse < best[0]:
            best = (sse, a, b, c_mid)
    # 💡 ScaleRL 在 A 和 C_mid 的网格上搜索、用 SciPy 的 curve_fit 拟合 B；这里固定 A 后线性化，只用 NumPy
    # 选出的 A 落在网格的两端时，说明这些点定不住上限，不要拿去外推
    return best[1:]


def fit_power_law(c, r, a_grid):
    # @step:4 对照：预训练常用的幂律 R = A − D / C^B；固定 A 后 log(A − R) 对 log C 是直线
    best = None
    for a in a_grid:
        if a <= r.max():
            continue
        slope, intercept = np.polyfit(np.log(c), np.log(a - r), 1)
        pred = a - np.exp(intercept) * c**slope
        sse = np.sum((pred - r) ** 2)
        if best is None or sse < best[0]:
            best = (sse, a, -slope, np.exp(intercept))
    # ⚠️ 幂律对 log C 处处是凹的：拟合区间包含 C_mid 附近时，只能用更小的 B 和更高的 A 去贴近，常常高估渐近值
    return best[1:]
# @endregion
