"""scaling-laws 的手撕：参数化的 loss、C = 6ND 下的闭式最优解、IsoFLOP 抛物线的顶点、在对数空间里拟合幂律。

NumPy。N 是总参数量，D 是训练 token 数，算力 C = 6ND（FLOPs）。
玩具的参数和取点和 src/lib/scaling-law.ts 一样，本页「图示」一节的读数由它们算出：
E = 2，A、B 取成 N = 10⁹、D = 10¹⁰ 时两项各是 0.5；四个算力预算是 6×10¹⁸ 到 6×10²¹。
"""

import numpy as np

E_TOY = 2.0
N0, D0 = 1e9, 1e10
BUDGETS = [6e18, 6e19, 6e20, 6e21]
GRID = np.arange(24, 49) / 4  # log10 N 从 6 到 12，每 1/4 个数量级一个模型


def toy_params(alpha, beta):
    # 返回 (E, A, B)：A、B 取成 N = N0、D = D0 时两项各是 0.5
    return E_TOY, 0.5 * N0**alpha, 0.5 * D0**beta


# @region:main
def chinchilla_loss(n, d, e, a, b, alpha, beta):
    # @step:1 参数化的 loss：E 是不可约的部分，后两项是模型有限、数据有限多出来的 loss
    n = np.asarray(n, dtype=float)
    d = np.asarray(d, dtype=float)
    return e + a / n**alpha + b / d**beta  # @hl:loss


def compute_optimal(c, a, b, alpha, beta):
    # @step:2 在 C = 6ND 上求 loss 最小的 N、D：一阶条件是 αA/N^α = βB/D^β
    s = alpha + beta
    g = (alpha * a / (beta * b)) ** (1 / s)
    exp_n = beta / s  # @hl:opt
    n = g * (c / 6) ** exp_n
    # 💡 α = β 时 exp_n = 1/2：N 和 D 按同一个比例长，每参数的 token 数不随算力变
    return n, c / (6 * n)


def isoflop_minimum(log_n, loss):
    # @step:3 同一个算力预算下几个模型的 loss，对 log N 拟合抛物线，返回顶点的 log N
    # ⚠️ 在 log N 上拟合，不在 N 上：IsoFLOP 曲线在对数坐标里才接近抛物线
    k2, k1, _ = np.polyfit(log_n, loss, 2)
    if k2 <= 0:
        raise ValueError("the parabola opens downward")
    return -k1 / (2 * k2)  # @hl:iso


def fit_power_law(x, y, offset=0.0):
    # @step:4 拟合 y − offset = k·x^p：两边取对数以后是一条直线，用最小二乘
    lx = np.log(np.asarray(x, dtype=float))
    # ⚠️ 拟合 loss 时 offset 要传 E：减掉不可约的部分以后才是幂律
    ly = np.log(np.asarray(y, dtype=float) - offset)
    p, logk = np.polyfit(lx, ly, 1)
    return np.exp(logk), p  # @hl:fit
# @endregion


def isoflop_points(c, e, a, b, alpha, beta):
    # 一个预算在网格上取的模型：D = C/(6N)，loss 最低的那个和两边各 3 个
    n = 10**GRID
    loss = chinchilla_loss(n, c / (6 * n), e, a, b, alpha, beta)
    i = int(np.argmin(loss))
    if i < 3 or i > len(GRID) - 4:
        raise ValueError("the lowest point is at the edge of the grid")
    return GRID[i - 3 : i + 4], loss[i - 3 : i + 4]


def figure_readouts(alpha, beta):
    # 本页图里的读数：四个顶点的 log10 N、拟合的斜率、闭式解的指数、顶点的每参数 token 数
    e, a, b = toy_params(alpha, beta)
    log_v = np.array([isoflop_minimum(*isoflop_points(c, e, a, b, alpha, beta)) for c in BUDGETS])
    n = 10**log_v
    d = np.array(BUDGETS) / (6 * n)
    _, slope = fit_power_law(BUDGETS, n)
    return {"log_n": log_v, "slope": slope, "a": beta / (alpha + beta), "tpp": d / n}
