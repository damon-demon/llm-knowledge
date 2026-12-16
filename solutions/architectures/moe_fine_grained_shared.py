"""细粒度切分和共享专家：给一个 MoE 层的配置，算路由组合数、总参数和每个 token 激活的参数（纯 Python）。
配置是一个 dict：d（隐藏维度）、d_ff（每个 expert 的中间维度）、routed、k（路由 expert 的个数和每个 token 选几个）、shared（共享 expert 的个数）。"""
from math import comb


# @region:main
def split_experts(cfg, m):
    # @step:1 细粒度切分：每个 expert 的中间维度除以 m，路由 expert、共享 expert 的个数和每个 token 选的个数都乘上 m
    if cfg["d_ff"] % m:
        raise ValueError("d_ff 要能被 m 整除")
    # ⚠️ 切的是中间维度，不是 d：每个小 expert 的输入、输出还是 d 维；共享 expert 也一起切，所以总参数和激活参数都不变
    return {**cfg, "d_ff": cfg["d_ff"] // m, "shared": cfg["shared"] * m, "routed": cfg["routed"] * m, "k": cfg["k"] * m}


def isolate_shared(cfg, n):
    # @step:2 共享专家：拿出 n 个 expert 给每个 token 都用，路由 expert 和每个 token 选的个数都减掉 n，激活参数不变
    if not 0 <= n <= cfg["k"]:
        raise ValueError("n 不能超过每个 token 选的个数")
    return {
        **cfg,
        "routed": cfg["routed"] - n,
        "k": cfg["k"] - n,
        "shared": cfg["shared"] + n,  # 每个 token 都经过，不由 router 选 @hl:shared
    }


def routing_combinations(cfg):
    # @step:3 路由组合：从路由 expert 里无序地选 k 个；共享 expert 每个 token 都经过，不算在组合里
    # 💡 C(32, 8) = 10,518,300，是 C(8, 2) = 28 的 37 万多倍；隔离 1 个共享 expert 以后是 C(31, 7) = 2,629,575
    return comb(cfg["routed"], cfg["k"])  # @hl:combo


def layer_params(cfg):
    # @step:4 参数：每个 expert 是 SwiGLU 的三个矩阵；总参数数全部 expert，激活参数数选中的 k 个加上全部共享 expert（不算 router）
    per_expert = 3 * cfg["d"] * cfg["d_ff"]
    total = (cfg["routed"] + cfg["shared"]) * per_expert
    active = (cfg["k"] + cfg["shared"]) * per_expert  # @hl:active
    return total, active
# @endregion
