"""KV 分层缓存：一段算过的前缀，KV 存在显存之外的一层里，再来的请求是把它读回显存还是重新 prefill；
再加一个三层的缓存（比如显存、主机内存、固态硬盘），每层按最近使用排序，满了把最久没用的挪到下一层。纯 Python。
时间模型和 kv-tiered-cache 页的图一样：重算照 prefill-decode，线性层和 attention 各取读写和计算的较大者；
读回 = 字节数 ÷ 带宽，不算延迟，也不和计算重叠。"""
from collections import OrderedDict


# @region:main
def kv_bytes_per_token(layers, kv_heads, head_dim, bytes_per_value=2):
    # @step:1 每个 token 每层存 K、V 两个向量，各 kv_heads × head_dim 个数
    return 2 * layers * kv_heads * head_dim * bytes_per_value


def load_time(tokens, kv_per_token, bandwidth):
    # @step:2 读回：这段前缀的 KV 字节数除以这一层到显存的带宽
    return tokens * kv_per_token / bandwidth  # @hl:load


def recompute_time(tokens, params, hidden, layers, kv_per_token, peak, hbm_bw,
                   bytes_per_value=2):
    # @step:3 重算：线性层读一遍权重、每个 token 算 2·params 次；attention 里第 i 个 token 看 i 个 key
    linear = max(params * bytes_per_value / hbm_bw, 2 * params * tokens / peak)
    pairs = tokens * (tokens + 1) / 2
    attn = max(tokens * kv_per_token / hbm_bw, 4 * hidden * layers * pairs / peak)  # @hl:recompute
    return linear + attn


def crossover(kv_per_token, bandwidth, params, hidden, layers, peak):
    # @step:4 前缀超过几百个 token 时两部分都受算力限制：T·m/B = 2PT/F + a·T(T+1)/(2F)，解出 T
    per_token = kv_per_token / bandwidth - 2 * params / peak
    # ⚠️ 每个 token 读回都比重算的线性层快时，前缀多长都是读回快，没有交点
    if per_token <= 0:
        return None
    return 2 * peak * per_token / (4 * hidden * layers) - 1  # @hl:cross


class TieredCache:
    def __init__(self, capacities):
        # @step:5 每层的容量按 token 数算，排在前面的层更快；层内按最近使用排序，最久没用的在最前面
        self.capacities = list(capacities)
        self.tiers = [OrderedDict() for _ in self.capacities]

    def put(self, key, tokens, tier=0):
        for t in self.tiers:
            t.pop(key, None)  # 同一个前缀只留一份
        self.tiers[tier][key] = tokens
        self.tiers[tier].move_to_end(key)
        while sum(self.tiers[tier].values()) > self.capacities[tier]:
            old, n = self.tiers[tier].popitem(last=False)
            # 💡 挤出来的前缀不丢，挪到下一层；最后一层也满了才真正丢掉
            if tier + 1 < len(self.tiers):
                self.put(old, n, tier + 1)

    def get(self, key):
        # @step:6 从快到慢逐层找；找到就返回在第几层，再放回第 0 层（刚用过，最热）；都没有返回 None
        for i, tier in enumerate(self.tiers):
            if key in tier:
                self.put(key, tier.pop(key))
                return i
        return None
# @endregion
