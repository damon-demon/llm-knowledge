"""Prefill 与 decode：带 KV cache 的增量解码、decode 时线性层的算术强度和 decode 一步的时间，NumPy。
一层单头 attention 的玩具：prefill 一次算完整个提示，把 K、V 存进 cache；decode 每一步只算新 token 的 Q、K、V，
把 K、V 拼到 cache 末尾，再让这一个 query 看全部 cache。decode_step_time 和 prefill-decode 页图里的算法一样。"""
import numpy as np

from attention_basics import causal_mask, sdpa


# @region:main
def prefill(x, wq, wk, wv):
    # @step:1 prefill：提示的 T 个 token 一次算完，矩阵乘的输入是 (T, d)，K、V 存进 cache
    q, k, v = x @ wq, x @ wk, x @ wv
    out = sdpa(q, k, v, causal_mask(len(x)))  # @hl:ttft
    return out, (k, v)


def decode_step(x_t, cache, wq, wk, wv):
    # @step:2 decode 一步：x_t 是 (1, d)，只算这个新 token 的 Q、K、V
    k_cache, v_cache = cache
    q, k, v = x_t @ wq, x_t @ wk, x_t @ wv
    # ⚠️ 新的 K、V 先拼进 cache 再做 attention：新 token 也要看自己
    k_cache = np.concatenate([k_cache, k])  # @hl:kv
    v_cache = np.concatenate([v_cache, v])
    # 💡 新 token 排在最后，cache 里的每个 token 它都看得见，不用 mask
    return sdpa(q, k_cache, v_cache), (k_cache, v_cache)


def incremental_decode(x, wq, wk, wv, n_prompt):
    # @step:3 前 n_prompt 个 token 是提示，一次 prefill；后面的 token 一个一个 decode
    out, cache = prefill(x[:n_prompt], wq, wk, wv)
    outs = [out]
    for t in range(n_prompt, len(x)):
        o, cache = decode_step(x[t:t + 1], cache, wq, wk, wv)
        outs.append(o)
    return np.concatenate(outs), cache


def kv_cache_bytes(layers, kv_heads, head_dim, tokens, batch, bytes_per_value):
    # @step:4 KV cache 的字节数：每层、每个 KV head、每个 token 存 K 和 V 两个 head_dim 维的向量
    return 2 * layers * kv_heads * head_dim * tokens * batch * bytes_per_value


def decode_arithmetic_intensity(B, d_in, d_out, bytes_per_value=2):
    # @step:5 decode 时 B 个请求各有 1 个新 token，过一个 d_in × d_out 的线性层：(B, d_in) 乘 (d_in, d_out)
    flops = 2 * B * d_in * d_out
    # 💡 权重只读一遍，B 个请求共用；输入、输出每个请求各一份。BF16、d 远大于 B 时强度趋近 B
    moved = bytes_per_value * (d_in * d_out + B * d_in + B * d_out)
    return flops / moved


def decode_step_time(params, batch, kv_bytes, attn_flops, bandwidth, peak,
                     bytes_per_value=2):
    # @step:6 decode 一步的时间：线性层和 attention 各取读写和计算中较大的那个，再加起来
    linear = max(params * bytes_per_value / bandwidth, 2 * params * batch / peak)  # @hl:weight
    # ⚠️ attention 每个请求读自己的 KV，batch 变大时读的字节跟着变多，算术强度不随 batch 提高
    attention = max(kv_bytes / bandwidth, attn_flops / peak)
    return linear + attention
# @endregion
