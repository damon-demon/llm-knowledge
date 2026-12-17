"""PD 分离的三笔账：KV 从 prefill 卡传到 decode 卡，整段传和按层边算边传各露出多少时间；
prefill 卡排队以后 TTFT 是多少（DistServe 用的 M/D/1 排队模型）；按请求率配多少张 prefill 卡、多少张 decode 卡。
纯 Python；时间的单位是秒，带宽是字节 / 秒。"""
import math


# @region:main
def kv_transfer_time(tokens, kv_per_token, bandwidth, layers, prefill_time,
                     layerwise=True):
    # @step:1 一共要传 tokens × kv_per_token 个字节；整段传时 prefill 做完才开始，这段时间全部露在外面
    total = tokens * kv_per_token / bandwidth
    if not layerwise:
        return total
    # @step:2 按层传：第 l 层算完就传这一层，每层传 x、算 c；x ≤ c 时只露出最后一层的 x
    x, c = total / layers, prefill_time / layers
    # ⚠️ x > c 时传输排起队，每层多出 x − c，露出来的是 x + (L − 1)(x − c)，不是 x
    return x + (layers - 1) * max(0.0, x - c)  # @hl:transfer


def prefill_ttft(rate, service):
    # @step:3 请求按泊松过程到达、每个 prefill 固定要 service 秒、先来先服务不合批：M/D/1 队列，平均排队 rate·service² / (2(1 − rate·service))
    load = rate * service
    if load >= 1:
        return math.inf
    return service + rate * service * service / (2 * (1 - load))  # @hl:queue


def pd_ratio(rate, prompt, output, prefill_tokens_per_s, decode_tokens_per_s):
    # @step:4 每秒要 prefill rate × prompt 个 token、decode rate × output 个 token，各除以一张卡在 SLO 内的吞吐
    n_prefill = math.ceil(rate * prompt / prefill_tokens_per_s)
    n_decode = math.ceil(rate * output / decode_tokens_per_s)
    # 💡 两个数一般不相等：prompt 长、输出短的负载要更多 prefill 卡，反过来要更多 decode 卡
    return n_prefill, n_decode
# @endregion
