"""s1 的 budget forcing（2501.19393）：解码时给思考设上限和下限，纯 Python，模型换成按脚本出 token 的玩具。"""

END = "</think>"
WAIT = "Wait"
ANSWER_PREFIX = "Final Answer:"


def scripted_thinker(segments):
    """玩具模型：第 k 次（从 0 起）开始想时，想 segments[k] 个 token 才写结束标记（之后都用最后一个数）。"""
    def next_token(thinking):
        waits = thinking.count(WAIT)
        want = segments[min(waits, len(segments) - 1)]
        last = max((i for i, t in enumerate(thinking) if t == WAIT), default=-1)
        return END if len(thinking) - (last + 1) >= want else "t"
    return next_token


# @region:main
def budget_forcing(next_token, max_think=None, min_think=0):
    # @step:1 检查预算：下限不能超过上限
    if max_think is not None and min_think > max_think:
        raise ValueError("min_think must not exceed max_think")
    thinking, waits = [], 0
    # @step:2 解码循环：每次让模型出一个 token，思考长度到上限就停
    while max_think is None or len(thinking) < max_think:
        tok = next_token(thinking)
        if tok == END:
            # @step:3 模型想结束：没到下限就屏蔽结束标记，接上「Wait」让它接着想
            if len(thinking) < min_think:
                thinking.append(WAIT)  # @hl:wait
                waits += 1
                # ⚠️ 「Wait」也算进思考的长度；太频繁地屏蔽，模型可能陷入重复（s1 的说法）
                continue
            return thinking, waits, [END]
        thinking.append(tok)
    # @step:4 到上限：接上结束标记和作答前缀，让模型给出当前最好的答案
    # 💡 s1 说作答前缀「Final Answer:」是可选的；Qwen3 的思考预算接的是一句提示，大意是时间有限、直接根据已有的思考作答
    return thinking, waits, [END, ANSWER_PREFIX]  # @hl:cap
# @endregion
