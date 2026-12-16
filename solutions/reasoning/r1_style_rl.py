"""R1 式的规则奖励：<think> 的格式检查、语言一致性比例，以及 R1-Zero 和 R1 推理 RL 的两种组合（纯 Python）。"""

import re

from rlvr import verify

OPEN, CLOSE = "<think>", "</think>"
HAN = re.compile(r"[\u4e00-\u9fff]")
LATIN = re.compile(r"[A-Za-z]+")


# @region:main
def split_think(response):
    # @step:1 拆开：标签恰好各一个，回答以 <think> 开头；拆不开返回 None
    if response.count(OPEN) != 1 or response.count(CLOSE) != 1:
        return None
    s = response.lstrip()
    # 💡 两个标签各只有一个，开头又是 <think>，</think> 就一定在它后面：顺序颠倒的情况在这里被挡掉
    if not s.startswith(OPEN):
        return None
    think, _, answer = s[len(OPEN):].partition(CLOSE)
    return think.strip(), answer.strip()


def format_reward(response):
    # @step:2 格式奖励：拆得开，推理和答案都不为空，给 1，否则 0
    parts = split_think(response)
    return 1.0 if parts is not None and all(parts) else 0.0  # @hl:format


def language_consistency(cot, target="zh"):
    # @step:3 语言一致性：CoT 里目标语言的词所占的比例（一个汉字、一串连续的拉丁字母各算一个词）
    # 💡 论文只说是目标语言的词所占的比例，没写怎么切词；公式里的变量名也会被算成英文词
    zh = len(HAN.findall(cot))
    en = len(LATIN.findall(cot))
    if zh + en == 0:
        # ⚠️ 只有数字和符号的 CoT 没有词可数，给 0，不让它白拿这一项
        return 0.0
    return (zh if target == "zh" else en) / (zh + en)  # @hl:lang


def r1_zero_reward(response, gold):
    # @step:4 R1-Zero：答案对错加格式，两项都是规则；答案只看 </think> 之后的部分
    parts = split_think(response)
    if parts is None:
        # ⚠️ 拆不开就不判答案：否则把答案框写在推理里也能拿分
        return 0.0
    acc = verify(parts[1], gold)  # @hl:acc
    # 💡 v1 没写两项怎么组合，v2 写的是等权相加，这里也直接相加
    return acc + format_reward(response)


def r1_reasoning_reward(response, gold, target="zh"):
    # @step:5 R1 的推理 RL：答案对错和语言一致性直接相加（v1 原话是 directly summing）
    parts = split_think(response)
    if parts is None:
        return 0.0
    return verify(parts[1], gold) + language_consistency(parts[0], target)
# @endregion
