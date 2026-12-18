"""工具调用 RL 的玩具：解析策略每一轮写的工具调用，调一个字典做的假检索器，把检索结果接回上下文，
构造 loss mask，算掩码以后的策略梯度 loss；奖励是规范化以后的精确匹配（另有 F1）。
分词规则和 src/lib/tool-use-rl.ts 一样：一个标签 1 个 token，连续的英文字母、数字或下划线 1 个，
其余每个非空白字符 1 个。"""
import re
import string
from collections import Counter

import numpy as np

TOKEN = re.compile(r"<[^<>]+>|[A-Za-z0-9_]+|\S")
ARTICLES = re.compile(r"\b(a|an|the)\b", re.ASCII)
PUNCT = set(string.punctuation)
INVALID = "格式不对：查询写在 <search> 里，答案写在 <answer> 里。"


def tokenize(text):
    return TOKEN.findall(text)


# @region:main
def normalize_answer(s):
    # @step:1 规范化：小写，去掉英文标点和冠词 a、an、the，空白合成一个空格
    s = "".join(ch for ch in s.lower() if ch not in PUNCT)
    return " ".join(ARTICLES.sub(" ", s).split())


def exact_match(pred, gold):
    return int(normalize_answer(pred) == normalize_answer(gold))


def f1(pred, gold):
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    common = sum((Counter(p) & Counter(g)).values())  # 重复的词按次数算
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


CALL = re.compile(r"<(search|answer)>([^<>]*)</\1>")


def parse_turn(text):
    # @step:2 一轮要以一个完整的 <search>…</search> 或 <answer>…</answer> 结尾
    found = CALL.findall(text)
    opened = text.count("<search>") + text.count("<answer>")
    if len(found) != 1 or opened != 1:  # @hl:call
        return "invalid", ""
    kind, arg = found[0]
    if not text.rstrip().endswith(f"</{kind}>"):
        return "invalid", ""
    return kind, arg.strip()


class FakeRetriever:
    def __init__(self, docs):
        self.docs = docs

    def __call__(self, query):
        return self.docs.get(query, "没有找到。")


def rollout(turns, retriever, gold, max_turns=4):
    # @step:3 多轮 rollout：策略写一轮，环境执行工具调用，结果包在 <information> 里接回上下文
    segs = []  # (文本, 谁写的)：1 是策略写的，0 是环境写的
    for text in turns[:max_turns]:
        segs.append((text, 1))
        kind, arg = parse_turn(text)
        if kind == "answer":
            return segs, exact_match(arg, gold)  # @hl:reward
        obs = retriever(arg) if kind == "search" else INVALID  # @hl:env
        # 💡 格式不对的一轮也占一轮预算，环境回一句提示
        segs.append((f"<information>{obs}</information>", 0))
    # ⚠️ 轮数用完还没给答案：奖励 0
    return segs, 0


def loss_mask(segs):
    # @step:4 loss mask：策略写的 token 是 1，检索结果的 token 是 0
    return np.array([m for text, m in segs for _ in tokenize(text)], dtype=float)  # @hl:mask


def masked_pg_loss(logp, adv, mask):
    # @step:5 只在 mask 为 1 的 token 上求平均：检索结果的 log π 不进 loss，也就没有梯度
    return -(adv * logp * mask).sum() / mask.sum()
# @endregion
