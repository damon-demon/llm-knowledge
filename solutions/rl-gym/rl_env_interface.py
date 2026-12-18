"""多轮环境的接口（纯 Python）：只会加法和乘法的玩具工具环境 CalcEnv（reset / step 照 Gymnasium 返回五个值）、最长匹配的玩具分词器、按脚本写回答的假策略和多轮 rollout。例子和 rl-env-interface 页的图一样。"""

import re

VOCAB = ("<calc>", "</calc>", "<result>", "</result>", "<answer>", "</answer>", "(", ")", "+", "×", "=?", "3", "6", "12", "17", "25", "42", "126")
# 假策略给每个 token 的 log π，和上下文无关，数是编的
LOGP = {"<calc>": -0.2, "</calc>": -0.1, "<result>": -6.5, "</result>": -5.2, "<answer>": -0.3, "</answer>": -0.1, "(": -3.1, ")": -2.8, "+": -0.2, "×": -0.3, "=?": -4.0, "3": -0.2, "6": -0.4, "12": -0.9, "17": -0.4, "25": -0.3, "42": -0.2, "126": -2.6}
QUESTION, ANSWER = "(17+25)×3=?", "126"
# 三轮：两次调计算器，最后提交答案；第 3 轮把 126 写成 12 和 6 两个 token（采样不保证和分词器的切法一样）
TURNS = (("<calc>", "17", "+", "25", "</calc>"), ("<calc>", "42", "×", "3", "</calc>"), ("<answer>", "12", "6", "</answer>"))
ONE_TURN = (("<answer>", "126", "</answer>"),)  # 单轮：第一轮就直接写答案


class Tokenizer:
    """最长匹配的玩具分词器：每个位置取词表里能匹配上的最长 token；解码直接拼接。"""

    def __init__(self, vocab=VOCAB):
        self.vocab = list(vocab)
        self.by_len = sorted(range(len(self.vocab)), key=lambda i: -len(self.vocab[i]))

    def encode(self, text):
        ids, i = [], 0
        while i < len(text):
            k = next((k for k in self.by_len if text.startswith(self.vocab[k], i)), None)
            if k is None:
                raise ValueError(f"no token at {i} in {text!r}")
            ids.append(k)
            i += len(self.vocab[k])
        return ids

    def decode(self, ids):
        return "".join(self.vocab[i] for i in ids)


def calc(expr):
    """计算器：只认整数、+、× 和括号（递归下降）；写错了返回 None。"""
    pos = 0

    def num():
        nonlocal pos
        if expr[pos:pos + 1] == "(":
            pos += 1
            v = total()
            if v is None or expr[pos:pos + 1] != ")":
                return None
            pos += 1
            return v
        m = re.match(r"\d+", expr[pos:])
        if not m:
            return None
        pos += len(m.group())
        return int(m.group())

    def prod():
        nonlocal pos
        v = num()
        while v is not None and expr[pos:pos + 1] == "×":
            pos += 1
            w = num()
            v = None if w is None else v * w
        return v

    def total():
        nonlocal pos
        v = prod()
        while v is not None and expr[pos:pos + 1] == "+":
            pos += 1
            w = prod()
            v = None if w is None else v + w
        return v

    v = total()
    return v if v is not None and pos == len(expr) else None


class ScriptedPolicy:
    """假策略：第 t 次调用返回脚本里第 t 轮的 token id 和每个 token 的 log π（查 LOGP 表）。"""

    def __init__(self, turns, tok):
        self.turns, self.tok, self.t = turns, tok, 0

    def logprob(self, token_id):
        return LOGP[self.tok.vocab[token_id]]

    def __call__(self, context_ids):
        toks = self.turns[self.t]
        self.t += 1
        ids = [self.tok.vocab.index(x) for x in toks]
        return ids, [self.logprob(i) for i in ids]


# @region:main
class CalcEnv:
    def __init__(self, question=QUESTION, answer=ANSWER, max_turns=3):
        self.question, self.answer, self.max_turns = question, answer, max_turns

    def reset(self):
        # @step:1 reset：回到初始状态，返回第一个观测（题目）和 info
        self.turn = 0
        return self.question, {}

    def step(self, action):
        # @step:2 step：执行一整轮回答，返回观测、reward、terminated、truncated、info
        self.turn += 1
        ans = re.fullmatch(r"<answer>(.*)</answer>", action)
        call = re.fullmatch(r"<calc>(.*)</calc>", action)
        value = calc(call.group(1)) if call else None
        obs, reward, terminated = "", 0.0, True  # 写得不对：结束，0 分
        if ans:
            reward = float(ans.group(1) == self.answer)
        elif value is not None:
            obs, terminated = f"<result>{value}</result>", False
        # ⚠️ 截断是 MDP 以外的原因（轮数、上下文、时间用完），这时的状态不是终止状态
        truncated = not terminated and self.turn >= self.max_turns  # @hl:done
        return obs, reward, terminated, truncated, {"turn": self.turn}


def rollout(policy, env, tok):
    # @step:3 多轮 rollout：token 进、token 出，记下 id、loss mask 和采样时的 log π
    obs, _ = env.reset()
    ids = tok.encode(obs)
    mask, logps, rewards = [0] * len(ids), [0.0] * len(ids), []
    while True:
        act, lp = policy(ids)
        ids += act  # 直接接上采样的 id，不解码再分词
        mask += [1] * len(act)  # @hl:mask
        logps += lp  # @hl:logp
        obs, r, terminated, truncated, _ = env.step(tok.decode(act))
        rewards.append(r)
        if obs:
            # 💡 观测单独分词再接在后面，mask 是 0：它是环境写的
            obs_ids = tok.encode(obs)  # @hl:obs
            ids += obs_ids
            mask += [0] * len(obs_ids)
            logps += [0.0] * len(obs_ids)
        if terminated or truncated:
            return {
                "ids": ids, "mask": mask, "logps": logps, "rewards": rewards,
                "terminated": terminated, "truncated": truncated,
            }


def replay_logprobs(policy, ids, mask):
    # @step:4 训练端：按记下的 id 重算 log π，只留 mask 为 1 的位置
    return [policy.logprob(i) if m else 0.0 for i, m in zip(ids, mask)]  # @hl:retok


def value_target(reward, v_next, gamma, terminated):
    # @step:5 价值目标：终止时只有 rₜ；截断或没结束时接上 γV(sₜ₊₁)
    return reward if terminated else reward + gamma * v_next
# @endregion
