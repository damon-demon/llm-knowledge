"""env-scaling 的手撕：可调难度的任务生成器、verifier、两道过滤、去重，和自我出题时给出题者的奖励。

纯 Python，不依赖 NumPy。任务是「从 x 开始依次做 d 步整数运算，结果是多少」，难度 d 就是参考解的步数。
生成器只用自己的伪随机数，同一个种子、同一个难度总是同一道题；src/lib/env-scaling.ts 是同一套算法，
本页「图示」一节程序生成和自我出题两个面板里的题和数由它算出。
「解题者」是一个玩具：每一步有 15% 的概率多算 1，只用来演示答对的次数怎样随难度变。
"""

import re

M = 65537
SLIP = 15  # 玩具解题者每一步算错的概率（百分比）
SYM = {"+": "+", "-": "−", "*": "×"}


class Lcg:
    """x ← (75x + 74) mod 65537，递推和 multi_turn_credit.py 的一样；种子先乘 40503 打散，相邻的种子才不会得到相近的题。"""

    def __init__(self, seed):
        self.x = seed * 40503 % M

    def below(self, n):
        self.x = (75 * self.x + 74) % M
        return self.x % n


def apply(v, op, a):
    return v + a if op == "+" else v - a if op == "-" else v * a


def prompt(task):
    # 题面：「6 +6 −1 ×2 ×2 = ?」
    return " ".join([str(task["x"])] + [SYM[op] + str(a) for op, a in task["ops"]]) + " = ?"


def reference(task):
    # 参考解：一步一步算，记下每一步的结果；步数就是难度
    steps, v = [], task["x"]
    for op, a in task["ops"]:
        v = apply(v, op, a)
        steps.append(v)
    return steps


def toy_solve(task, rng):
    # 玩具解题者：每一步有 SLIP% 的概率多算 1；三种运算都是增函数，算错一次答案就不对
    v = task["x"]
    for op, a in task["ops"]:
        v = apply(v, op, a)
        if rng.below(100) < SLIP:
            v += 1
    return f"答案是 {v}"


def pass_count(task, n=10):
    # 解题者答 n 次，数答对几次；它的伪随机数从 10000 + 种子开始，和生成器的分开
    rng = Lcg(10000 + task["seed"])
    return sum(verify(task, toy_solve(task, rng)) for _ in range(n))


# @region:main
def make_task(seed, difficulty):
    # @step:1 生成器：种子决定起点和每一步的运算，难度 d 就是步数
    if not isinstance(difficulty, int) or difficulty < 1:
        raise ValueError("difficulty must be an integer >= 1")
    rng = Lcg(seed)
    x, ops = 1 + rng.below(9), []
    for _ in range(difficulty):
        op = "+-*"[rng.below(3)]
        ops.append((op, 2 + rng.below(2) if op == "*" else 1 + rng.below(9)))  # @hl:src
    v = x
    for op, a in ops:
        v = apply(v, op, a)
    # 答案是生成器自己算的，和参考解分开写：生成器写错了，参考解就过不了 verifier
    return {"seed": seed, "x": x, "ops": ops, "answer": v}


def verify(task, response):
    # @step:2 verifier：题面里的减号「−」（\u2212）也当负号，取回答里的最后一个整数，和答案比
    nums = re.findall(r"-?[0-9]+", response.replace("\u2212", "-"))
    return int(bool(nums) and int(nums[-1]) == task["answer"])  # @hl:verify


def keep(task, k, lo=3, hi=7):
    # @step:3 两道过滤：参考解要能过 verifier（题是对的），答对的次数在 lo 到 hi 之间（不太简单也不太难）
    # ⚠️ 两端都算在区间里：10 次对 3 次和对 7 次的题都留下
    ok = verify(task, str(reference(task)[-1])) == 1
    return ok and lo <= k <= hi  # @hl:keep


def dedup(tasks, held_out=()):
    # @step:4 去重：题面一样的只留第一道，和评测集里的题一样的也扔掉
    seen, out = {prompt(t) for t in held_out}, []
    for t in tasks:
        if prompt(t) not in seen:
            seen.add(prompt(t))
            out.append(t)
    return out


def learnability(k, n):
    # @step:5 自我出题：Absolute Zero 给出题者的奖励，解题者 n 次全错时是 0，否则是 1 减去答对的比例
    # 💡 全对时 1 − n/n 也是 0：太简单和太难的题都拿不到奖励
    return 0.0 if k == 0 else 1 - k / n  # @hl:learn
# @endregion


def build(seeds, difficulty, n=10, lo=3, hi=7, held_out=()):
    # 一条小流水线：生成、过滤、去重，返回留下的题和每道题答对的次数
    tasks = [make_task(s, difficulty) for s in seeds]
    counts = {t["seed"]: pass_count(t, n) for t in tasks}
    kept = [t for t in tasks if keep(t, counts[t["seed"]], lo, hi)]
    return dedup(kept, held_out), counts
