"""带种子的伪随机数 mulberry32，和 src/lib/mulberry32.ts 逐位相同：同一个种子给出同一串数，rl-basics 的解法和图的读数才对得上（纯 Python）。"""

MASK = 0xFFFFFFFF


def mulberry32(seed):
    """返回一个函数，每次调用给出 [0, 1) 里的下一个数。32 位的运算都按 2³² 取模，和 JavaScript 的 Math.imul、>>> 一样。"""
    state = seed & MASK

    def next_float():
        nonlocal state
        state = (state + 0x6D2B79F5) & MASK
        t = ((state ^ (state >> 15)) * (state | 1)) & MASK
        t = ((t + (((t ^ (t >> 7)) * (t | 61)) & MASK)) & MASK) ^ t
        return ((t ^ (t >> 14)) & MASK) / 4294967296

    return next_float
