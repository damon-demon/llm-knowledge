"""Constrained decoding：按字符走的自动机、每个状态的合法 token 索引、mask 以后的 greedy 解码和 jump-forward。纯 Python。
玩具语法是 {"n": 后接一个或多个数字再接 }；词表里有跨好几个字符的 token，结束符记成 None。
和 constrained-decoding 页的图是同一套算法。"""
import math


# @region:main
DIGITS = "0123456789"
FIXED = {0: "{", 1: '"', 2: "n", 3: '"', 4: ":"}  # 状态 0 到 4 各只认一个字符
ACCEPT, N_STATES = 7, 8
ALPHABET = '{"n:}' + DIGITS


def step(state, ch):
    # @step:1 自动机读一个字符：状态 0 到 7，7 是接受状态；走不通返回 None
    if state in FIXED:
        return state + 1 if ch == FIXED[state] else None
    if state == 5:
        return 6 if ch in DIGITS else None
    if state == 6:
        return 6 if ch in DIGITS else (ACCEPT if ch == "}" else None)
    return None


def walk(state, text):
    # @step:2 一个 token 可能跨好几个字符、好几个状态：从 state 起把字符逐个读完
    for ch in text:
        state = step(state, ch)  # @hl:walk
        if state is None:
            return None
    return state


def build_token_index(vocab, eos):
    # @step:3 解码前算好每个状态下合法的 token 和读完走到的状态（Outlines 的索引），解码时每一步只查表
    index = []
    for s in range(N_STATES):
        legal = {}
        for t, text in enumerate(vocab):
            if t == eos:
                if s == ACCEPT:
                    legal[t] = ACCEPT  # @hl:eos
                continue
            # ⚠️ 要把整个 token 读完，不能只看第一个字符：「":」在状态 1 读得进「"」，读到「:」就走不通了
            nxt = walk(s, text)
            if nxt is not None:
                legal[t] = nxt  # @hl:index
        index.append(legal)
    return index


def masked_probs(logits, legal):
    # @step:4 mask：不合法的 logit 记成负无穷再 softmax，合法的 token 按原来的比例重新归一化
    m = max(logits[t] for t in legal)
    w = [math.exp(z - m) if t in legal else 0.0 for t, z in enumerate(logits)]  # @hl:mask
    total = sum(w)
    return [x / total for x in w]


def forced_text(state):
    # @step:5 jump-forward：从 state 起每一步只有一个字符可写的那一段，不用问模型；到接受状态或有分叉的状态停下
    text = ""
    while state != ACCEPT:
        outs = [ch for ch in ALPHABET if step(state, ch) is not None]
        if len(outs) != 1:
            break
        text += outs[0]  # @hl:jump
        state = step(state, outs[0])
    return text, state


def retokenize(state, text, vocab, index):
    # 💡 拼上的字符要按词表重新分词（这里每次取最长的合法 token），不要一个字符一个 token：那种切法模型训练时很少见到
    tokens = []
    while text:
        fits = [t for t in index[state] if vocab[t] and text.startswith(vocab[t])]
        if not fits:
            raise ValueError(f"no legal token starts {text!r} at state {state}")
        t = max(fits, key=lambda t: len(vocab[t]))
        tokens.append(t)
        state = index[state][t]
        text = text[len(vocab[t]):]
    return tokens, state


def constrained_greedy(next_logits, vocab, eos, max_tokens=32, jump_forward=False):
    # @step:6 逐步 mask 的 greedy：next_logits(tokens) 是模型；选到结束符就停，返回写出的 token 和调用模型的次数
    index = build_token_index(vocab, eos)
    state, tokens, calls = 0, [], 0
    while len(tokens) < max_tokens:
        text = forced_text(state)[0] if jump_forward else ""
        if text:
            new, state = retokenize(state, text, vocab, index)
            tokens += new
            continue
        probs = masked_probs(next_logits(tokens), index[state])
        calls += 1
        t = max(range(len(probs)), key=probs.__getitem__)
        if t == eos:
            return tokens, calls
        tokens.append(t)
        state = index[state][t]
    raise RuntimeError("no end token within max_tokens")
# @endregion
