import math
import random

import pytest

from constrained_decoding import (ACCEPT, build_token_index, constrained_greedy, forced_text, masked_probs,
                                  retokenize, step, walk)

# constrained-decoding 页的图：10 个 token，最后一个是结束符
VOCAB = ["{", '{"', "n", '"', '":', ":", "1", "17", "}", None]
EOS = 9
LOGITS0 = [1, 2, -1, 2.5, 0, -1.5, 0.5, -0.5, -1, -2]
# 不经过自动机：列出语言里数字最多 3 位的全部串（任何一个 token 最多再读 2 个数字，3 位够用）
D = "0123456789"
LANGUAGE = ['{"n":' + d + "}" for d in [*D, *(a + b for a in D for b in D), *(a + b + c for a in D for b in D for c in D)]]
REACH = ["", "{", '{"', '{"n', '{"n"', '{"n":', '{"n":1', '{"n":1}']  # 第 s 个走到状态 s


def text_of(tokens):
    return "".join(VOCAB[t] for t in tokens)


def log(ps):
    return [math.log(p) if p > 0 else -math.inf for p in ps]


def random_model(seed):
    """玩具模型：logits 只取决于已经写出的文字，不管它是怎么切成 token 的"""
    def next_logits(tokens):
        rng = random.Random(f"{seed}:{text_of(tokens)}")
        return [rng.gauss(0, 2) for _ in VOCAB]
    return next_logits


def figure_model(tokens):
    """图的第 ② 到 ④ 步：开头用 LOGITS0，之后偏爱长的 token，写了数字以后想收尾"""
    text = text_of(tokens)
    if text == "":
        return LOGITS0
    if text[-1] in D:
        return [0] * 8 + [1, 1]
    return [len(v) if v else 0 for v in VOCAB]


def test_the_automaton_accepts_exactly_the_grammar():
    assert len(LANGUAGE) == 1110 and all(walk(0, w) == ACCEPT for w in LANGUAGE)
    for w in ['{"n":}', '{"n"1}', '{"m":1}', '{"n":1}}', '{"n":a}', ""]:
        assert walk(0, w) != ACCEPT, w
    assert walk(0, '{"n":') == 5 and walk(3, '":') == 5 and walk(1, '":') is None
    assert step(6, "}") == ACCEPT and step(ACCEPT, "}") is None


def test_the_index_matches_a_brute_force_check_on_prefixes_of_the_language():
    index = build_token_index(VOCAB, EOS)
    for s, pre in enumerate(REACH):
        assert walk(0, pre) == s
        for t, tok in enumerate(VOCAB):
            ok = pre in LANGUAGE if tok is None else any(w.startswith(pre + tok) for w in LANGUAGE)
            assert (t in index[s]) == ok, (s, tok)


def test_multi_character_tokens_cross_states_and_the_end_token_is_legal_only_in_the_accepting_state():
    index = build_token_index(VOCAB, EOS)
    assert index[0] == {0: 1, 1: 2} and index[3] == {3: 4, 4: 5} and index[6] == {6: 6, 7: 6, 8: 7}
    assert [s for s in range(8) if EOS in index[s]] == [ACCEPT] and index[ACCEPT] == {EOS: ACCEPT}


def test_forced_text_and_retokenization():
    assert forced_text(0) == ('{"n":', 5) and forced_text(1) == ('"n":', 5)
    assert forced_text(5) == ("", 5) and forced_text(6) == ("", 6) and forced_text(ACCEPT) == ("", ACCEPT)
    index = build_token_index(VOCAB, EOS)
    assert retokenize(0, '{"n":', VOCAB, index) == ([1, 2, 4], 5)
    assert retokenize(5, "17}", VOCAB, index) == ([7, 8], ACCEPT)
    with pytest.raises(ValueError):
        retokenize(0, "n", VOCAB, index)


def test_the_mask_renormalises_the_legal_tokens_in_their_old_ratio():
    index = build_token_index(VOCAB, EOS)
    p = masked_probs(LOGITS0, index[0])
    assert p[1] == pytest.approx(0.731059, abs=1e-6) and p[0] == pytest.approx(0.268941, abs=1e-6)
    assert [t for t, x in enumerate(p) if x > 0] == [0, 1]
    assert max(range(10), key=LOGITS0.__getitem__) == 3  # 不加约束取最大，是不合法的 "


def test_masking_step_by_step_is_not_conditioning_on_a_grammatical_output():
    # 图的第 ⑤ 步：状态 5 模型给 " 0.6、1 0.3、17 0.1；写了 1 以后 } 0.5，写了 17 以后 0.9，其余的给了不合法的 token（数字合法，模型给 0）；写完 } 以后两边给结束符的概率一样
    index = build_token_index(VOCAB, EOS)
    p5 = [0, 0, 0, 0.6, 0, 0, 0.3, 0.1, 0, 0]
    close = {6: 0.5, 7: 0.9}
    first = masked_probs(log(p5), index[5])
    masked = {t: first[t] * masked_probs(log([0] * 8 + [close[t], 1 - close[t]]), index[6])[8] for t in (6, 7)}
    joint = {t: p5[t] * close[t] for t in (6, 7)}
    assert masked[6] == pytest.approx(0.75) and masked[7] == pytest.approx(0.25)
    assert joint[6] / sum(joint.values()) == pytest.approx(0.625) and joint[7] / sum(joint.values()) == pytest.approx(0.375)


def test_the_figure_three_calls_by_hand_and_none_for_the_forced_part_with_jump_forward():
    plain, n_plain = constrained_greedy(figure_model, VOCAB, EOS)
    jumped, n_jump = constrained_greedy(figure_model, VOCAB, EOS, jump_forward=True)
    assert plain == jumped == [1, 2, 4, 7, 8] and text_of(plain) == '{"n":17}'
    assert (n_plain, n_jump) == (6, 3)


def test_the_output_is_always_grammatical_with_random_logits():
    for seed in range(200):
        tokens, calls = constrained_greedy(random_model(seed), VOCAB, EOS)
        assert walk(0, text_of(tokens)) == ACCEPT and calls == len(tokens) + 1, seed


def test_jump_forward_writes_the_same_text_with_fewer_model_calls():
    for seed in range(200):
        model = random_model(seed)
        plain, n_plain = constrained_greedy(model, VOCAB, EOS)
        jumped, n_jump = constrained_greedy(model, VOCAB, EOS, jump_forward=True)
        head = next(i for i in range(1, len(plain) + 1) if walk(0, text_of(plain[:i])) == 5)
        assert text_of(jumped) == text_of(plain) and jumped[:3] == [1, 2, 4], seed
        assert n_jump == n_plain - head, seed


def test_a_model_that_never_closes_runs_into_max_tokens():
    def loves_digits(tokens):
        return [0, 0, 0, 0, 0, 0, 5, 0, 0, 0]
    with pytest.raises(RuntimeError):
        constrained_greedy(loves_digits, VOCAB, EOS, max_tokens=12)
