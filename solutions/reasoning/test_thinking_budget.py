import pytest

from thinking_budget import ANSWER_PREFIX, END, WAIT, budget_forcing, scripted_thinker


def toy():
    # 和 src/lib/budget-forcing.ts 的 SEGMENTS 一样：先想 8 个，每次「Wait」之后再想 3 个、2 个
    return scripted_thinker([8, 3, 2])


def test_without_a_budget_the_model_ends_by_itself():
    thinking, waits, tail = budget_forcing(toy())
    assert thinking == ["t"] * 8
    assert waits == 0
    assert tail == [END]


def test_the_cap_cuts_the_thinking_and_forces_the_answer_prefix():
    thinking, waits, tail = budget_forcing(toy(), max_think=5)
    assert len(thinking) == 5
    assert waits == 0
    assert tail == [END, ANSWER_PREFIX]


def test_a_cap_equal_to_the_natural_length_is_still_a_cut_and_one_more_is_not():
    assert budget_forcing(toy(), max_think=8)[2] == [END, ANSWER_PREFIX]
    assert budget_forcing(toy(), max_think=9)[2] == [END]


def test_the_floor_suppresses_the_end_and_appends_wait():
    thinking, waits, tail = budget_forcing(toy(), min_think=13)
    assert len(thinking) == 15
    assert waits == 2
    assert [i for i, t in enumerate(thinking) if t == WAIT] == [8, 12]
    assert tail == [END]


def test_ending_exactly_at_the_floor_needs_no_wait():
    assert budget_forcing(toy(), min_think=8)[1] == 0
    assert budget_forcing(toy(), min_think=9)[1] == 1


def test_the_cap_is_never_exceeded_and_the_end_never_comes_before_the_floor():
    for cap in range(1, 20):
        for floor in range(0, cap + 1):
            thinking, waits, tail = budget_forcing(toy(), max_think=cap, min_think=floor)
            assert len(thinking) <= cap
            assert len(thinking) >= floor
            assert waits == thinking.count(WAIT)
            assert tail in ([END], [END, ANSWER_PREFIX])
            if tail == [END, ANSWER_PREFIX]:
                assert len(thinking) == cap


def test_both_set_the_cap_wins_after_one_wait():
    thinking, waits, tail = budget_forcing(toy(), max_think=10, min_think=10)
    assert len(thinking) == 10
    assert waits == 1
    assert tail == [END, ANSWER_PREFIX]


def test_a_floor_above_the_cap_is_rejected():
    with pytest.raises(ValueError):
        budget_forcing(toy(), max_think=5, min_think=6)
