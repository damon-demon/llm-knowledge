from mulberry32 import mulberry32


def take(seed, n):
    rng = mulberry32(seed)
    return [rng() for _ in range(n)]


def test_the_same_first_numbers_as_src_lib_mulberry32_ts_for_seeds_1_and_2026():
    assert take(1, 5) == [0.6270739405881613, 0.002735721180215478, 0.5274470399599522, 0.9810509674716741, 0.9683778982143849]
    assert take(2026, 3) == [0.45540769933722913, 0.30849614599719644, 0.6611574492417276]


def test_the_same_seed_repeats_another_does_not_and_every_number_is_in_0_1():
    assert take(7, 20) == take(7, 20)
    assert take(8, 20) != take(7, 20)
    xs = take(3, 10000)
    assert 0 <= min(xs) and max(xs) < 1
    assert 0.49 < sum(xs) / len(xs) < 0.51
