import math

import pytest

from data_constrained_scaling import (
    FIGURE_EPOCHS,
    FIGURE_RSTARS,
    R_D_STAR,
    R_N_STAR,
    effective_data,
    figure_readouts,
    fmt_value,
    marginal_value,
    max_effective,
    raw_tokens,
    repetitions_for,
)


def test_constants_are_the_fit_of_appendix_a():
    assert (R_D_STAR, R_N_STAR) == (15.387756, 5.309743)
    assert R_D_STAR > R_N_STAR  # 多余的参数比重复的数据衰减得快


def test_raw_tokens_count_every_pass_and_one_epoch_has_no_repeats():
    assert raw_tokens(10.0, 1) == 10.0
    assert raw_tokens(10.0, 4) == 40.0
    with pytest.raises(ValueError, match="epochs = 0.5"):
        raw_tokens(10.0, 0.5)
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="epochs = "):
            raw_tokens(10.0, bad)


def test_no_repeats_is_the_unique_data_and_few_repeats_are_almost_fresh():
    assert effective_data(7.0, 0) == 7.0
    # R_D ≪ R_D* 时 D′ ≈ U_D·(1 + R_D) = D
    assert effective_data(1.0, 0.01) == pytest.approx(1.01, abs=1e-5)
    with pytest.raises(ValueError, match="R_D = -1"):
        effective_data(1.0, -1)
    with pytest.raises(ValueError, match="R_D = -1"):
        marginal_value(-1)
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="R_D = "):
            effective_data(1.0, bad)
        with pytest.raises(ValueError, match="R_D = "):
            marginal_value(bad)
    # R_D* 不是有限的正数（含 0、负数、nan、inf）时四个函数都拒绝，和 effective-data.ts 的 checkStar 一样
    for bad in (0, -5.0, float("nan"), float("inf")):
        for call in (lambda: effective_data(1.0, 1, bad), lambda: marginal_value(1, bad), lambda: max_effective(1.0, bad), lambda: repetitions_for(1.5, bad)):
            with pytest.raises(ValueError, match=r"R_D\* = .* must be positive"):
                call()


def test_effective_data_grows_but_never_reaches_the_ceiling():
    prev = 0.0
    for r_d in [0, 1, 3, 15, 39, 100]:
        d = effective_data(1.0, r_d)
        assert prev < d < max_effective(1.0)
        assert d <= 1 + r_d
        prev = d
    assert effective_data(1.0, 1e4) == pytest.approx(max_effective(1.0), abs=1e-9)
    assert max_effective(2.0) == pytest.approx(2 * 16.387756, abs=1e-12)
    # 式 6 的有效参数量 N′ 是同一个式子换成 U_N、R_N、R_N*：上限 (1 + R_N*)·U_N 小得多
    assert max_effective(1.0, R_N_STAR) == pytest.approx(6.309743, abs=1e-12)


def test_the_fractions_of_raw_tokens_at_4_16_and_40_epochs():
    # 用附录 A 的 R_D*：93.1%、66.1%、37.9%
    assert effective_data(1.0, 3) / 4 == pytest.approx(0.9314, abs=5e-5)
    assert effective_data(1.0, 15) / 16 == pytest.approx(0.6614, abs=5e-5)
    assert effective_data(1.0, 39) / 40 == pytest.approx(0.3792, abs=5e-5)
    # R_D = R_D* 时，重复的 U_D·R_D 个 token 平均每个值 1 − 1/e 个新 token
    rep = effective_data(1.0, R_D_STAR) - 1
    assert rep / R_D_STAR == pytest.approx(1 - math.exp(-1), abs=1e-12)


def test_the_worked_examples_on_the_page():
    # 页面上写出的数，钉到页面的位数（tests/unit/effective-data.test.tsx 里同样的数）
    assert (f"{R_D_STAR:.2f}", f"{R_D_STAR:.3f}", f"{R_N_STAR:.2f}") == ("15.39", "15.388", "5.31")
    # 4 个 epoch：e^(−3/R_D*)、R_D*·(1 − e^(−3/R_D*))、U_D = 100B 时的 D′ 和它占原始 token 的比例
    assert f"{marginal_value(3):.3f}" == "0.823"
    assert f"{R_D_STAR * (1 - marginal_value(3)):.3f}" == "2.726"
    assert (f"{effective_data(100, 3):.1f}", f"{effective_data(100, 3) / 400:.1%}") == ("372.6", "93.1%")
    # 16 个 epoch
    assert (f"{marginal_value(15):.3f}", f"{R_D_STAR * (1 - marginal_value(15)):.3f}") == ("0.377", "9.582")
    assert (f"{effective_data(100, 15):.0f}", f"{effective_data(100, 15) / 1600:.1%}") == ("1058", "66.1%")
    # 降到一半的 R_D、R_D = R_D* 时的 1/e 和 1 − 1/e、U_D = 100B 时的上限
    assert f"{R_D_STAR * math.log(2):.1f}" == "10.7"
    assert (f"{marginal_value(R_D_STAR):.2f}", f"{(effective_data(1.0, R_D_STAR) - 1) / R_D_STAR:.2f}") == ("0.37", "0.63")
    assert f"{max_effective(100):.0f}" == "1639"
    # loss 里数据的一项 B/D′^β：4 个 epoch 时 D′ 少 6.9%，β ≈ 0.353 时这一项大 2.5%
    short = 1 - effective_data(1.0, 3) / 4
    assert (f"{short:.1%}", f"{(1 - short) ** -0.3526596 - 1:.1%}") == ("6.9%", "2.5%")


def test_marginal_value_is_the_slope_of_effective_data():
    # 中心差分：截断误差约 h²/6·|D′′′| < 10⁻¹³，舍入误差约 10⁻¹⁶/h = 10⁻¹⁰，都远小于容差 10⁻⁶
    h = 1e-6
    for r_d in [1.0, 3.0, 15.0, 63.0]:
        slope = (effective_data(1.0, r_d + h) - effective_data(1.0, r_d - h)) / (2 * h)
        assert marginal_value(r_d) == pytest.approx(slope, abs=1e-6)
    assert marginal_value(0) == 1.0
    assert marginal_value(R_D_STAR * math.log(2)) == pytest.approx(0.5, abs=1e-12)
    assert marginal_value(R_D_STAR) == pytest.approx(math.exp(-1), abs=1e-12)
    assert marginal_value(39) == pytest.approx(0.0793, abs=5e-5)


def test_repetitions_for_inverts_effective_data():
    for r_star in FIGURE_RSTARS:
        for r_d in [0, 1, 3, 15, 39, 63]:
            assert repetitions_for(effective_data(1.0, r_d, r_star), r_star) == pytest.approx(r_d, rel=1e-9, abs=1e-9)
    # 4 遍得到 3.726 倍 U_D；要 10 倍就得重复 13.53 次（训 14.53 遍）
    assert repetitions_for(10.0) == pytest.approx(13.5287, abs=1e-4)
    # 上限本身到不了，比它小一点就要重复上百次
    with pytest.raises(ValueError, match=r"D'/U_D = 16.387756 is not in \[1, 1 \+ R_D\*\)"):
        repetitions_for(1 + R_D_STAR)
    assert repetitions_for(16.38) == pytest.approx(116.8, abs=0.05)
    with pytest.raises(ValueError, match="D'/U_D = 0.5"):
        repetitions_for(0.5)


def test_figure_readouts_match_the_page():
    # 和 src/lib/effective-data.ts、tests/unit/effective-data.test.tsx 里的数一样
    assert FIGURE_EPOCHS == (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)
    assert FIGURE_RSTARS == (5, 10, 15.4, 20, 30)
    assert figure_readouts(4, 15.4) == {"rep": "3", "raw": "4", "eff": "3.73", "ratio": "93.1%", "marg": "0.823", "cap": "16.4"}
    assert figure_readouts(1, 5) == {"rep": "0", "raw": "1", "eff": "1.00", "ratio": "100.0%", "marg": "1.000", "cap": "6.0"}
    assert figure_readouts(64, 5) == {"rep": "63", "raw": "64", "eff": "6.00", "ratio": "9.4%", "marg": "3.37×10⁻⁶", "cap": "6.0"}
    assert figure_readouts(64, 30) == {"rep": "63", "raw": "64", "eff": "27.33", "ratio": "42.7%", "marg": "0.122", "cap": "31.0"}
    assert figure_readouts(16, 15.4) == {"rep": "15", "raw": "16", "eff": "10.59", "ratio": "66.2%", "marg": "0.378", "cap": "16.4"}
    # 不小于 0.001 写三位小数，更小的写成 a.bc×10⁻ⁿ
    assert fmt_value(0.001) == "0.001"
    assert fmt_value(0.0012) == "0.001"
    assert fmt_value(0.00099) == "9.90×10⁻⁴"
    assert fmt_value(0.0005) == "5.00×10⁻⁴"
    with pytest.raises(ValueError, match="value 0"):
        fmt_value(0)
    with pytest.raises(ValueError, match="value 1.5"):
        fmt_value(1.5)
