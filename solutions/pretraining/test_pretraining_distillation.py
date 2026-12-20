import math

import pytest
import torch
import torch.nn.functional as F

from pretraining_distillation import (
    TOY_K,
    TOY_TARGET,
    TOY_TEACHER,
    figure_readouts,
    full_storage_bytes,
    kd_loss,
    teacher_topk,
    topk_kd_loss,
    topk_storage_bytes,
)

# 两个位置、6 个 token 的老师和学生（float64），学生和老师差得不少
TEACHER = torch.tensor([[2.0, 1.0, 0.5, -0.5, -1.0, -2.0], [0.0, 1.5, -0.5, 1.0, -1.5, 0.5]], dtype=torch.float64)
STUDENT = torch.tensor([[0.5, 1.5, -1.0, 0.0, 0.5, -0.5], [1.0, 0.0, 0.5, -1.0, 0.0, 1.5]], dtype=torch.float64)
TARGETS = torch.tensor([1, 3])
# 下面的比较都用 rtol=0、atol=1e-12：全是 float64，softmax、log 和求和的舍入在 1e-15 量级，
# 1e-12 留足余量，又远小于写错的版本差出的量


def grad_of(f, z):
    z = z.clone().requires_grad_(True)
    f(z).backward()
    return z.grad


def test_kd_loss_is_the_forward_kl_teacher_to_student_and_zero_when_they_are_equal():
    p_t, p_s = TEACHER.softmax(-1), STUDENT.softmax(-1)
    forward = (p_t * (p_t.log() - p_s.log())).sum(-1).mean()
    reverse = (p_s * (p_s.log() - p_t.log())).sum(-1).mean()
    torch.testing.assert_close(kd_loss(STUDENT, TEACHER), forward, rtol=0, atol=1e-12)
    # 两个方向在这个例子上差得多：写反了测得出来
    assert abs(forward.item() - reverse.item()) > 0.05
    assert abs(kd_loss(TEACHER, TEACHER).item()) < 1e-12
    assert kd_loss(STUDENT, TEACHER).item() > 0


def test_at_tau_1_the_gradient_on_the_student_logits_is_p_s_minus_p_t_over_the_positions():
    g = grad_of(lambda z: kd_loss(z, TEACHER), STUDENT)
    torch.testing.assert_close(g, (STUDENT.softmax(-1) - TEACHER.softmax(-1)) / 2, rtol=0, atol=1e-12)


def test_tau_divides_both_sides_and_tau_squared_keeps_the_gradient_at_tau_times_the_difference():
    for tau in (0.5, 2.0, 4.0):
        p_t, p_s = (TEACHER / tau).softmax(-1), (STUDENT / tau).softmax(-1)
        want = tau**2 * (p_t * (p_t.log() - p_s.log())).sum(-1).mean()
        torch.testing.assert_close(kd_loss(STUDENT, TEACHER, tau=tau), want, rtol=0, atol=1e-12)
        # KL(p_T^τ ‖ p_S^τ) 对 z_S 的梯度是 (p_S^τ − p_T^τ)/τ，乘 τ² 以后是 τ·(p_S^τ − p_T^τ)，再按 2 个位置平均
        g = grad_of(lambda z: kd_loss(z, TEACHER, tau=tau), STUDENT)
        torch.testing.assert_close(g, tau * (p_s - p_t) / 2, rtol=0, atol=1e-12)


def test_lambda_0_is_the_cross_entropy_on_the_data_and_lambda_mixes_the_two_losses():
    ce = F.cross_entropy(STUDENT, TARGETS)
    torch.testing.assert_close(kd_loss(STUDENT, TEACHER, lam=0.0, targets=TARGETS), ce, rtol=0, atol=1e-12)
    soft = kd_loss(STUDENT, TEACHER, tau=2.0)
    mixed = kd_loss(STUDENT, TEACHER, tau=2.0, lam=0.3, targets=TARGETS)
    torch.testing.assert_close(mixed, 0.7 * ce + 0.3 * soft, rtol=0, atol=1e-12)
    # 交叉熵用的是 τ = 1 的学生分布，不随 τ 变
    torch.testing.assert_close(kd_loss(STUDENT, TEACHER, tau=3.0, lam=0.0, targets=TARGETS), ce, rtol=0, atol=1e-12)
    # 三维的 logit（batch、序列、词表）也能算
    s3, t3 = STUDENT.unsqueeze(0), TEACHER.unsqueeze(0)
    torch.testing.assert_close(kd_loss(s3, t3, lam=0.5, targets=TARGETS.unsqueeze(0)), 0.5 * ce + 0.5 * kd_loss(STUDENT, TEACHER), rtol=0, atol=1e-12)


def test_teacher_topk_keeps_the_k_largest_log_probabilities_over_the_full_vocabulary():
    idx, lp = teacher_topk(TEACHER, 2)
    assert idx.tolist() == [[0, 1], [1, 3]]
    torch.testing.assert_close(lp, F.log_softmax(TEACHER, -1).gather(-1, idx), rtol=0, atol=0)
    assert teacher_topk(TEACHER, 4)[0].shape == (2, 4)
    # 和 kd-targets.ts 的 kdTopK 一样：k 是 1 到词表大小（这里是 6）的整数
    for k in (0, 7, 2.5):
        with pytest.raises(ValueError, match=f"k = {k} is not in"):
            teacher_topk(TEACHER, k)


def test_with_k_equal_to_the_vocabulary_both_top_k_losses_equal_full_distillation():
    idx, lp = teacher_topk(TEACHER, 6)
    full = kd_loss(STUDENT, TEACHER)
    for mode in ("renorm", "bucket"):
        torch.testing.assert_close(topk_kd_loss(STUDENT, idx, lp, mode), full, rtol=0, atol=1e-12)
        g = grad_of(lambda z: topk_kd_loss(z, idx, lp, mode), STUDENT)
        torch.testing.assert_close(g, grad_of(lambda z: kd_loss(z, TEACHER), STUDENT), rtol=0, atol=1e-12)


def test_renormalising_divides_the_kept_probabilities_by_their_sum_and_pushes_the_tail_towards_zero():
    idx, lp = teacher_topk(TEACHER, 3)
    q = lp.exp() / lp.exp().sum(-1, keepdim=True)
    p_s = STUDENT.softmax(-1)
    want = (q * (q.log() - p_s.gather(-1, idx).log())).sum(-1).mean()
    torch.testing.assert_close(topk_kd_loss(STUDENT, idx, lp, "renorm"), want, rtol=0, atol=1e-12)
    # 梯度是 p_S − q̃：前 k 个以外的 token 是 p_S 本身，学生等于老师时也不是 0
    target = torch.zeros_like(p_s).scatter(-1, idx, q)
    torch.testing.assert_close(grad_of(lambda z: topk_kd_loss(z, idx, lp, "renorm"), STUDENT), (p_s - target) / 2, rtol=0, atol=1e-12)
    g_t = grad_of(lambda z: topk_kd_loss(z, idx, lp, "renorm"), TEACHER)
    p_t = TEACHER.softmax(-1)
    tail = torch.ones_like(p_t, dtype=torch.bool).scatter(-1, idx, False)
    torch.testing.assert_close(g_t[tail], p_t[tail] / 2, rtol=0, atol=1e-12)


def test_the_bucket_compares_the_teachers_leftover_mass_with_the_students():
    idx, lp = teacher_topk(TEACHER, 3)
    p_t, p_s = TEACHER.softmax(-1), STUDENT.softmax(-1)
    tail = torch.ones_like(p_t, dtype=torch.bool).scatter(-1, idx, False)
    r_t, r_s = (p_t * tail).sum(-1), (p_s * tail).sum(-1)
    kept = (p_t.gather(-1, idx) * (p_t.gather(-1, idx).log() - p_s.gather(-1, idx).log())).sum(-1)
    want = (kept + r_t * (r_t.log() - r_s.log())).mean()
    torch.testing.assert_close(topk_kd_loss(STUDENT, idx, lp, "bucket"), want, rtol=0, atol=1e-12)
    # 前 k 个上梯度是 p_S − p_T，前 k 个以外是 p_S·(1 − r_T/r_S)：按学生自己的比例分，总量对上就停
    g = grad_of(lambda z: topk_kd_loss(z, idx, lp, "bucket"), STUDENT)
    want_g = torch.where(tail, p_s * (1 - r_t / r_s).unsqueeze(-1), p_s - p_t) / 2
    torch.testing.assert_close(g, want_g, rtol=0, atol=1e-12)
    # 学生等于老师时梯度是 0
    assert grad_of(lambda z: topk_kd_loss(z, idx, lp, "bucket"), TEACHER).abs().max().item() < 1e-12


def test_an_unknown_mode_is_an_error():
    idx, lp = teacher_topk(TEACHER, 3)
    with pytest.raises(ValueError):
        topk_kd_loss(STUDENT, idx, lp, "renormalise")


def test_storage_counts_the_indices_and_the_probabilities():
    assert topk_storage_bytes(1, 64) == 384
    assert topk_storage_bytes(1, 100) == 600  # k 真的被用到（不是写死的 64）
    assert topk_storage_bytes(1, 64, idx_bytes=0) == 128
    assert topk_storage_bytes(1, 64, prob_bytes=4) == 512
    assert topk_storage_bytes(10**12, 64) == 384 * 10**12
    assert full_storage_bytes(1, 250_000) == 500_000
    assert full_storage_bytes(10**12, 250_000) == 5 * 10**17
    assert full_storage_bytes(1, 250_000, prob_bytes=4) == 10**6
    assert full_storage_bytes(1, 1000) == 2000
    # 页面上的「约 1/1300」：500000 / 384 = 1302.08
    assert round(full_storage_bytes(1, 250_000) / topk_storage_bytes(1, 64)) == 1302


def test_the_figure_readouts_match_the_page():
    r = figure_readouts()
    assert TOY_K == 3 and TOY_TARGET == 1
    assert TOY_TEACHER.dtype == torch.float64
    # 页面和图里写到两位小数：1.5、0、0.46、0；前 3 个之和 0.77，桶里 0.23
    assert {k: round(v, 2) for k, v in r["grad"].items()} == {"hard": 1.5, "soft": 0.0, "renorm": 0.46, "rest": 0.0}
    # 这几个数在 float64 里只差舍入：1e-12 远大于舍入误差，又远小于两位小数的间距
    assert math.isclose(r["grad"]["renorm"], 2 * (1 - 0.77), rel_tol=0, abs_tol=1e-12)
    assert math.isclose(r["grad"]["hard"], 1.5, rel_tol=0, abs_tol=1e-12)
    assert r["grad"]["soft"] < 1e-12 and r["grad"]["rest"] < 1e-12
    assert math.isclose(r["kept"], 0.77, rel_tol=0, abs_tol=1e-12)
    assert math.isclose(r["rest"], 0.23, rel_tol=0, abs_tol=1e-12)
