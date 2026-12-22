"""Shampoo、Adafactor 和 SOAP 的一步（shampoo-soap 的手撕，本页可选），NumPy。

shampoo_step 照 1802.09568 v2 的算法 1（左右两个累积量、两边各取 −1/4 次幂），adafactor_step 照 `torch.optim.Adafactor`（`torch` 2.12.0、2.15.0 的写法一样，
二阶矩只存每行、每列的均值，和 1804.04235 算法 4 存和是同一个估计），soap_step 照 2409.11321 v2 的算法 3（在 Shampoo 的特征基里做 Adam）。
测试拿 float64 的 `torch.optim.Adafactor` 逐步核对 adafactor_step；`torch` 没有 Shampoo 和 SOAP，这两个按论文的式子和性质核对。
"""
import math
import numbers

import numpy as np


def _num(x):
    """int、float 和 NumPy 的数都算，bool 不算"""
    return isinstance(x, numbers.Real) and not isinstance(x, (bool, np.bool_))


def _rms(X):
    return math.sqrt(float(np.mean(X * X)))


def _check_matrix(*mats):
    for X in mats:
        if np.ndim(X) != 2 or not np.all(np.isfinite(X)):
            raise ValueError(f'expected a finite 2-D matrix, got shape {np.shape(X)}')
        if np.size(X) == 0:
            raise ValueError(f'expected a non-empty matrix, got shape {np.shape(X)}')


def _check_shape(X, shape, name):
    if np.shape(X) != shape:
        raise ValueError(f'{name} must have shape {shape}, got {np.shape(X)}')


def _check_lr(lr):
    if not (_num(lr) and lr > 0 and math.isfinite(lr)):
        raise ValueError(f'the learning rate must be a positive finite number, got {lr!r}')


def _check_sym(A):
    _check_matrix(A)
    if A.shape[0] != A.shape[1] or not np.allclose(A, A.T, rtol=0, atol=1e-12 * max(1.0, float(np.abs(A).max()))):
        raise ValueError(f'expected a symmetric square matrix, got shape {A.shape}')


def _check_spd(A):
    _check_sym(A)
    if np.linalg.eigvalsh(A).min() <= 0:
        raise ValueError('a negative power needs a positive definite matrix')


def _check_adafactor(t, lr, eps1, eps2, d):
    if not (_num(t) and math.isfinite(t) and t == int(t) and t >= 1):
        raise ValueError(f'the step count starts at 1, got {t!r}')
    _check_lr(lr)
    for name, x in (('eps1', eps1), ('eps2', eps2)):
        if not (_num(x) and x > 0 and math.isfinite(x)):
            raise ValueError(f'{name} must be a positive finite number, got {x!r}')
    if not (_num(d) and d >= 1 and math.isfinite(d)):
        raise ValueError(f'the clipping threshold d must be a finite number >= 1, got {d!r}')


def _check_soap(lr, beta1, beta2, eps):
    _check_lr(lr)
    for name, b in (('beta1', beta1), ('beta2', beta2)):
        if not (_num(b) and 0 <= b < 1):
            raise ValueError(f'{name} must be in [0, 1), got {b!r}')
    if not (_num(eps) and eps > 0 and math.isfinite(eps)):
        raise ValueError(f'eps must be a positive finite number, got {eps!r}')


# @region:main
def mat_power(A, p):
    # @step:1 对称正定矩阵的 p 次幂，先做特征分解，每个特征值取 p 次幂
    if not (_num(p) and math.isfinite(p)):
        raise ValueError(f'the power must be a finite number, got {p!r}')
    _check_spd(A)
    lam, Q = np.linalg.eigh(A)
    return (Q * lam ** p) @ Q.T


def shampoo_step(W, G, L, R, lr):
    # @step:2 左右两个累积量，L 是 d_out × d_out、R 是 d_in × d_in（1802.09568 算法 1）
    _check_matrix(W, G, L, R)
    d_out, d_in = G.shape
    _check_shape(W, (d_out, d_in), 'W')
    _check_shape(L, (d_out, d_out), 'L')
    _check_shape(R, (d_in, d_in), 'R')
    _check_lr(lr)
    L = L + G @ G.T
    R = R + G.T @ G
    # 💡 两边各取 −1/4 次幂，合起来是 L ⊗ R 的 −1/4 次幂
    W = W - lr * mat_power(L, -0.25) @ G @ mat_power(R, -0.25)
    return W, L, R


def adafactor_step(W, G, r, c, t, lr=1e-2, eps1=1e-30, eps2=1e-3, d=1.0):
    # @step:3 二阶矩只存每行、每列的均值，β̂₂ = 1 − t^(−0.8)
    _check_matrix(W, G, r, c)
    d_out, d_in = G.shape
    _check_shape(W, (d_out, d_in), 'W')
    _check_shape(r, (d_out, 1), 'r')
    _check_shape(c, (1, d_in), 'c')
    _check_adafactor(t, lr, eps1, eps2, d)
    w = t ** -0.8
    r = (1 - w) * r + w * (G * G).mean(axis=1, keepdims=True)
    c = (1 - w) * c + w * (G * G).mean(axis=0, keepdims=True)
    V = r @ c / max(r.mean(), eps1)
    # @step:4 相对步长；更新的均方根超过 d 时缩回 d
    U = G / np.maximum(np.sqrt(V), eps1)
    alpha = max(eps2, _rms(W)) * min(lr, 1 / math.sqrt(t))
    W = W - alpha / max(1.0, _rms(U) / d) * U
    return W, r, c


def soap_step(W, G, M, V, QL, QR, lr, beta1, beta2, eps):
    # @step:5 在 Shampoo 的特征基里做 Adam（2409.11321 算法 3）；动量存在原来的坐标里
    _check_matrix(W, G, M, V, QL, QR)
    d_out, d_in = G.shape
    for X, name in ((W, 'W'), (M, 'M'), (V, 'V')):
        _check_shape(X, (d_out, d_in), name)
    _check_shape(QL, (d_out, d_out), 'QL')
    _check_shape(QR, (d_in, d_in), 'QR')
    _check_soap(lr, beta1, beta2, eps)
    M = beta1 * M + (1 - beta1) * G
    Gr = QL.T @ G @ QR
    V = beta2 * V + (1 - beta2) * Gr * Gr
    N = (QL.T @ M @ QR) / (np.sqrt(V) + eps)
    # ⚠️ 转回原来的坐标
    W = W - lr * QL @ N @ QR.T
    return W, M, V
# @endregion


def soap_factors(L, R, G, beta2):
    """SOAP 每步也更新 L、R（指数移动平均），每 f 步取一次它们的特征向量当新的基（2409.11321 算法 3 的最后几行）"""
    _check_matrix(L, R, G)
    _check_shape(L, (G.shape[0],) * 2, 'L')
    _check_shape(R, (G.shape[1],) * 2, 'R')
    if not (_num(beta2) and 0 <= beta2 < 1):
        raise ValueError(f'beta2 must be in [0, 1), got {beta2!r}')
    return beta2 * L + (1 - beta2) * G @ G.T, beta2 * R + (1 - beta2) * G.T @ G


def eigenbasis(A):
    """对称矩阵的特征向量（按列），SOAP 的 QL、QR"""
    _check_sym(A)
    return np.linalg.eigh(A)[1]


STATE = ('AdamW', 'Adafactor', 'Shampoo', 'SOAP', 'Muon')


def state_floats(method, d_out, d_in, block=None):
    """一个 d_out × d_in 矩阵（d_out 行）的优化器状态有多少个数（不算权重本身）。AdamW 存 m、v；Adafactor 只存行、列（不带动量）；
    Shampoo 存 L、R（block 给定时按 block × block 切块，每块各存自己的 L、R）；SOAP 存 m、v、L、R 和两个特征基；Muon 只存动量"""
    if method not in STATE:
        raise ValueError(f'method must be one of {STATE}, got {method!r}')
    for x in (d_out, d_in):
        if not (_num(x) and math.isfinite(x) and x == int(x) and x >= 1):
            raise ValueError(f'd_out and d_in must be positive integers, got {x!r}')
    if block is not None and not (method == 'Shampoo' and _num(block) and math.isfinite(block) and block == int(block) and block >= 1 and d_out % block == 0 and d_in % block == 0):
        raise ValueError(f'blocking is for Shampoo with a block size dividing d_out and d_in, got {block!r}')
    if method == 'AdamW':
        return 2 * d_out * d_in
    if method == 'Adafactor':
        return d_out + d_in
    if method == 'Shampoo':
        if block is None:
            return d_out * d_out + d_in * d_in
        return (d_out // block) * (d_in // block) * 2 * block * block
    if method == 'SOAP':
        return 2 * d_out * d_in + 2 * (d_out * d_out + d_in * d_in)
    return d_out * d_in
