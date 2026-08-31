# -*- coding: utf-8 -*-
"""
Thevenin 模型参数辨识（充放电联合、单调 OCV 约束）

为什么用充放电两段联合辨识？
  - 单独恒流放电时，电流恒定，慢极化电压 U2(t) 与 OCV(SOC(t)) 的形状
    完全耦合（SOC 随时间线性下降），两者不可分，参数辨识退化；
  - 加入充电段（CC-CV，电流方向相反、CV 段电流渐变）后，
    极化电压符号翻转、幅值变化，与 OCV 的耦合被打破，参数可辨识。

方法：联合最小二乘
  - 给定 (R1, tau1, R2, tau2) -> 每段 RC 极化电压用线性滤波器解析算出
  - OCV 用单调折线基（非负权重 -> 物理合理的单调曲线，EKF 收敛前提），
    与 R0 一起以内层带约束线性最小二乘求解
    （R0 由放电瞬间电压跳变单独估计后固定：恒流数据中 R0 与 OCV
    截距不可分）
  - 外层对 4 个非线性参数先粗网格搜索（避免局部极小），再局部精化

方程：V = OCV(s) - I*R0 - U1 - U2，I 放电为正（充电为负）
"""
import numpy as np
from scipy.optimize import least_squares, lsq_linear
from scipy.signal import lfilter
from battery import OCVModel

# SOC 折线节点（低端加密：低 SOC 段 OCV 下降陡峭）
KNOTS = np.array([0.02, 0.05, 0.08, 0.12, 0.16, 0.22, 0.30, 0.40,
                  0.50, 0.60, 0.70, 0.78, 0.84, 0.89, 0.93, 0.96, 0.98])


def ocv_basis(s):
    """[1, relu(s-k1), ..., relu(s-km)] 设计矩阵"""
    s = np.asarray(s, dtype=float)
    cols = [np.ones_like(s)] + [np.maximum(0.0, s - k) for k in KNOTS]
    return np.column_stack(cols)


def _polarization(I, dt, R, tau):
    """一阶 RC 极化电压解析解（离散线性滤波，初值 0）"""
    a = np.exp(-dt / tau)
    b = (1 - a) * R
    return lfilter([b], [1, -a], I)


def _pack(segments):
    soc = np.concatenate([sg["soc"] for sg in segments])
    I = np.concatenate([sg["I"] for sg in segments])
    V = np.concatenate([sg["V"] for sg in segments])
    return soc, I, V


def _solve_linear(soc, I, V, u1, u2, R0):
    """内层：给定极化电压与 R0，解 OCV 系数（非负权重 -> 单调）"""
    A = ocv_basis(soc)
    b = V + u1 + u2 + I * R0
    lb = np.concatenate([[-10.0], np.zeros(len(KNOTS))])
    ub = np.concatenate([[10.0], np.full(len(KNOTS), 5.0)])
    res = lsq_linear(A, b, bounds=(lb, ub), method='bvls')
    return res.x


def identify(segments, dt=1.0, R0=0.05, dis_weight=2.0):
    """
    两阶段辨识：
      阶段1（联合）：放电段与充电段联合最小二乘，确定 RC 参数
        (R1, tau1, R2, tau2)。放电段残差乘 dis_weight 加权——
        EKF 部署在放电工况，分解歧义应偏向放电段精度。
        先粗网格搜索（避免局部极小），再 least_squares 精化。
      阶段2（精修）：固定 RC 参数，仅在放电段重新解 OCV 曲线，
        使 OCV 形状与放电域（测试域）最贴合。
    R0 由放电瞬间电压跳变单独估计后传入（恒流数据中 R0 与 OCV
    截距不可分）。
    返回 (参数 dict, OCVModel, 每段的模型电压列表)。
    """
    soc_all, I_all, V_all = _pack(segments)
    S_all = ocv_basis(soc_all)
    n_dis = len(segments[0]["I"])
    W = np.ones(len(V_all))
    W[:n_dis] = dis_weight

    def _coef_and_Vhat(p, refine_only_dis=False):
        R1, tau1, R2, tau2 = p
        u1s = [_polarization(sg["I"], dt, R1, tau1) for sg in segments]
        u2s = [_polarization(sg["I"], dt, R2, tau2) for sg in segments]
        u1 = np.concatenate(u1s)
        u2 = np.concatenate(u2s)
        coef = _solve_linear(soc_all, I_all, V_all, u1, u2, R0)
        V_hat = S_all @ coef - I_all * R0 - u1 - u2
        return coef, V_hat, (u1s, u2s)

    def fit_rmse(p):
        _, V_hat, _ = _coef_and_Vhat(p)
        return float(np.sqrt(np.mean(((V_all - V_hat) * W) ** 2)))

    # ---- 阶段1a：粗网格搜索 ----
    grid_R1 = [0.01, 0.03, 0.08, 0.15]
    grid_t1 = [10, 30, 60, 120, 200]
    grid_R2 = [0.02, 0.05, 0.10, 0.20]
    grid_t2 = [300, 600, 1200, 2400, 3600]
    best_p, best_r = None, np.inf
    for R1 in grid_R1:
        for tau1 in grid_t1:
            for R2 in grid_R2:
                for tau2 in grid_t2:
                    p = np.array([R1, tau1, R2, tau2])
                    r = fit_rmse(p)
                    if r < best_r:
                        best_p, best_r = p, r

    # ---- 阶段1b：局部精化 ----
    def resid(p):
        _, V_hat, _ = _coef_and_Vhat(p)
        return (V_all - V_hat) * W

    lb = np.array([0.001, 5.0, 0.005, 100.0])
    ub = np.array([0.30, 300.0, 0.30, 5000.0])
    sol = least_squares(resid, best_p, bounds=(lb, ub), method='trf')
    R1, tau1, R2, tau2 = sol.x
    joint_rmse = float(np.sqrt(np.mean((V_all - _coef_and_Vhat(sol.x)[1]) ** 2)))

    # ---- 阶段2：放电段单独精修 OCV ----
    sg = segments[0]
    u1d = _polarization(sg["I"], dt, R1, tau1)
    u2d = _polarization(sg["I"], dt, R2, tau2)
    coef = _solve_linear(sg["soc"], sg["I"], sg["V"], u1d, u2d, R0)
    ocv = OCVModel(coef, KNOTS)

    # 每段模型电压（放电段用精修 OCV；充电段复算显示两阶段的域差异）
    seg_V_hat = []
    k = 0
    for j, sgi in enumerate(segments):
        u1s = _polarization(sgi["I"], dt, R1, tau1)
        u2s = _polarization(sgi["I"], dt, R2, tau2)
        Vh = ocv(sgi["soc"]) - sgi["I"] * R0 - u1s - u2s
        seg_V_hat.append(Vh)
        k += len(sgi["I"])
    dis_rmse = float(np.sqrt(np.mean((sg["V"] - seg_V_hat[0]) ** 2)))

    params = dict(R0=float(R0), R1=float(R1), tau1=float(tau1),
                  R2=float(R2), tau2=float(tau2),
                  C1=float(tau1 / R1), C2=float(tau2 / R2),
                  joint_RMSE_V=joint_rmse, dis_RMSE_V=dis_rmse,
                  grid_RMSE_V=best_r)
    return params, ocv, seg_V_hat
