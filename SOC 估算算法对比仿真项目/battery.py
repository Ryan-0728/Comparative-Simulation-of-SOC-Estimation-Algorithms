# -*- coding: utf-8 -*-
"""
电池模型基础件：OCV-SOC 多项式 + 二阶 RC Thevenin 等效电路模型

等效电路（放电电流 I > 0）：
    V_t = OCV(SOC) - I*R0 - U1 - U2
    U1(k+1) = a1*U1(k) + (1-a1)*R1*I,   a1 = exp(-dt/tau1), tau1 = R1*C1
    U2(k+1) = a2*U2(k) + (1-a2)*R2*I,   a2 = exp(-dt/tau2), tau2 = R2*C2
    SOC(k+1) = SOC(k) - I*dt/Qn
"""
import numpy as np


class OCVModel:
    """
    单调 OCV-SOC 模型（保证物理合理性：SOC 越大电压越高）。

    OCV(s) = c0 + Σ w_i * max(0, s - k_i)，  w_i >= 0
    折线基（一阶 I-spline），非负权重 -> 曲线必然单调不减。
    系数由实测数据辨识得到；deriv() 为分段常数斜率。
    """

    def __init__(self, coeffs, knots):
        self.c0 = float(coeffs[0])
        self.w = np.asarray(coeffs[1:], dtype=float)
        self.knots = np.asarray(knots, dtype=float)

    @property
    def coeffs(self):
        return np.concatenate([[self.c0], self.w])

    def __call__(self, s):
        scalar = np.ndim(s) == 0
        arr = np.atleast_1d(np.asarray(s, dtype=float))
        arr = np.clip(arr, 0.0, 1.0)
        if self.w.size == 0:
            out = np.full_like(arr, self.c0)
        else:
            B = np.column_stack([np.maximum(0.0, arr - k) for k in self.knots])
            out = self.c0 + B @ self.w
        return float(out[0]) if scalar else out

    def deriv(self, s):
        """dOCV/dSOC（分段常数），EKF 观测雅可比需要"""
        scalar = np.ndim(s) == 0
        arr = np.atleast_1d(np.asarray(s, dtype=float))
        arr = np.clip(arr, 0.0, 1.0)
        if self.w.size == 0:
            out = np.zeros_like(arr)
        else:
            out = np.zeros_like(arr)
            for wi, ki in zip(self.w, self.knots):
                out = out + wi * (arr > ki)
        return float(out[0]) if scalar else out


class Thevenin2RC:
    """二阶 RC Thevenin 模型（参数由辨识结果构造，用于模型复算/验证）"""

    def __init__(self, ocv_model, R0, R1, tau1, R2, tau2, Qn, dt):
        self.ocv = ocv_model
        self.R0, self.R1, self.tau1 = R0, R1, tau1
        self.R2, self.tau2 = R2, tau2
        self.Qn, self.dt = Qn, dt
        self.a1 = np.exp(-dt / tau1)
        self.a2 = np.exp(-dt / tau2)

    def simulate(self, soc0, I):
        """开环仿真：给定电流序列，返回端电压/SOC/极化电压轨迹"""
        n = len(I)
        V = np.empty(n)
        soc = np.empty(n)
        u1 = u2 = 0.0
        s = soc0
        for k in range(n):
            V[k] = self.ocv(s) - I[k] * self.R0 - u1 - u2
            soc[k] = s
            s = np.clip(s - I[k] * self.dt / self.Qn, 0.0, 1.0)
            u1 = self.a1 * u1 + (1 - self.a1) * self.R1 * I[k]
            u2 = self.a2 * u2 + (1 - self.a2) * self.R2 * I[k]
        return dict(V=V, soc=soc, U1=None, U2=None)
