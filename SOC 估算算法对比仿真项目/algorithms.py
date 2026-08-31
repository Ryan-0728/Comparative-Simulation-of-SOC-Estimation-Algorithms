# -*- coding: utf-8 -*-
"""
两种 SOC 估算算法：
1. 安时积分法（Coulomb Counting）—— 开环积分，误差随时间累积
2. 扩展卡尔曼滤波（EKF）—— Thevenin 模型 + 端电压观测闭环修正
"""
import numpy as np


# ---------------- 1. 安时积分法 ----------------
def coulomb_counting(I_meas, dt, Qn, soc0):
    """
    SOC(k+1) = SOC(k) - I(k)*dt / Qn，放电电流为正。
    I_meas: 算法侧实际拿到的电流（含传感器噪声与偏置）。
    Qn: 算法使用的容量（若与实际容量不符 -> 系统性累积误差）。
    """
    n = len(I_meas)
    soc = np.empty(n)
    s = soc0
    for k in range(n):
        soc[k] = s
        s = np.clip(s - I_meas[k] * dt / Qn, 0.0, 1.0)
    return soc


# ---------------- 2. 扩展卡尔曼滤波 ----------------
class EKF:
    """
    状态向量 x = [SOC, U1, U2]^T
    状态方程（离散）:
        SOC(k+1) = SOC(k) - I*dt/Qn
        U1(k+1)  = a1*U1(k) + (1-a1)*R1*I
        U2(k+1)  = a2*U2(k) + (1-a2)*R2*I
    观测方程（非线性 -> EKF）:
        V(k) = OCV(SOC) - I*R0 - U1 - U2
    雅可比:
        F = diag(1, a1, a2)
        H = [dOCV/dSOC, -1, -1]
    """

    def __init__(self, ocv_model, soc0, R0, R1, tau1, R2, tau2,
                 Qn, dt=1.0, P0=None, Q=None, R=1e-4):
        self.ocv = ocv_model
        self.R0, self.R1, self.R2 = R0, R1, R2
        self.Qn, self.dt = Qn, dt
        self.a1 = np.exp(-dt / tau1)
        self.a2 = np.exp(-dt / tau2)

        self.x = np.array([float(soc0), 0.0, 0.0])   # [SOC, U1, U2]
        self.P = np.diag([1e-3, 1e-4, 1e-4]) if P0 is None else P0.copy()
        # 过程噪声：SOC 段需足够大以吸收容量失配带来的模型误差
        self.Q = np.diag([5e-8, 1e-6, 1e-6]) if Q is None else Q
        self.R = R                                     # 电压测量噪声方差 (V^2)

    def step(self, I, V_meas):
        # ---------- 预测 ----------
        s, u1, u2 = self.x
        s_pred = s - I * self.dt / self.Qn
        u1_pred = self.a1 * u1 + (1 - self.a1) * self.R1 * I
        u2_pred = self.a2 * u2 + (1 - self.a2) * self.R2 * I
        self.x = np.array([s_pred, u1_pred, u2_pred])

        F = np.diag([1.0, self.a1, self.a2])
        self.P = F @ self.P @ F.T + self.Q

        # ---------- 更新（非线性观测 -> 线性化） ----------
        s, u1, u2 = self.x
        V_pred = self.ocv(s) - I * self.R0 - u1 - u2
        H = np.array([self.ocv.deriv(s), -1.0, -1.0])  # 观测雅可比
        innov = V_meas - V_pred                          # 新息（残差）
        S = H @ self.P @ H + self.R                      # 新息协方差
        K = self.P @ H / S                               # 卡尔曼增益
        self.x = self.x + K * innov
        self.x[0] = np.clip(self.x[0], 0.0, 1.0)
        IKH = np.eye(3) - np.outer(K, H)
        self.P = IKH @ self.P @ IKH.T + K * self.R @ K.T  # Joseph 形式

        return self.x.copy(), innov, np.sqrt(S), np.sqrt(self.P[0, 0])

    def run(self, I_meas, V_meas):
        n = len(I_meas)
        soc = np.empty(n)
        innov = np.empty(n)
        innov_bound = np.empty(n)   # 新息 1σ 理论界
        soc_std = np.empty(n)       # SOC 估计标准差
        for k in range(n):
            x, e, sb, ss = self.step(I_meas[k], V_meas[k])
            soc[k], innov[k], innov_bound[k], soc_std[k] = x[0], e, sb, ss
        return soc, innov, innov_bound, soc_std
