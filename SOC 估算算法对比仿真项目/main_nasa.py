# -*- coding: utf-8 -*-
"""
项目三：SOC 估算算法对比（真实 NASA B0005 数据）

流程：
  1. 加载 NASA PCoE B0005 电池数据（18650，额定 2Ah，4.2V 充满）
  2. 用第 99 次放电 + 第 100 次充电池联合辨识 Thevenin 2RC 模型
     参数与 OCV-SOC 曲线（两阶段：联合定 RC -> 放电段精修 OCV）
  3. 在第 100 次放电循环上运行两种算法（同一数据、同一误差条件）：
       - 安时积分法：只用铭牌容量 2Ah（无容量标定的常见做法）
       - EKF：同样的铭牌容量 + 辨识模型，靠端电压观测闭环修正
  4. 对比相对 SOC 真值的误差，输出指标与图表
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from nasa_data import (load_discharge, resample_uniform, true_soc,
                       estimate_r0, build_id_segments)
from identify import identify
from algorithms import coulomb_counting, EKF
from battery import Thevenin2RC

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

MAT = "E:/项目/项目（数据分析）/B0005.mat"
BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "output")
os.makedirs(OUT, exist_ok=True)

Q_RATED = 2.0 * 3600.0     # 铭牌容量 2Ah -> 7200 As（算法侧唯一可用容量信息）
DT = 1.0

# ================= 1. 参数辨识（第 99 次放电 + 第 100 次充电联合） =================
# 模拟真实 BMS：用测试循环之前最近一次完整的充放电数据离线刷新模型参数
N_ID = 99          # 辨识用的放电循环号（测试循环为 100，紧邻）
raw_id = load_discharge(MAT, nth=N_ID)
R0 = estimate_r0(raw_id)          # 欧姆内阻：放电瞬间电压跳变
segments = build_id_segments(MAT, N_ID)
params, ocv, seg_V_fit = identify(segments, dt=DT, R0=R0)

print("=" * 62)
print(f"步骤1：Thevenin 模型参数辨识（第 {N_ID} 次放电 + 第 {N_ID+1} 次充电联合）")
print("=" * 62)
for k, v in params.items():
    print(f"  {k:<12} {v:.6g}")
print(f"  辨识放电段容量(第{N_ID}次)  {raw_id['Q_As']/3600:.4f} Ah")

# ================= 2. 测试数据（第 100 次放电） =================
rec = resample_uniform(load_discharge(MAT, nth=100), dt=DT)
t, V_meas, I_meas = rec["t"], rec["V"], rec["I"]
soc_true = true_soc(rec)
Q_actual = rec["Q_As"]
print(f"\n测试循环：第 100 次放电，实际放出容量 {Q_actual/3600:.4f} Ah "
      f"(铭牌 2Ah，衰减 {(1 - Q_actual/7200)*100:.1f}%)")

# ================= 3. 安时积分法（铭牌容量 + 实测电流） =================
soc_cc = coulomb_counting(I_meas, DT, Q_RATED, soc0=1.0)

# ================= 4. EKF（同样的铭牌容量 + 辨识模型） =================
# Q(SOC过程噪声) 取 5e-6：大到能吸收容量失配（实际 1.486Ah vs 铭牌 2Ah）
# 带来的模型漂移；R(电压噪声) 0.006V 近似真实传感器噪声。
ekf = EKF(ocv, soc0=1.0,
          R0=params["R0"], R1=params["R1"], tau1=params["tau1"],
          R2=params["R2"], tau2=params["tau2"],
          Qn=Q_RATED, dt=DT,
          P0=np.diag([1e-3, 1e-4, 1e-4]),
          Q=np.diag([5e-6, 1e-6, 1e-6]),
          R=0.006 ** 2)
soc_ekf, innov, innov_bound, soc_std = ekf.run(I_meas, V_meas)

# ================= 5. 误差指标 =================
def metrics(est, ref):
    e = (est - ref) * 100.0
    return dict(RMSE=float(np.sqrt(np.mean(e ** 2))),
                MAE=float(np.mean(np.abs(e))),
                MaxAE=float(np.max(np.abs(e))),
                Final=float(e[-1]))

m_cc, m_ekf = metrics(soc_cc, soc_true), metrics(soc_ekf, soc_true)

report = "\n".join([
    "=" * 64,
    "SOC 估算误差对比（NASA B0005 第 100 次放电，单位：百分点）",
    "两种算法均只使用铭牌容量 2Ah（实际容量已衰减至 "
    f"{Q_actual/3600:.3f} Ah）",
    "=" * 64,
    f"{'算法':<14}{'RMSE':>10}{'MAE':>10}{'MaxAE':>10}{'末态误差':>10}",
    f"{'安时积分法':<14}{m_cc['RMSE']:>10.2f}{m_cc['MAE']:>10.2f}"
    f"{m_cc['MaxAE']:>10.2f}{m_cc['Final']:>+10.2f}",
    f"{'EKF':<14}{m_ekf['RMSE']:>10.2f}{m_ekf['MAE']:>10.2f}"
    f"{m_ekf['MaxAE']:>10.2f}{m_ekf['Final']:>+10.2f}",
    "-" * 64,
    f"真值 SOC   : 100.0% -> {soc_true[-1]*100:.1f}%",
    f"安时积分   : 100.0% -> {soc_cc[-1]*100:.1f}%  (容量失配 -> 误差累积)",
    f"EKF        : 100.0% -> {soc_ekf[-1]*100:.1f}%  (电压观测闭环修正)",
    "-" * 64,
    f"辨识模型电压拟合 RMSE: 联合 {params['joint_RMSE_V']*1000:.1f} mV / "
    f"放电段精修后 {params['dis_RMSE_V']*1000:.1f} mV",
    f"新息落入 ±3σ 比例   : {np.mean(np.abs(innov) < 3*innov_bound)*100:.1f}%"
    "（应接近 99.7%，滤波一致）",
])
print("\n" + report)
with open(os.path.join(OUT, "metrics.txt"), "w", encoding="utf-8") as f:
    f.write(report + "\n")

# ================= 6. 绘图 =================
# 图1：辨识结果 —— 放电段+充电段 模型电压 vs 实测电压 + OCV 曲线
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for sg, Vf in zip(segments, seg_V_fit):
    lbl = "实测电压(放电段)" if sg["kind"] == "discharge" else "实测电压(充电段)"
    ax[0].plot(sg["t"], sg["V"], lw=0.8, label=lbl)
    ax[0].plot(sg["t"], Vf, "--", lw=1.2)
ax[0].set_xlabel("时间 (s)")
ax[0].set_ylabel("电压 (V)")
ax[0].set_title(f"模型辨识拟合（虚线为模型；放电段 RMSE="
                f"{params['dis_RMSE_V']*1000:.0f} mV）")
ax[0].legend()
ax[0].grid(alpha=0.3)
s_grid = np.linspace(0, 1, 100)
ax[1].plot(s_grid, ocv(s_grid), lw=1.5, color="tab:red")
ax[1].set_xlabel("SOC")
ax[1].set_ylabel("OCV (V)")
ax[1].set_title("辨识得到的 OCV-SOC 曲线（单调约束）")
ax[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_模型辨识.png"), dpi=150)

# 图2：测试工况数据
fig, ax = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
ax[0].plot(t, I_meas, lw=0.8, color="tab:blue")
ax[0].set_ylabel("放电电流 I (A)")
ax[0].set_title("NASA B0005 第 100 次放电循环（2A 恒流放电至 2.7V 后静置）")
ax[0].grid(alpha=0.3)
ax[1].plot(t, V_meas, lw=0.8, color="tab:red")
ax[1].set_ylabel("端电压 V (V)")
ax[1].set_xlabel("时间 (s)")
ax[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_测试数据.png"), dpi=150)

# 图3：SOC 对比 + 误差（核心图）
fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
ax[0].plot(t, soc_true * 100, "k", lw=2, label="SOC 真值（按实际放出容量）")
ax[0].plot(t, soc_cc * 100, color="tab:orange", lw=1.2, label="安时积分法")
ax[0].plot(t, soc_ekf * 100, color="tab:green", lw=1.2, ls="--", label="EKF")
ax[0].set_ylabel("SOC (%)")
ax[0].set_title("SOC 估算对比：安时积分法 vs EKF"
                "（两者均只知铭牌容量 2Ah，实际 1.486Ah）")
ax[0].legend()
ax[0].grid(alpha=0.3)

e_cc = (soc_cc - soc_true) * 100
e_ekf = (soc_ekf - soc_true) * 100
ax[1].plot(t, e_cc, color="tab:orange",
           label=f"安时积分误差 (RMSE={m_cc['RMSE']:.2f})")
ax[1].plot(t, e_ekf, color="tab:green",
           label=f"EKF误差 (RMSE={m_ekf['RMSE']:.2f})")
ax[1].axhline(0, color="k", lw=0.8)
ax[1].set_ylabel("SOC 误差 (百分点)")
ax[1].set_xlabel("时间 (s)")
ax[1].legend()
ax[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig3_SOC对比.png"), dpi=150)

# 图4：EKF 内部行为
fig, ax = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
ax[0].plot(t, innov, lw=0.5, color="tab:blue", label="电压新息")
ax[0].plot(t, 3 * innov_bound, "r--", lw=1, label="±3σ 理论界")
ax[0].plot(t, -3 * innov_bound, "r--", lw=1)
ax[0].set_ylabel("新息 (V)")
ax[0].set_title("EKF 新息一致性检验（应基本落在 ±3σ 内）")
ax[0].legend()
ax[0].grid(alpha=0.3)
ax[1].plot(t, soc_ekf * 100, "g", lw=1.2, label="EKF 估计")
ax[1].fill_between(t, (soc_ekf - 3 * soc_std) * 100,
                   (soc_ekf + 3 * soc_std) * 100,
                   color="tab:green", alpha=0.2, label="±3σ 协方差带")
ax[1].plot(t, soc_true * 100, "k", lw=1.5, label="真值")
ax[1].set_ylabel("SOC (%)")
ax[1].set_xlabel("时间 (s)")
ax[1].legend()
ax[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig4_EKF分析.png"), dpi=150)

print(f"\n图表已保存至: {OUT}")
