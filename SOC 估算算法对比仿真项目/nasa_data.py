# -*- coding: utf-8 -*-
"""
NASA PCoE B0005 电池数据加载与预处理

数据结构：
    B0005.cycle[i] -> {type: charge/discharge/impedance, data: {...}}
    放电循环 data 字段：
        Voltage_measured / Current_measured / Temperature_measured /
        Current_load / Voltage_load / Time / Capacity(该循环实际放出的安时数)

约定：放电电流 I > 0（NASA 原始数据放电为负，这里取反）。
真值 SOC 定义：放电前满电（前一充电循环充至 4.2V 截止），
    SOC_true(k) = 1 - ∫I dt / Q_actual，Q_actual 取该循环实测放出容量。
"""
import numpy as np
from scipy.io import loadmat


def list_discharge_cycles(mat_path):
    d = loadmat(mat_path)
    cycles = d['B0005']['cycle'][0, 0][0]
    return [i for i in range(len(cycles))
            if str(cycles[i]['type'].ravel()[0]) == 'discharge']


def load_discharge(mat_path, nth):
    """取第 nth 次放电循环（1-based），返回原始不规则采样数据"""
    d = loadmat(mat_path)
    cycles = d['B0005']['cycle'][0, 0][0]
    dis_idx = [i for i in range(len(cycles))
               if str(cycles[i]['type'].ravel()[0]) == 'discharge']
    dd = cycles[dis_idx[nth - 1]]['data'][0, 0]
    t = dd['Time'].ravel().astype(float)
    V = dd['Voltage_measured'].ravel().astype(float)
    I = -dd['Current_measured'].ravel().astype(float)   # 放电为正
    Q_As = dd['Capacity'].ravel()[0] * 3600.0           # Ah -> As
    return dict(t=t, V=V, I=I, Q_As=Q_As, cycle_no=nth)


def load_charge(mat_path, nth):
    """取第 nth 次充电循环（1-based），电流转为'放电为正'约定（充电为负）"""
    d = loadmat(mat_path)
    cycles = d['B0005']['cycle'][0, 0][0]
    chg_idx = [i for i in range(len(cycles))
               if str(cycles[i]['type'].ravel()[0]) == 'charge']
    dd = cycles[chg_idx[nth - 1]]['data'][0, 0]
    t = dd['Time'].ravel().astype(float)
    V = dd['Voltage_measured'].ravel().astype(float)
    I = -dd['Current_measured'].ravel().astype(float)   # 充电为负
    Q_As = -float(np.trapz(I, t))                        # 充入的总安时数
    return dict(t=t, V=V, I=I, Q_As=Q_As, cycle_no=nth)


def build_id_segments(mat_path, nth_discharge):
    """
    组装联合辨识数据（第 nth 次放电 + 随后的第 nth+1 次充电）：
      - 放电段：SOC 1 -> 0（按该循环实际放出容量）
      - 充电段：SOC 0 -> 1（按该循环实际充入容量）
    两段都从长时间静置后开始 -> 极化电压初值取 0。
    充放电电流方向相反 + CV 段电流渐变 -> 打破'恒流放电下 OCV 与慢极化
    不可分'的辨识退化，这是联合辨识的目的。
    """
    raw_d = load_discharge(mat_path, nth_discharge)
    raw_c = load_charge(mat_path, nth_discharge + 1)
    segs = []
    for raw, soc_from in ((raw_d, "discharge"), (raw_c, "charge")):
        t0, t1 = raw['t'][0], raw['t'][-1]
        n = int((t1 - t0)) + 1
        tg = np.arange(n) * 1.0
        Vg = np.interp(tg, raw['t'] - t0, raw['V'])
        Ig = np.interp(tg, raw['t'] - t0, raw['I'])
        cum = np.concatenate([[0.0],
                              np.cumsum((Ig[1:] + Ig[:-1]) / 2 * np.diff(tg))])
        if soc_from == "discharge":
            soc = np.clip(1.0 - cum / raw['Q_As'], 0.0, 1.0)
        else:
            # 充电电流为负 -> cum 为负，取反后从 0 升到 1
            soc = np.clip(-cum / raw['Q_As'], 0.0, 1.0)
        segs.append(dict(t=tg, V=Vg, I=Ig, soc=soc, kind=soc_from))
    return segs


def resample_uniform(rec, dt=1.0):
    """原始采样约 9.4s 且不均匀，插值到均匀网格便于滤波（dt=1s）"""
    t0, t1 = rec['t'][0], rec['t'][-1]
    n = int((t1 - t0) / dt) + 1
    tg = np.arange(n) * dt
    Vg = np.interp(tg, rec['t'] - t0, rec['V'])
    Ig = np.interp(tg, rec['t'] - t0, rec['I'])
    return dict(t=tg, V=Vg, I=Ig, Q_As=rec['Q_As'], cycle_no=rec['cycle_no'])


def true_soc(rec):
    """基于该循环实际容量的 SOC 真值（库仑计基准，工程界通用做法）"""
    I, t = rec['I'], rec['t']
    cum = np.concatenate([[0.0], np.cumsum((I[1:] + I[:-1]) / 2 * np.diff(t))])
    return np.clip(1.0 - cum / rec['Q_As'], 0.0, 1.0)


def estimate_r0(rec_raw):
    """
    用放电起始瞬间的电压跳变估计欧姆内阻 R0：
    电流从 0 突变为 ~2A 的那个采样点，电压突降 ΔV ≈ I*R0
    （采样间隔 ~9s 内快极化 buildup 很小，近似纯欧姆压降）。
    必须用原始不规则采样数据（含放电开始前的静置点）。
    """
    I, V = rec_raw['I'], rec_raw['V']
    for k in range(1, len(I)):
        if I[k] > 0.5 and I[k - 1] < 0.1:
            return float((V[k - 1] - V[k]) / I[k])
    return 0.05  # 找不到跳变点时的保守默认值
