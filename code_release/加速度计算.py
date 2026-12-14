# -*- coding: utf-8 -*-
"""
加速度计算工具
--------------
从车辆轨迹 CSV 计算每辆车逐帧的纵向加速度和分量加速度。

⚠️ 重要说明：
    csv 里的 speed(km/h) 列是逐帧从像素位移算的，像素抖动在 30Hz 下会被放大成
    ±27 m/s² 的速度噪声，直接差分完全不可用。
    本脚本改用【位置梯度法】：由 x/y 坐标(m) 求一阶导得真实速度，做滑动平均
    滤波后再求一阶导得加速度。中段加速度 std 约 ±2 m/s²，符合正常驾驶特征。

算法：
    dx = gradient(x_m, dt); dy = gradient(y_m, dt)
    v_ms = sqrt(dx^2 + dy^2)             # 真实速度 m/s
    v_ms_s = moving_average(v_ms, w)     # 滑动平均（窗口默认15帧≈0.5s）
    a_long = gradient(v_ms_s, dt)        # 纵向加速度 m/s^2
    accel_x = gradient(gradient(smooth(x_m), dt), dt)   # x 向加速度
    accel_y = gradient(gradient(smooth(y_m), dt), dt)

操作：
    1. 选择包含 *_masked_tracked.csv 的文件夹（批量）或单个文件
    2. 自动逐文件处理，按 VehicleID 分组
    3. 输出到同目录下的 加速度结果/ 子文件夹
"""
import os
import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import filedialog

# ── 可调参数 ────────────────────────────────────────────────
SMOOTH_WINDOW = 15          # 加速度平滑窗口（帧），默认15帧≈0.5s。窗口越大越平滑但越滞后
SPEED_WINDOW = 0            # 速度平滑窗口（帧），0=与加速度窗口相同；设小值可让速度保留更多细节
MIN_FRAMES = 20             # 帧数小于此值的车辆跳过（轨迹太短算不准）
FPS = 29.97                 # 帧率
# 加速度限幅：低质量数据（检测框抖动大）即便平滑后仍会残留飞天值，
# 对 |a|>CLIP_ACCEL 的点截断到 ±CLIP_ACCEL。仅当窗口≥CLIP_WINDOW_THRESH 时启用。
CLIP_ACCEL = 4.0            # 限幅阈值 m/s²
CLIP_WINDOW_THRESH = 61     # 窗口≥此值视为低质量数据，启用限幅（广园15/31不限幅，龙潭61启用）
MAX_SPEED_DESPIKE = 140     # 速度飞天段剔除阈值(km/h)，龙潭数据改为120(剔除>120的飞天点并用周围值插值)


def moving_average(a, w=SMOOTH_WINDOW):
    """居中滑动平均，边界用最近有效值填充（避免端点 NaN）"""
    if w < 3 or len(a) < w:
        return a.copy()
    kernel = np.ones(w) / w
    conv = np.convolve(a, kernel, mode='same')
    # 修正边界（convolve 的 same 模式在两端会用零填充导致偏低）
    half = w // 2
    for i in range(half):
        conv[i] = a[:i + half + 1].mean()
        conv[-i - 1] = a[-(i + half + 1):].mean()
    return conv


def despike(x, threshold=2.5, max_accel=3.0, fps=29.97):
    """
    剔除位置序列中的突变点。两阶段检测：
      阶段1：中值滤波参考——检测偏离局部趋势的点（catch孤立尖刺）
      阶段2：加速度约束——检测帧间位移突变（catch阶跃跳变）
    阶段2原理：正常加速度≤max_accel m/s²，每帧位置变化不应突变量级。
    异常点删除后用线性插值连接两侧正常点。
    """
    if len(x) < 9:
        return x.copy()
    x = x.copy()
    n = len(x)
    dt = 1.0 / fps
    # 正常单帧位移的合理上限：v_max≈130km/h=36m/s → dx≈1.2m/帧
    # 加速度约束：帧间位移的变化 ≤ max_accel * dt² ≈ 0.003m（太严）
    # 实际用：正常位移的5倍 或 2m（物理上限），取较严者
    diffs = np.abs(np.diff(x))
    med_diff = np.median(diffs)
    if med_diff < 1e-6:
        med_diff = max(diffs.mean(), 0.1)
    phys_limit = max(med_diff * 5, 2.0)   # 帧间位移上限

    abnormal = np.zeros(n, dtype=bool)
    # 阶段1：中值滤波参考（catch孤立尖刺）
    from numpy.lib.stride_tricks import sliding_window_view
    hw = 3
    pad = np.pad(x, hw, mode='edge')
    win = sliding_window_view(pad, 7)
    ref = np.median(win, axis=1)
    abnormal[np.abs(x - ref) > threshold] = True

    # 阶段2：加速度约束（catch阶跃跳变）
    # 检测：与前帧和后帧的位移都超过 phys_limit 的"孤立大跳"
    for i in range(1, n):
        if abs(x[i] - x[i - 1]) > phys_limit:
            # 检查这是不是"阶跃"（跳完就稳定在新值）vs"尖刺"（跳完又跳回）
            if i + 1 < n and abs(x[i + 1] - x[i]) < phys_limit:
                # 后一帧没跳回来 = 阶跃跳变 → 标记 i 和后续受影响的点
                # 判断哪一侧是异常：看整体趋势（x应该单调）
                if i >= 2:
                    trend = np.sign(x[i - 1] - x[i - 2])  # 行驶方向
                    if trend != 0 and np.sign(x[i] - x[i - 1]) != trend:
                        abnormal[i] = True   # 逆方向跳变 = 异常
                    elif abs(x[i] - x[i - 1]) > med_diff * 8:
                        abnormal[i] = True   # 位移远超正常 = 异常
    if not abnormal.any():
        return x
    # 线性插值替换异常段
    i = 0
    while i < n:
        if abnormal[i]:
            j = i
            while j < n and abnormal[j]:
                j += 1
            left_idx = i - 1
            right_idx = j
            if left_idx >= 0 and right_idx < n:
                for k in range(i, j):
                    frac = (k - left_idx) / (right_idx - left_idx)
                    x[k] = x[left_idx] + frac * (x[right_idx] - x[left_idx])
            elif left_idx >= 0:
                x[i:j] = x[left_idx]
            elif right_idx < n:
                x[i:j] = x[right_idx]
            i = j
        else:
            i += 1
    return x


def despike_acc(a, threshold=10.0, window=5):
    """
    加速度序列尖刺压制（你说的"用周围斜率拉回来"）。
    算法：
      1) 用 window 帧中位数滤波得到"参考加速度"（中位数对尖刺鲁棒）
      2) 凡是与参考差超过 threshold 的点，视为尖刺
      3) 尖刺点用前后正常点的线性插值替换（保持斜率连续）
    这样能保留真实加减速（幅度<threshold），只干掉飞天尖刺。
    """
    if len(a) < window + 2:
        return a.copy()
    a = a.copy()
    n = len(a)
    # 中位数滤波作为参考（对尖刺鲁棒）
    half = window // 2
    ref = np.array([np.median(a[max(0, i - half):min(n, i + half + 1)])
                    for i in range(n)])
    # 标记尖刺：与中位数参考差超过 threshold
    is_spike = np.abs(a - ref) > threshold
    if not is_spike.any():
        return a
    # 对连续尖刺段做线性插值（用段两侧正常点）
    i = 0
    while i < n:
        if is_spike[i]:
            j = i
            while j < n and is_spike[j]:
                j += 1
            # 左右正常点
            left_idx = i - 1
            right_idx = j
            if left_idx >= 0 and right_idx < n:
                # 线性插值
                for k in range(i, j):
                    frac = (k - left_idx) / (right_idx - left_idx)
                    a[k] = a[left_idx] + frac * (a[right_idx] - a[left_idx])
            elif left_idx >= 0:
                a[i:j] = a[left_idx]
            elif right_idx < n:
                a[i:j] = a[right_idx]
            i = j
        else:
            i += 1
    return a


def despike_speed_segment(v, max_speed=130.0, edge_pad=3):
    """
    速度序列飞天段剔除（你说的"剔除飞天→用前后正常值连接"）。
    算法：
      1) 检测速度 > max_speed 的连续段（飞天段）
      2) 取飞天段前 edge_pad 帧的平均值 = 起点值（飞天前的稳定值）
      3) 取飞天段后 edge_pad 帧的平均值 = 终点值（飞天后的稳定值）
      4) 飞天段内用 起点值→终点值 的线性插值填充（平滑过渡，不猜飞天期的真实值）
    max_speed: 正常速度上限，超过视为飞天
    edge_pad: 取前后稳定值的帧数
    """
    if len(v) < 10:
        return v.copy()
    v = v.copy()
    n = len(v)
    is_bad = v > max_speed
    if not is_bad.any():
        return v
    # 找连续飞天段
    i = 0
    while i < n:
        if is_bad[i]:
            j = i
            while j < n and is_bad[j]:
                j += 1
            # 飞天段 = [i, j)
            # 起点值：飞天前 edge_pad 帧的平均值
            pre_lo = max(0, i - edge_pad)
            pre_vals = v[pre_lo:i]
            if len(pre_vals) > 0:
                v_start = float(np.mean(pre_vals))
            else:
                # 开头飞天（前面没有正常值）：用飞天后的稳定值
                post_hi2 = min(n, j + edge_pad)
                post_vals2 = v[j:post_hi2]
                v_start = float(np.mean(post_vals2)) if len(post_vals2) > 0 else float(v[min(n - 1, j)])
            # 终点值：飞天后 edge_pad 帧的平均值
            post_hi = min(n, j + edge_pad)
            post_vals = v[j:post_hi]
            v_end = float(np.mean(post_vals)) if len(post_vals) > 0 else float(v[min(n - 1, j)])
            # 线性插值填充飞天段
            seg_len = j - i
            for k in range(i, j):
                frac = (k - i + 1) / (seg_len + 1)
                v[k] = v_start + frac * (v_end - v_start)
            i = j
        else:
            i += 1
    return v


def compute_acceleration_for_vehicle(g, dt_nominal, clip_accel=None):
    """
    对单辆车的轨迹计算速度和加速度。
    改进点：
      1) despike 剔除单点位置突变（检测跳变）
      2) 使用实际帧间隔 dt_arr（处理跳帧：跳帧处间隔变大，速度/加速度被正确稀释）
    返回新增列的 ndarray：speed_real, speed_smooth, accel_long, accel_x, accel_y
    """
    x = despike(g['x-axis position(m)'].values.astype(float))
    y = despike(g['y-axis position(m)'].values.astype(float))

    # 用实际时间间隔（处理跳帧）
    t = g['Time(s)'].values.astype(float)
    dt_arr = np.gradient(t)  # 每帧的局部 dt
    dt_arr = np.where(dt_arr > 1e-6, dt_arr, dt_nominal)  # 防 0

    # 一阶导：瞬时速度分量（m/s），用实际 dt
    vx = np.gradient(x) / dt_arr
    vy = np.gradient(y) / dt_arr
    v_ms = np.sqrt(vx ** 2 + vy ** 2)

    # 速度飞天剔除（平滑前）：位置梯度法在检测框瞬移时会产生飞天速度，
    # 必须在平滑前剔除，否则滑动平均会把飞天值扩散到周围帧造成"突变+平顶"
    v_kmh_pre = v_ms * 3.6
    v_kmh_pre = despike_speed_segment(v_kmh_pre, max_speed=120.0, edge_pad=3)
    v_ms = v_kmh_pre / 3.6   # 转回 m/s 用于后续平滑

    # 速度平滑：用 SPEED_WINDOW（若为0则用 SMOOTH_WINDOW）
    speed_w = SPEED_WINDOW if SPEED_WINDOW > 0 else SMOOTH_WINDOW
    v_ms_s_speed = moving_average(v_ms, speed_w)   # 用于显示速度曲线
    v_kmh_s = v_ms_s_speed * 3.6
    # 速度飞天段剔除（平滑后兜底）
    v_kmh_s = despike_speed_segment(v_kmh_s, max_speed=140.0, edge_pad=3)

    # 加速度专用平滑：用 SMOOTH_WINDOW（求导放大噪声，需要更大窗口）
    v_ms_s_acc = moving_average(v_ms, SMOOTH_WINDOW)
    a_long = np.gradient(v_ms_s_acc) / dt_arr
    # 尖刺压制：干掉"飞天"的孤立异常值（用周围斜率拉回来）
    a_long = despike_acc(a_long, threshold=10.0, window=5)
    # 限幅：低质量数据残留的飞天加速度直接截断到 ±clip_accel
    if clip_accel is not None:
        a_long = np.clip(a_long, -clip_accel, clip_accel)

    # 分量加速度：对平滑位置求二阶导（用实际 dt）
    x_s = moving_average(x, SMOOTH_WINDOW)
    y_s = moving_average(y, SMOOTH_WINDOW)
    a_x = np.gradient(np.gradient(x_s) / dt_arr) / dt_arr
    a_y = np.gradient(np.gradient(y_s) / dt_arr) / dt_arr

    return v_ms * 3.6, v_kmh_s, a_long, a_x, a_y


def process_file(csv_path, out_dir, clip_accel=None):
    """处理单个轨迹 CSV 文件
    clip_accel: 若不为 None，对最终加速度做 ±clip_accel 限幅（低质量数据用）
    """
    fname = os.path.basename(csv_path)
    print(f"\n处理: {fname}")
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"  ✗ 读取失败: {e}")
        return 0

    required = ['VehicleID', 'x-axis position(m)', 'y-axis position(m)', 'Time(s)']
    if not all(c in df.columns for c in required):
        print(f"  ✗ 缺少必要列: {required}")
        return 0

    dt_nominal = 1.0 / FPS  # 标称帧间隔（秒）

    out_cols_data = {col: np.full(len(df), np.nan) for col in
                     ['speed_real(km/h)', 'speed_smooth(km/h)',
                      'acceleration(m/s²)', 'accel_x', 'accel_y']}

    n_vehicles_ok = 0
    n_vehicles_skip = 0
    for vid, g in df.groupby('VehicleID'):
        if len(g) < MIN_FRAMES:
            n_vehicles_skip += 1
            continue
        g_sorted = g.sort_values('Time(s)')
        try:
            sr, ss, al, ax, ay = compute_acceleration_for_vehicle(
                g_sorted, dt_nominal, clip_accel=clip_accel)
        except Exception:
            n_vehicles_skip += 1
            continue
        # 写回原 df 对应行
        for j, row_idx in enumerate(g_sorted.index):
            out_cols_data['speed_real(km/h)'][row_idx] = sr[j]
            out_cols_data['speed_smooth(km/h)'][row_idx] = ss[j]
            out_cols_data['acceleration(m/s²)'][row_idx] = al[j]
            out_cols_data['accel_x'][row_idx] = ax[j]
            out_cols_data['accel_y'][row_idx] = ay[j]
        n_vehicles_ok += 1

    for col, arr in out_cols_data.items():
        df[col] = arr

    base = fname.replace('_masked_tracked.csv', '').replace('.csv', '')
    out_path = os.path.join(out_dir, f'{base}_with_accel.csv')
    df.to_csv(out_path, index=False, encoding='utf-8-sig')

    # 统计：去掉边界效应（首尾各窗口/2 帧）后的加速度范围
    valid = df['acceleration(m/s²)'].dropna()
    if len(valid) > 0:
        a_mid = valid.iloc[SMOOTH_WINDOW // 2: -SMOOTH_WINDOW // 2] if len(valid) > SMOOTH_WINDOW else valid
        print(f"  ✓ {n_vehicles_ok} 辆车处理成功，{n_vehicles_skip} 辆因帧数不足跳过")
        print(f"    加速度(去边界) 均值={a_mid.mean():.3f} std={a_mid.std():.3f} "
              f"范围[{a_mid.min():.2f}, {a_mid.max():.2f}] m/s²")
    print(f"  → 已保存: {os.path.basename(out_path)}")
    return n_vehicles_ok


def detect_data_source(path):
    """根据文件路径自动判断数据来源。
    含 '龙潭' 或 '张凯' → 龙潭数据（检测框抖动大，需大窗口+限幅）
    否则 → 广园数据（高质量，小窗口）
    """
    p = path.lower().replace('\\', '/')
    if '龙潭' in path or '张凯' in path or 'longtan' in p or 'zhangkai' in p:
        return '龙潭'
    return '广园'


def main():
    global SMOOTH_WINDOW, SPEED_WINDOW
    root = tk.Tk()
    root.withdraw()

    print("═" * 60)
    print("  加速度计算工具（位置梯度法 + 滑动平均滤波）")
    print("═" * 60)
    print("\n请选择操作模式：")
    print("  1) 递归批量（选顶层目录，自动找所有子目录下的 *_masked_tracked.csv）")
    print("  2) 单目录批量（只处理所选目录下的 *_masked_tracked.csv）")
    print("  3) 处理单个文件")
    while True:
        c = input("请输入选项 (1/2/3): ").strip()
        if c in ('1', '2', '3'):
            break

    if c == '3':
        csv_path = filedialog.askopenfilename(
            title="选择轨迹 CSV 文件",
            filetypes=[("CSV 文件", "*.csv"), ("所有文件", "*.*")])
        if not csv_path:
            print("未选择文件，退出。"); return
        csv_paths = [csv_path]
        # 单文件：输出到所在目录的"加速度结果"
        tasks = [(csv_path, os.path.join(os.path.dirname(csv_path), '加速度结果'))]
    else:
        top_dir = filedialog.askdirectory(
            title="选择顶层目录（递归查找 *_masked_tracked.csv）" if c == '1'
            else "选择包含 *_masked_tracked.csv 的文件夹")
        if not top_dir:
            print("未选择文件夹，退出。"); return
        if c == '1':
            # 递归查找
            csv_paths = []
            for dirpath, _, fnames in os.walk(top_dir):
                for fn in fnames:
                    if fn.endswith('_masked_tracked.csv'):
                        csv_paths.append(os.path.join(dirpath, fn))
            csv_paths.sort()
        else:
            csv_paths = sorted([os.path.join(top_dir, f) for f in os.listdir(top_dir)
                                if f.endswith('_masked_tracked.csv')])
        # 每个文件的输出到它所在目录的"加速度结果"子文件夹
        tasks = [(p, os.path.join(os.path.dirname(p), '加速度结果')) for p in csv_paths]

    root.destroy()

    if not tasks:
        print("未找到 *_masked_tracked.csv 文件"); return

    print(f"\n找到 {len(tasks)} 个文件待处理：")
    for p, _ in tasks:
        print(f"  - {os.path.basename(p)}")

    total = 0
    for p, out_dir in tasks:
        os.makedirs(out_dir, exist_ok=True)
        # ── 按数据来源自动设置参数（无需手动选模式）──
        src = detect_data_source(p)
        if src == '龙潭':
            win, sw = 61, 30     # 龙潭：加速度61帧（去抖），速度30帧（保留细节）
        else:
            win, sw = 15, 15     # 广园：干净轨迹，小窗口
        # 所有数据都启用 ±4 限幅（杜绝飞天加速度污染 TCI）
        clip = CLIP_ACCEL
        SMOOTH_WINDOW = win
        SPEED_WINDOW = sw
        print(f"\n[{src}] 加速度窗口={win}帧 速度窗口={sw}帧 限幅±{clip}")
        total += process_file(p, out_dir, clip_accel=clip)

    print(f"\n{'═' * 60}")
    print(f"  完成！共处理 {total} 辆车")
    print(f"  每个文件的输出在其所在目录的「加速度结果」子文件夹")
    print(f"{'═' * 60}")


if __name__ == '__main__':
    main()
