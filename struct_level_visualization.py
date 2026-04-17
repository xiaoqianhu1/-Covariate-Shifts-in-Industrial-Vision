import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft2, fftshift
from scipy import ndimage
from skimage import data, color
import cv2
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from PIL import Image
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Ellipse
import os
import pandas as pd

def compute_spectral_analysis(image):
    # --- 第一步：预处理与变换 ---
    # 1. 加窗处理 (Hann Window)
    win_r = np.hanning(image.shape[0])
    win_c = np.hanning(image.shape[1])
    window2d = np.outer(win_r, win_c)
    image_windowed = image * window2d

    # 2. 2D FFT & FFTSHIFT
    f_coeffs = fftshift(fft2(image_windowed))

    # 3. 计算功率谱密度 (PSD)
    psd = np.abs(f_coeffs) ** 2
    psd_log = np.log1p(psd)  # 用于可视化的对数谱

    # --- 第二步：径向平均 (全向展宽) ---
    h, w = psd.shape
    center = (h // 2, w // 2)
    y, x = np.indices(psd.shape)
    r = np.sqrt((x - center[1]) ** 2 + (y - center[0]) ** 2)
    r = r.astype(int)

    # 统计每个半径处的能量总和与像素计数
    tbin = np.bincount(r.ravel(), psd.ravel())
    nr = np.bincount(r.ravel())
    # 处理除零风险
    radial_profile = np.divide(tbin, nr, out=np.zeros_like(tbin), where=nr != 0)

    # --- 修正后的主峰寻找 ---
    # 避开中心直流分量 (根据图像大小，通常跳过前 5-10 个 bin)
    offset = 10
    if len(radial_profile) > offset:
        # 在偏离中心的区域寻找真正的花纹主频
        peak_idx = np.argmax(radial_profile[offset:]) + offset
        peak_val = radial_profile[peak_idx]
        print('径向频谱主峰：',peak_idx)
    else:
        peak_idx = 0
        peak_val = 0

    # --- 修正后的 FWHM 计算 ---
    # 寻找峰值左侧和右侧最接近 half_max 的点
    half_max = 0.5 * peak_val

    # 1. 寻找右边界 (从峰值向右找第一个低于 half_max 的点)
    right_part = radial_profile[peak_idx:]
    below_half_right = np.where(right_part < half_max)[0]
    r_idx = below_half_right[0] + peak_idx if len(below_half_right) > 0 else len(radial_profile) - 1

    # 2. 寻找左边界 (从峰值向左找第一个低于 half_max 的点)
    left_part = radial_profile[:peak_idx][::-1]  # 翻转数组
    below_half_left = np.where(left_part < half_max)[0]
    l_idx = peak_idx - below_half_left[0] if len(below_half_left) > 0 else 0

    # 3. 计算半高全宽
    fwhm = r_idx - l_idx

    print(f"径向频谱主峰展宽: {fwhm}")

    # --- 第四步：椭圆拟合 (长短轴展宽) ---
    # 使用二阶矩计算等效椭圆
    m00 = np.sum(psd)   #总能量
    #质心位置（频谱能量中心）
    m10 = np.sum(x * psd) / m00     #X方向质心
    m01 = np.sum(y * psd) / m00     #Y方向质心
    #方差（能量在X,Y方向的分散程度）
    mu20 = np.sum((x - m10) ** 2 * psd) / m00    #X方向方差
    mu02 = np.sum((y - m01) ** 2 * psd) / m00    #Y方向方差
    #协方差 （XY方向的相关性）
    mu11 = np.sum((x - m10) * (y - m01) * psd) / m00

    # 构造协方差矩阵并求特征值
    cov = np.array([[mu20, mu11], [mu11, mu02]])
    # 特征值evals在自然方向上的分散程度（最小分散方向，最大分散方向）=（短轴，长轴）
    # 特征向量evecs自然方向的角度，max(evecs)为椭圆长轴方向
    evals, evecs = np.linalg.eigh(cov)
    # 展宽通常定义为 2*sqrt(特征值)
    major_axis = 2 * np.sqrt(evals[1]) #长轴轴长（能量在最长分散方向上的"宽度"）
    minor_axis = 2 * np.sqrt(evals[0]) #短轴轴长（能量在最短分散方向上的"宽度"）
    # 实际能量方向
    angle = np.degrees(np.arctan2(evecs[1, 1], evecs[0, 1]))
    print('椭圆拟合长轴：',major_axis,'短轴：', minor_axis,'倾角：',angle)

    return {
        "psd_log": psd_log,
        "radial_profile": radial_profile,
        "fwhm_radius": fwhm,
        "ellipse_params": (m10, m01, evals, major_axis, minor_axis, angle),
        "peak_idx": peak_idx,
        "peak_val": peak_val
    }


def analyze_anisotropy(image):
    # 1. 计算梯度
    Ix = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
    Iy = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)

    # 2. 构建结构张量分量 (使用高斯平滑整合局部信息)
    Ixx = cv2.GaussianBlur(Ix ** 2, (5, 5), 0)
    Iyy = cv2.GaussianBlur(Iy ** 2, (5, 5), 0)
    Ixy = cv2.GaussianBlur(Ix * Iy, (5, 5), 0)

    # 3. 计算特征值
    trace = Ixx + Iyy
    det = Ixx * Iyy - Ixy ** 2
    sqrt_discr = np.sqrt(np.maximum(trace ** 2 - 4 * det, 0))
    l1 = (trace + sqrt_discr) / 2
    l2 = (trace - sqrt_discr) / 2

    # 4. 计算相干性 (Coherency)
    coherency = np.divide(l1 - l2, l1 + l2 + 1e-6)

    # 5. 提取主方向 (Orientation) - 映射到 [-90, 90] 度
    orientation = 0.5 * np.arctan2(2 * Ixy, Iyy - Ixx)
    orientation_deg = np.rad2deg(orientation)

    return coherency, orientation_deg


def plot_anisotropy_spectrum(image):
    # 核心计算：获取相干性和角度矩阵
    coherency, orientation = analyze_anisotropy(image)

    # --- 1. 计算直方图数据 ---
    # 相干性直方图
    c_counts, c_bins = np.histogram(coherency.ravel(), bins=100, range=(0, 1))
    c_centers = (c_bins[:-1] + c_bins[1:]) / 2

    # 角度直方图 (过滤掉低相干区域)
    valid_ori = orientation[coherency > 0.15].ravel()
    o_counts, o_bins = np.histogram(valid_ori, bins=180, range=(-90, 90))
    o_centers = (o_bins[:-1] + o_bins[1:]) / 2

    # --- 2. 改进的统计函数 (支持搜索范围限制) ---
    def get_stats(centers, counts, search_range=None):
        """
        centers: 直方图bin中心点
        counts:  直方图频数
        search_range: 元组 (min, max)，限制主峰搜索区域
        """
        temp_counts = counts.copy()
        if search_range is not None:
            # 将搜索范围之外的频数暂时设为0，确保argmax只在指定区间寻找
            mask = (centers < search_range[0]) | (centers > search_range[1])
            temp_counts[mask] = 0

        # 寻找主峰
        p_idx = np.argmax(temp_counts)
        p_val = counts[p_idx]
        half = 0.5 * p_val

        # 基于主峰寻找 FWHM 边界 (在完整曲线上寻找)
        r_idx_list = np.where(counts[p_idx:] < half)[0]
        r_idx = r_idx_list[0] + p_idx if len(r_idx_list) > 0 else len(counts) - 1

        l_idx_list = np.where(counts[:p_idx][::-1] < half)[0]
        l_idx = p_idx - l_idx_list[0] if len(l_idx_list) > 0 else 0

        return p_idx, p_val, half, l_idx, r_idx

    # --- 3. 执行统计计算 ---
    cp_idx, cp_val, chalf, cl, cr = get_stats(c_centers, c_counts, search_range=(0.05, 0.95))
    print('相干性主峰：', cp_idx,'相干性展宽:',cr-cl)
    op_idx, op_val, ohalf, ol, or_ = get_stats(o_centers, o_counts)
    print('主方向主峰：', op_idx, '主方向展宽:',or_-ol)

    fig = plt.figure(figsize=(22, 14))
    # 使用 (2, 1) 的布局即可，因为你每个图都占用了整行 [:, :]
    grid = plt.GridSpec(2, 1, hspace=0.35)

    # --- 全局字体大小配置---
    TITLE_SIZE = 18
    LABEL_SIZE = 16
    TICK_SIZE = 14
    LEGEND_SIZE = 14

    # --- 1. 相干性直方图 ---
    ax_coh = fig.add_subplot(grid[0, 0])
    ax_coh.plot(c_centers, c_counts, color='blue', label='Coherency Density', linewidth=2.5)
    ax_coh.axvspan(0.05, 0.95, color='gray', alpha=0.1, label='Search Range')

    # 绘制垂直主峰线
    ax_coh.axvline(x=c_centers[cp_idx], color='red', linestyle='--', linewidth=2,
                   label=f'Structural Peak: {c_centers[cp_idx]:.2f}')

    # 修改点：使用 axhline 横穿全图表示 Y 轴展宽位置
    ax_coh.axhline(y=chalf, color='green', linestyle='--', linewidth=2,
                   label=f'FWHM Level')

    # 辅助标记：仅在实际的 FWHM 边界处绘制散点
    ax_coh.scatter([c_centers[cl], c_centers[cr]], [chalf, chalf],
                   color='green', s=100, zorder=5, label='FWHM Boundary')

    # 坐标轴与文字优化
    ax_coh.set_title("Coherency Spectrum Analysis", fontsize=TITLE_SIZE, pad=15)
    ax_coh.set_xlabel('Coherency', fontsize=LABEL_SIZE)  # X轴是相干性数值
    ax_coh.set_ylabel('Density', fontsize=LABEL_SIZE)  # Y轴是频数
    ax_coh.tick_params(axis='both', which='major', labelsize=TICK_SIZE)
    ax_coh.set_xlim(0, 1)
    ax_coh.legend(loc='upper left', framealpha=0.9, fontsize=LEGEND_SIZE)  # 建议放右侧避免挡住主峰

    # --- 2. 方向直方图 ---
    ax_ori = fig.add_subplot(grid[1, 0])
    ax_ori.plot(o_centers, o_counts, color='purple', label='Orientation Density', linewidth=2.5)

    # 绘制垂直角度主峰线
    ax_ori.axvline(x=o_centers[op_idx], color='red', linestyle='--', linewidth=2,
                   label=f'Peak Angle: {o_centers[op_idx]:.1f}°')

    # 修改点：使用 axhline 横穿全图
    ax_ori.axhline(y=ohalf, color='green', linestyle='--', linewidth=2,
                   label=f'Half-Max Level')

    # 辅助标记：FWHM 边界点
    ax_ori.scatter([o_centers[ol], o_centers[or_]], [ohalf, ohalf],
                   color='green', s=100, zorder=5)

    # 坐标轴与文字优化
    ax_ori.set_title("Orientation Spectrum Analysis", fontsize=TITLE_SIZE, pad=15)
    ax_ori.set_xlabel('Orientation Angle', fontsize=LABEL_SIZE)  # X轴是角度
    ax_ori.set_ylabel('Density', fontsize=LABEL_SIZE)  # Y轴是频数
    ax_ori.tick_params(axis='both', which='major', labelsize=TICK_SIZE)
    ax_ori.set_xticks(np.arange(-90, 91, 15))
    ax_ori.set_xlim(-90, 90)
    ax_ori.legend(loc='upper left', framealpha=0.9, fontsize=LEGEND_SIZE)

    # --- 保存与展示 ---
    # 移除了 plt.tight_layout() 因为 GridSpec 已手动控制 hspace
    plt.savefig('各项异性特征谱.png', dpi=600, bbox_inches='tight')
    plt.show()


# --- 配置区 ---
DPI_HIGH = 900
SAVE_DIR = "Origin_Export_Data"
if not os.path.exists(SAVE_DIR):
    os.makedirs(SAVE_DIR)


def save_csv(df, filename):
    path = os.path.join(SAVE_DIR, filename)
    df.to_csv(path, index=False)
    print(f"已导出 CSV: {path}")


# --- 1. 频域周期性退化分析函数 ---
def compute_spectral_analysis_v2(image):
    # --- 原有计算逻辑 ---
    win_r, win_c = np.hanning(image.shape[0]), np.hanning(image.shape[1])
    window2d = np.outer(win_r, win_c)
    image_windowed = image * window2d
    f_coeffs = fftshift(fft2(image_windowed))
    psd = np.abs(f_coeffs) ** 2
    psd_log = np.log1p(psd)

    h, w = psd.shape
    center = (h // 2, w // 2)
    y, x = np.indices(psd.shape)
    r = np.sqrt((x - center[1]) ** 2 + (y - center[0]) ** 2).astype(int)
    tbin = np.bincount(r.ravel(), psd.ravel())
    nr = np.bincount(r.ravel())
    radial_profile = np.divide(tbin, nr, out=np.zeros_like(tbin), where=nr != 0)

    # 寻找主峰与 FWHM
    offset = 10
    # 寻找径向峰值及其坐标
    peak_idx = np.argmax(radial_profile[offset:]) + offset  # X轴：半径位置
    peak_val = radial_profile[peak_idx]  # Y轴：平均功率强度

    # FWHM 计算
    half_max = 0.5 * peak_val
    r_idx = (np.where(radial_profile[peak_idx:] < half_max)[0][0] + peak_idx) if len(
        np.where(radial_profile[peak_idx:] < half_max)[0]) > 0 else len(radial_profile) - 1
    l_idx = (peak_idx - np.where(radial_profile[:peak_idx][::-1] < half_max)[0][0]) if len(
        np.where(radial_profile[:peak_idx][::-1] < half_max)[0]) > 0 else 0
    fwhm = r_idx - l_idx
    # 椭圆拟合参数
    m00 = np.sum(psd)
    m10, m01 = np.sum(x * psd) / m00, np.sum(y * psd) / m00
    mu20 = np.sum((x - m10) ** 2 * psd) / m00
    mu02 = np.sum((y - m01) ** 2 * psd) / m00
    mu11 = np.sum((x - m10) * (y - m01) * psd) / m00
    evals, evecs = np.linalg.eigh(np.array([[mu20, mu11], [mu11, mu02]]))
    major, minor = 2 * np.sqrt(evals[1]), 2 * np.sqrt(evals[0])

    angle = np.degrees(np.arctan2(evecs[1, 1], evecs[0, 1]))
    # --- 导出数据 ---
    #1、径向谱
    max_display_radius = 100

    # 确保不会超出数组实际长度
    safe_limit = min(max_display_radius, len(radial_profile))

    radial_df = pd.DataFrame({
        'Radius': np.arange(safe_limit),
        'Intensity': radial_profile[:safe_limit],
        # 只有当峰值落在展示范围内时才记录
        'Peak_Y': [peak_val if i == peak_idx else np.nan for i in range(safe_limit)],
        'FWHM_Y': [half_max if i in [l_idx, r_idx] and i < safe_limit else np.nan for i in range(safe_limit)]
    })

    save_csv(radial_df, "1_Radial_Power_Spectrum_Filtered.csv")

    # 2. 横截面 CSV
    center_y = psd_log.shape[0] // 2
    h_cross = psd_log[center_y, :]
    save_csv(pd.DataFrame({'Freq_Index': np.arange(len(h_cross)), 'Log_Intensity': h_cross}),
             "2_Horizontal_Cross_Section.csv")

    return {
        "psd_log": psd_log, "radial_profile": radial_profile, "fwhm_radius": fwhm,
        "ellipse_params": (m10, m01, evals, major, minor, standard_angle),
        "peak_x": peak_idx, "peak_y": peak_val,  # 径向谱的 X, Y
        "half_max": half_max, "h_cross": h_cross,
        "major": major, "minor": minor, "angle": standard_angle, "m10": m10, "m01": m01
    }


# --- 2. 各向异性特征分析函数 ---
def analyze_anisotropy_v2(image):
    Ix = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
    Iy = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
    Ixx, Iyy, Ixy = [cv2.GaussianBlur(i, (5, 5), 0) for i in [Ix ** 2, Iy ** 2, Ix * Iy]]

    trace, det = Ixx + Iyy, Ixx * Iyy - Ixy ** 2
    sqrt_discr = np.sqrt(np.maximum(trace ** 2 - 4 * det, 0))
    l1, l2 = (trace + sqrt_discr) / 2, (trace - sqrt_discr) / 2
    coherency = np.divide(l1 - l2, l1 + l2 + 1e-6)
    orientation = np.rad2deg(0.5 * np.arctan2(2 * Ixy, Iyy - Ixx))

    # 通用统计函数
    def get_stats_with_xy(centers, counts, search_range):
        mask = (centers >= search_range[0]) & (centers <= search_range[1])
        temp_counts = counts.copy()
        temp_counts[~mask] = 0
        p_idx = np.argmax(temp_counts)

        peak_x = centers[p_idx]  # X轴数值
        peak_y = counts[p_idx]  # Y轴频数/密度

        half = 0.5 * peak_y
        r_i = (np.where(counts[p_idx:] < half)[0][0] + p_idx) if len(np.where(counts[p_idx:] < half)[0]) > 0 else len(
            counts) - 1
        l_i = (p_idx - np.where(counts[:p_idx][::-1] < half)[0][0]) if len(
            np.where(counts[:p_idx][::-1] < half)[0]) > 0 else 0
        fwhm_val = centers[r_i] - centers[l_i]

        return peak_x, peak_y, fwhm_val

    # 相干性统计
    c_counts, c_bins = np.histogram(coherency.ravel(), bins=100, range=(0, 1))
    c_centers = (c_bins[:-1] + c_bins[1:]) / 2
    c_peak_x, c_peak_y, c_fwhm = get_stats_with_xy(c_centers, c_counts, (0.05, 0.95))

    # 方向角度统计
    valid_ori = orientation[coherency > 0.15].ravel()
    o_counts, o_bins = np.histogram(valid_ori, bins=180, range=(-90, 90))
    o_centers = (o_bins[:-1] + o_bins[1:]) / 2
    o_peak_x, o_peak_y, o_fwhm = get_stats_with_xy(o_centers, o_counts, (-90, 90))

    return {
            "c_peak_x": c_peak_x, "c_peak_y": c_peak_y, "c_fwhm": c_fwhm,
            "o_peak_x": o_peak_x, "o_peak_y": o_peak_y, "o_fwhm": o_fwhm
        }

# --- 3. 图像独立保存函数 ---
def save_5_plots_separately(res, img_pre):
    titles = ['1_Original', '2_Spectrum', '3_Ellipse', '4_CrossSection', '5_RadialProfile']
    for i in range(1, 6):
        plt.figure(figsize=(8, 7))
        if i == 1:
            plt.imshow(img_pre, cmap='gray')
        elif i == 2:
            plt.imshow(res['psd_log'], cmap='magma')
        elif i == 3:
            plt.imshow(res['psd_log'], cmap='magma')
            ell = Ellipse(xy=(res['m10'], res['m01']), width=res['major'], height=res['minor'],
                          angle=res['angle'], edgecolor='cyan', fc='none', lw=2)
            plt.gca().add_patch(ell)
        elif i == 4:
            plt.plot(res['h_cross'], color='#1f77b4')
        elif i == 5:
            plt.plot(res['radial_profile'][:100])
            plt.axvline(x=res['peak_idx'], color='r', ls='--')
            plt.axhline(y=res['half_max'], color='g', ls='--')

        plt.axis('off') if i <= 3 else plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(SAVE_DIR, f"Plot_{titles[i - 1]}.png"), dpi=DPI_HIGH, bbox_inches='tight')
        plt.close()


# --- 配置区 ---
DPI_HIGH = 900
SAVE_DIR = "Origin_Export_Data"
if not os.path.exists(SAVE_DIR):
    os.makedirs(SAVE_DIR)


def save_csv(df, filename):
    path = os.path.join(SAVE_DIR, filename)
    df.to_csv(path, index=False)


# --- 3. TXT 导出函数 (格式化输出 X, Y) ---
def export_summary_stats_to_txt(spectral_res, anisotropy_res):
    m10, m01, evals, major, minor, angle = spectral_res["ellipse_params"]
    ratio = major / minor if minor != 0 else 0

    summary_text = [
        "========== 图像分析关键参数统计 (含 X/Y 坐标) ==========",
        f"1. 各向异性分析 (Anisotropy):",
        f"   - 相干性主峰坐标 (Coherency Peak): X={anisotropy_res['c_peak_x']:.4f}, Y={anisotropy_res['c_peak_y']:.0f}",
        f"   - 相干性半高展宽 (Coherency FWHM): {anisotropy_res['c_fwhm']:.4f}",
        f"   - 主方向角度峰值坐标 (Orientation Peak): X={anisotropy_res['op_val_x']:.2f}°, Y={anisotropy_res['op_val_y']:.0f}",
        f"   - 主方向半高展宽 (Orientation FWHM): {anisotropy_res['o_fwhm']:.2f}°",
        "",
        f"2. 椭圆拟合分析 (Ellipse Fitting):",
        f"   - 长轴长度 (Major Axis): {major:.4f}",
        f"   - 短轴长度 (Minor Axis): {minor:.4f}",
        f"   - 长短轴比率 (Major/Minor Ratio): {ratio:.4f}",
        f"   - 拟合倾角 (Ellipse Angle): {angle:.2f}° (Range: -90 to 90)",
        "",
        f"3. 径向功率谱分析 (Radial Power Spectrum):",
        # --- 此处为修复点：使用正确的键名 peak_idx 和 peak_val ---
        f"   - 径向功率主峰坐标 (Radial Peak): X={spectral_res['peak_idx']} (px), Y={spectral_res['peak_val']:.4e}",
        f"   - 径向功率半高展宽 (Radial FWHM): {spectral_res['fwhm_radius']} (px)",
        "========================================================"
    ]

    txt_path = os.path.join(SAVE_DIR, "Summary_Statistics.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(summary_text))
    print(f"已导出详细参数统计: {txt_path}")

# --- 1. 频域周期性退化分析函数 ---
def compute_spectral_analysis_v2(image):
    win_r, win_c = np.hanning(image.shape[0]), np.hanning(image.shape[1])
    window2d = np.outer(win_r, win_c)
    image_windowed = image * window2d
    f_coeffs = fftshift(fft2(image_windowed))
    psd = np.abs(f_coeffs) ** 2
    psd_log = np.log1p(psd)

    h, w = psd.shape
    center = (h // 2, w // 2)
    y, x = np.indices(psd.shape)
    r = np.sqrt((x - center[1]) ** 2 + (y - center[0]) ** 2).astype(int)
    tbin = np.bincount(r.ravel(), psd.ravel())
    nr = np.bincount(r.ravel())
    radial_profile = np.divide(tbin, nr, out=np.zeros_like(tbin), where=nr != 0)

    offset = 10
    peak_idx = np.argmax(radial_profile[offset:]) + offset
    peak_val = radial_profile[peak_idx]
    half_max = 0.5 * peak_val
    r_idx = (np.where(radial_profile[peak_idx:] < half_max)[0][0] + peak_idx) if len(
        np.where(radial_profile[peak_idx:] < half_max)[0]) > 0 else len(radial_profile) - 1
    l_idx = (peak_idx - np.where(radial_profile[:peak_idx][::-1] < half_max)[0][0]) if len(
        np.where(radial_profile[:peak_idx][::-1] < half_max)[0]) > 0 else 0
    fwhm = r_idx - l_idx

    m00 = np.sum(psd)
    m10, m01 = np.sum(x * psd) / m00, np.sum(y * psd) / m00
    mu20 = np.sum((x - m10) ** 2 * psd) / m00
    mu02 = np.sum((y - m01) ** 2 * psd) / m00
    mu11 = np.sum((x - m10) * (y - m01) * psd) / m00
    evals, evecs = np.linalg.eigh(np.array([[mu20, mu11], [mu11, mu02]]))
    major, minor = 2 * np.sqrt(evals[1]), 2 * np.sqrt(evals[0])
    angle = -np.degrees(np.arctan2(evecs[1, 1], evecs[0, 1]))

    radial_df = pd.DataFrame({
        'Radius': np.arange(len(radial_profile)),
        'Intensity': radial_profile,
        'Peak_Y': [peak_val if i == peak_idx else np.nan for i in range(len(radial_profile))],
        'FWHM_Y': [half_max if i in [l_idx, r_idx] else np.nan for i in range(len(radial_profile))]
    })
    save_csv(radial_df, "1_Radial_Power_Spectrum.csv")

    center_y = psd_log.shape[0] // 2
    h_cross = psd_log[center_y, :]
    save_csv(pd.DataFrame({'Freq_Index': np.arange(len(h_cross)), 'Log_Intensity': h_cross}),
             "2_Horizontal_Cross_Section.csv")

    return {
        "psd_log": psd_log, "radial_profile": radial_profile, "fwhm_radius": fwhm,
        "ellipse_params": (m10, m01, evals, major, minor, angle),  # 修正变量名
        "peak_idx": peak_idx, "peak_val": peak_val, "half_max": half_max, "h_cross": h_cross,
        "major": major, "minor": minor, "angle": angle, "m10": m10, "m01": m01
    }


# --- 2. 各向异性特征分析函数 ---
def analyze_anisotropy_v2(image):
    Ix = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
    Iy = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
    Ixx, Iyy, Ixy = [cv2.GaussianBlur(i, (5, 5), 0) for i in [Ix ** 2, Iy ** 2, Ix * Iy]]
    trace, det = Ixx + Iyy, Ixx * Iyy - Ixy ** 2
    sqrt_discr = np.sqrt(np.maximum(trace ** 2 - 4 * det, 0))
    l1, l2 = (trace + sqrt_discr) / 2, (trace - sqrt_discr) / 2
    coherency = np.divide(l1 - l2, l1 + l2 + 1e-6)
    orientation = np.rad2deg(0.5 * np.arctan2(2 * Ixy, Iyy - Ixx))

    def get_stats(centers, counts, search_range):
        mask = (centers >= search_range[0]) & (centers <= search_range[1])
        temp_counts = counts.copy()
        temp_counts[~mask] = 0
        p_idx = np.argmax(temp_counts)
        half = 0.5 * counts[p_idx]
        r_i = (np.where(counts[p_idx:] < half)[0][0] + p_idx) if len(np.where(counts[p_idx:] < half)[0]) > 0 else len(
            counts) - 1
        l_i = (p_idx - np.where(counts[:p_idx][::-1] < half)[0][0]) if len(
            np.where(counts[:p_idx][::-1] < half)[0]) > 0 else 0
        return p_idx, half, l_i, r_i, centers[p_idx], (centers[r_i] - centers[l_i])

    c_counts, c_bins = np.histogram(coherency.ravel(), bins=100, range=(0, 1))
    c_centers = (c_bins[:-1] + c_bins[1:]) / 2
    cp_i, chalf, cl, cr, cp_val_x, c_fwhm = get_stats(c_centers, c_counts, (0.05, 0.95))
    save_csv(pd.DataFrame({'Coherency': c_centers, 'Density': c_counts,
                           'Peak': [c_counts[cp_i] if i == cp_i else np.nan for i in range(len(c_centers))]}),
             "3_Coherency_Spectrum.csv")

    valid_ori = orientation[coherency > 0.15].ravel()
    o_counts, o_bins = np.histogram(valid_ori, bins=180, range=(-90, 90))
    o_centers = (o_bins[:-1] + o_bins[1:]) / 2
    op_i, ohalf, ol, or_, op_val_x, o_fwhm = get_stats(o_centers, o_counts, (-90, 90))
    save_csv(pd.DataFrame({'Angle': o_centers, 'Density': o_counts,
                           'Peak': [o_counts[op_i] if i == op_i else np.nan for i in range(len(o_centers))]}),
             "4_Orientation_Spectrum.csv")

    return {
        "c_peak_x": cp_val_x,
        "c_peak_y": c_counts[cp_i],
        "c_fwhm": c_fwhm,
        "op_val_x": op_val_x,
        "op_val_y": o_counts[op_i],  # 确保这里的键名与 TXT 导出函数一致
        "o_fwhm": o_fwhm
    }


def save_5_plots_separately(res, img_pre):
    titles = ['1_Original', '2_Spectrum', '3_Ellipse', '4_CrossSection', '5_RadialProfile']
    for i, title in enumerate(titles, 1):
        plt.figure(figsize=(8, 7))
        if i == 1:
            plt.imshow(img_pre, cmap='gray')
        elif i == 2:
            plt.imshow(res['psd_log'], cmap='magma')
        elif i == 3:
            plt.imshow(res['psd_log'], cmap='magma')
            ell = Ellipse(xy=(res['m10'], res['m01']), width=res['major'], height=res['minor'],
                          angle=res['angle'], edgecolor='cyan', fc='none', lw=2)
            plt.gca().add_patch(ell)
        elif i == 4:
            plt.plot(res['h_cross'], color='#1f77b4')
        elif i == 5:
            plt.plot(res['radial_profile'][:100])
            plt.axvline(x=res['peak_idx'], color='r', ls='--')
            plt.axhline(y=res['half_max'], color='g', ls='--')

        plt.axis('off') if i <= 3 else plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(SAVE_DIR, f"Plot_{title}.png"), dpi=DPI_HIGH, bbox_inches='tight')
        plt.close()
if __name__ == '__main__':
    # --- 加载数据与运行 ---
    # 使用示例图像（砖块纹理，具有明显的方向性和频率特征）
    img = Image.open(r'E:\data_distribution_shift\analysis_level\11.tif')
    pil_img = img.convert('L')
    gray_image = np.array(pil_img)
    # 这能移除背景光照趋势，使频谱图中的花纹特征点更突出
    g1 = cv2.GaussianBlur(gray_image, (0, 0), 1.0)
    g2 = cv2.GaussianBlur(gray_image, (0, 0), 50.0)
    img_preprocessed = g1.astype(np.float64) - g2.astype(np.float64)

    # #各项异性特征谱
    # plot_anisotropy_spectrum(img_preprocessed)
    #
    # # 频域周期性退化分析
    # results = compute_spectral_analysis(img_preprocessed)
    #
    # # 1. 建立精细网格 (2行 x 20列)
    # # height_ratios=[1, 1.8] 让第二行显著高于第一行，这是实现正方形的关键
    # fig = plt.figure(figsize=(18, 11))
    # gs = GridSpec(2, 20, figure=fig, height_ratios=[1, 1.8], hspace=0.35)
    #
    # # --- 第一行：三张宽长方形图 (每张占 6 列，间距 1 列) ---
    # # 占据列范围: 0-5, 7-12, 14-19
    # ax0 = fig.add_subplot(gs[0, 0:6])
    # ax0.imshow(img_preprocessed, cmap='gray', aspect='auto')  # aspect='auto' 填充整个长方形框
    # ax0.set_title("Original Image", fontsize=16, pad=10)
    #
    # ax1 = fig.add_subplot(gs[0, 7:13])
    # ax1.imshow(results["psd_log"], cmap='magma', aspect='auto')
    # ax1.set_title("2D FFT Spectrum", fontsize=16, pad=10)
    #
    # ax2 = fig.add_subplot(gs[0, 14:20])
    # ax2.imshow(results["psd_log"], cmap='magma', aspect='auto')
    # m10, m01, evals, major, minor, angle = results["ellipse_params"]
    # ell = Ellipse(xy=(m10, m01), width=major, height=minor, angle=angle,
    #               edgecolor='cyan', fc='none', lw=2)
    # ax2.add_patch(ell)
    # ax2.set_title("Ellipse Fitting", fontsize=16, pad=10)
    #
    # # --- 第二行：两张正方形趋势图 (每张占 5 列，通过侧边留白控制比例) ---
    # # 为了让其看起来像正方形，我们不让它占满全宽。
    # # 位置：第 3-8 列 和 第 12-17 列 (左右对称留空)
    # ax3 = fig.add_subplot(gs[1, 2:10])
    # center_y = results["psd_log"].shape[0] // 2
    # ax3.plot(results["psd_log"][center_y, :], color='#1f77b4', lw=1.5)
    # ax3.set_title("Horizontal Cross-section", fontsize=16)
    # ax3.grid(True, linestyle=':', alpha=0.6)
    #
    # ax4 = fig.add_subplot(gs[1, 11:19])
    # ax4.plot(results["radial_profile"][:100], color='#1f77b4', lw=1.5)
    # ax4.axhline(y=results["peak_val"] * 0.5, color='#2ca02c', linestyle='--')
    # ax4.axvline(x=results["peak_idx"], color='r', linestyle='--')
    # ax4.set_title("Radial Power Spectrum", fontsize=16)
    # ax4.grid(True, linestyle=':', alpha=0.6)
    # ax4.legend(['Profile', 'FWHM', 'Peak'], fontsize=10, loc='upper right')
    #
    # # --- 4. 全局手动调整 ---
    # # 调低 top 和 调高 bottom 确保正方形不被拉伸
    # plt.subplots_adjust(left=0.06, right=0.94, top=0.92, bottom=0.08, wspace=0.3)
    #
    # plt.savefig('频域周期性退化分析.png', dpi=600, bbox_inches='tight')
    # plt.show()

# 执行分析与数据导出
    anisotropy_results =analyze_anisotropy_v2(img_preprocessed)
    spectral_results = compute_spectral_analysis_v2(img_preprocessed)

    # 3. 导出 TXT 汇总数据 (包含长短轴比、峰值、展宽)
    export_summary_stats_to_txt(spectral_results, anisotropy_results)
    # # 保存 900 DPI 图片
    # save_5_plots_separately(spectral_results, img_preprocessed)
    # print(f"\n[完成] 数据和高清图已存至: {SAVE_DIR}")
    # print(f"\n所有任务完成！数据和图像已保存在: {SAVE_DIR}")


