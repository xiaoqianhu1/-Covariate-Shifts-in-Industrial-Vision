import os
import numpy as np
from PIL import Image
from importlib_metadata import distribution
from scipy import stats
from scipy.stats import wasserstein_distance
import cv2
from scipy import stats
from numpy.fft import fft2, fftshift
import torch
from torchvision import models, transforms
from sklearn.preprocessing import StandardScaler


# ================= 1. 像素级指标计算函数 =================
def compute_pixel_metrics(flat_a, flat_b):
    """
    具体的计算过程：接收展平后的 numpy 数组，返回指标字典
    """
    # --- 1. 字典初始化 (必须先创建外层 key) ---
    metrics = {'pixel': {}}
    eps = 1e-10

    # --- 1. 提取基础统计量 ---
    var_train = np.var(flat_a)
    var_test = np.var(flat_b)

    # 熵的计算逻辑（需外部定义逻辑）
    ent_train = calculate_entropy_logic(flat_a)
    ent_test = calculate_entropy_logic(flat_b)

    # --- 2. 差异归一化逻辑 (1 - exp(-|z|)) ---
    # 定义：z = (测定值 - 基准值) / 尺度系数

    # [方差归一化]
    # 方差属于尺度参数，通常使用基准的标准差(sqrt(var))作为其波动的自然尺度
    z_var = (var_test - var_train) / (np.sqrt(var_train) + eps)
    norm_var = 1 - np.exp(-np.abs(z_var))

    # [熵归一化]
    # 熵的波动通常在 0.01-0.5 之间。使用 0.1 作为经验尺度（Scale）
    # 或者如果你有多个 train 样本，建议计算 train_ent_std
    z_ent = (ent_test - ent_train) / 0.1
    norm_ent = 1 - np.exp(-np.abs(z_ent))

    # --- 3. 结果组装 ---
    metrics['pixel']['train'] = {
        'var': float(var_train),
        'entropy': float(ent_train),
        'normalized_deviation': 0.0
    }

    metrics['pixel']['test'] = {
        'var': float(var_test),
        'entropy': float(ent_test),
        'var_deviation_score': float(norm_var),  # 衡量方差偏移程度 [0,1]
        'entropy_deviation_score': float(norm_ent)  # 衡量熵偏移程度 [0,1]
    }

    # 1. KS 检验
    ks_stat, ks_p = stats.ks_2samp(flat_a, flat_b)

    # 2. Wasserstein 距离计算与归一化 (新增量纲统一逻辑)
    wass_dist_raw = wasserstein_distance(flat_a, flat_b)

    # [专业的量纲统一处理：正态累积分布函数映射]
    # 依据：以训练集的标准差作为 Wass 距离的参考尺度 (Scale)
    # 正常情况下，两个分布间的 Wass 距离若远大于训练集自身的标准差，则视为极度偏移
    mu_reference = 0.0  # 理想状态下完全一致距离为 0
    sigma_reference = np.std(flat_a) + eps  # 使用训练集灰度分布的宽度作为物理基准尺度

    # 计算 Z-score
    z_wass = (wass_dist_raw - mu_reference) / sigma_reference
    # 利用正态 CDF 映射到 [0, 1]。因为 Wass 恒为正，我们只关注正半轴，故使用 2*Phi(|z|) - 1
    # stats.norm.cdf 是标准正态分布的累积函数
    wass_dist = 2 * stats.norm.cdf(np.abs(z_wass)) - 1

    # 3. JS 距离 (基于直方图)
    hist_a, _ = np.histogram(flat_a, bins=256, range=(0, 256), density=True)
    hist_b, _ = np.histogram(flat_b, bins=256, range=(0, 256), density=True)
    js_dist = jensen_shannon_logic(hist_a, hist_b)

    distribution_deviation = ks_stat * wass_dist * js_dist
    distribution_deviation_score = distribution_deviation ** (1/3)
    # 整合对比指标
    metrics['pixel']['comparison'] = {
        'ks_statistic': float(ks_stat),
        'ks_p_value': float(ks_p),
        'wass_distance': float(wass_dist),
        'js_distance': float(js_dist),
        'distribution_deviation_score':float(distribution_deviation_score)
    }

    return metrics


# ----------------- 内部逻辑辅助 -----------------
def calculate_entropy_logic(data):
    hist, _ = np.histogram(data, bins=256, range=(0, 256))
    prob = hist / (np.sum(hist) + 1e-10)
    prob = prob[prob > 0]
    return -np.sum(prob * np.log2(prob))


def jensen_shannon_logic(p, q):
    p = p + 1e-10
    q = q + 1e-10
    p /= np.sum(p)
    q /= np.sum(q)
    m = 0.5 * (p + q)
    js = 0.5 * (np.sum(p * np.log(p / m)) + np.sum(q * np.log(q / m)))
    return np.sqrt(max(js, 0))



# ================= 2. 结构级指标计算函数 =================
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
        # print('径向频谱主峰：',peak_idx)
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

    # print(f"径向频谱主峰展宽: {fwhm}")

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
    # print('椭圆拟合长轴：',major_axis,'短轴：', minor_axis,'倾角：',angle)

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


def compute_struct_metrics(flat_data_a, flat_data_b, img_shape=(300, 300)):
    """
    整合结构级指标：相干性、角度、频域展宽及椭圆拟合参数
    修复了直接 reshape 导致的 size mismatch 报错
    """
    # 1. 计算图片张数并还原为 3D 序列 (N, H, W)
    # 计算原理：总像素数 / (300 * 300)
    pixels_per_img = img_shape[0] * img_shape[1]

    num_imgs_a = len(flat_data_a) // pixels_per_img
    num_imgs_b = len(flat_data_b) // pixels_per_img

    # 还原为 (N, 300, 300)
    imgs_a = flat_data_a.reshape(num_imgs_a, *img_shape).astype(np.float32)
    imgs_b = flat_data_b.reshape(num_imgs_b, *img_shape).astype(np.float32)

    # 2. 定义单图特征提取逻辑
    def get_single_img_features(img):
        # --- 各向异性分析 ---
        coh, ori = analyze_anisotropy(img)

        # 相干性直方图统计
        c_counts, c_bins = np.histogram(coh.ravel(), bins=100, range=(0, 1))
        c_centers = (c_bins[:-1] + c_bins[1:]) / 2
        cp_idx, _, _, cl, cr = get_stats(c_centers, c_counts, search_range=(0.05, 0.95))

        # 角度直方图统计 (过滤低相干区域)
        mask = coh > 0.15
        valid_ori = ori[mask].ravel()
        if len(valid_ori) > 10:  # 确保有足够样点
            o_counts, o_bins = np.histogram(valid_ori, bins=180, range=(-90, 90))
            o_centers = (o_bins[:-1] + o_bins[1:]) / 2
            op_idx, _, _, ol, or_ = get_stats(o_centers, o_counts)
            o_peak = o_centers[op_idx]
            o_fwhm = o_centers[or_] - o_centers[ol]
        else:
            o_peak, o_fwhm = 0.0, 0.0

        # --- 频域分析 ---
        spec_res = compute_spectral_analysis(img)

        return {
            'c_peak': float(c_centers[cp_idx]),
            'c_fwhm': float(c_centers[cr] - c_centers[cl]),
            'o_peak': float(o_peak),
            'o_fwhm': float(o_fwhm),
            'radial_peak_idx': float(spec_res['peak_idx']),
            'radial_fwhm': float(spec_res['fwhm_radius']),
            'major_axis': float(spec_res['ellipse_params'][3]),
            'minor_axis': float(spec_res['ellipse_params'][4])
        }

    # 3. 循环计算所有图片并求平均
    def get_batch_average(imgs, label="Group"):
        results_list = []
        print(f"正在分析 {label} 组共 {len(imgs)} 张图片的结构特征...")
        for i in range(len(imgs)):
            try:
                res = get_single_img_features(imgs[i])
                results_list.append(res)
            except Exception as e:
                print(f"图片 {i} 分析失败: {e}")
                continue

        # 对所有指标取均值
        avg_metrics = {}
        if results_list:
            for key in results_list[0].keys():
                avg_metrics[key] = np.mean([r[key] for r in results_list])
        return avg_metrics

    res_a = get_batch_average(imgs_a, "Train (April)")
    res_b = get_batch_average(imgs_b, "Test (Current)")

    # 极小值，防止除零错误
    eps = 1e-10

    # ---相干性相对损失率---
    d_c_peak = np.max([0, (res_a['c_peak'] - res_b['c_peak'])]) / (res_a['c_peak'] + eps) + eps

    # ---相干性展宽放大因子---
    fwhm_ratio = (res_b['c_fwhm'] + eps) / (res_a['c_fwhm'] + eps)
    # 计算 exp(|ln(ratio)|)
    f_scale = np.exp(np.abs(np.log(fwhm_ratio)))

    d_angle_peak = np.abs(res_a['o_peak'] - res_b['o_peak']) / 90
    #---各向异性偏移---
    d_anisotropy = f_scale * d_c_peak + d_angle_peak

    #---径向峰值偏移---
    r_peak = (res_b['radial_peak_idx'] + eps) / (res_a['radial_peak_idx'] + eps)
    # 计算 exp(|ln(ratio)|)
    d_r_peak = np.exp(np.abs(np.log(r_peak)))

    #---径向峰值放大因子---
    r_peak_scale = np.maximum(1.0, res_b['radial_fwhm'] / res_a['radial_fwhm'])

    #---椭圆拟合偏移---
    train_ellipse = res_a['major_axis'] / (res_a['minor_axis'] + eps)
    test_ellipse = res_b['major_axis'] / (res_b['minor_axis'] + eps)

    d_ellipse = np.abs(test_ellipse - train_ellipse) / train_ellipse + eps

    #---频域退化偏移---
    d_fft = d_r_peak * r_peak_scale + d_ellipse

    # 4. 组装输出格式
    metrics = {'struct': {'comparison': {}}}
    comp = metrics['struct']['comparison']

    # 填充结果 (Train vs Test)
    # 相干性
    comp['coherency_peak_train'] = float(res_a['c_peak'])
    comp['coherency_peak_test'] = float(res_b['c_peak'])
    comp['coherency_fwhm_train'] = float(res_a['c_fwhm'])
    comp['coherency_fwhm_test'] = float(res_b['c_fwhm'])
    comp['d_c_peak'] = float(d_c_peak)
    comp['f_scale'] = float(f_scale)

    # 方向性
    comp['orientation_peak_train'] = float(res_a['o_peak'])
    comp['orientation_peak_test'] = float(res_b['o_peak'])
    comp['orientation_fwhm_train'] = float(res_a['o_fwhm'])
    comp['orientation_fwhm_test'] = float(res_b['o_fwhm'])
    comp['d_angle_peak'] = float(d_angle_peak)
    comp['d_anisotropy'] = float(d_anisotropy)


    # 频域/径向
    comp['radial_peak_train'] = float(res_a['radial_peak_idx'])
    comp['radial_peak_test'] = float(res_b['radial_peak_idx'])
    comp['radial_peak_fwhm_train'] = float(res_a['radial_fwhm'])
    comp['radial_peak_fwhm_test'] = float(res_b['radial_fwhm'])
    comp['r_peak'] = float(r_peak)
    comp['r_peak_scale'] = float(r_peak_scale)


    # 椭圆比例 (由平均长短轴计算)
    comp['ellipse_ratio_train'] = float(res_a['major_axis'] / (res_a['minor_axis'] + 1e-10))
    comp['ellipse_ratio_test'] = float(res_b['major_axis'] / (res_b['minor_axis'] + 1e-10))
    comp['d_ellipse'] = float(d_ellipse)
    comp['d_fft'] = float(d_fft)
    return metrics


# ================= 3. 特征级指标计算函数 =================
def compute_feature_metrics(flat_data_a, flat_data_b, img_shape=(300, 300)):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    win_size = 224  # ResNet 标准输入尺寸
    stride = 32  # 滑动步长，越小生成的 patch 越多，统计越稳健

    def get_patches(img_array):
        """将单张图片通过滑动窗口切分为多个 patch"""
        h, w = img_array.shape
        patches = []
        # 确保即使图片小于 224x224 也能处理（虽然你设定的是 300x300）
        for y in range(0, h - win_size + 1, stride):
            for x in range(0, w - win_size + 1, stride):
                patch = img_array[y:y + win_size, x:x + win_size]
                patches.append(patch)

        # 处理边缘残留（Padding 思想）：如果最后一行/列没切到，手动补一个边缘窗口
        if (h - win_size) % stride != 0:
            for x in range(0, w - win_size + 1, stride):
                patches.append(img_array[h - win_size:h, x:x + win_size])
        if (w - win_size) % stride != 0:
            for y in range(0, h - win_size + 1, stride):
                patches.append(img_array[y:y + win_size, w - win_size:w])

        return np.array(patches)

    # 1. 数据还原与动态切片判断
    pixels_per_img = img_shape[0] * img_shape[1]
    num_a = len(flat_data_a) // pixels_per_img
    num_b = len(flat_data_b) // pixels_per_img

    imgs_a_raw = flat_data_a.reshape(num_a, *img_shape)
    imgs_b_raw = flat_data_b.reshape(num_b, *img_shape)

    # --- 核心改进：单图变多 Patch ---
    if num_a == 1:
        print("检测到 Train 组为单张图片，启动滑动窗口切片...")
        imgs_a_raw = get_patches(imgs_a_raw[0])
    if num_b == 1:
        print("检测到 Test 组为单张图片，启动滑动窗口切片...")
        imgs_b_raw = get_patches(imgs_b_raw[0])
    # -----------------------------

    # 后续的 preprocess、model 和 get_features 保持不变
    # 但由于此时 imgs_a_raw 已经是 (N, 224, 224)，preprocess 中无需 Resize
    preprocess = transforms.Compose([
        transforms.ToPILImage(),
        # transforms.Resize((224, 224)), # 如果已经是 patch，则可省略
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # 2. 加载模型并注册 Hook 提取 Stage 4 特征
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1).to(device).eval()

    captured_feats = []

    def hook_fn(module, input, output):
        # 使用全局平均池化 (GAP) 得到 [Batch, 2048]
        feat = torch.mean(output, dim=[2, 3])
        captured_feats.append(feat.detach().cpu())

    handle = model.layer4.register_forward_hook(hook_fn)

    def get_features(img_stack):
        all_feats = []
        # 小批量处理防止显存溢出
        batch_size = 16
        for i in range(0, len(img_stack), batch_size):
            batch = img_stack[i:i + batch_size]
            batch_t = torch.stack([preprocess(img) for img in batch]).to(device)
            with torch.no_grad():
                model(batch_t)
            all_feats.append(captured_feats.pop(0))
        return torch.cat(all_feats, dim=0).numpy()

    print("正在提取深度特征 (ResNet50 Stage 4)...")
    feat_a = get_features(imgs_a_raw)
    feat_b = get_features(imgs_b_raw)
    handle.remove()  # 移除钩子

    # 3. 核心指标计算逻辑
    def calculate_cka(X, Y):
        min_n = min(X.shape[0], Y.shape[0])
        X, Y = X[:min_n], Y[:min_n]

        def get_centered_gram(m):
            K = m @ m.T
            n = K.shape[0]
            H = np.eye(n) - np.ones((n, n)) / n
            return H @ K @ H

        Kc, Lc = get_centered_gram(X), get_centered_gram(Y)
        return np.sum(Kc * Lc) / (np.sqrt(np.sum(Kc ** 2) * np.sum(Lc ** 2)) + 1e-8)

    def analyze_svd(matrix):
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(matrix)
        _, s, _ = np.linalg.svd(scaled_data, full_matrices=False)
        energy = (s ** 2) / (np.sum(s ** 2) + 1e-8)
        # 有效秩: 95% 能量占比
        eff_rank = (np.where(np.cumsum(energy) >= 0.95)[0][0] + 1) / len(s)
        # 衰减率: Log谱斜率
        n_fit = min(50, len(energy))
        slope, _ = np.polyfit(np.arange(n_fit), np.log(energy[:n_fit] + 1e-12), 1)
        return eff_rank, np.abs(slope)

    cka_val = calculate_cka(feat_a, feat_b)
    rank_a, decay_a = analyze_svd(feat_a)
    rank_b, decay_b = analyze_svd(feat_b)

    # 4. 组装输出格式
    metrics = {'feature': {'comparison': {}}}
    comp = metrics['feature']['comparison']

    comp['cka_similarity'] = float(cka_val)
    comp['effective_rank_train'] = float(rank_a)
    comp['effective_rank_test'] = float(rank_b)
    comp['decay_rate_train'] = float(decay_a)
    comp['decay_rate_test'] = float(decay_b)

    """
        基于 CKA 和 SVD 指标计算综合特征偏移得分
        结果范围 [0, 1]，越大代表偏移越严重
        """
    # 1. 语义对齐损失 (0-1)
    l_cka = 1.0 - comp['cka_similarity']

    # 2. 流形复杂度偏移 (使用指数归一化)
    # 计算相对变化：abs(test - train) / train
    rank_diff_ratio = abs(comp['effective_rank_test'] - comp['effective_rank_train']) / (
                comp['effective_rank_train'] + 1e-8)
    l_rank = 1.0 - np.exp(-rank_diff_ratio)

    # 3. 确定性能谱偏移
    decay_diff_ratio = abs(comp['decay_rate_test'] - comp['decay_rate_train']) / (comp['decay_rate_train'] + 1e-8)
    l_decay = 1.0 - np.exp(-decay_diff_ratio)

    # 4. 指标耦合

    combined_dist = np.sqrt(l_cka ** 2 +  l_rank ** 2 + l_decay ** 2)

    # 最终映射，确保平滑饱和
    d_feat = 1.0 - np.exp(-combined_dist)

    comp['d_feat_total'] = float(d_feat)
    comp['l_cka'] = float(l_cka)
    comp['l_rank'] = float(l_rank)
    comp['l_decay'] = float(l_decay)
    return metrics

# =================  主逻辑函数 (读取与保存) =================
def main(path_a, path_b, output_file):
    """
    主控流程：负责读取图像 -> 调用计算函数 -> 保存结果
    """

    # --- 图像读取过程 ---
    def load_folder(path):
        imgs = []
        valid_ext = ('.png', '.jpg', '.jpeg', '.tif')
        for f in os.listdir(path):
            if f.lower().endswith(valid_ext):
                # 统一缩放为 300x300 灰度图
                img = Image.open(os.path.join(path, f)).convert('L')
                img = img.resize((300, 300), Image.Resampling.LANCZOS)
                imgs.append(np.array(img))
        return np.array(imgs).flatten() if imgs else np.array([])

    print("Step 1: 正在读取图像数据...")
    flat_data_a = load_folder(path_a)
    flat_data_b = load_folder(path_b)

    if flat_data_a.size == 0 or flat_data_b.size == 0:
        print("错误：文件夹为空或未找到有效图片。")
        return

    # --- 调用计算过程 ---
    print("Step 2: 正在执行分布度量计算...")
    pixel_results = compute_pixel_metrics(flat_data_a, flat_data_b)
    struct_results = compute_struct_metrics(flat_data_a, flat_data_b)
    feature_results = compute_feature_metrics(flat_data_a, flat_data_b)
    # --- 数据保存过程 ---
    print(f"Step 3: 正在将结果保存至 {output_file}...")
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("=========== 图像分布指标对比报告 ===========\n\n")
        f.write(f"--------[像素级偏移指标]--------\n")
        f.write(f"train熵: {pixel_results['pixel']['train']['entropy']:.4f}, 方差: {pixel_results['pixel']['train']['var']:.2f}\n")
        f.write(f"test熵: {pixel_results['pixel']['test']['entropy']:.4f}, 方差: {pixel_results['pixel']['test']['var']:.2f}\n")
        f.write(f"熵偏移: {pixel_results['pixel']['test']['entropy_deviation_score']:.4f}, 方差偏移: {pixel_results['pixel']['test']['var_deviation_score']:.2f}\n\n")
        comp = pixel_results['pixel']['comparison']
        f.write(f"KS Statistic: {comp['ks_statistic']:.4f}\n")
        # f.write(f"KS P-Value: {comp['ks_p_value']:.4e}\n")
        f.write(f"JS Distance: {comp['js_distance']:.4f}\n")
        f.write(f"Wasserstein Distance: {comp['wass_distance']:.4f}\n")
        f.write(f"分布偏移: {comp['distribution_deviation_score']:.4f}\n\n")
        total_pixel_score = pixel_results['pixel']['test']['entropy_deviation_score'] + pixel_results['pixel']['test']['var_deviation_score'] + comp['distribution_deviation_score']
        f.write(f"像素级分布偏移评分: {total_pixel_score:.4f}\n\n")

        f.write(f"--------[结构级偏移指标]--------\n")
        comp = struct_results['struct']['comparison']
        # 1. 相干性 (Coherency)
        f.write(f"相干性峰值 (Train/Test): {comp['coherency_peak_train']:.4f} / {comp['coherency_peak_test']:.4f}\n")
        f.write(f"相干性峰值 FWHM (Train/Test): {comp['coherency_fwhm_train']:.4f} / {comp['coherency_fwhm_test']:.4f}\n\n")

        # 2. 方向性 (Orientation)
        f.write(f"角度峰值 (Train/Test): {comp['orientation_peak_train']:.4f} / {comp['orientation_peak_test']:.4f}\n")
        f.write(f"角度峰值 FWHM (Train/Test): {comp['orientation_fwhm_train']:.4f} / {comp['orientation_fwhm_test']:.4f}\n\n")
        # 3. 径向功率谱 (Radial Profile)
        f.write(f"径向功率谱峰值 (Train/Test): {comp['radial_peak_train']:.2f} / {comp['radial_peak_test']:.2f}\n")
        f.write(f"径向功率谱峰值 FWHM (Train/Test): {comp['radial_peak_fwhm_train']:.4f} / {comp['radial_peak_fwhm_test']:.4f}\n\n")
        # 4. 椭圆拟合 (Ellipse Analysis)
        f.write(f"椭圆拟合长短轴比率 (Train/Test): {comp['ellipse_ratio_train']:.4f} / {comp['ellipse_ratio_test']:.4f}\n\n")
        # ---偏移指标---
        f.write(f"相干性峰值偏移: {comp['d_c_peak']:.4f}\n")
        f.write(f"相干性放大因子: {comp['f_scale']:.4f}\n")
        f.write(f"角度偏移: {comp['d_angle_peak']:.4f}\n")

        f.write(f"各项异性偏移: {comp['d_anisotropy']:.4f}\n\n")

        f.write(f"径向峰值偏移: {comp['r_peak']:.4f}\n")
        f.write(f"径向峰值放大因子: {comp['r_peak_scale']:.4f}\n")
        f.write(f"椭圆拟合偏移: {comp['d_ellipse']:.4f}\n")
        f.write(f"频域退化偏移: {comp['d_fft']:.4f}\n\n")

        total_struct_score = comp['d_anisotropy'] + comp['d_fft']
        f.write(f"结构级分布偏移评分: {total_struct_score:.4f}\n\n")

        f.write(f"--------[特征级偏移指标]--------\n")
        comp = feature_results['feature']['comparison']
        f.write(f"CKA值: {comp['cka_similarity']:.4f}\n")
        f.write(f"有效秩(train): {comp['effective_rank_train']:.4f}\n")
        f.write(f"有效秩(test): {comp['effective_rank_test']:.4f}\n")
        f.write(f"SVD衰减率(train): {comp['decay_rate_train']:.4f}\n")
        f.write(f"SVD衰减率(test): {comp['decay_rate_test']:.4f}\n\n")
        total_feature_score = comp['d_feat_total']
        f.write(f"特征级分布偏移评分:{comp['d_feat_total']:.4f}\n")

        f.write(f"--------[总偏移指标]--------\n")
        d = 0.33 * total_pixel_score + 0.5 * total_struct_score + 2.5 * total_feature_score - 0.5
        f.write(f"总偏移评分:{d:.4f}\n")


# ================= 3. 入口 =================
if __name__ == "__main__":
    # 配置你的文件夹路径
    dir_april = r'D:\data_distribution_shift\analysis_level\struct_data\4\crop'
    dir_july = r'D:\data_distribution_shift\analysis_level\struct_data\11\crop'
    save_path = "4-11struct-metrics_score.txt"

    if os.path.exists(dir_april) and os.path.exists(dir_july):
        main(dir_april, dir_july, save_path)
    else:
        print("请检查文件夹路径。")