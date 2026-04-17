from typing import Dict, List, Tuple, Optional, Any
import numpy as np
import json
from PIL import Image
import os
from scipy import stats
from scipy.stats import wasserstein_distance
from collections import defaultdict
from scipy.interpolate import interp1d
import itertools
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import pickle
import pandas as pd

class TireDriftAnalyzer:
    """
    轮胎图像分布偏移统一分析框架
    特点：
    1. 多层级分析：像素级 → 特征级 → 语义级
    2. 多视角分析：统计、拓扑、时间、空间
    3. 可迁移性：框架设计独立于具体数据格式
    4. 可解释性：提供偏移的根因分析
    """

    def __init__(self,
                 reference_data: Dict[str, Any]):

        self.reference_data = reference_data

        # 初始化分析模块
        self.analyzers = self._initialize_analyzers()

        # 结果存储
        self.drift_patterns = []
        self.drift_history = []

    def _initialize_analyzers(self):
        """初始化各层分析器"""
        return {
            'pixel_level': PixelLevelAnalyzer(),
        }

raw_data = defaultdict(dict)
# 保存计算结果
analysis_results = None

class PixelLevelAnalyzer:
    """像素级分布偏移分析"""
    def __init__(self):
        self.raw_data = defaultdict(dict)
        # 保存计算结果
        self.analysis_results = None

    def analyze(self, ref_images, cur_images1, cur_images2):
        """像素级统计分析整体框架"""
        results = {}

        # 1. 全局统计量变化
        results['global_statistics'] = self._analyze_global_stats(ref_images, cur_images1, cur_images2)

        #2. 通道级分析（RGB或灰度）
        results['channel_analysis'] = self._analyze_channel_distribution(ref_images, cur_images1, cur_images2)

        return results

    def _analyze_global_stats(self, ref, cur1, cur2):
        """全局统计量分析 """
        stats = {}
        target_size = (300, 300)
        groups = [('reference', ref), ('current1', cur1), ('current2', cur2)]

        # 1. 基础特征计算
        for name, images in groups:
            if len(images) == 0:
                continue

            # 统一缩放并转换为浮点型避免溢出
            img_array = self.standardize_images(images, target_size=target_size)
            flattened = np.array(img_array).reshape(-1)

            # 计算基础统计量
            mean = np.mean(flattened)
            variance = np.var(flattened)
            std = np.std(flattened)

            # 熵计算：range 设置为 (0, 256) 以覆盖 0-255 的像素值
            hist, _ = np.histogram(flattened, bins=256, range=(0, 256))
            prob = hist / (np.sum(hist) + 1e-10)  # 归一化，加微小值防除零
            prob = prob[prob > 0]
            entropy = -np.sum(prob * np.log2(prob))

            stats[name] = {
                'mean': mean,
                'var': variance,
                'std': std,
                'entropy': entropy
            }

        # 2. 差异性分析逻辑
        if all(k in stats for k in ['reference', 'current1', 'current2']):
            stats['differences'] = {
                "has_significant_diff": False,  # 统一键名
                "significant_groups": [],
                "details": {}
            }

            # 经验阈值定义
            thresholds = {
                'mean': 0.01,
                'entropy': 0.02,
                'var': (0.95, 1.05),
                'std': (0.95, 1.05)
            }

            eps = 1e-10
            for key in ['mean', 'var', 'entropy', 'std']:
                ref_val = stats['reference'][key]
                group_results = {}

                for group_name in ['current1', 'current2']:
                    cur_val = stats[group_name][key]
                    is_significant = False
                    res_detail = {'raw_val': cur_val, 'ref_val': ref_val}

                    # 类型 A：基于相对误差判断 (mean, entropy)
                    if key in ['mean', 'entropy']:
                        denom = ref_val if abs(ref_val) > eps else 1.0
                        norm_diff = abs(cur_val - ref_val) / denom
                        is_significant = norm_diff > thresholds[key]
                        res_detail['norm_diff'] = norm_diff

                    # 类型 B：基于比率判断 (var, std)
                    elif key in ['var', 'std']:
                        ratio = cur_val / (ref_val + eps)
                        t_min, t_max = thresholds[key]
                        is_significant = not (t_min <= ratio <= t_max)
                        res_detail['ratio'] = ratio

                    res_detail['is_significant'] = is_significant
                    group_results[group_name] = res_detail

                    # 更新全局显著性状态
                    if is_significant:
                        stats['differences']['has_significant_diff'] = True
                        if group_name not in stats['differences']['significant_groups']:
                            stats['differences']['significant_groups'].append(group_name)

                # 存储该指标下两组的结果
                stats['differences']['details'][key] = group_results
            print(stats)

        return stats

    def _analyze_channel_distribution(self, ref_images, cur_images1, cur_images2):
        """
        通道级分布分析
        输入: ref_images, cur_images1, cur_images2 (List of numpy arrays)
        """
        results = {}

        # 将图像列表转换为 4D Numpy 数组 (N, H, W, C)
        def list_to_stack(img_list):
            if not img_list: return None
            # 假设 standardize_images 已经统一了尺寸，直接 stack
            return np.stack(img_list, axis=0)

        data_groups = {
            'April': list_to_stack(ref_images),
            'July': list_to_stack(cur_images1),
            'November': list_to_stack(cur_images2)
        }

        # 定义两两对比对
        comparisons = [
            ('April', 'July', 'April_vs_July'),
            ('April', 'November', 'April_vs_November'),
            ('July', 'November', 'July_vs_November')
        ]

        channels = ['R', 'G', 'B']

        # 遍历每个颜色通道，保存原始数据
        for c_idx, ch_name in enumerate(channels):
            results[ch_name] = {}
            # 保存当前通道的三组原始数据（ref/cur1/cur2）
            for group_name in ['April', 'July', 'November']:
                if data_groups[group_name] is None:
                    self.raw_data[ch_name][group_name] = None
                    continue
                # 提取通道数据并展平
                flat_data = data_groups[group_name][..., c_idx].flatten()
                # 计算直方图（用于密度图）
                hist_data, bins = np.histogram(flat_data, bins=256, range=(0, 256), density=True)
                self.raw_data[ch_name][group_name] = {
                    'flat': flat_data,
                    'hist': hist_data,
                    'bins': bins
                }

            # 计算两两对比的统计量
            for name_a, name_b, label in comparisons:
                if data_groups[name_a] is None or data_groups[name_b] is None:
                    continue

                flat_a = self.raw_data[ch_name][name_a]['flat']
                flat_b = self.raw_data[ch_name][name_b]['flat']

                # 1. KS检验
                KstestResult = stats.ks_2samp(flat_a, flat_b)
                # 2. JS散度
                hist_a = self.raw_data[ch_name][name_a]['hist']
                hist_b = self.raw_data[ch_name][name_b]['hist']
                js_div = self._jensen_shannon_divergence(hist_a, hist_b)
                # 3. Wasserstein距离
                was_dist = wasserstein_distance(flat_a, flat_b)


                results[ch_name][label] = {
                    'ks_statistic': float(KstestResult[0]),
                    'ks_p_value': "{0:.4e}".format(KstestResult[1]),
                    'js_divergence': float(js_div),
                    'wasserstein_distance': float(was_dist),
                    'has_shift': bool(KstestResult[1] < 0.05 or js_div > 0.1)
                }

        self.analysis_results = results

        return results




#-------------------辅助实现方法----------------------------------
    def standardize_images(self,images, target_size=(300, 300)):
    #统一图像为【单通道灰度图+固定尺寸】，避免通道数广播错误
        standardized = []
        for img in images:
            try:
                if isinstance(img, np.ndarray):
                    # 1. 无论输入是灰度/彩色，先转PIL再转灰度
                    if len(img.shape) == 2:  # 已是灰度图
                        pil_img = Image.fromarray(img, mode='L')
                    elif len(img.shape) == 3:  # 彩色图（3/4通道）
                        pil_img = Image.fromarray(img).convert('L')  # 强制转灰度
                    else:
                        continue
                else:  # PIL图像直接转灰度
                    pil_img = img.convert('L')

                # 2. 统一尺寸
                pil_img_resized = pil_img.resize(target_size, Image.Resampling.LANCZOS)  # 3.9+；低版本用Image.ANTIALIAS
                # 3. 转回numpy数组（单通道，shape=(300,300)）
                standardized.append(np.array(pil_img_resized))
            except Exception as e:
                print(f"处理图像失败：{str(e)}，跳过该图像")
                continue
        return np.array(standardized) if standardized else np.array([])

    def _jensen_shannon_divergence(self, p, q):
        """计算Jensen-Shannon散度"""
        p = p + 1e-10
        q = q + 1e-10
        p = p / np.sum(p)
        q = q / np.sum(q)
        m = 0.5 * (p + q)
        js = 0.5 * (np.sum(p * np.log(p / m)) + np.sum(q * np.log(q / m)))
        return np.sqrt(js)  # JS距离

class UnifiedTireDriftAnalysisFramework:
    """
    轮胎图像分布偏移统一分析框架
    整合所有分析模块，提供端到端的偏移诊断
    """
    def __init__(self, pixelanalyzer = PixelLevelAnalyzer(), config = None):
        self.config = config or self._default_config()
        self.analyzers = {
            'pixel': pixelanalyzer,
        }
        self.results = {}
        # 定义线型（固定：ref实线，cur1虚线，cur2点线）
        self.linestyles = {'April': '-', 'July': '--', 'November': ':'}
        # 定义颜色（固定：R红，G绿，B蓝）
        self.colors = {'R': 'red', 'G': 'green', 'B': 'blue'}


    def _default_config(self):
        """默认配置"""
        return {
            'analysis_levels': ['pixel', 'feature', 'semantic', 'temporal', 'spatial', 'causal'],
            # 'output_format': 'detailed',  # 'detailed', 'summary', 'visual'
            # 'save_intermediate': True,
            'visualization_enabled': True
        }

    def analyze_drift(self,
                      reference_data: Dict[str, Any],
                      current_data1: Dict[str, Any],
                      current_data2: Dict[str, Any],
                      ) -> Dict[str, Any]:
        """
        执行完整的分布偏移分析

        Args:
            reference_data: 参考数据 {images: [], labels: [], metadata: []}
            current_data: 当前数据 {images: [], labels: [], metadata: []}
            metadata: 额外的元数据信息

        Returns:
            完整的分析结果
        """
        # 数据准备
        ref_images = reference_data.get('images', [])
        cur_images1 = current_data1.get('images', [])
        cur_images2 = current_data2.get('images', [])

        ref_labels = reference_data.get('labels', None)
        cur_labels1 = current_data1.get('labels', None)
        cur_labels2 = current_data2.get('labels', None)

        # 各层级分析
        analysis_results = {}

        # 1. 像素级分析
        if 'pixel' in self.config['analysis_levels']:
            print("进行像素级分析...")
            analysis_results['pixel_level'] = self.analyzers['pixel'].analyze(
                ref_images, cur_images1, cur_images2
            )

        save_path = 'analysis_results.txt'
        with open(save_path, 'w') as f:
            f.write(json.dumps(analysis_results, indent=4, ensure_ascii=False, cls=NumpyEncoder))
        print(f'分析完毕，结果以保存到{save_path}')
        # # 综合诊断
        # analysis_results['synthesis'] = self._synthesize_drift_patterns(analysis_results)

        # 8. 可视化
        if self.config['visualization_enabled']:
            self._visualize_results(analysis_results)

        self.results = analysis_results
        return analysis_results

    def _visualize_results(self, analysis_results):
        """可视化分析结果"""
        try:
            import matplotlib.pyplot as plt
            # 1. 像素级分布对比
            # 方差熵可视化
            if 'pixel_level' in analysis_results:
                pixel_results = analysis_results['pixel_level']
                if 'global_statistics' in pixel_results:
                    stats = pixel_results['global_statistics']
                    if 'reference' in stats and 'current1' in stats and 'current2' in stats:
                        # 1. 提取数据
                        x_labels = ['April', 'July','November']  # X轴标签
                        x = [0.3, 0.6, 0.9]  # X轴位置

                        # 方差数据（左Y轴，实线）
                        var_vals = [stats['reference']['var'], stats['current1']['var'], stats['current2']['var']]
                        # 熵数据（右Y轴，虚线）
                        entropy_vals = [stats['reference']['entropy'], stats['current1']['entropy'], stats['current2']['entropy']]

                        # 2. 创建画布+双Y轴
                        fig, ax1 = plt.subplots(figsize=(10, 10))  # 左Y轴（方差）
                        line1 = ax1.plot(x, var_vals, 'o-', color='#ff7f0e', linewidth=2.5,
                                         markersize=9, label='Variance')
                        # --- 动态设置左Y轴（方差）范围 ---
                        var_min, var_max = min(var_vals), max(var_vals)
                        ax1.set_ylim(var_min - 20, var_max + 20)

                        line1 = ax1.plot(x, var_vals, 'o-', color='#ff7f0e', linewidth=2.5,
                                         markersize=9, label='Variance')

                        # 智能标注方差数值
                        for i, (xi, val) in enumerate(zip(x, var_vals)):
                            # 逻辑：如果当前值比前后的平均值小，则标在下方，否则标在上方
                            # 对于边界点，只与相邻的一个点比较
                            is_low = False
                            if i == 0:
                                is_low = val < var_vals[i + 1]
                            elif i == len(var_vals) - 1:
                                is_low = val < var_vals[i - 1]
                            else:
                                is_low = val < (var_vals[i - 1] + var_vals[i + 1]) / 2

                            offset = -5 if is_low else 5
                            va_pos = 'top' if is_low else 'bottom'

                            ax1.annotate(f'{val:.0f}', (xi, val), xytext=(0, offset),
                                         textcoords="offset points", ha='center', va=va_pos,
                                         fontsize=10, color='#ff7f0e', fontweight='bold')
                        # 3. 创建右Y轴
                        ax2 = ax1.twinx()

                        # --- 动态设置右Y轴（熵）范围 ---
                        ent_min, ent_max = min(entropy_vals), max(entropy_vals)
                        ax2.set_ylim(ent_min - 0.25, ent_max + 0.25)

                        line2 = ax2.plot(x, entropy_vals, 's--', color='#2ca02c', linewidth=2.5,
                                         markersize=9, label='Entropy')

                        # 智能标注熵数值
                        for i, (xi, val) in enumerate(zip(x, entropy_vals)):
                            is_low = False
                            if i == 0:
                                is_low = val < entropy_vals[i + 1]
                            elif i == len(entropy_vals) - 1:
                                is_low = val < entropy_vals[i - 1]
                            else:
                                is_low = val < (entropy_vals[i - 1] + entropy_vals[i + 1]) / 2

                            offset = -8 if is_low else 8
                            va_pos = 'top' if is_low else 'bottom'

                            ax2.annotate(f'{val:.2f}', (xi, val), xytext=(0, offset),
                                         textcoords="offset points", ha='center', va=va_pos,
                                         fontsize=10, color='#2ca02c', fontweight='bold')
                        # 4. 细节优化与合并图例
                        lines = line1 + line2
                        labels = [l.get_label() for l in lines]
                        ax1.legend(lines, labels, loc='upper left', fontsize=11)

                        ax1.set_xlabel('Data Month', fontsize=16)  # 修改了标签名以匹配数据
                        ax1.set_ylabel('Variance', fontsize=16, color='#ff7f0e')
                        ax1.set_xticks(x)
                        ax1.set_xticklabels(x_labels, fontsize=14)
                        ax1.tick_params(axis='y', labelcolor='#ff7f0e')

                        ax2.set_ylabel('Entropy', fontsize=16, color='#2ca02c')
                        ax2.tick_params(axis='y', labelcolor='#2ca02c')

                        plt.title('Variance & Entropy Comparison', fontsize=18)

                        # 5. 网格与保存
                        ax1.grid(True, alpha=0.3, linestyle='--')
                        plt.tight_layout()
                        plt.savefig('像素级分布-方差熵.png', dpi=600, bbox_inches='tight')
                        plt.show()

            #均值可视化
            plt.figure()
            if 'pixel_level' in analysis_results :
                pixel_results = analysis_results['pixel_level']
                if 'global_statistics' in pixel_results:
                    stats = pixel_results['global_statistics']
                    if 'reference' in stats and 'current1' in stats and 'current2' in stats:
                        ref_mean = stats['reference']['mean']
                        cur_mean1 = stats['current1']['mean']
                        cur_mean2 = stats['current2']['mean']

                        ref_std = stats['reference']['std']
                        cur_std1 = stats['current1']['std']
                        cur_std2 = stats['current2']['std']

                        plt.bar([0.5, 1, 1.5], [ref_mean, cur_mean1,cur_mean2],width=0.3, align='center',
                                           yerr=[ref_std, cur_std1, cur_std2],
                                           capsize=5, alpha=0.5)

                        plt.xticks([0.5, 1, 1.5],['April', 'July','November'], fontsize = 14)
                        plt.xlabel('Data Month',fontsize=16)
                        plt.title('Pixel mean comparison',fontsize=18)
                        plt.ylabel('Mean pixel intensity',fontsize=16)
                        plt.grid(axis='y', alpha=0.3)  # 仅显示y轴网格线，更整洁

            plt.tight_layout()
            plt.savefig('像素级分布-均值.png', dpi=600, bbox_inches='tight')
            plt.show()

            # 绘制CDF函数
            # 遍历每个通道
            for ch_name in ['R']:
                plt.figure(figsize=(10, 7))
                # 遍历每个组别
                # 存储每组的 CDF 函数，用于计算两两之间的 D-statistic
                cdf_functions = {}
                group_names = ['April', 'July', 'November']
                for group_name in group_names:
                    data = self.analyzers['pixel'].raw_data[ch_name][group_name]
                    flat_data = data['flat']
                    # 计算经验CDF
                    sorted_data = np.sort(flat_data)
                    cdf = np.arange(1, len(sorted_data) + 1) / len(sorted_data)

                    # 绘制CDF曲线
                    plt.plot(
                        sorted_data, cdf,
                        color=self.colors[ch_name],
                        linestyle=self.linestyles[group_name],
                        linewidth=2,
                        label=f'{group_name}'
                    )
                    # 创建插值函数（为了在相同的横坐标下比较不同组的纵坐标）
                    # bounds_error=False 处理超出 [0,255] 的情况
                    cdf_functions[group_name] = interp1d(sorted_data, cdf,
                                                         kind='linear', bounds_error=False, fill_value=(0, 1))

                # 2. 计算并标注 D-statistic (两两之间均做对比)
                group_names = ['April', 'July', 'November']
                x_eval = np.linspace(0, 255, 1000)  # 评估点

                # 使用 itertools.combinations 自动生成两两组合: (April, July), (April, November), (July, November)
                combinations = list(itertools.combinations(group_names, 2))

                # 为不同的对比组合分配不同的颜色，方便区分 D 值线
                # 或者统一使用黑色，但通过标签区分
                # 预设每组对比的颜色，建议使用深色系保证文字可读
                pair_colors = ['#D32F2F', '#1976D2', '#388E3C']  # 红、蓝、绿
                for idx, (g1, g2) in enumerate(combinations):
                    y1 = cdf_functions[g1](x_eval)
                    y2 = cdf_functions[g2](x_eval)

                    diff = np.abs(y1 - y2)
                    max_idx = np.argmax(diff)

                    max_d = diff[max_idx]
                    x_pos = x_eval[max_idx]
                    y_start, y_end = y1[max_idx], y2[max_idx]

                    color = pair_colors[idx]

                    # --- 绘制部分 ---
                    # 绘制垂直线，增加 alpha 防止遮挡背景曲线
                    plt.vlines(x=x_pos, ymin=min(y_start, y_end), ymax=max(y_start, y_end),
                               color=color, linestyle='--', linewidth=1.5, alpha=0.7)

                    # 线段端点
                    plt.scatter([x_pos, x_pos], [y_start, y_end], color=color, s=20, zorder=5)

                    # --- 避让标注逻辑 ---
                    # 1. 决定文字在虚线左侧还是右侧
                    # 如果 x 偏右，文字写左边；如果偏左，文字写右边
                    ha = 'left' if x_pos < 180 else 'right'
                    x_text_offset = 5 if ha == 'left' else -5

                    # 2. 纵向错位：防止三个 D 值的文字在 Y 轴中心打架
                    # 将 Y 轴分为三段高度，根据 idx 分配位置
                    y_centers = [0.2, 0.5, 0.8]
                    text_y = y_centers[idx]

                    # 3. 绘制指向 D 值的细引线 (可选，增加指向感)
                    plt.annotate(
                        f"$D_{{{g1}-{g2}}}$ = {max_d:.3f}",
                        xy=(x_pos, (y_start + y_end) / 2),  # 箭头指向 D 线中心
                        xytext=(x_pos + x_text_offset * 6, text_y),  # 文字偏移位置
                        fontsize=10,
                        fontweight='bold',
                        color='white',
                        ha=ha,
                        va='center',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor=color, alpha=0.8, edgecolor='none'),
                        arrowprops=dict(arrowstyle='->', color=color, connectionstyle="arc3,rad=0.1", alpha=0.6)
                    )
                # 图表美化
                plt.title(f"KS Test - CDF of {ch_name} Channels", fontsize=18)
                plt.xlabel("Pixel Value", fontsize=16)
                plt.ylabel("Empirical CDF", fontsize=16)
                plt.xlim(0, 255)
                plt.ylim(0, 1)
                plt.legend(loc='lower right', fontsize=14)
                plt.grid(alpha=0.3)
                plt.tight_layout()
                plt.savefig(f'CDF曲线-{ch_name}通道', dpi=600, bbox_inches='tight')
                plt.show()

            # 绘制KDE曲线
            group_names = ['April', 'July', 'November']
            # 设置对应的颜色（建议与 CDF 保持一致或使用更有区分度的色系）
            colors = {'April': '#1f77b4', 'July': '#2ca02c', 'November': '#d62728'}
            for ch_name in ['R']:
                plt.figure(figsize=(10, 6))

                for group in group_names:
                    # 从 raw_data 中获取展平的像素数据
                    if group not in self.analyzers['pixel'].raw_data[ch_name] or self.analyzers['pixel'].raw_data[ch_name][group] is None:
                        continue

                    data = self.analyzers['pixel'].raw_data[ch_name][group]
                    flat_data = data['flat']

                    # 1. 计算当前组的均值
                    mean_val = np.mean(flat_data)

                    # 2. 绘制 KDE 曲线
                    # fill=True 增加半透明填充，更美观
                    sns.kdeplot(
                        flat_data,
                        label=f"{group} (Mean: {mean_val:.1f})",
                        color=colors[group],
                        fill=True,
                        alpha=0.15,
                        linewidth=2
                    )

                    # 3. 绘制垂直均值线
                    # 获取当前 KDE 曲线的最大高度，用于控制虚线长度（或者直接画满整个 y 轴）
                    plt.axvline(
                        x=mean_val,
                        color=colors[group],
                        linestyle='--',
                        linewidth=1.5,
                        alpha=0.8
                    )

                    # 4. 在均值线上方标注数值
                    # 使用 transform=plt.gca().get_xaxis_transform() 可以让文本固定在顶部
                    plt.text(
                        mean_val + 1,
                        plt.gca().get_ylim()[1] * 0.9,
                        f'{mean_val:.1f}',
                        color=colors[group],
                        rotation=90,
                        fontsize=9,
                        fontweight='bold'
                    )

                # 图表美化
                plt.title(f"Density Distribution & Means - {ch_name} Channel", fontsize=18)
                plt.xlabel("Pixel Value", fontsize=16)
                plt.ylabel("Density", fontsize=16)
                plt.xlim(0, 255)
                # 自动调整 y 轴范围，给顶部的文本留出空间
                plt.ylim(0, plt.gca().get_ylim()[1] * 1.1)

                plt.legend(loc='upper right', fontsize=14)
                plt.grid(axis='y', alpha=0.3)
                plt.tight_layout()

                # 保存并展示
                plt.savefig(f'KDE曲线_{ch_name}.png', dpi=600, bbox_inches='tight')
                plt.show()
                plt.close()


            # 散点迁移路径图表示Wasserstein 距离
            for ch_name in ['R']:
                plt.figure(figsize=(12, 7))

                # 设定参考组
                ref_group = 'April'
                target_groups = ['July', 'November']
                colors = {'April': '#1f77b4', 'July': '#ff7f0e', 'November': '#2ca02c'}

                if ref_group not in self.analyzers['pixel'].raw_data[ch_name]:
                    continue

                # 1. 提取参考组的分位数数据 (用于对齐散点)
                ref_data = np.sort(self.analyzers['pixel'].raw_data[ch_name][ref_group]['flat'])
                # 取 50 个等间距的分位数点，避免散点过密
                quantiles = np.linspace(0, 1, 50)
                ref_qs = np.quantile(ref_data, quantiles)

                # 绘制参考组的 CDF 背景（轻微透明）
                plt.step(ref_data, np.linspace(0, 1, len(ref_data)), color=colors[ref_group],
                         label=f'{ref_group} (Ref)', alpha=0.3, where='post')

                # 2. 遍历目标组，绘制迁移路径
                for i, target in enumerate(target_groups):
                    if target not in self.analyzers['pixel'].raw_data[ch_name]:
                        continue

                    target_data = np.sort(self.analyzers['pixel'].raw_data[ch_name][target]['flat'])
                    target_qs = np.quantile(target_data, quantiles)

                    # 绘制目标组 CDF 曲线
                    plt.step(target_data, np.linspace(0, 1, len(target_data)), color=colors[target],
                             label=f'{target} Distribution', linewidth=1.5, where='post')

                    # 核心：绘制迁移矢量（散点+箭头/连线）
                    # 挑选部分点进行标注，避免视觉混乱
                    for q_idx in range(len(quantiles)):
                        x_start = ref_qs[q_idx]
                        x_end = target_qs[q_idx]
                        y_val = quantiles[q_idx]

                        # 绘制水平迁移线
                        plt.plot([x_start, x_end], [y_val, y_val], color=colors[target],
                                 alpha=0.4, linestyle='-', linewidth=0.8)

                        # 在终点画散点
                        if q_idx % 5 == 0:  # 每隔5个点强化显示
                            plt.scatter(x_end, y_val, color=colors[target], s=20, edgecolors='white', zorder=5)

                    # 3. 面积填充：直观展示 Wasserstein 距离
                    # 这一步计算 CDF 之间的差异区域并填充
                    common_x = np.linspace(0, 255, 500)
                    ref_cdf_interp = np.interp(common_x, ref_data, np.linspace(0, 1, len(ref_data)))
                    target_cdf_interp = np.interp(common_x, target_data, np.linspace(0, 1, len(target_data)))
                    plt.fill_between(common_x, ref_cdf_interp, target_cdf_interp,
                                     color=colors[target], alpha=0.1, label=f'W-Dist Area ({target})')

                # 4. 标注数值 (放在图表左上角，采用专业面板样式)
                res = analysis_results.get(ch_name, {})
                info_text = ""
                if 'ref_vs_cur1' in res:
                    info_text += f"W-Dist (Ref-July): {res['ref_vs_cur1']['wasserstein_distance']:.2f}\n"
                if 'ref_vs_cur2' in res:
                    info_text += f"W-Dist (Ref-Nov): {res['ref_vs_cur2']['wasserstein_distance']:.2f}"

                if info_text:
                    plt.gca().text(0.05, 0.95, info_text, transform=plt.gca().transAxes,
                                   verticalalignment='top', fontsize=10,
                                   bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8,
                                             edgecolor='#cccccc'))

                # 图表细节美化
                plt.title(f"Optimal Transport Visualization (Wasserstein Shift) - Channel {ch_name}", fontsize=18,
                          pad=15)
                plt.xlabel("Pixel Intensity", fontsize=16)
                plt.ylabel("Quantile / Cumulative Probability", fontsize=16)
                plt.xlim(0, 255)
                plt.ylim(0, 1.05)
                plt.grid(True, linestyle=':', alpha=0.6)
                plt.legend(loc='lower right', fontsize=14, frameon=True)

                plt.tight_layout()
                plt.savefig(f'Wasserstein距离{ch_name}.png', dpi=600)
                plt.show()


        except Exception as e:
            print(f"可视化失败: {e}")




class NumpyEncoder(json.JSONEncoder):
    """自定义编码器，处理 NumPy 数据类型"""
    def default(self, obj):
        if isinstance(obj, (np.int_, np.intc, np.intp, np.int8,
                            np.int16, np.int32, np.int64, np.uint8,
                            np.uint16, np.uint32, np.uint64)):
            return int(obj)
        elif isinstance(obj, (np.float_, np.float16, np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        elif isinstance(obj, (np.bool_)):
            return bool(obj)
        return json.JSONEncoder.default(self, obj)

def load_single_class_data(class_path: str, label: int, data_type: str) -> Dict[str, Any]:
    """加载单个类别（normal/bubble）的图像数据并打标签"""
    images = []
    labels = []
    if not os.path.exists(class_path):
        print(f"警告：类别路径不存在 {class_path}，跳过该类别")
        return {'images': images, 'labels': labels}

    # 遍历目录下的图像文件
    for img_name in os.listdir(class_path):
        img_path = os.path.join(class_path, img_name)
        if not img_name.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            continue
        try:
            # 读取图像（Pillow方式，也可替换为cv2）
            with Image.open(img_path) as img:
                img_array = np.array(img)
            if img_array is None:
                continue
            # 收集数据
            images.append(img_array)
            labels.append(label)

        except Exception as e:
            print(f"读取图像 {img_path} 出错：{str(e)}，跳过")
    print(f"成功读取 {data_type}-{'normal' if label == 0 else 'bubble'}：共 {len(images)} 张")
    return {'images': images, 'labels': labels}


def export_to_origin_format(analysis_results, analyzer):
    """
    将分析结果导出为 Origin 可读的格式
    """

    # 1. 导出全局统计量（均值、熵、方差）
    stats_data = []
    if 'pixel_level' in analysis_results:
        pixel_results = analysis_results['pixel_level']
        if 'global_statistics' in pixel_results:
            stats = pixel_results['global_statistics']

            # 创建数据行
            stats_row = {
                'Month': ['April', 'July', 'November'],
                'Mean': [stats['reference']['mean'],
                         stats['current1']['mean'],
                         stats['current2']['mean']],
                'Variance': [stats['reference']['var'],
                             stats['current1']['var'],
                             stats['current2']['var']],
                'Entropy': [stats['reference']['entropy'],
                            stats['current1']['entropy'],
                            stats['current2']['entropy']],
                'Std_Dev': [stats['reference']['std'],
                            stats['current1']['std'],
                            stats['current2']['std']]
            }

            df_stats = pd.DataFrame(stats_row)
            df_stats.to_csv('Origin_Global_Statistics.csv', index=False)
            df_stats.to_excel('Origin_Global_Statistics.xlsx', index=False)
            print("✓ 全局统计量已导出")

    # 2. 导出通道对比指标（KS, JS, Wasserstein）
    channel_comparisons = []
    if 'pixel_level' in analysis_results and 'channel_analysis' in analysis_results['pixel_level']:
        channel_results = analysis_results['pixel_level']['channel_analysis']

        for channel, comparisons in channel_results.items():
            for comp_name, metrics in comparisons.items():
                parts = comp_name.split('_vs_')
                if len(parts) == 2:
                    month1, month2 = parts
                else:
                    month1, month2 = comp_name.split('_vs_') if '_vs_' in comp_name else (comp_name, comp_name)

                channel_comparisons.append({
                    'Channel': channel,
                    'Month1': month1,
                    'Month2': month2,
                    'Comparison': f'{month1}_{month2}',
                    'KS_Statistic': metrics.get('ks_statistic', None),
                    'KS_P_Value': float(metrics.get('ks_p_value', 0)) if isinstance(metrics.get('ks_p_value'),
                                                                                    str) else metrics.get('ks_p_value'),
                    'JS_Divergence': metrics.get('js_divergence', None),
                    'Wasserstein_Distance': metrics.get('wasserstein_distance', None),
                    'Has_Shift': metrics.get('has_shift', False)
                })

        df_comparisons = pd.DataFrame(channel_comparisons)

        # 创建透视表格式（更适合 Origin）
        pivot_ks = df_comparisons.pivot_table(
            values='KS_Statistic',
            index='Comparison',
            columns='Channel',
            aggfunc='first'
        )
        pivot_wasserstein = df_comparisons.pivot_table(
            values='Wasserstein_Distance',
            index='Comparison',
            columns='Channel',
            aggfunc='first'
        )
        pivot_js = df_comparisons.pivot_table(
            values='JS_Divergence',
            index='Comparison',
            columns='Channel',
            aggfunc='first'
        )

        # 保存为多个文件
        df_comparisons.to_csv('Origin_Channel_Comparisons.csv', index=False)
        pivot_ks.to_csv('Origin_KS_Matrix.csv')
        pivot_wasserstein.to_csv('Origin_Wasserstein_Matrix.csv')
        pivot_js.to_csv('Origin_JS_Matrix.csv')

        print("✓ 通道对比指标已导出")

    # 3. 导出 CDF 数据（用于 Origin 中绘制 CDF 曲线）
    cdf_data = []
    for ch_name in ['R', 'G', 'B']:
        for group_name in ['April', 'July', 'November']:
            if ch_name in analyzer.analyzers['pixel'].raw_data:
                if group_name in analyzer.analyzers['pixel'].raw_data[ch_name]:
                    data = analyzer.analyzers['pixel'].raw_data[ch_name][group_name]
                    if data is not None:
                        flat_data = data['flat']
                        sorted_data = np.sort(flat_data)
                        cdf = np.arange(1, len(sorted_data) + 1) / len(sorted_data)

                        # 采样以减少数据量（Origin 处理大量数据可能较慢）
                        sample_size = min(1000, len(sorted_data))
                        indices = np.linspace(0, len(sorted_data) - 1, sample_size, dtype=int)

                        for idx in indices:
                            cdf_data.append({
                                'Channel': ch_name,
                                'Month': group_name,
                                'Pixel_Value': sorted_data[idx],
                                'CDF_Value': cdf[idx]
                            })

    df_cdf = pd.DataFrame(cdf_data)
    df_cdf.to_csv('Origin_CDF_Data.csv', index=False)
    print("✓ CDF 数据已导出")

    # 4. 导出 KDE 数据（用于 Origin 中绘制密度曲线）
    kde_data = []
    from scipy.stats import gaussian_kde

    for ch_name in ['R', 'G', 'B']:
        for group_name in ['April', 'July', 'November']:
            if ch_name in analyzer.analyzers['pixel'].raw_data:
                if group_name in analyzer.analyzers['pixel'].raw_data[ch_name]:
                    data = analyzer.analyzers['pixel'].raw_data[ch_name][group_name]
                    if data is not None:
                        flat_data = data['flat']

                        # 计算 KDE
                        kde = gaussian_kde(flat_data)
                        x_grid = np.linspace(0, 255, 200)
                        density = kde(x_grid)

                        for x, d in zip(x_grid, density):
                            kde_data.append({
                                'Channel': ch_name,
                                'Month': group_name,
                                'Pixel_Value': x,
                                'Density': d
                            })

    df_kde = pd.DataFrame(kde_data)
    df_kde.to_csv('Origin_KDE_Data.csv', index=False)
    print("✓ KDE 数据已导出")

    # 5. 创建 Origin 项目文件说明
    with open('Origin_Import_Instructions.txt', 'w', encoding='utf-8') as f:
        f.write("=== Origin 数据导入说明 ===\n\n")
        f.write("1. 全局统计量数据: Origin_Global_Statistics.csv\n")
        f.write("   - 用于绘制柱状图、折线图\n")
        f.write("   - 包含列: Month, Mean, Variance, Entropy, Std_Dev\n\n")
        f.write("2. 通道对比数据: Origin_Channel_Comparisons.csv\n")
        f.write("   - 用于绘制热力图、散点图\n")
        f.write("   - 包含列: Channel, Comparison, KS_Statistic, JS_Divergence, Wasserstein_Distance\n\n")
        f.write("3. CDF 数据: Origin_CDF_Data.csv\n")
        f.write("   - 用于绘制累积分布函数曲线\n")
        f.write("   - 包含列: Channel, Month, Pixel_Value, CDF_Value\n\n")
        f.write("4. KDE 数据: Origin_KDE_Data.csv\n")
        f.write("   - 用于绘制核密度估计曲线\n")
        f.write("   - 包含列: Channel, Month, Pixel_Value, Density\n\n")
        f.write("=== Origin 绘图建议 ===\n\n")
        f.write("CDF 曲线:\n")
        f.write("  - 选择 Plot > Statistical > CDF\n")
        f.write("  - 或使用 Line + Symbol 图\n\n")
        f.write("KDE 曲线:\n")
        f.write("  - 选择 Plot > Statistical > Probability Density\n")
        f.write("  - 或使用 Line 图 + 填充\n\n")
        f.write("热力图:\n")
        f.write("  - 选择 Plot > Contour > Heat Map\n")
        f.write("  - 使用导出的矩阵文件 (KS_Matrix, Wasserstein_Matrix)\n")

    print("✓ 所有数据已导出完成")
    print("✓ 请查看 Origin_Import_Instructions.txt 获取详细说明")
def main():
    REF_NORMAL_PATH = r'E:\data_distribution_shift\data\normal_data\same_batch\4\gray_img\4_4（实验数据）\crop_image\调试暂时锁定'   # 参考normal数据路径
    REF_BUBBLE_PATH = r'E:\data_distribution_shift\data\defect_data\bubble\4\cropped_images'   # 参考bubble数据路径

    CUR_NORMAL_PATH1 = r'E:\data_distribution_shift\data\normal_data\same_batch\7\gray_img\7_21（实验数据）\crop_image'     # 当前normal数据路径

    CUR_NORMAL_PATH2 = r'E:\data_distribution_shift\data\normal_data\same_batch\11\gray_img\11_12（实验数据）\crop_image'     # 当前normal数据路径
    CUR_BUBBLE_PATH3 = r'E:\data_distribution_shift\data\defect_data\bubble\11\cropped_images'     # 当前bubble数据路径

    ref_normal_data = load_single_class_data(REF_NORMAL_PATH, label=0, data_type='reference')
    # ref_bubble_data = load_single_class_data(REF_BUBBLE_PATH, label=1, data_type='reference')
    cur_normal_data1 = load_single_class_data(CUR_NORMAL_PATH1, label=0, data_type='current')

    cur_normal_data2 = load_single_class_data(CUR_NORMAL_PATH2, label=0, data_type='current')

    # ref_images = ref_normal_data['images'] + ref_bubble_data['images']  # 图像列表拼接
    # ref_labels = ref_normal_data['labels'] + ref_bubble_data['labels']  # 标签列表拼接
    #
    # cur_images = cur_normal_data['images'] + cur_bubble_data['images']
    # cur_labels = cur_normal_data['labels'] + cur_bubble_data['labels']
    ref_images = ref_normal_data['images']   # 图像列表拼接
    img = ref_images[0]
    print(f"图像形状: {img.shape}")
    ref_labels = ref_normal_data['labels']  # 标签列表拼接

    cur_images1 = cur_normal_data1['images']
    cur_labels1 = cur_normal_data1['labels']

    cur_images2 = cur_normal_data2['images']
    cur_labels2 = cur_normal_data2['labels']

    # 验证拼接结果
    print(f"\n参考图像总数：{len(ref_images)} 张（4月={len(ref_normal_data['images'])}, 7月={len(cur_normal_data1['images'])}, 11月={len(cur_normal_data2['images'])}）")

    # 2. 初始化分析框架
    pixel_analyzer = PixelLevelAnalyzer()
    pixel_analyzer._analyze_channel_distribution(ref_images,cur_images1,cur_images2)
    analyzer = UnifiedTireDriftAnalysisFramework(pixelanalyzer=pixel_analyzer, config={
        'analysis_levels': ['pixel'],
        'visualization_enabled':True
    })

    # 3. 执行分析
    print("开始执行分布偏移分析...")
    reference_data = {'images': ref_images, 'labels': ref_labels}
    current_data1 = {'images': cur_images1, 'labels': cur_labels1}
    current_data2 = {'images': cur_images2, 'labels': cur_labels2}

    results = analyzer.analyze_drift(reference_data, current_data1, current_data2)
    export_to_origin_format(results, analyzer)
if __name__ == '__main__':
    main()
