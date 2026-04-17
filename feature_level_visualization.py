import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import models, transforms
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import cv2
import pandas as pd

# --- 1. 数据集与分析器基础 ---

class TirePngDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_files = [f for f in os.listdir(root_dir) if f.lower().endswith('.tif')]
        if len(self.image_files) == 0:
            raise FileNotFoundError(f"No tif in {root_dir}")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.root_dir, self.image_files[idx])
        image = Image.open(img_path).convert('RGB')
        if self.transform: image = self.transform(image)
        return image, img_path  # 额外返回路径方便追踪


class FeatureAnalyzer:
    def __init__(self, model_name='resnet50'):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # # 修改这里：强制设为 cpu
        # self.device = torch.device("cpu")
        # print("警告：由于显卡架构太新，当前强制切换至 CPU 模式进行计算。")
        self.model = getattr(models, model_name)(weights=models.ResNet50_Weights.IMAGENET1K_V1).to(self.device).eval()

        self.features = {}
        self.gradients = {}
        self.layers = {'Stage_1': self.model.layer1, 'Stage_2': self.model.layer2,
                       'Stage_3': self.model.layer3, 'Stage_4': self.model.layer4}

    # 重新设计的 Hook 机制，确保梯度能被正确捕获
    def _save_gradient(self, name):
        def hook(module, grad_input, grad_output):
            self.gradients[name] = grad_output[0].detach()

        return hook

    def _save_feature(self, name):
        def hook(module, input, output):
            self.features[name] = output

        return hook

    def extract_features(self, loader):
        """用于批量计算 CKA 的特征提取"""
        all_feats = {name: [] for name in self.layers.keys()}
        # 批量处理时不注册梯度 Hook 以节省内存
        handles = [layer.register_forward_hook(self._save_feature(name)) for name, layer in self.layers.items()]

        with torch.no_grad():
            for imgs, _ in loader:
                self.model(imgs.to(self.device))
                for name in self.layers.keys():
                    all_feats[name].append(torch.mean(self.features[name], dim=[2, 3]).cpu())

        for h in handles: h.remove()
        return {k: torch.cat(v, dim=0) for k, v in all_feats.items()}

    @staticmethod
    def compute_cka(X, Y):
        """计算两个分布特征矩阵的 CKA 相似度"""

        def centering(K):
            n = K.shape[0]
            unit = torch.ones([n, n])
            I = torch.eye(n)
            H = I - unit / n
            return torch.matmul(torch.matmul(H, K), H)

        # 确保样本量一致进行对比
        min_n = min(X.shape[0], Y.shape[0])
        X, Y = X[:min_n], Y[:min_n]

        K = torch.matmul(X, X.T)
        L = torch.matmul(Y, Y.T)
        Kc, Lc = centering(K), centering(L)
        hsic = (Kc * Lc).sum()
        norm = torch.sqrt((Kc ** 2).sum() * (Lc ** 2).sum())
        return (hsic / norm).item()




# --- 2. 主逻辑执行 ---
if __name__ == '__main__':
    train_path = r"D:\data_distribution_shift\analysis_level\struct_data\4\crop"
    test_path = r"D:\data_distribution_shift\analysis_level\struct_data\11\crop"
    single_test_img_path = r"D:\data_distribution_shift\analysis_level\struct_data\7\crop\7_patch_3_3.tif"  # 请确保该图存在

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    analyzer = FeatureAnalyzer('resnet50')

    # A. Null Hypothesis 数据准备
    full_train_ds = TirePngDataset(train_path, transform)
    indices = torch.randperm(len(full_train_ds))
    split = len(full_train_ds) // 2
    print(split)
    loader_null_a = DataLoader(Subset(full_train_ds, indices[:split]), batch_size=64)
    loader_null_b = DataLoader(Subset(full_train_ds, indices[split:]), batch_size=64)

    # B. 正常 Train vs Test 数据准备
    loader_train = DataLoader(full_train_ds, batch_size=64)
    loader_test = DataLoader(TirePngDataset(test_path, transform), batch_size=64)

    # 特征提取
    f_null_a = analyzer.extract_features(loader_null_a)
    f_null_b = analyzer.extract_features(loader_null_b)
    f_train = analyzer.extract_features(loader_train)
    f_test = analyzer.extract_features(loader_test)
    a= analyzer.compute_cka(f_null_a['Stage_4'], f_null_b['Stage_4'])
    # print(a)

    # --- 1. 计算并存储 CKA 数据 ---
    stages = ['Stage_1', 'Stage_2', 'Stage_3', 'Stage_4']
    cka_results = [analyzer.compute_cka(f_train[s], f_test[s]) for s in stages]
    cka_null = [analyzer.compute_cka(f_train[s], f_train[s]) for s in stages]
    drift_threshold = [0.8] * len(stages)  # 阈值线数据

    # 构造 CKA DataFrame
    df_cka = pd.DataFrame({
        'Stage': stages,
        'Inter_distribution_CKA': cka_results,
        'Baseline': cka_null,
        'Drift_Threshold': drift_threshold
    })

    # 导出 CSV
    cka_csv_path = "4-7origin_cka_data.csv"
    df_cka.to_csv(cka_csv_path, index=False)
    print(f"CKA 数据已保存至: {cka_csv_path}")


    # --- 2. 计算并存储 SVD 数据 ---
    def get_svd_energy(feat):
        """返回前50个奇异值能量占比"""
        data = StandardScaler().fit_transform(feat.numpy())
        _, s, _ = np.linalg.svd(data, full_matrices=False)
        energy = (s ** 2) / np.sum(s ** 2)
        return energy[:50]


    energy_train = get_svd_energy(f_train['Stage_4'])
    energy_test = get_svd_energy(f_test['Stage_4'])
    indices = np.arange(len(energy_train))

    # 构造 SVD DataFrame
    df_svd = pd.DataFrame({
        'Singular_Value_Index': indices,
        'Training_Energy': energy_train,
        'Test_Energy': energy_test
    })

    # 导出 CSV
    svd_csv_path = "4-7origin_svd_data.csv"
    df_svd.to_csv(svd_csv_path, index=False)
    print(f"SVD 数据已保存至: {svd_csv_path}")


    # --- 3. 可视化 1: CKA 与 Null Hypothesis ---

    # 4. 可视化与学术图表
    stages = ['Stage_1', 'Stage_2', 'Stage_3', 'Stage_4']
    cka_results = [analyzer.compute_cka(f_train[s], f_test[s]) for s in stages]
    # 这代表了“理想状态下的完美对齐”
    cka_null = [analyzer.compute_cka(f_train[s], f_train[s]) for s in stages]

    plt.figure(figsize=(15, 6))

    # 图 1: CKA 层级分析 (显示特征漂移的深度敏感性)
    plt.subplot(1, 2, 1)
    plt.plot(stages, cka_results, marker='s', markersize=6, lw=2,label="Inter-distribution CKA" , color='#1f77b4')
    plt.plot(stages, cka_null, marker='s', markersize=6, lw=2, label="Baseline", color='gray', alpha=0.6)
    plt.axhline(y=0.8, color='r', linestyle='--', alpha=0.5, label='Drift Threshold')
    plt.title("Latent Space Alignment (CKA Analysis)", fontsize=18)
    plt.xlabel("Stage",fontsize=16)
    plt.ylabel("Linear CKA Similarity Index", fontsize=16)
    plt.ylim(0.4, 1.1)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(loc="lower left", framealpha=0.6, fontsize=14)

    # 图 2: SVD 奇异值能谱 (显示高维信息的保留度)
    plt.subplot(1, 2, 2)


    def plot_svd(feat, label, color):
        data = StandardScaler().fit_transform(feat.numpy())
        _, s, _ = np.linalg.svd(data, full_matrices=False)
        energy = (s ** 2) / np.sum(s ** 2)
        plt.plot(energy[:50], label=label, color=color, lw=2)


    plot_svd(f_train['Stage_4'], "Training (Standard)", "#2ca02c")
    plot_svd(f_test['Stage_4'], "Test (Potential Drift)", "#d62728")
    plt.yscale('log')
    plt.title("Feature Singular Value Spectrum (Stage 4)", fontsize=18)
    plt.xlabel("Singular Value Index",fontsize=16)
    plt.ylabel("Normalized Energy",fontsize=16)
    plt.legend(loc="upper right", framealpha=0.6, fontsize=14)
    plt.grid(True, which="both", linestyle=':', alpha=0.4)

    plt.tight_layout()
    plt.savefig("特征级偏移分析.png")
    plt.show()

# --- 4. 可视化 2: Drift-CAM 特征漂移回传 ---

def generate_drift_cam(analyzer, target_img_path, ref_mean_feat, stage='Stage_1'):
    # 1. 加载图像并预处理
    img_pil = Image.open(target_img_path).convert('RGB')
    input_tensor = transform(img_pil).unsqueeze(0).to(analyzer.device)
    input_tensor.requires_grad = True  # 必须开启

    # 用于存储特征和梯度的临时容器
    container = {'feat': None, 'grad': None}

    # 定义临时 Hook
    def forward_hook(module, input, output):
        container['feat'] = output

    def backward_hook(grad):
        container['grad'] = grad

    # 注册 Hook (仅针对本次计算)
    target_layer = analyzer.layers[stage]
    h_f = target_layer.register_forward_hook(forward_hook)

    # 2. 前向传播
    analyzer.model.zero_grad()
    analyzer.model(input_tensor)

    # 获取特征图并手动注册张量级别的 Backward Hook (比模块 Hook 更稳定)
    feature_map = container['feat']
    h_b = feature_map.register_hook(backward_hook)

    # 3. 计算漂移损失 (GAP 后计算距离)
    current_feat = torch.mean(feature_map, dim=[2, 3])
    loss = F.mse_loss(current_feat, ref_mean_feat.to(analyzer.device))

    # 4. 反向传播
    loss.backward()

    # 5. 检查并处理结果
    if container['grad'] is None:
        h_f.remove();
        h_b.remove()
        raise RuntimeError(f"梯度捕获失败！请检查 {stage} 是否在计算图中。")

    # Grad-CAM 计算
    f_map = feature_map.detach().squeeze(0)  # [C, H, W]
    grads = container['grad'].detach().squeeze(0)  # [C, H, W]

    # 权重 Alpha: 梯度的全局平均
    weights = torch.mean(grads, dim=[1, 2], keepdim=True)  # [C, 1, 1]
    cam = torch.sum(weights * f_map, dim=0).cpu().numpy()  # [H, W]

    # ReLU 修正与归一化
    cam = np.maximum(cam, 0)
    cam = cv2.resize(cam, (224, 224))
    if cam.max() > 0:
        cam = cam / cam.max()

    # 移除 Hook
    h_f.remove()
    h_b.remove()

    return img_pil.resize((224, 224)), cam
# 计算训练集 Stage 4 的质心 (Centroid)
train_centroid_s4 = torch.mean(f_train['Stage_4'], dim=0, keepdim=True)
train_centroid_s1 = torch.mean(f_train['Stage_1'], dim=0, keepdim=True)

# 确保 single_test_img_path 是正确的 PNG 路径
try:
    orig_img, drift_mask = generate_drift_cam(analyzer, single_test_img_path, train_centroid_s1)

    plt.figure(figsize=(12, 5))

    # 原图
    plt.subplot(1, 3, 1)
    plt.imshow(orig_img)
    plt.title("Original Test Image (Shifted)")
    plt.axis('off')

    # 漂移归因图
    plt.subplot(1, 3, 2)
    plt.imshow(orig_img)
    # 荧光绿 (Green overlay)
    mask_overlay = np.zeros((224, 224, 4))
    mask_overlay[..., 1] = 1.0  # Green 通道
    mask_overlay[..., 3] = drift_mask * 0.9  # 透明度设为 0.7
    plt.imshow(mask_overlay)
    plt.title("Drift Attribution (Evidence of Feature Shift)")
    plt.axis('off')

    plt.savefig("drift_analysis_final.png", dpi=300)
    plt.show()

except Exception as e:
    import traceback

    traceback.print_exc()
    print(f"Error: {e}")