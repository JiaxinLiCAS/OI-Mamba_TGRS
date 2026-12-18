# # -*- coding:utf-8 -*-
# import os
# import numpy as np
# import scipy.io as sio
# import torch
# import torch.utils.data as Data
# import random
# from sklearn.decomposition import PCA
# from einops import rearrange
# from module import get_image_cubes
#
# def setup_seed(seed):
#     torch.manual_seed(seed)
#     torch.cuda.manual_seed_all(seed)
#     np.random.seed(seed)
#     random.seed(seed)
#     torch.backends.cudnn.deterministic = True
#     torch.backends.cudnn.benchmark = False
#
# def applyPCA(X, numComponents=75):
#     newX = np.reshape(X, (-1, X.shape[2]))
#     pca = PCA(n_components=numComponents, whiten=True)
#     newX = pca.fit_transform(newX)
#     newX = np.reshape(newX, (X.shape[0], X.shape[1], numComponents))
#     return newX
#
# def split_data(gt, train_ratio, seed=100):
#     """
#     功能：当缺少 TRLabel/TSLabel 文件时，自动从 GT 随机划分训练集和测试集
#     """
#     random.seed(seed)
#     np.random.seed(seed)
#
#     train_label = np.zeros_like(gt)
#     test_label = np.zeros_like(gt)
#
#     classes = np.unique(gt)
#     classes = classes[classes != 0]  # 去除背景类 0
#
#     for c in classes:
#         # 获取当前类别的所有坐标位置
#         idx = np.argwhere(gt == c)
#         np.random.shuffle(idx)
#
#         # 计算该类别的训练样本数量
#         train_num = int(len(idx) * train_ratio)
#
#         # 至少保证有1个训练样本，防止报错
#         if train_num == 0 and len(idx) > 0:
#             train_num = 1
#
#         train_idx = idx[:train_num]
#         test_idx = idx[train_num:]
#
#         # 填充 Label 矩阵
#         for i in train_idx:
#             train_label[i[0], i[1]] = c
#         for i in test_idx:
#             test_label[i[0], i[1]] = c
#
#     return train_label, test_label
# #
# # def load_mat_file(path, key_candidates):
# #     if not os.path.exists(path):
# #         raise FileNotFoundError(f"找不到文件: {path}")
# #
# #     mat = sio.loadmat(path)
# #     for key in key_candidates:
# #         if key in mat:
# #             return mat[key]
# #
# #     valid_keys = [k for k in mat.keys() if not k.startswith('__')]
# #     if valid_keys:
# #         print(f"警告: 在 {os.path.basename(path)} 中未找到预期的 Key {key_candidates}，将使用 '{valid_keys[0]}'")
# #         return mat[valid_keys[0]]
# #
# #     raise KeyError(f"在文件 {path} 中未找到有效数据，可用 Keys: {mat.keys()}")
#
# def load_mat_file(path, expected_keys=None):
#     """
#     健壮的 .mat 文件读取器，自动兼容 MATLAB v7.2(scipy) 和 v7.3(h5py) 格式
#     """
#     if expected_keys is None:
#         expected_keys = []
#
#     try:
#         # 1. 尝试使用常规的 scipy.io 读取 (适用于 v7.2 及更早版本)
#         mat = sio.loadmat(path)
#
#         if expected_keys:
#             for key in expected_keys:
#                 if key in mat:
#                     return mat[key]
#
#         # 如果没有指定 key 或者指定的 key 不存在，返回第一个非内置变量
#         for key in mat.keys():
#             if not key.startswith('__'):
#                 print(f"警告: 未找到预期的 Key，自动使用找到的 Key: '{key}'")
#                 return mat[key]
#
#     except (ValueError, NotImplementedError) as e:
#         # 2. 如果捕获到 ValueError (version 0, 0) 或 NotImplementedError，说明是 v7.3 格式
#         print(f"检测到 MATLAB v7.3 格式文件 ({path})，正在使用 h5py 读取...")
#         try:
#             import h5py
#         except ImportError:
#             raise ImportError("读取 v7.3 格式的 .mat 文件需要 h5py 库，请运行 'pip install h5py' 安装。")
#
#         with h5py.File(path, 'r') as f:
#             if expected_keys:
#                 for key in expected_keys:
#                     if key in f:
#                         # 注意：h5py 读取 MATLAB 矩阵时，维度顺序是倒置的，需要转置 (Transpose)
#                         data = np.array(f[key])
#                         if data.ndim >= 2:
#                             data = data.T
#                         return data
#
#             # 如果没找到 key，同样返回第一个非系统 key
#             for key in f.keys():
#                 if not key.startswith('#'):
#                     print(f"警告: 未找到预期的 Key，自动使用 h5py 找到的 Key: '{key}'")
#                     data = np.array(f[key])
#                     if data.ndim >= 2:
#                         data = data.T
#                     return data
#
#     raise KeyError(f"在 {path} 中无法提取任何有效数据！")
#
#
# # 【关键修改】：这里增加了 train_ratio 参数，默认 0.1
# def load_data(dataset, train_ratio=0.1):
#     current_dir = os.path.dirname(os.path.abspath(__file__))
#     data_path = os.path.join(current_dir, 'data')
#
#     print(f"正在加载数据集: {dataset}, 目标训练比例: {train_ratio}")
#
#     if dataset == 'Houston':
#         HSI_data = load_mat_file(os.path.join(data_path, '2013houston_hsi.mat'), ['HSI', 'hsi', 'data'])
#         LiDAR_data = load_mat_file(os.path.join(data_path, '2013houston_lidar.mat'), ['LiDAR', 'lidar', 'data'])
#         GT = load_mat_file(os.path.join(data_path, '2013houston_gt.mat'), ['gt', 'GT', 'data'])
#         LiDAR_data = np.expand_dims(LiDAR_data, axis=-1)
#         # 使用传入的 train_ratio
#         Train_data, Test_data = split_data(GT, train_ratio=train_ratio)
#
#     elif dataset == 'Trento':
#         HSI_data = load_mat_file(os.path.join(data_path, 'trento_hsi.mat'), ['HSI', 'hsi'])
#         LiDAR_data = load_mat_file(os.path.join(data_path, 'trento_lidar.mat'), ['LiDAR', 'lidar'])
#         GT = load_mat_file(os.path.join(data_path, 'trento_gt.mat'), ['gt', 'GT'])
#         LiDAR_data = np.expand_dims(LiDAR_data, axis=-1)
#         Train_data, Test_data = split_data(GT, train_ratio=train_ratio)
#
#     elif dataset == 'MUUFL':
#         HSI_data = load_mat_file(os.path.join(data_path, 'muufl_hsi.mat'), ['HSI', 'hsi'])
#         LiDAR_data = load_mat_file(os.path.join(data_path, 'muufl_lidar.mat'), ['LiDAR', 'lidar'])
#         GT = load_mat_file(os.path.join(data_path, 'muufl_gt.mat'), ['gt', 'GT'])
#         GT[GT == -1] = 0
#         Train_data, Test_data = split_data(GT, train_ratio=train_ratio)
#
#     elif dataset == 'Berlin':
#         HSI_data = load_mat_file(os.path.join(data_path, 'berlin_hsi.mat'), ['data_HS_LR', 'HSI', 'hsi'])
#         LiDAR_data = load_mat_file(os.path.join(data_path, 'berlin_sar.mat'), ['data_SAR_HR', 'SAR', 'LiDAR'])
#         GT = load_mat_file(os.path.join(data_path, 'berlin_gt.mat'), ['gt', 'GT'])
#         if LiDAR_data.ndim == 2:
#             LiDAR_data = np.expand_dims(LiDAR_data, axis=-1)
#         Train_data, Test_data = split_data(GT, train_ratio=train_ratio)
#
#     elif dataset == 'Augsburg':
#         HSI_data = load_mat_file(os.path.join(data_path, 'augsburg_hsi.mat'), ['data_HS_LR', 'HSI'])
#         LiDAR_data = load_mat_file(os.path.join(data_path, 'augsburg_sar.mat'), ['data_DSM', 'data_SAR_HR', 'LiDAR'])
#         GT = load_mat_file(os.path.join(data_path, 'augsburg_gt.mat'), ['gt', 'GT'])
#         if LiDAR_data.ndim == 2:
#             LiDAR_data = np.expand_dims(LiDAR_data, axis=-1)
#         Train_data, Test_data = split_data(GT, train_ratio=train_ratio)
#
#     # elif dataset == 'Mangrove2':
#     #     HSI_data = load_mat_file(os.path.join(data_path, 'HSI_data.mat'), ['data_HS_LR', 'HSI'])
#     #     LiDAR_data = load_mat_file(os.path.join(data_path, 'LiDAR_data.mat'), ['data_DSM', 'data_SAR_HR', 'LiDAR'])
#     #     GT = load_mat_file(os.path.join(data_path, 'Ground_Truth.mat'), ['gt', 'GT'])
#     #     if LiDAR_data.ndim == 2:
#     #         LiDAR_data = np.expand_dims(LiDAR_data, axis=-1)
#     #     Train_data, Test_data = split_data(GT, train_ratio=train_ratio)
#
#     elif dataset == 'Mangrove2':
#         # 更新了正确的 Key，消除未找到 Key 的警告
#         HSI_data = load_mat_file(os.path.join(data_path, 'HSI_data.mat'), ['HSI_cube', 'data_HS_LR', 'HSI'])
#         LiDAR_data = load_mat_file(os.path.join(data_path, 'LiDAR_data.mat'),['LiDAR_CHM', 'data_DSM', 'data_SAR_HR', 'LiDAR'])
#         GT = load_mat_file(os.path.join(data_path, 'Ground_Truth.mat'), ['ground_truth', 'gt', 'GT'])
#         # =========================================================
#         # 【关键修复】：自动将 255 等异常像素标签映射为连续整数 1, 2, 3...
#         # =========================================================
#         unique_labels = np.unique(GT)
#         unique_labels = unique_labels[unique_labels != 0]  # 排除背景 0
#         new_GT = np.zeros_like(GT)
#         for new_idx, old_val in enumerate(unique_labels, start=1):
#             new_GT[GT == old_val] = new_idx
#         GT = new_GT
#
#         print(
#             f"✅ Mangrove2 标签已重新映射，原始标签: {unique_labels.tolist()} -> 映射后有效类别数: {len(unique_labels)}")
#         # =========================================================
#
#         if LiDAR_data.ndim == 2:
#             LiDAR_data = np.expand_dims(LiDAR_data, axis=-1)
#         Train_data, Test_data = split_data(GT, train_ratio=train_ratio)
#
#     else:
#         raise ValueError(f"未知的数据集名称: {dataset}")
#
#     return HSI_data, LiDAR_data, Train_data, Test_data, GT
#
# def generater(dataset_name, X_hsi, X_lidar, train_pixels, test_pixels, GT, batch_size, windowSize):
#     x_train_hsi, y_train_hsi = get_image_cubes(input_data=X_hsi, pixels_select=train_pixels, windowSize=windowSize)
#     x_test_hsi, y_test_hsi = get_image_cubes(input_data=X_hsi, pixels_select=test_pixels, windowSize=windowSize)
#
#     x_train_lidar, y_train_lidar = get_image_cubes(input_data=X_lidar, pixels_select=train_pixels, windowSize=windowSize)
#     x_test_lidar, y_test_lidar = get_image_cubes(input_data=X_lidar, pixels_select=test_pixels, windowSize=windowSize)
#
#     TRAIN_SIZE = x_train_hsi.shape[0]
#     TEST_SIZE = x_test_hsi.shape[0]
#     TOTAL_SIZE = TRAIN_SIZE + TEST_SIZE
#
#     hsi_train_tensor = torch.from_numpy(x_train_hsi).type(torch.FloatTensor)
#     hsi_test_tensor = torch.from_numpy(x_test_hsi).type(torch.FloatTensor)
#     lidar_train_tensor = torch.from_numpy(x_train_lidar).type(torch.FloatTensor)
#     lidar_test_tensor = torch.from_numpy(x_test_lidar).type(torch.FloatTensor)
#     y_train = torch.from_numpy(y_train_hsi).type(torch.int64)
#     y_test = torch.from_numpy(y_test_hsi).type(torch.int64)
#
#     torch_train = Data.TensorDataset(hsi_train_tensor, lidar_train_tensor, y_train)
#     torch_test = Data.TensorDataset(hsi_test_tensor, lidar_test_tensor, y_test)
#
#     train_iter = Data.DataLoader(dataset=torch_train, batch_size=batch_size, shuffle=True, num_workers=0)
#     test_iter = Data.DataLoader(dataset=torch_test, batch_size=batch_size, shuffle=False, num_workers=0)
#
#     return TRAIN_SIZE, TEST_SIZE, TOTAL_SIZE, train_iter, test_iter
#
# def normalize(X, type):
#     x = np.zeros(shape=X.shape, dtype='float32')
#     if type == 1:
#         for i in range(X.shape[2]):
#             temp = X[:, :, i]
#             mean = np.mean(temp)
#             std = np.std(temp)
#             x[:, :, i] = ((temp - mean) / std)
#     if type == 2:
#         for i in range(X.shape[2]):
#             x[:, :, i] = (X[:, :, i]-X[:, :, i].min()) / (X[:, :, i].max() - X[:, :, i].min())
#     return x

# -*- coding:utf-8 -*-
import os
import numpy as np
import scipy.io as sio
import torch
import torch.utils.data as Data
import random
from sklearn.decomposition import PCA
from module import get_image_cubes


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def applyPCA(X, numComponents=75):
    newX = np.reshape(X, (-1, X.shape[2]))
    pca = PCA(n_components=numComponents, whiten=True)
    newX = pca.fit_transform(newX)
    newX = np.reshape(newX, (X.shape[0], X.shape[1], numComponents))
    return newX


def split_data(gt, train_ratio, seed=100):
    random.seed(seed)
    np.random.seed(seed)
    train_label = np.zeros_like(gt)
    test_label = np.zeros_like(gt)
    classes = np.unique(gt)
    classes = classes[classes != 0]

    for c in classes:
        idx = np.argwhere(gt == c)
        np.random.shuffle(idx)
        train_num = int(len(idx) * train_ratio)
        if train_num == 0 and len(idx) > 0:
            train_num = 1
        train_idx = idx[:train_num]
        test_idx = idx[train_num:]
        for i in train_idx:
            train_label[i[0], i[1]] = c
        for i in test_idx:
            test_label[i[0], i[1]] = c

    return train_label, test_label


def load_mat_file(path, expected_keys=None):
    if expected_keys is None:
        expected_keys = []
    try:
        mat = sio.loadmat(path)
        if expected_keys:
            for key in expected_keys:
                if key in mat:
                    return mat[key]
        for key in mat.keys():
            if not key.startswith('__'):
                return mat[key]
    except (ValueError, NotImplementedError):
        import h5py
        with h5py.File(path, 'r') as f:
            if expected_keys:
                for key in expected_keys:
                    if key in f:
                        # 注意：去掉了盲目的 data.T，交由下游智能对齐
                        return np.array(f[key])
            for key in f.keys():
                if not key.startswith('#'):
                    return np.array(f[key])
    raise KeyError(f"在 {path} 中无法提取任何有效数据！")


def load_data(dataset, train_ratio=0.1):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(current_dir, 'data')
    print(f"正在加载数据集: {dataset}, 目标训练比例: {train_ratio}")

    if dataset == 'Houston':
        HSI_data = load_mat_file(os.path.join(data_path, '2013houston_hsi.mat'), ['HSI', 'hsi', 'data'])
        LiDAR_data = load_mat_file(os.path.join(data_path, '2013houston_lidar.mat'), ['LiDAR', 'lidar', 'data'])
        GT = load_mat_file(os.path.join(data_path, '2013houston_gt.mat'), ['gt', 'GT', 'data'])
        LiDAR_data = np.expand_dims(LiDAR_data, axis=-1)
        Train_data, Test_data = split_data(GT, train_ratio=train_ratio)
    elif dataset == 'Trento':
        HSI_data = load_mat_file(os.path.join(data_path, 'trento_hsi.mat'), ['HSI', 'hsi'])
        LiDAR_data = load_mat_file(os.path.join(data_path, 'trento_lidar.mat'), ['LiDAR', 'lidar'])
        GT = load_mat_file(os.path.join(data_path, 'trento_gt.mat'), ['gt', 'GT'])
        LiDAR_data = np.expand_dims(LiDAR_data, axis=-1)
        Train_data, Test_data = split_data(GT, train_ratio=train_ratio)
    elif dataset == 'MUUFL':
        HSI_data = load_mat_file(os.path.join(data_path, 'muufl_hsi.mat'), ['HSI', 'hsi'])
        LiDAR_data = load_mat_file(os.path.join(data_path, 'muufl_lidar.mat'), ['LiDAR', 'lidar'])
        GT = load_mat_file(os.path.join(data_path, 'muufl_gt.mat'), ['gt', 'GT'])
        GT[GT == -1] = 0
        Train_data, Test_data = split_data(GT, train_ratio=train_ratio)
    elif dataset == 'Berlin':
        HSI_data = load_mat_file(os.path.join(data_path, 'berlin_hsi.mat'), ['data_HS_LR', 'HSI', 'hsi'])
        LiDAR_data = load_mat_file(os.path.join(data_path, 'berlin_sar.mat'), ['data_SAR_HR', 'SAR', 'LiDAR'])
        GT = load_mat_file(os.path.join(data_path, 'berlin_gt.mat'), ['gt', 'GT'])
        if LiDAR_data.ndim == 2:
            LiDAR_data = np.expand_dims(LiDAR_data, axis=-1)
        Train_data, Test_data = split_data(GT, train_ratio=train_ratio)
    elif dataset == 'Augsburg':
        HSI_data = load_mat_file(os.path.join(data_path, 'augsburg_hsi.mat'), ['data_HS_LR', 'HSI'])
        LiDAR_data = load_mat_file(os.path.join(data_path, 'augsburg_sar.mat'), ['data_DSM', 'data_SAR_HR', 'LiDAR'])
        GT = load_mat_file(os.path.join(data_path, 'augsburg_gt.mat'), ['gt', 'GT'])
        if LiDAR_data.ndim == 2:
            LiDAR_data = np.expand_dims(LiDAR_data, axis=-1)
        Train_data, Test_data = split_data(GT, train_ratio=train_ratio)
    elif dataset == 'Mangrove2':
        HSI_data = load_mat_file(os.path.join(data_path, 'HSI_data.mat'), ['HSI_cube', 'data_HS_LR', 'HSI'])
        LiDAR_data = load_mat_file(os.path.join(data_path, 'LiDAR_data.mat'),
                                   ['LiDAR_CHM', 'data_DSM', 'data_SAR_HR', 'LiDAR'])
        GT = load_mat_file(os.path.join(data_path, 'Ground_Truth.mat'), ['ground_truth', 'gt', 'GT'])

        # ========================================================
        # 🌟 智能维度自适应对齐系统 (Self-Healing Dimension Alignment)
        # ========================================================
        # 1. 强制纠正 HSI 数据，确保通道 C 永远在最后 (H, W, C)
        if HSI_data.ndim == 3:
            min_dim = np.argmin(HSI_data.shape)  # 寻找最小的维度（必定是光谱通道 C）
            if min_dim == 0:
                HSI_data = HSI_data.transpose(1, 2, 0)
            elif min_dim == 1:
                HSI_data = HSI_data.transpose(0, 2, 1)

        H_hsi, W_hsi = HSI_data.shape[:2]

        # 2. 强制纠正 GT 标签尺寸
        if GT.shape != (H_hsi, W_hsi) and GT.shape == (W_hsi, H_hsi):
            GT = GT.T

        # 3. 强制纠正 LiDAR 尺寸
        if LiDAR_data.ndim == 2:
            if LiDAR_data.shape != (H_hsi, W_hsi) and LiDAR_data.shape == (W_hsi, H_hsi):
                LiDAR_data = LiDAR_data.T
            LiDAR_data = np.expand_dims(LiDAR_data, axis=-1)
        elif LiDAR_data.ndim == 3:
            min_dim = np.argmin(LiDAR_data.shape)
            if min_dim == 0:
                LiDAR_data = LiDAR_data.transpose(1, 2, 0)
            elif min_dim == 1:
                LiDAR_data = LiDAR_data.transpose(0, 2, 1)
        # ========================================================

        unique_labels = np.unique(GT)
        unique_labels = unique_labels[unique_labels != 0]  # 排除背景 0
        new_GT = np.zeros_like(GT)
        for new_idx, old_val in enumerate(unique_labels, start=1):
            new_GT[GT == old_val] = new_idx
        GT = new_GT
        print(
            f"✅ Mangrove2 标签已重新映射，原始标签: {unique_labels.tolist()} -> 映射后有效类别数: {len(unique_labels)}")

        Train_data, Test_data = split_data(GT, train_ratio=train_ratio)
    else:
        raise ValueError(f"未知的数据集名称: {dataset}")

    return HSI_data, LiDAR_data, Train_data, Test_data, GT


# def generater(dataset_name, X_hsi, X_lidar, train_pixels, test_pixels, GT, batch_size, windowSize):
#     # 边缘防御机制：防止切割越界产生残缺数组
#     margin = windowSize // 2
#     if margin > 0:
#         train_pixels[:margin, :] = 0
#         train_pixels[-margin:, :] = 0
#         train_pixels[:, :margin] = 0
#         train_pixels[:, -margin:] = 0
#         test_pixels[:margin, :] = 0
#         test_pixels[-margin:, :] = 0
#         test_pixels[:, :margin] = 0
#         test_pixels[:, -margin:] = 0
#
#     x_train_hsi, y_train_hsi = get_image_cubes(input_data=X_hsi, pixels_select=train_pixels, windowSize=windowSize)
#     x_test_hsi, y_test_hsi = get_image_cubes(input_data=X_hsi, pixels_select=test_pixels, windowSize=windowSize)
#
#     x_train_lidar, y_train_lidar = get_image_cubes(input_data=X_lidar, pixels_select=train_pixels,
#                                                    windowSize=windowSize)
#     x_test_lidar, y_test_lidar = get_image_cubes(input_data=X_lidar, pixels_select=test_pixels, windowSize=windowSize)
#
#     TRAIN_SIZE = x_train_hsi.shape[0]
#     TEST_SIZE = x_test_hsi.shape[0]
#     TOTAL_SIZE = TRAIN_SIZE + TEST_SIZE
#
#     hsi_train_tensor = torch.from_numpy(x_train_hsi).type(torch.FloatTensor)
#     hsi_test_tensor = torch.from_numpy(x_test_hsi).type(torch.FloatTensor)
#     lidar_train_tensor = torch.from_numpy(x_train_lidar).type(torch.FloatTensor)
#     lidar_test_tensor = torch.from_numpy(x_test_lidar).type(torch.FloatTensor)
#     y_train = torch.from_numpy(y_train_hsi).type(torch.int64)
#     y_test = torch.from_numpy(y_test_hsi).type(torch.int64)
#
#     torch_train = Data.TensorDataset(hsi_train_tensor, lidar_train_tensor, y_train)
#     torch_test = Data.TensorDataset(hsi_test_tensor, lidar_test_tensor, y_test)
#
#     train_iter = Data.DataLoader(dataset=torch_train, batch_size=batch_size, shuffle=True, num_workers=0)
#     test_iter = Data.DataLoader(dataset=torch_test, batch_size=batch_size, shuffle=False, num_workers=0)
#
#     return TRAIN_SIZE, TEST_SIZE, TOTAL_SIZE, train_iter, test_iter
# =========================================================================
# 🌟 OOM 终极防御机制：自定义动态提取 Dataset
# 替代原本会占用 1.4TB 内存的 get_image_cubes 函数
# =========================================================================
class HSILiDAR_Dataset(Data.Dataset):
    def __init__(self, X_hsi, X_lidar, pixels_select, windowSize):
        self.windowSize = windowSize
        self.margin = windowSize // 2

        # 提取出被选中的像素坐标（注意: pixels_select中 > 0 的就是有效的类标）
        self.indices = np.argwhere(pixels_select > 0)
        # 获取真实的类别标签（PyTorch的CrossEntropy需要从0开始算，所以统一减1）
        self.labels = pixels_select[self.indices[:, 0], self.indices[:, 1]] - 1

        # 对全图进行镜像 Padding，保证即使是在边缘的像素，也能完整切出 11x11 的图块
        self.padded_hsi = np.pad(X_hsi, ((self.margin, self.margin), (self.margin, self.margin), (0, 0)),
                                 mode='symmetric')
        self.padded_lidar = np.pad(X_lidar, ((self.margin, self.margin), (self.margin, self.margin), (0, 0)),
                                   mode='symmetric')

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        # r, c 是在原始未 padding 图像中的中心坐标
        r, c = self.indices[idx]

        # 因为在上下左右都加了 margin，所以原图坐标 (r, c) 的切片左上角恰好是 (r, c)
        patch_hsi = self.padded_hsi[r: r + self.windowSize, c: c + self.windowSize, :]
        patch_lidar = self.padded_lidar[r: r + self.windowSize, c: c + self.windowSize, :]

        label = self.labels[idx]

        # 转换为 Tensor，并调整维度从 Numpy的 (H, W, C) -> PyTorch的 (C, H, W)
        patch_hsi = torch.from_numpy(patch_hsi).type(torch.FloatTensor).permute(2, 0, 1)
        patch_lidar = torch.from_numpy(patch_lidar).type(torch.FloatTensor).permute(2, 0, 1)

        return patch_hsi, patch_lidar, torch.tensor(label, dtype=torch.int64)


def generater(dataset_name, X_hsi, X_lidar, train_pixels, test_pixels, GT, batch_size, windowSize):
    # =========================================================
    # 取消 get_image_cubes，直接使用动态 Dataset
    # 彻底告别 Numpy 的 ArrayMemoryError
    # =========================================================
    torch_train = HSILiDAR_Dataset(X_hsi, X_lidar, train_pixels, windowSize)
    torch_test = HSILiDAR_Dataset(X_hsi, X_lidar, test_pixels, windowSize)

    TRAIN_SIZE = len(torch_train)
    TEST_SIZE = len(torch_test)
    TOTAL_SIZE = TRAIN_SIZE + TEST_SIZE

    # 使用 DataLoader 实现批次生成 (num_workers=0 保证最高兼容性)
    train_iter = Data.DataLoader(dataset=torch_train, batch_size=batch_size, shuffle=True, num_workers=0)
    test_iter = Data.DataLoader(dataset=torch_test, batch_size=batch_size, shuffle=False, num_workers=0)

    return TRAIN_SIZE, TEST_SIZE, TOTAL_SIZE, train_iter, test_iter

def normalize(X, type):
    x = np.zeros(shape=X.shape, dtype='float32')
    if type == 1:
        for i in range(X.shape[2]):
            temp = X[:, :, i]
            mean = np.mean(temp)
            std = np.std(temp)
            x[:, :, i] = ((temp - mean) / std)
    if type == 2:
        for i in range(X.shape[2]):
            x[:, :, i] = (X[:, :, i] - X[:, :, i].min()) / (X[:, :, i].max() - X[:, :, i].min())
    return x