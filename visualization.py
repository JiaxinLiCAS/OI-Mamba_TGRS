import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors
import torch
import os
import time


# ==============================================================
# 1. 颜色映射定义
# ==============================================================
def get_colormap(dataset_name, exclude_background=False):
    colors_list = []

    # 【关键修改 1】：将 == 改为 in，实现动态名称的模糊匹配
    if 'Houston' in dataset_name:
        colors_list = [
            [0, 0, 0],  # 0: Background
            [78, 188, 56],  # 1
            [128, 204, 42],  # 2
            [64, 138, 88],  # 3
            [56, 138, 62],  # 4
            [144, 72, 47],  # 5
            [114, 208, 210],  # 6
            [255, 255, 255],  # 7
            [201, 169, 206],  # 8
            [232, 33, 39],  # 9
            [121, 31, 36],  # 10
            [62, 99, 183],  # 11
            [223, 230, 49],  # 12
            [226, 134, 32],  # 13
            [80, 41, 13],  # 14
            [234, 99, 77]  # 15
        ]

    elif 'Berlin' in dataset_name:
        colors_list = [
            [0, 0, 0],  # 0: Background
            [25, 163, 24],  # 1: Forest
            [255, 0, 0],  # 2: Residential
            [216, 89, 90],  # 3: Industrial
            [0, 204, 51],  # 4: Low Plants
            [205, 152, 51],  # 5: Soil
            [245, 231, 2],  # 6: Allotment
            [203, 102, 204],  # 7: Commercial
            [0, 53, 255],  # 8: Water
        ]
    elif 'Augsburg' in dataset_name:
        colors_list = [
            [0, 0, 0],
            [0, 100, 0],
            [154, 205, 50],
            [0, 0, 128],
            [165, 42, 42],
            [255, 69, 0],
            [124, 252, 0],
            [72, 61, 139],
        ]
    elif 'MUUFL' in dataset_name:
        colors_list = [
            [0, 0, 0],  # 0: Background
            [0, 128, 0],  # 1: Trees
            [0, 255, 0],  # 2: Mostly Grass
            [160, 160, 160],  # 3: Mix Ground Surface
            [255, 255, 255],  # 4: Dirt/Sand
            [255, 0, 0],  # 5: Road
            [0, 0, 255],  # 6: Water
            [0, 0, 128],  # 7: Building's shadow
            [255, 128, 128],  # 8: Buildings
            [128, 0, 0],  # 9: Sidewalk
            [255, 255, 0],  # 10: Yellow Curb
            [255, 0, 255],  # 11: Cloth Panels
        ]
    elif 'Trento' in dataset_name:
        colors_list = [
            [0, 0, 0],  # 0: Background
            [0, 100, 0],  # 1: Apple trees
            [34, 139, 34],  # 2: Buildings
            [139, 69, 19],  # 3: Ground
            [255, 165, 0],  # 4: Wood
            [0, 0, 255],  # 5: Vineyard
            [128, 0, 128],  # 6: Roads
        ]
    # 【关键修改 2】：补充 Mangrove2 的颜色定义 (8类+1背景=9种颜色)
    elif 'Mangrove2' in dataset_name:
        colors_list = [
            [0, 0, 0],  # 0: Background (黑)
            [34, 139, 34],  # 1: 森林绿
            [255, 69, 0],  # 2: 橙红
            [30, 144, 255],  # 3: 亮蓝
            [255, 215, 0],  # 4: 金色
            [138, 43, 226],  # 5: 紫罗兰
            [0, 255, 255],  # 6: 青色
            [255, 20, 147],  # 7: 深粉红
            [139, 69, 19],  # 8: 棕色
        ]
    else:
        # 【关键修改 3】：防止返回字符串 'jet'，生成一个万能的默认调色板避免崩溃
        print(f"Warning: No custom colors found for {dataset_name}. Using default 'tab20' palette.")
        default_cmap = plt.cm.get_cmap('tab20')
        # 取出前 20 种颜色构造一个安全的 ListedColormap
        colors_list = [default_cmap(i)[:3] for i in range(20)]
        # 将 [0-1] 的 RGB 转回 [0-255] 以匹配下方统一除以 255 的逻辑
        colors_list = [[int(c[0] * 255), int(c[1] * 255), int(c[2] * 255)] for c in colors_list]

    if exclude_background:
        colors_list = colors_list[1:]

    colors_array = np.array(colors_list) / 255.0
    cmap = colors.ListedColormap(colors_array)
    return cmap


# ==============================================================
# 2. t-SNE 绘图函数
# ==============================================================
def plot_tsne(features, labels, dataset_name, save_dir, show=True):
    """
    绘制 t-SNE 散点图，使用与分类图一致的颜色
    """
    try:
        from sklearn.manifold import TSNE
    except ImportError:
        print("sklearn not installed, skipping t-SNE.")
        return

    print(f"\n[TSNE] Running t-SNE on {len(labels)} samples...")
    tsne = TSNE(n_components=2, perplexity=30, learning_rate=200, init='pca', random_state=100)
    feats_2d = tsne.fit_transform(features)

    # 获取颜色表 (含背景色)
    cmap = get_colormap(dataset_name, exclude_background=False)
    # cmap.colors 是归一化后的 RGB 列表
    # labels 是 0~C-1，对应 cmap 中的索引 1~C (因为索引0是背景黑)
    color_list = cmap.colors

    fig, ax = plt.subplots(figsize=(6, 6), facecolor='white')

    unique_labels = np.unique(labels)
    legend_handles = []
    legend_labels = []

    for idx, cla in enumerate(unique_labels):
        mask = labels == cla
        # 颜色映射：Label 0 -> Color List Index 1
        c = color_list[int(cla) + 1] if (int(cla) + 1) < len(color_list) else (0, 0, 0)

        sc = ax.scatter(
            feats_2d[mask, 0],
            feats_2d[mask, 1],
            s=8,
            alpha=0.8,
            color=c,
            label=f"Class {cla + 1}"
        )
        legend_handles.append(sc)
        legend_labels.append(f"Class {cla + 1}")

    # 样式调整
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.set_title(f"{dataset_name} - t-SNE", fontsize=12)

    # 保存主图
    tsne_path = os.path.join(save_dir, f"{dataset_name}_TSNE.png")
    plt.savefig(tsne_path, dpi=300, bbox_inches='tight', pad_inches=0.02)
    print(f"[TSNE] Scatter plot saved to: {tsne_path}")

    if show:
        plt.show()
    plt.close(fig)

    # 保存图例
    legend_path = os.path.join(save_dir, f"{dataset_name}_TSNE_legend.png")
    fig_legend = plt.figure(figsize=(max(4, len(unique_labels) * 1.2 / 4), 1.2), facecolor='white')
    fig_legend.legend(legend_handles, legend_labels, loc='center', ncol=min(6, len(unique_labels)), frameon=False)
    fig_legend.savefig(legend_path, dpi=300, bbox_inches='tight')
    plt.close(fig_legend)
    print(f"[TSNE] Legend saved to: {legend_path}")


# ==============================================================
# 3. 混淆矩阵绘图函数
# ==============================================================
def plot_confusion_matrix(cm, class_names, normalize=True, title="Confusion Matrix", cmap='YlGnBu', save_path=None,
                          show=True):
    if normalize:
        with np.errstate(all='ignore'):
            cm_display = cm.astype(np.float32) / cm.sum(axis=1, keepdims=True)
            cm_display = np.nan_to_num(cm_display)
    else:
        cm_display = cm

    fig, ax = plt.subplots(figsize=(8, 7))  # 稍微调大一点
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')

    im = ax.imshow(cm_display, interpolation='nearest', cmap=cmap)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=10)

    ax.set_title(title, fontsize=14, fontweight='bold')
    tick_marks = np.arange(len(class_names))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=10)
    ax.set_yticklabels(class_names, fontsize=10)

    ax.set_ylabel('True label', fontsize=12)
    ax.set_xlabel('Predicted label', fontsize=12)

    fmt = '.2f' if normalize else 'd'
    thresh = cm_display.max() * 0.6 if cm_display.max() > 0 else 0.5
    for i in range(cm_display.shape[0]):
        for j in range(cm_display.shape[1]):
            val = cm_display[i, j]
            color = "white" if val > thresh else "black"
            text_val = format(val, fmt)
            ax.text(j, i, text_val, horizontalalignment="center", verticalalignment="center", color=color, fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"[CM] Saved to: {save_path}")
    if show:
        plt.show()
    plt.close(fig)


# ==============================================================
# 4. 其他核心推断逻辑
# ==============================================================
def extract_batches(coords, hsi_pad, lidar_pad, window_size, batch_size):
    num_total = len(coords)
    for i in range(0, num_total, batch_size):
        batch_coords = coords[i: min(i + batch_size, num_total)]
        batch_hsi = []
        batch_lidar = []
        for r, c in batch_coords:
            hsi_patch = hsi_pad[r:r + window_size, c:c + window_size, :]
            lidar_patch = lidar_pad[r:r + window_size, c:c + window_size, :]
            hsi_patch = hsi_patch.transpose(2, 0, 1)
            if lidar_patch.ndim == 2:
                lidar_patch = lidar_patch[np.newaxis, :, :]
            else:
                lidar_patch = lidar_patch.transpose(2, 0, 1)
            batch_hsi.append(hsi_patch)
            batch_lidar.append(lidar_patch)
        yield np.array(batch_hsi), np.array(batch_lidar), batch_coords


def generate_map(net, hsi_data, lidar_data, gt, dataset_name, window_size, batch_size=128, mode='full', device='cuda'):
    net.eval()
    height, width, _ = hsi_data.shape
    margin = window_size // 2
    hsi_pad = np.pad(hsi_data, ((margin, margin), (margin, margin), (0, 0)), mode='constant', constant_values=0)
    lidar_pad = np.pad(lidar_data, ((margin, margin), (margin, margin), (0, 0)), mode='constant', constant_values=0)

    if mode == 'labeled':
        rows, cols = np.nonzero(gt)
        coords = np.column_stack((rows, cols))
        print(f"Generating Labeled Map for {dataset_name}: {len(coords)} pixels...")
    else:
        rows, cols = np.meshgrid(np.arange(height), np.arange(width), indexing='ij')
        coords = np.column_stack((rows.ravel(), cols.ravel()))
        print(f"Generating Full Map for {dataset_name}: {len(coords)} pixels...")

    pred_map = np.zeros((height, width), dtype=np.uint8)
    data_loader = extract_batches(coords, hsi_pad, lidar_pad, window_size, batch_size)

    with torch.no_grad():
        for b_hsi, b_lidar, b_coords in data_loader:
            b_hsi = torch.from_numpy(b_hsi).float().to(device)
            b_lidar = torch.from_numpy(b_lidar).float().to(device)
            outputs = net(b_hsi, b_lidar)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            for k, (r, c) in enumerate(b_coords):
                pred_map[r, c] = preds[k] + 1
    return pred_map


def plot_and_save_map(pred_map, dataset_name, save_name, show=True, remove_background=False):
    cmap = get_colormap(dataset_name, exclude_background=remove_background)
    if remove_background:
        plot_data = pred_map.astype(np.int16) - 1
    else:
        plot_data = pred_map
    fig = plt.figure(figsize=(10, 10))
    if isinstance(cmap, colors.ListedColormap):
        plt.imshow(plot_data, cmap=cmap, interpolation='nearest')
    else:
        plt.imshow(plot_data, cmap=cmap, interpolation='nearest')
    plt.axis('off')
    plt.xticks([])
    plt.yticks([])
    plt.subplots_adjust(top=1, bottom=0, left=0, right=1, hspace=0, wspace=0)

    # =========================================================
    # 【核心修复】：智能解析嵌套目录
    # 例如将 Houston_0.05_11x11_0.0003_run0 解析回 results/Houston/Houston_0.05_11x11_0.0003/
    # =========================================================
    if '_run' in dataset_name:
        # 1. 切掉 "_run0"，拿到 exp_name (Houston_0.05_11x11_0.0003)
        exp_name = dataset_name.split('_run')[0]
        # 2. 切掉 "_" 后面的参数，拿到根数据集名称 (Houston)
        base_dataset = exp_name.split('_')[0]
        save_dir = f'./results/{base_dataset}/{exp_name}'
    else:
        save_dir = f'./results/{dataset_name}'

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    file_path = os.path.join(save_dir, f'{save_name}.png')
    plt.savefig(file_path, dpi=600, bbox_inches='tight', pad_inches=0)
    print(f"Saved: {file_path}")
    if show:
        plt.show()
    plt.close(fig)


def generate_classification_maps(net, hsi_data, lidar_data, gt, dataset_name, window_size, device, show=True):
    print(f"\n>>> 开始生成可视化分类图 ({dataset_name})...")
    start = time.time()
    map_labeled = generate_map(net, hsi_data, lidar_data, gt, dataset_name, window_size, mode='labeled', device=device)
    plot_and_save_map(map_labeled, dataset_name, f"{dataset_name}_Labeled_Pred", show=show, remove_background=False)
    map_full = generate_map(net, hsi_data, lidar_data, gt, dataset_name, window_size, mode='full', device=device)
    plot_and_save_map(map_full, dataset_name, f"{dataset_name}_Full_Pred", show=show, remove_background=True)
    plot_and_save_map(gt, dataset_name, f"{dataset_name}_GroundTruth", show=show, remove_background=False)
    end = time.time()
    print(f">>> 可视化完成，耗时: {end - start:.2f}s")