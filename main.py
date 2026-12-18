# -*- coding:utf-8 -*-

import os
import sys
import time
import argparse
import numpy as np
import torch
import torch.optim as optim
import torch.nn as nn
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report, cohen_kappa_score, f1_score

# 引入自定义模块
from dataset import load_data, generater, normalize, setup_seed
from module import weight_init, AA_andEachClassAccuracy, applyPCA
from mamba.vmamba_1 import OIMamba

# 引入可视化模块 (包含 plot_tsne 和 plot_confusion_matrix)
from visualization import generate_classification_maps, plot_tsne, plot_confusion_matrix

# 尝试导入 thop 用于计算 FLOPs
try:
    from thop import profile
except ImportError:
    profile = None
    print("提示: 未检测到 thop 库，将无法计算 FLOPs。如需计算请运行 'pip install thop'")


# -----------------------------------------------------------------------
# 1. 参数解析函数
# -----------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--dataset', type=str, default='MUUFL',
                        choices=['Houston', 'Trento', 'MUUFL', 'Berlin', 'Augsburg', 'Mangrove2'],
                        help='选择要训练的数据集')

    parser.add_argument('--gpu', type=str, default='0',
                        help='指定GPU编号')

    parser.add_argument('--epochs', type=int, default=200,
                        help='训练轮数')

    parser.add_argument('--window_size', type=int, default=7,
                        help='Patch窗口大小')

    parser.add_argument('--seed', type=int, default=100,
                        help='随机种子起始值')

    parser.add_argument('--train_ratio', type=float, default=0.2,
                        help='手动指定训练集比例(0.0~1.0)，不指定则使用数据集默认配置')

    parser.add_argument('--runs', type=int, default=5,
                        help='重复实验的次数，用于计算均值和方差')

    return parser.parse_args()


# -----------------------------------------------------------------------
# 2. 计算模型复杂度 (FLOPs & Params)
# -----------------------------------------------------------------------
def get_complexity(net, l1, l2, window_size, device):
    total_params = sum(p.numel() for p in net.parameters())
    flops = 0.0
    if profile is not None:
        try:
            dummy_hsi = torch.randn(1, l1, window_size, window_size).to(device)
            dummy_lidar = torch.randn(1, l2, window_size, window_size).to(device)
            flops, _ = profile(net, inputs=(dummy_hsi, dummy_lidar), verbose=False)
        except Exception as e:
            print(f"FLOPs 计算失败 (可能是显存不足或层不支持): {e}")

    return total_params, flops


# -----------------------------------------------------------------------
# 3. 训练主逻辑函数
# -----------------------------------------------------------------------
def train_model(net, epoches, train_iter, test_iter, optimizer, criterion, device, dataset, exp_name, lr_adjust,
                run_idx):
    train_loss_list = []
    best_accuracy = 0.0

    # 【修改】：模型同样存入嵌套目录 models/DatasetName/
    model_dir = f'./models/{dataset}'
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
    best_model_path = os.path.join(model_dir, f'{exp_name}_run{run_idx}.pt')

    print(f"开始训练... (Total Epochs: {epoches})")
    tick_start = time.time()

    for epoch in range(epoches):
        net.train()
        train_acc_sum, train_loss_sum = 0.0, 0.0

        for step, (x1, x2, y) in enumerate(train_iter):
            x1, x2, y = x1.to(device), x2.to(device), y.to(device)
            y_hat = net(x1, x2)
            loss = criterion(y_hat, y.long())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item()
            train_acc_sum += (y_hat.argmax(dim=-1) == y).float().sum().item()

        lr_adjust.step()

        if (epoch + 1) % 10 == 0 or (epoch + 1) == epoches:
            print('epoch %d, train loss %.6f, train acc %.4f' % (
                epoch + 1, train_loss_sum / len(train_iter), train_acc_sum / len(train_iter.dataset)))

        train_loss_list.append(train_loss_sum / len(train_iter))

        if train_loss_list[-1] <= min(train_loss_list) or (epoch + 1) % 5 == 0:
            y_test = []
            y_pred = []
            net.eval()
            with torch.no_grad():
                for step, (x1, x2, y) in enumerate(test_iter):
                    x1, x2, y = x1.to(device), x2.to(device), y.to(device)
                    y_hat = net(x1, x2)
                    y_pred.extend(y_hat.cpu().argmax(dim=1))
                    y_test.extend(y.cpu())

            oa = accuracy_score(np.array(y_test), np.array(y_pred))

            if oa > best_accuracy:
                best_accuracy = oa
                torch.save(net.state_dict(), best_model_path)
                print(f'  Epoch {epoch + 1} | New Best OA: {oa:.4f} | Model Saved.')

    tick_end = time.time()
    train_time = tick_end - tick_start
    return train_time, best_accuracy


# -----------------------------------------------------------------------
# 4. 评估与报告函数 (含 t-SNE 和 混淆矩阵)
# -----------------------------------------------------------------------
def evaluate_and_report(net, test_iter, device, dataset, exp_name, train_time, total_params, flops, run_idx):
    best_model_path = os.path.join(f'./models/{dataset}', f'{exp_name}_run{run_idx}.pt')
    if not os.path.exists(best_model_path):
        print("未找到保存的模型文件，无法进行测试。")
        return 0, 0, 0, [], [], 0

    print(f"\n>>> 开始最终测试 (加载最佳模型: {best_model_path})...")
    net.load_state_dict(torch.load(best_model_path))
    net.eval()

    y_test = []
    y_pred = []
    tsne_features = []
    tsne_labels = []

    test_start = time.time()

    with torch.no_grad():
        for step, (x1, x2, y) in enumerate(test_iter):
            x1, x2, y = x1.to(device), x2.to(device), y.to(device)
            y_hat = net(x1, x2)
            y_pred.extend(y_hat.cpu().argmax(dim=1))
            y_test.extend(y.cpu())

            features = net.extract_features(x1, x2)
            tsne_features.append(features.cpu().numpy())
            tsne_labels.append(y.cpu().numpy())

    test_end = time.time()
    test_time = test_end - test_start

    y_test_np = np.array(y_test)
    y_pred_np = np.array(y_pred)
    tsne_features_np = np.concatenate(tsne_features, axis=0)
    tsne_labels_np = np.concatenate(tsne_labels, axis=0)

    oa = accuracy_score(y_test_np, y_pred_np)
    confusion = confusion_matrix(y_test_np, y_pred_np)
    each_acc, aa = AA_andEachClassAccuracy(confusion)
    kappa = cohen_kappa_score(y_test_np, y_pred_np)
    per_class_f1 = f1_score(y_test_np, y_pred_np, average=None)

    print("-" * 50)
    print(f"Run {run_idx + 1} | OA: {oa:.4f} | AA: {aa:.4f} | Kappa: {kappa:.4f}")
    print("-" * 50)

    # 【核心修改】：结果存放目录变更为嵌套格式：results/Houston/Houston_0.05_11x11_0.0003/
    result_dir = f"./results/{dataset}/{exp_name}"
    if not os.path.exists(result_dir):
        os.makedirs(result_dir)

    target_names = []
    if dataset == 'Houston':
        target_names = [f'Class {i}' for i in range(1, 16)]
    elif dataset == 'Berlin':
        target_names = [f'Class {i}' for i in range(1, 9)]
    elif dataset == 'Trento':
        target_names = [f'Class {i}' for i in range(1, 7)]
    elif dataset == 'MUUFL':
        target_names = [f'Class {i}' for i in range(1, 12)]
    elif dataset == 'Augsburg':
        target_names = [f'Class {i}' for i in range(1, 8)]
    elif dataset == 'Mangrove2':
        target_names = [f'Class {i}' for i in range(1, 9)]

    if len(target_names) != len(np.unique(y_test)):
        target_names = [f"Class {i + 1}" for i in range(len(np.unique(y_test)))]

    classification = classification_report(y_test_np, y_pred_np, target_names=target_names, digits=4)

    file_name = f"{result_dir}/{exp_name}_Summary.txt"
    with open(file_name, 'a') as x_file:
        x_file.write(f'\n--- Run {run_idx + 1} --- [{time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())}]\n')
        x_file.write(f'OA: {oa * 100:.2f} | AA: {aa * 100:.2f} | Kappa: {kappa * 100:.2f}\n')
        x_file.write(f'Train Time: {train_time:.4f}s | Test Time: {test_time:.4f}s\n')
        x_file.write(f'{classification}\n')

    cm_save_path = f"{result_dir}/{exp_name}_run{run_idx}_Confusion_Matrix.png"
    plot_confusion_matrix(confusion, class_names=target_names, save_path=cm_save_path,
                          title=f"{exp_name} Confusion Matrix (Run {run_idx + 1})", show=False)

    MAX_TSNE_SAMPLES = 5000
    if tsne_features_np.shape[0] > MAX_TSNE_SAMPLES:
        indices = np.random.choice(tsne_features_np.shape[0], MAX_TSNE_SAMPLES, replace=False)
        tsne_features_vis = tsne_features_np[indices]
        tsne_labels_vis = tsne_labels_np[indices]
    else:
        tsne_features_vis = tsne_features_np
        tsne_labels_vis = tsne_labels_np

    plot_tsne(tsne_features_vis, tsne_labels_vis, dataset_name=f"{exp_name}_run{run_idx}", save_dir=result_dir,
              show=False)

    return oa, aa, kappa, each_acc, per_class_f1, test_time


# -----------------------------------------------------------------------
# 5. 程序入口
# -----------------------------------------------------------------------
if __name__ == '__main__':
    args = parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    dataset = args.dataset
    epoches = args.epochs

    dataset_configs = {
        'Houston': {'l1': 144, 'l2': 1, 'num_classes': 15, 'learning_rate': 0.0001, 'train_ratio': 0.1},
        'Trento': {'l1': 63, 'l2': 1, 'num_classes': 6, 'learning_rate': 0.0005, 'train_ratio': 0.1},
        'MUUFL': {'l1': 64, 'l2': 2, 'num_classes': 11, 'learning_rate': 0.0003, 'train_ratio': 0.05},
        'Berlin': {'l1': 244, 'l2': 4, 'num_classes': 8, 'learning_rate': 0.0003, 'train_ratio': 0.1},
        'Augsburg': {'l1': 180, 'l2': 1, 'num_classes': 7, 'learning_rate': 0.0003, 'train_ratio': 0.1},
        'Mangrove2': {'l1': 258, 'l2': 1, 'num_classes': 8, 'learning_rate': 0.0003, 'train_ratio': 0.05},
    }

    if dataset not in dataset_configs:
        raise ValueError(f"Dataset {dataset} configuration not found.")

    config = dataset_configs[dataset]
    final_train_ratio = args.train_ratio if args.train_ratio is not None else config.get('train_ratio', 0.1)
    exp_name = f"{dataset}_{final_train_ratio}_{args.window_size}x{args.window_size}_{config['learning_rate']}_state4_OI-Mamba"

    print('-----------------------------------------')
    print(f'实验配置名称: {exp_name}')
    print(f'使用GPU设备: {args.gpu} ({device})')
    print(f'单次训练轮数: {epoches}')
    print(f'独立实验次数: {args.runs}')
    print('-----------------------------------------')

    print("正在计算模型复杂度...")
    temp_net = OIMamba(l1=config['l1'], l2=config['l2'], dim=config['l1'],
                                  num_classes=config['num_classes']).to(device)
    params, flops = get_complexity(temp_net, config['l1'], config['l2'], args.window_size, device)
    del temp_net  # 释放显存

    params_str = f"Total Parameters: {params / 1e6:.3f} M"
    flops_str = f"FLOPs: {flops / 1e9:.3f} G"
    print(params_str)
    print(flops_str)
    print('-----------------------------------------')

    all_oa, all_aa, all_kappa = [], [], []
    all_each_acc = []
    all_each_f1 = []
    all_train_time, all_test_time = [], []

    for run in range(args.runs):
        print(f"\n" + "=" * 50)
        print(f"    🚀 开始第 {run + 1} / {args.runs} 次独立实验 ")
        print("=" * 50)

        current_seed = args.seed + run
        setup_seed(seed=current_seed)

        HSI_data, LiDAR_data, Train_data, Test_data, GT = load_data(dataset, train_ratio=final_train_ratio)
        HSI_data = normalize(HSI_data, type=1)
        LiDAR_data = normalize(LiDAR_data, type=1)

        (TRAIN_SIZE, TEST_SIZE, TOTAL_SIZE, train_iter, test_iter) = generater(
            dataset, HSI_data, LiDAR_data, Train_data, Test_data, GT,
            batch_size=32, windowSize=args.window_size
        )

        net = OIMamba(
            l1=config['l1'],
            l2=config['l2'],
            dim=config['l1'],
            num_classes=config['num_classes']
        ).to(device)

        optimizer = optim.AdamW(net.parameters(), lr=config['learning_rate'], weight_decay=0.0001)
        criterion = nn.CrossEntropyLoss().to(device)
        lr_adjust = torch.optim.lr_scheduler.StepLR(optimizer=optimizer, step_size=30, gamma=0.5, last_epoch=-1)

        # 传入 dataset 用于构建嵌套目录
        train_time, best_acc = train_model(net, epoches, train_iter, test_iter, optimizer, criterion, device, dataset,
                                           exp_name, lr_adjust, run_idx=run)

        oa, aa, kappa, each_acc, per_class_f1, test_time = evaluate_and_report(net, test_iter, device, dataset,
                                                                               exp_name, train_time, params, flops,
                                                                               run_idx=run)

        all_oa.append(oa)
        all_aa.append(aa)
        all_kappa.append(kappa)
        all_each_acc.append(each_acc)
        all_each_f1.append(per_class_f1)
        all_train_time.append(train_time)
        all_test_time.append(test_time)

        # 全图可视化也同步嵌套路径
        best_model_path = os.path.join(f'./models/{dataset}', f'{exp_name}_run{run}.pt')
        if os.path.exists(best_model_path):
            net.load_state_dict(torch.load(best_model_path))
            generate_classification_maps(
                net=net, hsi_data=HSI_data, lidar_data=LiDAR_data, gt=GT,
                dataset_name=f"{exp_name}_run{run}", window_size=args.window_size, device=device, show=False
            )

    # 所有实验结束计算统计结果
    all_oa = np.array(all_oa) * 100
    all_aa = np.array(all_aa) * 100
    all_kappa = np.array(all_kappa) * 100
    all_each_acc = np.array(all_each_acc) * 100
    all_each_f1 = np.array(all_each_f1) * 100

    mean_oa, std_oa = np.mean(all_oa), np.std(all_oa)
    mean_aa, std_aa = np.mean(all_aa), np.std(all_aa)
    mean_kappa, std_kappa = np.mean(all_kappa), np.std(all_kappa)

    mean_train_time, std_train_time = np.mean(all_train_time), np.std(all_train_time)
    mean_test_time, std_test_time = np.mean(all_test_time), np.std(all_test_time)

    mean_each_acc = np.mean(all_each_acc, axis=0)
    std_each_acc = np.std(all_each_acc, axis=0)

    mean_each_f1 = np.mean(all_each_f1, axis=0)
    std_each_f1 = np.std(all_each_f1, axis=0)

    # 组装综合报告
    report_str = "\n" + "=" * 60 + "\n"
    report_str += f"     🏆 最终综合报告: {exp_name} ({args.runs} RUNS)\n"
    report_str += "=" * 60 + "\n"

    report_str += "【模型与训练配置】\n"
    report_str += f"Dataset:       {dataset}\n"
    report_str += f"Train Ratio:   {final_train_ratio}\n"
    report_str += f"Patch Size:    {args.window_size} x {args.window_size}\n"
    report_str += f"Epochs:        {epoches}\n"
    report_str += f"Learning Rate: {config['learning_rate']}\n"
    report_str += f"{params_str}\n"
    report_str += f"{flops_str}\n"
    report_str += "-" * 60 + "\n"

    report_str += "【时间开销 (Mean ± Std)】\n"
    report_str += f"Train Time:    {mean_train_time:.2f} ± {std_train_time:.2f} s\n"
    report_str += f"Test Time:     {mean_test_time:.2f} ± {std_test_time:.2f} s\n"
    report_str += "-" * 60 + "\n"

    report_str += "【整体精度指标 (Mean ± Std)】\n"
    report_str += f"OA:            {mean_oa:.2f} ± {std_oa:.2f} %\n"
    report_str += f"AA:            {mean_aa:.2f} ± {std_aa:.2f} %\n"
    report_str += f"Kappa:         {mean_kappa:.2f} ± {std_kappa:.2f} %\n"
    report_str += "-" * 60 + "\n"

    report_str += "【各类别准确率 Acc (Mean ± Std)】\n"
    for i in range(len(mean_each_acc)):
        report_str += f"Class {i + 1:<2}:      {mean_each_acc[i]:.2f} ± {std_each_acc[i]:.2f} %\n"
    report_str += "-" * 60 + "\n"

    report_str += "【各类别 F1-Score (Mean ± Std)】\n"
    for i in range(len(mean_each_f1)):
        report_str += f"Class {i + 1:<2}:      {mean_each_f1[i]:.2f} ± {std_each_f1[i]:.2f} %\n"
    report_str += "=" * 60 + "\n"

    print(report_str)

    # 写入带有嵌套目录的成果 Summary
    result_dir = f"./results/{dataset}/{exp_name}"
    file_name = f"{result_dir}/{exp_name}_Summary.txt"
    with open(file_name, 'a', encoding='utf-8') as x_file:
        x_file.write(report_str)