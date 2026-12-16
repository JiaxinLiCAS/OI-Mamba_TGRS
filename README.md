# OI-Mamba_TGRS

OI-Mamba: An Omnidirectional and Interleaved State Space Model for Hyperspectral and LiDAR Image Classification, TGRS. (PyTorch)

Dekai Li, Songpeng Gong, Uzair Aslam Bhatti, Jiaxin Li, and Jón Atli Benediktsson

*IEEE Transactions on Geoscience and Remote Sensing (TGRS)*

## 方法概览 | Overview

OI-Mamba 用两个独立分支提取高光谱和 LiDAR 的浅层特征，再共享深层特征提取模块。模型沿八个方向扫描图像，通过跨模态参数交换和空间位置一一对应的交错融合完成地物分类。

OI-Mamba extracts low-level features separately from hyperspectral and LiDAR images, then shares the deeper layers. Eight-direction scans capture spatial context. The two streams exchange state-space parameters before the fusion block interleaves tokens from matching spatial locations.

![OI-Mamba architecture](Imgs/framework.png)

**Fig. 1.** OI-Mamba 网络结构与主要模块。Overall architecture and building blocks of OI-Mamba.

## 文件结构 | Directory structure

| 文件 File | 功能 Description |
| --- | --- |
| [main.py](main.py) | 训练、评估和多次实验汇总 · Training, evaluation and run summaries |
| [dataset.py](dataset.py) | 数据读取、样本划分和图像块提取 · Data loading, splitting and patch extraction |
| [mamba/vmamba_1.py](mamba/vmamba_1.py) | OIMamba 主网络 · Asymmetric feature extraction and classification |
| [mamba/mambablock_1.py](mamba/mambablock_1.py) | 八方向扫描、参数交换与交错融合 · Omni-VSS, Omni-SS2D, MPS-SSM, PISU and IMFB |
| [selective_scan](selective_scan) | 选择性扫描接口 · PyTorch interface |
| [mamba/selective_scan_mu](mamba/selective_scan_mu) | CUDA 扩展源码和测试 · CUDA kernels and tests |
| [module.py](module.py) | 数据与评价工具 · Data utilities and classification metrics |
| [visualization.py](visualization.py) | 分类图、混淆矩阵和 t-SNE · Classification maps, confusion matrices and t-SNE |

## 环境配置 | Installation

请先在 Linux 下安装与显卡和 CUDA 工具包匹配的 PyTorch 和 torchvision，并确认可以运行 nvcc。以下命令在仓库根目录执行。

Start with a Linux environment containing PyTorch, torchvision, a compatible CUDA toolkit with nvcc, and a C++ compiler. Run the following commands from the repository root.

~~~bash
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation ./mamba/selective_scan_mu
python -c "import selective_scan_cuda_core; from mamba.vmamba_1 import OIMamba"
~~~

## 数据准备 | Data preparation

在仓库根目录创建 data 文件夹，将配准后的影像和标签按下表命名。数据集与训练权重需另行准备。

Create a data directory at the repository root. Place the aligned input images and ground-truth labels directly inside it. Datasets and pretrained weights are not included.

| Dataset | HSI | LiDAR | Ground truth |
| --- | --- | --- | --- |
| Houston | 2013houston_hsi.mat | 2013houston_lidar.mat | 2013houston_gt.mat |
| Trento | trento_hsi.mat | trento_lidar.mat | trento_gt.mat |
| MUUFL | muufl_hsi.mat | muufl_lidar.mat | muufl_gt.mat |

## 如何运行 | How to run

以下为命令示例。请根据实验设置指定训练比例、窗口大小、轮数和重复次数。

These examples illustrate the command-line interface. Set the training fraction, patch size, epochs and number of runs for your experiment.

~~~bash
python main.py --dataset Houston --window_size 9 --train_ratio 0.1 --gpu 0
python main.py --dataset Trento --window_size 7 --train_ratio 0.1 --gpu 0
python main.py --dataset MUUFL --window_size 7 --train_ratio 0.05 --gpu 0
~~~

## 实验输出 | Outputs

- **models/** 保存各次实验的模型权重。Each run saves a checkpoint in the dataset subdirectory.
- **results/** 保存 OA、AA、Kappa、各类别准确率和 F1 分数，以及分类图、混淆矩阵和 t-SNE 图。Each experiment produces a metrics summary, classification maps, a confusion matrix and a t-SNE plot.

原训练脚本按测试集总体精度选择权重。若需要独立测试结果，请使用单独的验证集选择权重。

The training script selects checkpoints by test-set overall accuracy. For an independent test estimate, use a separate validation set for checkpoint selection.

## 致谢 | Acknowledgments

This implementation builds on [E-Mamba](https://github.com/zhangyiyan001/E-Mamba) and uses selective scan components from [Mamba](https://github.com/state-spaces/mamba) and [VMamba](https://github.com/MzeroMiko/VMamba). See [NOTICE](NOTICE) for attribution.
