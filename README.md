# OI-Mamba_TGRS

OI-Mamba: An Omnidirectional and Interleaved State Space Model for Hyperspectral and LiDAR Image Classification, TGRS. (PyTorch)

Dekai Li, Songpeng Gong, Uzair Aslam Bhatti, Jiaxin Li, and Jón Atli Benediktsson

*IEEE Transactions on Geoscience and Remote Sensing (TGRS)*

# 欢迎添加 我的微信(WeChat): BatAug，欢迎交流与合作
### 我是李嘉鑫，25年毕业于中科院空天信息创新研究院的直博生，导师高连如研究员 ###

我的英文版本个人简历可在隔壁仓库下载，如您需要此简历模板可以通过微信联系我。
My english CV can be downloaded in this repository [![Static Badge](https://img.shields.io/badge/PDF-Download-blue])](https://github.com/JiaxinLiCAS/My-Curriculum-Vitae-CV-/blob/main/CV_JiaxinLi.pdf).

2025.09——, 就职于重庆邮电大学 计算机科学与技术学院 文峰副教授 $\color{red}{博后导师：韩军伟教授}$ 
【[官网](https://teacher.nwpu.edu.cn/hanjunwei.html)，[谷歌学术主页](https://scholar.google.com/citations?user=xrqsoesAAAAJ&hl=zh-CN&oi=ao)】

2020.09-2025.07 就读于中国科学院 空天信息创新研究院 五年制直博生 $\color{red}{导师：高连如研究员}$ 【[导师空天院官网](https://people.ucas.ac.cn/~gaolianru)，[谷歌学术主页](https://scholar.google.com/citations?user=La-8gLMAAAAJ&hl=zh-CN)】

2016.09-2020.7 就读于重庆大学 土木工程学院 测绘工程专业

From 2025.09, I work at the School of Computer Science and Technology (National Exemplary Software School), Chongqing University of Posts and Telecommunications, as a Wenfeng associate professor.
My postdoctoral supervisor is [Junwei Han](https://scholar.google.com/citations?user=La-8gLMAAAAJ&hl=zh-CN).

From 2020.09 to 2025.07, I am a PhD candidate at the Key Laboratory of Computational Optical Imaging Technology, Aerospace Information Research Institute, Chinese Academy of Sciences, Beijing, China.
My supervisor is [Lianru Gao](https://scholar.google.com/citations?user=La-8gLMAAAAJ&hl=zh-CN).

From 2016.0 to 2020.7, I studied in the school of civil engineering at Chongqing University, Chongqing, China, for a Bachelor of Engineering.

这是我的[谷歌学术](https://scholar.google.com/citations?user=aSPDpmgAAAAJ&hl=zh-CN)和[ResearchGate](https://www.researchgate.net/profile/Jiaxin-Li-lijiaxin?ev=hdr_xprf)，More information can be found in my [Google Scholar Citations](https://scholar.google.com/citations?user=aSPDpmgAAAAJ&hl=zh-CN) and my [ResearchGate](https://www.researchgate.net/profile/Jiaxin-Li-lijiaxin?ev=hdr_xprf)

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

## 快速运行 Trento | Quick start

完成上面的环境安装后，在仓库根目录执行以下命令。脚本从 [Trento 公开数据镜像](https://github.com/tyust-dayu/Trento/tree/929599b54968dbfaffe1d9511627fc8230ea732b) 下载并校验三份文件，转换为本项目需要的格式，然后用 GPU 0 训练一轮并生成分类图。无需手动重命名文件。

After installation, run this command at the repository root to download and verify the Trento scene, prepare the inputs, train for one epoch on GPU 0 and generate classification maps.

~~~bash
python data/prepare_trento.py --run
~~~

在 **results/Trento/** 查看精度汇总和分类图，在 **models/Trento/** 查看权重。单轮示例只用于检查流程，不能代表论文精度。

Check **results/Trento/** for the metrics and maps, and **models/Trento/** for the checkpoint. This one-epoch example checks the pipeline and does not reproduce the paper's accuracy.

只准备数据可省略 --run。已有文件不会被覆盖。若无法直接下载，请参考 [离线导入说明](data/README.md)。

Omit --run to prepare data only. Existing files are preserved. See the [offline instructions](data/README.md) if direct downloads fail.

## 数据准备 | Data preparation

手动准备数据时，请将配准后的影像和标签按下表命名，放入 data 文件夹。

For manual setup, place the aligned input images and ground-truth labels in the data directory. Datasets and pretrained weights are not included.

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
