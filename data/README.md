# Trento | 数据准备

Source: [tyust-dayu/Trento](https://github.com/tyust-dayu/Trento/tree/929599b54968dbfaffe1d9511627fc8230ea732b). The source files are downloaded on demand and are not redistributed here.

## 自动下载 | Automatic download

从项目根目录运行以下命令。Run from the repository root with NumPy and SciPy installed.

~~~bash
python data/prepare_trento.py
~~~

## 手动下载 | Offline import

若自动下载失败，请点击下表链接，将三个原始文件保存至同一文件夹。保留原文件名，将命令中的路径替换成该文件夹的实际路径。

Download all three files to one folder. Keep the original filenames and replace the example path below with that folder.

| 原始文件 Original | 转换结果 Output | 数组 Array |
| --- | --- | --- |
| [Italy_hsi.mat](https://raw.githubusercontent.com/tyust-dayu/Trento/929599b54968dbfaffe1d9511627fc8230ea732b/Italy_hsi.mat) | trento_hsi.mat | HSI · 166 × 600 × 63 |
| [Italy_lidar.mat](https://raw.githubusercontent.com/tyust-dayu/Trento/929599b54968dbfaffe1d9511627fc8230ea732b/Italy_lidar.mat) | trento_lidar.mat | LiDAR · 166 × 600 |
| [allgrd.mat](https://raw.githubusercontent.com/tyust-dayu/Trento/929599b54968dbfaffe1d9511627fc8230ea732b/allgrd.mat) | trento_gt.mat | gt · 166 × 600 |

~~~bash
python data/prepare_trento.py --source "/path/to/Trento"
~~~

脚本验证原始文件的 SHA-256，取 LiDAR 第一通道，保留全部 63 个高光谱波段。标签 0 表示背景，1 至 6 表示地物类别。训练脚本会重新划分有标签的样本。

The converter verifies the original SHA-256 hashes, selects the first LiDAR channel and keeps all 63 HSI bands. The mask_test array supplies class labels (0 for background and 1–6 for land cover). The training script splits the labeled pixels again.

Append --run to either command to launch one training epoch after installing the dependencies and native CUDA extension described in the [main README](../README.md).
