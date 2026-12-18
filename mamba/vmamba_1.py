# -*- coding:utf-8 -*-

import math
import copy
from functools import partial
from typing import Callable, Any
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from einops import rearrange, repeat
from timm.models.layers import DropPath, trunc_normal_
from fvcore.nn import flop_count, parameter_count
from mambapy.mamba import Mamba, MambaConfig
from mamba.mambablock_1 import (MPSInteraction, MPS_SSM,
                              CrossConcatMambaFusion, MPSBlock,
                              IMFB, SpectralMamba, Conv1d, VSSBlock, DWConv, OmniVSSBlock)


def conv_bn_relu(in_channel, out_channel, kernel_size=3, stride=1, padding=1):
    return nn.Sequential(
        nn.Conv2d(in_channel, out_channel, kernel_size=kernel_size, stride=stride, padding=padding),  # todo: paddint
        nn.BatchNorm2d(out_channel, momentum=0.9, eps=0.001),  # note 默认可以修改
        nn.ReLU()
    )


def conv_bn_relu_max(in_channel, out_channel, kernel_size=3, stride=1, padding=1, max_kernel=2):
    return nn.Sequential(
        nn.Conv2d(in_channel, out_channel, kernel_size=kernel_size, stride=stride, padding=padding),
        nn.BatchNorm2d(out_channel),
        nn.ReLU(),  # No effect on order
        nn.MaxPool2d(max_kernel),
    )


class OIMamba(nn.Module):
    def __init__(self, l1, l2, dim, num_classes):
        super().__init__()

        # LiDAR 的通道对齐 (1 -> 144)
        self.conv_lidar = conv_bn_relu(l2, l1, 1, 1, 0)

        # ==========================================================
        # 🌟 创新点 3：非对称架构 (Asymmetric Architecture)
        # ==========================================================
        # 阶段 1：早期独立 (Early-Independent) - 提取各自独特的底层物理特征
        # HSI 专属浅层分支
        self.hsi_block1 = OmniVSSBlock(dim=dim, drop_path=0.1, d_state=4, mlp_ratio=2.0)
        self.hsi_block2 = OmniVSSBlock(dim=dim, drop_path=0.1, d_state=4, mlp_ratio=2.0)

        # LiDAR 专属浅层分支
        self.lidar_block1 = OmniVSSBlock(dim=dim, drop_path=0.1, d_state=4, mlp_ratio=2.0)
        self.lidar_block2 = OmniVSSBlock(dim=dim, drop_path=0.1, d_state=4, mlp_ratio=2.0)

        # 阶段 2：晚期共享 (Late-Shared) - 强制高层语义对齐
        self.shared_block3 = OmniVSSBlock(dim=dim, drop_path=0.1, d_state=4, mlp_ratio=2.0)
        self.shared_block4 = OmniVSSBlock(dim=dim, drop_path=0.1, d_state=4, mlp_ratio=2.0)
        # ==========================================================

        # 跨模态交互与融合模块
        self.cross_mamba0 = MPSBlock(dim=dim, drop_path=0.1, d_state=4, mlp_ratio=2.0)
        self.concatmambafusion0 = IMFB(dim=dim, drop_path=0.1, mlp_ratio=2.0, d_state=16)

        self.classifier = nn.Sequential(OrderedDict(
            avgpool=nn.AdaptiveAvgPool2d(1),
            flatten=nn.Flatten(1),
        ))
        self.linear = nn.Linear(dim, num_classes, bias=False)

    def forward(self, x1, x2):  # x1: hsi (B, 144, 11, 11), x2: lidar (B, 1, 11, 11)

        x2 = self.conv_lidar(x2)  # 对齐 LiDAR 通道

        # --- 早期独立特征提取 ---
        x3_hsi = self.hsi_block1(x1)
        x4_lidar = self.lidar_block1(x2)

        x5_hsi = self.hsi_block2(x3_hsi)
        x6_lidar = self.lidar_block2(x4_lidar)

        # --- 晚期共享语义对齐 ---
        x7_hsi = self.shared_block3(x5_hsi)
        x8_lidar = self.shared_block3(x6_lidar)

        x9_hsi = self.shared_block4(x7_hsi)
        x10_lidar = self.shared_block4(x8_lidar)

        # --- 跨模态交互与融合 (Cross-Modal Attention) ---
        x11_trans, x12_trans = self.cross_mamba0(
            x9_hsi.permute(0, 2, 3, 1).contiguous(),
            x10_lidar.permute(0, 2, 3, 1).contiguous()
        )
        x11 = x11_trans.permute(0, 3, 1, 2).contiguous()
        x12 = x12_trans.permute(0, 3, 1, 2).contiguous()

        # --- 最终拼接与分类 ---
        x_add = self.concatmambafusion0(
            x11.permute(0, 2, 3, 1).contiguous(),
            x12.permute(0, 2, 3, 1).contiguous()
        )
        x_add = x_add.permute(0, 3, 1, 2).contiguous()

        out = self.classifier(x_add)
        out = self.linear(out)
        return out

    # 【更新】用于 t-SNE 的特征提取函数 (同步更新了块的名称)
    def extract_features(self, x1, x2):
        x2 = self.conv_lidar(x2)

        x3_hsi = self.hsi_block1(x1)
        x4_lidar = self.lidar_block1(x2)

        x5_hsi = self.hsi_block2(x3_hsi)
        x6_lidar = self.lidar_block2(x4_lidar)

        x7_hsi = self.shared_block3(x5_hsi)
        x8_lidar = self.shared_block3(x6_lidar)

        x9_hsi = self.shared_block4(x7_hsi)
        x10_lidar = self.shared_block4(x8_lidar)

        x11_trans, x12_trans = self.cross_mamba0(
            x9_hsi.permute(0, 2, 3, 1).contiguous(),
            x10_lidar.permute(0, 2, 3, 1).contiguous()
        )
        x11 = x11_trans.permute(0, 3, 1, 2).contiguous()
        x12 = x12_trans.permute(0, 3, 1, 2).contiguous()

        x_add = self.concatmambafusion0(
            x11.permute(0, 2, 3, 1).contiguous(),
            x12.permute(0, 2, 3, 1).contiguous()
        )
        x_add = x_add.permute(0, 3, 1, 2).contiguous()

        # 返回分类器（AvgPool+Flatten）之后的特征，不经过Linear层
        features = self.classifier(x_add)
        return features



# class OIMamba(nn.Module):
#     def __init__(self, l1, l2, dim, num_classes):
#         super().__init__()
#
#         self.conv_lidar = conv_bn_relu(l2, l1, 1, 1, 0)
#         self.vssblock1 = OmniVSSBlock(dim=dim, drop_path=0.1, d_state=16, mlp_ratio=2.0)
#         self.vssblock2 = OmniVSSBlock(dim=dim, drop_path=0.1, d_state=16, mlp_ratio=2.0)
#         self.vssblock3 = OmniVSSBlock(dim=dim, drop_path=0.1, d_state=16, mlp_ratio=2.0)
#         self.vssblock4 = OmniVSSBlock(dim=dim, drop_path=0.1, d_state=16, mlp_ratio=2.0)
#
#         self.cross_mamba0 = MPSBlock(dim=dim, drop_path=0.1, d_state=4, mlp_ratio=2.0)
#
#         self.concatmambafusion0 = IMFB(dim=dim, drop_path=0.1, mlp_ratio=2.0, d_state=16)
#
#         self.classifier = nn.Sequential(OrderedDict(
#             avgpool=nn.AdaptiveAvgPool2d(1),
#             flatten=nn.Flatten(1),
#         ))
#         self.linear = nn.Linear(dim, num_classes, bias=False)
#
#     def forward(self, x1, x2):  # x1 hsi (64, 144, 11, 11) x2 lidar (64, 1, 11, 11)
#
#         x2 = self.conv_lidar(x2)  # (64, 144, 11, 11)
#
#         x3_init = self.vssblock1(x1)
#         x4_init = self.vssblock1(x2)
#
#         x3 = x3_init
#         x4 = x4_init
#
#         x5_init = self.vssblock2(x3)
#         x6_init = self.vssblock2(x4)
#
#         x5 = x5_init
#         x6 = x6_init
#
#         x7_init = self.vssblock3(x5)
#         x8_init = self.vssblock3(x6)
#
#         x7 = x7_init
#         x8 = x8_init
#
#         x9_init = self.vssblock4(x7)
#         x10_init = self.vssblock4(x8)
#
#         x11_trans, x12_trans = self.cross_mamba0(x9_init.permute(0, 2, 3, 1).contiguous(),
#                                                  x10_init.permute(0, 2, 3, 1).contiguous())
#         x11_trans = x11_trans.permute(0, 3, 1, 2).contiguous()
#         x12_trans = x12_trans.permute(0, 3, 1, 2).contiguous()
#
#         x11 = x11_trans
#         x12 = x12_trans
#
#         x_add = self.concatmambafusion0(x11.permute(0, 2, 3, 1).contiguous(), x12.permute(0, 2, 3, 1).contiguous())
#         x_add = x_add.permute(0, 3, 1, 2).contiguous()
#
#         out = self.classifier(x_add)
#
#         out = self.linear(out)
#         return out
#
#     # 【新增】用于t-SNE的特征提取函数
#     def extract_features(self, x1, x2):
#         x2 = self.conv_lidar(x2)
#         x3_init = self.vssblock1(x1);
#         x4_init = self.vssblock1(x2)
#         x3 = x3_init;
#         x4 = x4_init
#         x5_init = self.vssblock2(x3);
#         x6_init = self.vssblock2(x4)
#         x5 = x5_init;
#         x6 = x6_init
#         x7_init = self.vssblock3(x5);
#         x8_init = self.vssblock3(x6)
#         x7 = x7_init;
#         x8 = x8_init
#         x9_init = self.vssblock4(x7);
#         x10_init = self.vssblock4(x8)
#
#         x11_trans, x12_trans = self.cross_mamba0(x9_init.permute(0, 2, 3, 1).contiguous(),
#                                                  x10_init.permute(0, 2, 3, 1).contiguous())
#         x11_trans = x11_trans.permute(0, 3, 1, 2).contiguous()
#         x12_trans = x12_trans.permute(0, 3, 1, 2).contiguous()
#         x11 = x11_trans;
#         x12 = x12_trans
#
#         x_add = self.concatmambafusion0(x11.permute(0, 2, 3, 1).contiguous(), x12.permute(0, 2, 3, 1).contiguous())
#         x_add = x_add.permute(0, 3, 1, 2).contiguous()
#
#         # 返回分类器（AvgPool+Flatten）之后的特征，不经过Linear层
#         features = self.classifier(x_add)
#         return features