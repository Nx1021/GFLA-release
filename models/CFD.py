# Double U-net Antipodal points Detection network
try:
    from . import ConfigDict, WeightsDict
except ImportError:
    from __init__ import ConfigDict, WeightsDict
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch import Tensor
import matplotlib.pyplot as plt

import os
import time
import cv2
from typing import Iterable, Optional, Union, Literal, Generic, TypeVar, TypedDict, TypeVarTuple
from collections import namedtuple
import torch
from LauncherTemplate import Trainer, TrainFlow, TrainFlowKW, TrainerConfig, LossManager, load_yaml
from LauncherTemplate import Predictor
import multiprocessing as mp
from tqdm import tqdm

import math
try:
    from .resnet_model import BasicBlock, BottleNeck, ResNet
    from .pointnet_utils import PointNetEncoder
    from .utils import resample, depth_to_pcd_map, dilation_operation, \
        dilation_operation, standardize_map_shape, cvt_map_shape, kmeans_gpu, depth_to_normal_map, batch_mask_slice, filling_torch, filling_torch_variable_kernel, visualize_points, _CudaSectionTimer
    from .segment import SegmentLayer, MySegmentLayer
    from .data_utils import _Grasp1B_BaseDataset, swin
    from .contact_grasp import CttGraspNet, get_attr_contact_grasp,\
                        MAX_GRIPPER_ROLL, dexnet_params_to_matrix, transform_points, \
                        normalize_ctt_map_widthangle, get_cls_score_cost_matrix, half_downsample_ctt_map_widthangle, \
                        widthangle_to_xy, ctt_map_widthangle_to_xy, ctt_map_xy_to_widthangle, normalize_ctt_map_xy, denormalize_ctt_map_xy
except ImportError:
    from resnet_model import BasicBlock, BottleNeck, ResNet
    from pointnet_utils import PointNetEncoder
    from utils import resample, depth_to_pcd_map, dilation_operation, \
        dilation_operation, standardize_map_shape, cvt_map_shape, kmeans_gpu, depth_to_normal_map, batch_mask_slice, filling_torch, filling_torch_variable_kernel, visualize_points, _CudaSectionTimer
    from segment import SegmentLayer, MySegmentLayer
    from data_utils import _Grasp1B_BaseDataset, swin
    from contact_grasp import CttGraspNet, get_attr_contact_grasp,\
                        MAX_GRIPPER_ROLL, dexnet_params_to_matrix, transform_points, \
                        normalize_ctt_map_widthangle, get_cls_score_cost_matrix, half_downsample_ctt_map_widthangle, \
                            widthangle_to_xy, ctt_map_widthangle_to_xy, ctt_map_xy_to_widthangle, normalize_ctt_map_xy, denormalize_ctt_map_xy

# region: Network
class SwinFourier(nn.Module):
    def __init__(self, kernel_size, stride, output_dim):
        super(SwinFourier, self).__init__()
        assert kernel_size % 2 == 1, "kernel_size must be odd"
        self.kernel_size    = int(kernel_size)
        self.stride         = int(stride)
        self._output_dim    = min(output_dim, kernel_size ** 2 -1)

        self._output_mask = self._gen_output_mask()

    def _gen_output_mask(self):
        mask = torch.zeros(self.kernel_size, self.kernel_size, dtype=torch.bool)
        y,x = torch.meshgrid(torch.arange(self.kernel_size), torch.arange(self.kernel_size))
        distance = torch.sqrt((y - self.kernel_size // 2 + 0.01) ** 2 + (x - self.kernel_size // 2) ** 2)
        distance = torch.reshape(distance, (-1,)) # [kernel_size*kernel_size]
        min_args = torch.argsort(distance[:(self.kernel_size ** 2 - 1) // 2])
        mask = mask.view(-1)
        mask[min_args[:self._output_dim//2]] = True
        mask = mask.view(self.kernel_size, self.kernel_size)
        # mask = mask.unsqueeze(0).unsqueeze(0).unsqueeze(0)
        return mask

    def _get_swin_windows(self, feature, kernel_size, dilation, stride):
        """
        feature: [B, C, H, W]
        """
        padding = (kernel_size - 1) // 2
        unfolded = F.unfold(feature, kernel_size=kernel_size, dilation=dilation, stride=stride, padding=padding) # [B, C*kernel_size*kernel_size, H*W//(stride**2)]
        B, C_, windows_num = unfolded.shape
        unfolded = unfolded.permute(0, 2, 1) # [B, H*W//(stride**2), C*kernel_size*kernel_size]
        unfolded = unfolded.view(B, windows_num, -1, kernel_size, kernel_size) # [B, H*W//(stride**2), C, kernel_size, kernel_size]
        return unfolded

    def forward(self, x, _output_size = None):
        """
        x: [B, C, H, W]

        output: [B, C*crop_size*crop_size*2, H//stride, W//stride]
        """
        B, C, H, W = x.shape
        unfolded = self._get_swin_windows(x, kernel_size=self.kernel_size, dilation=1, stride=self.stride) # [B, H*W//(stride**2), C, kernel_size, kernel_size]
        f_sw = torch.fft.fft2(unfolded) # [B, H*W//(stride**2), C, kernel_size, kernel_size]
        # transform into a vector
        f_sw = torch.fft.fftshift(f_sw) # [B, H*W//(stride**2), C, kernel_size, kernel_size]
        f_sw_cropped:Tensor = f_sw[:,:,:,self._output_mask] # [B, H*W//(stride**2), C, output_dim//2]
        feature = torch.concatenate([f_sw_cropped.real, f_sw_cropped.imag], dim=-1) # [B, H*W//(stride**2), C, output_dim]
        feature = feature.reshape(feature.shape[0], feature.shape[1], -1) # [B, H*W//(stride**2), C * output_dim]
        feature = feature.permute(0, 2, 1) # [B, C * output_dim, H*W//(stride**2)]
        if _output_size is None:
            feature = feature.reshape(feature.shape[0], feature.shape[1], H//self.stride, W//self.stride) # [B, C * output_dim, H//stride, W//stride]        
        else:
            feature = feature.reshape(feature.shape[0], feature.shape[1], _output_size[0], _output_size[1]) # [B, C * output_dim, H//stride, W//stride]        
        return feature

class Backbone(nn.Module):
    def __init__(self, in_dim, planes=16, mode='34'):
        # if out_dim is None then return features
        super().__init__()
        if mode == '18':
            self.net = ResNet(BasicBlock, [2, 2, 2, 2],
                              in_dim=in_dim,
                              planes=planes)
        elif mode == '34':
            self.net = ResNet(BasicBlock, [3, 4, 6, 3],
                              in_dim=in_dim,
                              planes=planes)
        elif mode == '50':
            # need to div 4 for same channels
            self.net = ResNet(BottleNeck, [3, 4, 6, 3],
                              in_dim=in_dim,
                              planes=planes // 4)
        else:
            raise RuntimeError(f'Backbone mode {mode} not found!')

    def forward(self, x):
        x = self.net(x)
        return x

class convolution(nn.Module):
    def __init__(self,
                 in_dim,
                 out_dim,
                 kernel,
                 bias=False,
                 stride=1,
                 act=nn.ReLU):
        super(convolution, self).__init__()
        pad = (kernel - 1) // 2
        self.conv = nn.Sequential(
            nn.Conv2d(in_dim, out_dim, kernel, stride, pad, bias=bias),
            nn.BatchNorm2d(out_dim), act())

    def forward(self, x):
        x = self.conv(x)
        return x

class trconvolution(nn.Module):

    def __init__(self,
                 in_dim,
                 out_dim,
                 padding=1,
                 output_padding=0,
                 act=nn.ReLU):
        super().__init__()
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(in_dim,
                               out_dim,
                               kernel_size=4,
                               stride=2,
                               padding=padding,
                               output_padding=output_padding,
                               bias=False), nn.BatchNorm2d(out_dim),
            act(inplace=True))

    def forward(self, x):
        x = self.deconv(x)
        return x

class upsampleconvolution(nn.Module):
    def __init__(self, in_dim, out_dim, output_size=None, act=nn.ReLU):
        super().__init__()
        self.deconv = nn.Sequential(
            nn.UpsamplingBilinear2d(scale_factor=2) if output_size is None else
            nn.UpsamplingBilinear2d(size=output_size),
            nn.Conv2d(in_channels=in_dim,
                      out_channels=out_dim,
                      kernel_size=5,
                      padding=2,
                      bias=False), nn.BatchNorm2d(out_dim), act(inplace=True))

    def forward(self, x):
        x = self.deconv(x)
        return x

class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(ChannelAttention, self).__init__()
        # 使用全局平均池化减少空间维度，通道数保持不变
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        # 通过两个全连接层实现通道注意力
        self.fc1 = nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False)
        self.fc2 = nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 全局平均池化，输出 [B, C, 1, 1]
        avg_out = self.avg_pool(x)
        # 通道注意力计算
        avg_out = self.fc1(avg_out)
        avg_out = self.relu(avg_out)
        avg_out = self.fc2(avg_out)
        # 使用Sigmoid激活函数生成通道注意力
        scale = self.sigmoid(avg_out)
        # 输入特征乘以通道注意力
        return x * scale

class FeatureFusionModule(nn.Module):
    def __init__(self, in_channels, out_channels, use_attention=True):
        super(FeatureFusionModule, self).__init__()
        # 定义一个卷积层，输入通道数为2C，输出通道数为C，保持H和W不变
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        # 加入通道注意力模块
        self.use_attention = use_attention
        if self.use_attention:
            self.channel_attention = ChannelAttention(out_channels)

    def forward(self, x1, x2):
        # 沿着通道维度连接两个特征 [B, C, H, W] -> [B, 2C, H, W]
        x = torch.cat((x1, x2), dim=1)
        # 通过卷积层压缩到 [B, C, H, W]
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        # 搴旂敤閫氶亾娉ㄦ剰鍔涙満鍒?
        if self.use_attention:
            x = self.channel_attention(x)
        return x

class ContactMapHead(nn.Module):
    def __init__(self, 
                 in_channels, out_channels):
        super(ContactMapHead, self).__init__()
        
        self.block = BasicBlock(in_channels, out_channels)
        self.adjust_channel_conv = nn.Conv2d(out_channels, out_channels, kernel_size=1, stride=1, padding=0)   

    def forward(self, x):
        x = self.block(x)
        x = self.adjust_channel_conv(x)
        return x

class ContactUNet(nn.Module):
    def __init__(self,
                 config:ConfigDict):
        super(ContactUNet, self).__init__()
        self.INPUT_DIM = 1 # 1 if config["ctc_net_input_type"] == "distance" else 4 # 1: depth, 4: depth + normal
        CTAT_DIM = 3
        self.config = config

        # Using imagenet pre-trained model as feature extractor
        self.__ratio = config["ratio"]
        self.__use_upsampling = True
        if self.config["fsam_size"] == 's':
            self.__rgb_feature_dims = (128, 256, 512)
        elif self.config["fsam_size"] == 'x':
            self.__rgb_feature_dims = (320, 640, 640)
        else:
            raise ValueError("fsam_size should be 's' or 'x'.")

        # local_down_conv
        self.feature_dim:int   = self.config["duad_feature_dim"]
        self.local_down_conv   = Backbone(self.INPUT_DIM, self.feature_dim // 8, mode='34') # 实际深度值+法向量

        # FeatureFusionModule
        self.feature_fusion_32 = FeatureFusionModule(self.rgb_feature_dims[2] + self.feature_dim*2,  self.rgb_feature_dims[2])
        self.feature_fusion_16 = FeatureFusionModule(self.rgb_feature_dims[1] + self.feature_dim,    self.rgb_feature_dims[1])
        self.feature_fusion_8  = FeatureFusionModule(self.rgb_feature_dims[0] + self.feature_dim//2, self.rgb_feature_dims[0])

        self.offset_fusing_conv = convolution(self.rgb_feature_dims[-3], self.rgb_feature_dims[-3], kernel=3)

        # 初始化trconv
        self.trconv = nn.ModuleList()
        self.trconv.append(upsampleconvolution(self.rgb_feature_dims[-1], self.rgb_feature_dims[-2], act=nn.ReLU))  # HW//32 -> HW//16
        self.trconv.append(upsampleconvolution(self.rgb_feature_dims[-2], self.rgb_feature_dims[-3], act=nn.ReLU))  # HW//16 -> HW//8
        # self.trconv.append(upsampleconvolution(self.rgb_feature_dims[-3], self.feature_dim//8, act=nn.ReLU))      # HW//8 -> HW//4
        # self.trconv.append(upsampleconvolution(self.feature_dim//8, self.feature_dim//16, act=nn.ReLU))           # HW//4 -> HW//2
        # self.trconv.append(upsampleconvolution(self.feature_dim//16, self.feature_dim//16, act=nn.ReLU))          # HW//2 -> HW
        self._depth = len(self.trconv)

        # self.cttmap_heads = ContactMapHead(self.rgb_feature_dims[-3], 6 * self.anchor_points.shape[0])
        self.ctt_pairs_head = ContactMapHead(self.rgb_feature_dims[-3], 6)
        
        # init weights
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, (nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    @property
    def ratio(self):
        return self.__ratio

    @property
    def use_upsampling(self):
        return self.__use_upsampling    

    @property
    def rgb_feature_dims(self):
        return self.__rgb_feature_dims
    
    def offset_fusing(self, x:Tensor, offset:Tensor):
        """_summary_

        Args:
            x (Tensor): [B, C, H, W]
            offset (Tensor): [B, (x,y), H, W]
        """
        conved_x:Tensor = self.offset_fusing_conv(x) # [B, C, H, W]
        temp    = torch.zeros_like(conved_x) # [B, C, H, W]
        W_grid, H_grid = torch.meshgrid([torch.arange(x.shape[3]), torch.arange(x.shape[2])], indexing="xy") # [H, W], [H, W]
        W_grid = W_grid.to(x.device).float().unsqueeze(0) # [1, H, W]
        H_grid = H_grid.to(x.device).float().unsqueeze(0) # [1, H, W]
        W_grid  = offset[:,0,:,:] + W_grid # [B, H, W]
        H_grid  = offset[:,1,:,:] + H_grid # [B, H, W]
        W_grid  = torch.clip(W_grid, 0, x.shape[3]-1).to(torch.int32)
        H_grid  = torch.clip(H_grid, 0, x.shape[2]-1).to(torch.int32)
        B_      = torch.arange(x.shape[0], device=x.device, dtype=torch.int32).unsqueeze(-1).unsqueeze(-1) # [B, 1, 1, 1]
        B_      = B_.expand(-1, x.shape[2], x.shape[3]) # [B, C, H, W]
        temp = torch.permute(temp, (0, 2, 3, 1)) # [B, H, W, C]
        temp[:, :, :] = conved_x.permute(0, 2, 3, 1)[B_, H_grid, W_grid]
        temp = torch.permute(temp, (0, 3, 1, 2)) # [B, C, H, W]

        x = (x + temp) / 2
        return x

    def forward(self, depth:Tensor, rgb_features:Tensor = None):
        """
        depth: [B, INPUT_DIM, H, W] or [B, H, W, INPUT_DIM]
        rgb_features: [[B, rgbC, H//8, W//8], [B, 2rgbC, H//16, W//16], [B, 2rgbC, H//32, W//32]]

        Brief
        -----
        //2                             xs[0](16)
        //4                             xs[1](32)
        //8     swin_fourier_8(64)      xs[2](64)         + rgb_features[0](128)
        //16    swin_fourier_16(128)    xs[3](128)        + rgb_features[1](256)
        //32    swin_fourier_32(256)    xs[4](256)        + rgb_features[2](512)
        """
        assert depth.ndim == 4, "The input depth should be 4-dim tensor"
        if depth.shape[1] != self.INPUT_DIM: # [B, H, W, 1]
            depth = torch.permute(depth, (0, 3, 1, 2)) # [B, 1, H, W]

        proj_normal = torch.concatenate(torch.gradient(depth, dim=(-2,-1)), dim=1) # [B, (x,y), H, W]
        
        # H, W = depth.shape[2], depth.shape[3]
        # PAD = int((0.6*W-H)/2)
        # depth = torch.nn.functional.pad(depth, (0, 0, PAD, PAD), mode = 'replicate')
        # proj_normal = depth[:,1:3,:,:] # [B, (x,y), H, W]

        xs = self.local_down_conv(depth)                             # [[B, 64, H//8, W//8], [B, 128, H//16, W//16], [B, 256, H//32, W//32]]

        feature_fusions = [self.feature_fusion_8, self.feature_fusion_16, self.feature_fusion_32]

        for i in range(2, 5):
            fusion = feature_fusions[i-2](xs[i], rgb_features[i-2])
            xs[i] = fusion # [B, RD[0], H//8, W//8], [B, RD[1], H//16, W//16], [B, RD[2], H//32, W//32]

        upsampled_xs = []
        x = xs[-1]
        upsampled_xs.append(x)
        for i, layer in enumerate(self.trconv):
            # skip connection
            x = layer(x) + xs[-(i+2)] # 逐个与上一层融合, layer的输出是上采样的结果：长宽翻倍，通道数减半。这个过程实际上就是decoder的过程
            upsampled_xs.append(x)

        base_feature = upsampled_xs[2] # [B, RD[0], H//8, W//8]

        if self.config["CPDN_with_offset"]:
            offset = -torch.round(F.avg_pool2d(proj_normal.float(), 8, 8)/8).to(torch.int32) * 6 # [B, 2, H//8, W//8]
            base_feature = self.offset_fusing(base_feature, offset) # [B, RD[0], H//8, W//8]

        ctt_pairs = self.ctt_pairs_head(base_feature) # [B, 6, H//8, W//8]

        return ctt_pairs, (base_feature, xs[:2]) # shallow features

class CFD(nn.Module):
    def __init__(self, cfg:ConfigDict):
        super(CFD, self).__init__()
        self.config = cfg
        # self.sl             = SegmentLayer(cfg, wohead=True)
        self.msl            = MySegmentLayer(cfg, wohead=True)
        self.ctc_net        = ContactUNet(cfg)
        self.mask_conv      = convolution(self.ctc_net.rgb_feature_dims[0], 1, kernel=1, act=nn.Sigmoid)
        
        self.return_processed_rgbd = False

    @staticmethod
    def depth_pre_process(depth:Tensor):
        """
        Args:
            depth (Tensor): [B, 1, H, W]
        """
        # 根据空洞大小自适应填充
        # hole = (depth == 0.0).to(torch.int32) # [B, 1, H, W]
        # group_W_roll = torch.roll(hole, shifts=1, dims=-1) # [B, 1, H, W]
        # group_W_roll[:,:,:,0] = hole[:,:,:,0] # [B, 1, H, W]
        # group_W_gap = (hole != group_W_roll).to(torch.int32) # [B, 1, H, W]
        # group_W_gap *= 1 - hole
        # hole_W      = torch.cumsum(hole, dim=-1)*group_W_gap        # [B, 1, H, W]
        # hole_W_neg  = torch.roll(-hole_W, shifts=1, dims=-1)        # [B, 1, H, W]
        # hole_W_neg[:,:,:,0] = 0
        # hole_W_neg  = torch.cumsum(hole_W_neg, dim=-1)
        # max_hole_W = torch.max(torch.max((hole_W + hole_W_neg)*group_W_gap, dim=-1)[0], dim=-1)[0] # [B, 1]

        # group_H_roll = torch.roll(hole, shifts=1, dims=-2) # [B, 1, H, W]
        # group_H_roll[:,:,0,:] = hole[:,:,0,:] # [B, 1, H, W]
        # group_H_gap = (hole != group_H_roll).to(torch.int32) # [B, 1, H, W]
        # group_H_gap *= 1 - hole
        # hole_H      = torch.cumsum(hole, dim=-2)*group_H_gap        # [B, 1, H, W]
        # hole_H_neg  = torch.roll(-hole_H, shifts=1, dims=-2)        # [B, 1, H, W]
        # hole_H_neg[:,:,0,:] = 0
        # hole_H_neg  = torch.cumsum(hole_H_neg, dim=-2)
        # max_hole_H = torch.max(torch.max((hole_H + hole_H_neg)*group_H_gap, dim=-2)[0], dim=-1)[0] # [B, 1]
        
        # max_hole = torch.max(max_hole_W, max_hole_H).squeeze(1) # [B, 1] -> [B]
        # max_hole = torch.clip(max_hole, 7) # [B]
        # kernel_sizes = torch.sqrt(max_hole - 7).to(torch.int32)//2 * 2 + 7  # [B]
        
        # depth = filling_torch_variable_kernel(depth, kernel_sizes) # [B, 1, H, W]
        
        depth = filling_torch(depth, kernel_size=15) # [B, 1, H, W]
        
        # 归一化
        hole = (depth == 0.0) # [B, 1, H, W]
        mean_depth = depth.sum((-1,-2)) / (depth>0.0).sum((-1,-2)) # [B, 1]
        std_depth = torch.sqrt(((depth - mean_depth.unsqueeze(-1).unsqueeze(-1)) ** 2).sum((-1, -2)) / (depth > 0.0).sum((-1, -2))) # [B, 1]
        
        # 根据均值和方差标准化
        normed_depth = (depth - mean_depth.unsqueeze(-1).unsqueeze(-1)) / std_depth.unsqueeze(-1).unsqueeze(-1) # [B, 1, H, W]
        normed_depth[hole] = 0.0 # [B, 1, H, W]
        min_ = (normed_depth.min(-1)[0].min(-1)[0].min(-1)[0])[:, None, None, None].expand_as(normed_depth) # [B]
        normed_depth[hole] = min_[hole] # [B, 1, H, W]
        return normed_depth, depth

    def _pad_image(self, img:Tensor, shape:tuple[int, int]):
        """_summary_

        Args:
            depth (Tensor): [B, INPUT_DIM, H, W] or [B, H, W, INPUT_DIM]
            shape (tuple[int, int]): _description_

        Returns:
            Tensor: _description_
        """
        if img.shape[2:] == shape:
            return img
        
        H_pad = (shape[0] - img.shape[2])
        assert H_pad % 2 == 0, "Padding height should be even"
        H_pad = H_pad // 2

        W_pad = (shape[1] - img.shape[3])
        assert W_pad % 2 == 0, "Padding width should be even"
        W_pad = W_pad // 2

        img = F.pad(img, (W_pad, W_pad, H_pad, H_pad), mode='replicate') # [B, INPUT_DIM, H+H_pad, W+W_pad]

        return img 

    def forward(self, rgb:list[np.ndarray], depth:Tensor):
        """_summary_

        Args:
            rgb (list[np.ndarray]): list[np.ndarray] B * [H, W, 3]
            depth (Tensor): [B, 1, H, W] or [B, 4, H, W]
            intr (Tensor):  [B, 3, 3]

        Returns:
            _type_: _description_
        """
        # intr = standardize_map_shape(intr, S=(3,3), C=1)
        # B = intr.shape[0]
        _timer = _CudaSectionTimer(device=depth.device, enabled=False)
        B = len(rgb)
        H, W = rgb[0].shape[0], rgb[0].shape[1]
        depth = standardize_map_shape(depth, B=B, S=(H,W)) # [B, 1, H, W]
        
        _timer.start("depth_pre_process")
        _normed_depth, depth = self.depth_pre_process(depth)
        _timer.stop("depth_pre_process")
        
        # if depth.shape[1] == 1 and depth.shape[1] != self.ctc_net.INPUT_DIM: # [B, H, W, 1]
        #     normal_map = depth_to_normal_map(depth, intr.to(depth.dtype)) # [B, 3, H, W]
        #     normal_map[torch.isnan(normal_map)] = 0.0
        #     depth = torch.cat([depth, normal_map], dim=1) # [B, 4, H, W]
        # else:
        #     assert depth.shape[1] == self.ctc_net.INPUT_DIM, "The input depth should be 4-dim tensor"
        
        _timer.start("sl_msl")
        with torch.no_grad():
            # mask_results, rgb_feature_maps = self.sl(rgb) # [B, N, H, W], [[B, 128, H//8, W//8], [B, 256, H//16, W//16], [B, 512, H//32, W//32]]
            mask_results, rgb_feature_maps = self.msl(rgb)
        _timer.stop("sl_msl")
        
        NH, NW = rgb_feature_maps[0].shape[2]*8, rgb_feature_maps[0].shape[3]*8
        _normed_depth   = self._pad_image(_normed_depth, (NH, NW)) # [B, INPUT_DIM, H//8, W//8]
        depth           = self._pad_image(depth, (NH, NW)) # [B, 1, H//8, W//8]
        
        _timer.start("ctc_net")
        ctt_pairs, last_feature = self.ctc_net(_normed_depth, rgb_feature_maps) # [B, 6, H//8, W//8], [B, 256, H//32, W//32]
        _timer.stop("ctc_net")
        
        # last_feature 生成前背景分离的mask
        if mask_results is None:
            _timer.start("mask_conv")
            mask = self.mask_conv(last_feature[0]) # [B, 1, H//8, W//8]
            _timer.stop("mask_conv")
        else:
            raise NotImplementedError("Mask results are not None, please check the code.")
            mask = mask_results[0] # [B, 1, H, W]        

        _timer.report()

        if self.return_processed_rgbd:
            rgb = torch.tensor(np.array(rgb), device=_normed_depth.device).permute(0,3,1,2) # [B, 3, H, W]
            rgb = self._pad_image(rgb, (NH, NW)) # [B, 3, H//8, W//8]
            return ctt_pairs, last_feature, mask, (rgb, depth)
        else:
            return ctt_pairs, last_feature, mask # [B, 3, H//32, W//32], [B, 256, H//32, W//32], [B, N, 3], [B, N]

    @classmethod
    def pred_ctt_pairs_absolutize(cls, pred_ctt_pairs:Tensor, denormalize:bool=False, inplace:bool=False):
        """_summary_

        Args:
            pred_ctt_map (Tensor): [B, 6, H/8, W/8] or [B, H/8, W/8, 6]
            conf_threshold (float, optional): _description_. Defaults to 0.5.
        """
        if not inplace:
            pred_ctt_pairs = pred_ctt_pairs.clone()
        pred_ctt_pairs, orig_shape = standardize_map_shape(pred_ctt_pairs, "BSC", C=6, S_ndim=2, return_orig_shape=True) # [B, H/8, W/8, 6]

        B, H_d8, W_d8 = pred_ctt_pairs.shape[0:3]
        H, W = H_d8*8, W_d8*8

        W_grid, H_grid = torch.meshgrid([torch.arange(W_d8), torch.arange(H_d8)], indexing="xy")
        patch_center = torch.stack([W_grid, H_grid], dim=-1).to(pred_ctt_pairs.device)*8 + (8-1)/2 # [H, W, 2]
        patch_center /= (W_d8*8)
        pred_ctt_pairs[..., 2:4]  += patch_center # [NBP, 2]
        pred_ctt_pairs[..., 4:6]  += patch_center # [NBP, 2]

        if denormalize:
            pred_ctt_pairs[..., 2:4]  *= W_d8*8
            pred_ctt_pairs[..., 4:6]  *= W_d8*8
        
        pred_ctt_pairs = cvt_map_shape(pred_ctt_pairs, "BSC", orig_shape)
        return pred_ctt_pairs

    @classmethod
    def pred_ctt_pairs_quantify(cls, pred_ctt_pairs:Tensor, conf_threshold:float=0.5):
        """_summary_

        Args:
            pred_ctt_map (Tensor): [B, H/8, W/8, 6] or [B, 6, H/8, W/8]
            conf_threshold (float, optional): _description_. Defaults to 0.5.
        """
        pred_ctt_pairs, orig_shape = standardize_map_shape(pred_ctt_pairs, "BSC", 
                                B =pred_ctt_pairs.shape[0], C=6, S_ndim=2, return_orig_shape=True) # [B, H/8, W/8, 6]

        B, H_d8, W_d8 = pred_ctt_pairs.shape[:3]
        H, W = H_d8*8, W_d8*8

        pred_ctt_pairs = cls.pred_ctt_pairs_absolutize(pred_ctt_pairs, denormalize=True) # [B, H/8, W/8, 6]

        pred_conf    = torch.sigmoid(pred_ctt_pairs[..., 0])         # [B, H/8, W/8]
        pred_score   = pred_ctt_pairs[..., 1]         # [B, H/8, W/8]
        start_points = pred_ctt_pairs[..., 2:4]       # [B, H/8, W/8, 2]
        start_points = torch.round(start_points)    # [B, H/8, W/8, 2]
        end_points   = pred_ctt_pairs[..., 4:6]       # [B, H/8, W/8, 2]
        offset       = end_points - start_points    # [B, H/8, W/8, 2]
        # exclude the points that are out of the image
        start_points = start_points.to(torch.int32)
        _out_of_image = (start_points[..., 0] < 0) | (start_points[..., 0] > W-1) | (start_points[..., 1] < 0) | (start_points[..., 1] > H-1) # [B, H/8, W/8]
        pred_conf[_out_of_image] = 0.0
        start_points[_out_of_image] = 0

        new_map = torch.zeros((B, H, W, 6), device=pred_ctt_pairs.device)
        batch_indices = torch.arange(B, device=pred_ctt_pairs.device).view(B, 1, 1).expand_as(start_points[..., 0])
        indices = torch.stack([batch_indices, start_points[..., 1], start_points[..., 0]], dim=-1)  # [B, H/8, W/8, 3]
        new_map[indices[:, :, :, 0], indices[:, :, :, 1], indices[:, :, :, 2], 0:2] = offset
        new_map[indices[:, :, :, 0], indices[:, :, :, 1], indices[:, :, :, 2], 2]   = pred_score
        new_map[indices[:, :, :, 0], indices[:, :, :, 1], indices[:, :, :, 2], 3]   = pred_conf
        new_map[indices[:, :, :, 0], indices[:, :, :, 1], indices[:, :, :, 2], 4:6] = indices[..., 1:3].float() # [B, H, W, 2]
        low_conf = new_map[..., 3] < conf_threshold # [B, H, W]
        new_map[low_conf] = 0.0 # [B, H, W, 3]

        ###
        # pred_ctt_pairs_B0 = new_map[0] # [H, W, 4]
        # valid_patch = ~low_conf[0] # [H, W]
        # pred_ctt_pairs_B0_valid  = pred_ctt_pairs_B0[valid_patch] # [NBP, 4]
        # for i in np.linspace(0, len(pred_ctt_pairs_B0_valid), len(pred_ctt_pairs_B0_valid), dtype = np.int32, endpoint=False):
        #     x1 = pred_ctt_pairs_B0_valid[i, 5].detach().cpu().numpy()
        #     y1 = pred_ctt_pairs_B0_valid[i, 4].detach().cpu().numpy()
        #     offset_x = pred_ctt_pairs_B0_valid[i, 0].detach().cpu().numpy()
        #     offset_y = pred_ctt_pairs_B0_valid[i, 1].detach().cpu().numpy()
        #     plt.arrow(x1, y1, offset_x, offset_y, head_width=5, head_length=5, fc='r', ec='r')
        #     # ax, ay = antipode_proj[y, x]
        #     # plt.scatter(ax, ay, c='r')
        # plt.show()

        ###
        new_map = new_map[..., 0:3] # [B, H, W, 3]

        new_map = ctt_map_xy_to_widthangle(new_map) # [B, H, W, 3]

        new_map = cvt_map_shape(new_map, "BSC", orig_shape) 

        return new_map

# class AdvancedUpConvolution(nn.Module):
#     def __init__(self, config:ConfigDict):
#         super(AdvancedUpConvolution, self).__init__()
#         self.config = config
#         self.trconv = nn.ModuleList()
#         self.upsample_channels = [64, 32, 32]
#         input_dims = 128 if self.config["fsam_size"] == 's' else 320
#         self.trconv.append(upsampleconvolution(input_dims,                  self.upsample_channels[0], act=nn.ReLU))    # HW//8 -> HW//4
#         self.trconv.append(upsampleconvolution(self.upsample_channels[0],   self.upsample_channels[1], act=nn.ReLU))    # HW//4 -> HW//2
#         self.trconv.append(upsampleconvolution(self.upsample_channels[1],   self.upsample_channels[2], act=nn.ReLU))    # HW//2 -> HW

#     def forward(self, feature_2d:Tensor, primary_feature_2d:Tensor):
#         for i, layer in enumerate(self.trconv[:2]):
#             # skip connection
#             feature_2d = layer(feature_2d) + primary_feature_2d[-(i+1)] # 逐个与上一层融合, layer的输出是上采样的结果：长宽翻倍，通道数减半。这个过程实际上就是decoder的过程
#         feature_2d = self.trconv[-1](feature_2d) # [B, 32, H, W]
#         return feature_2d

class AdvancedUpConvolution(nn.Module):
    def __init__(self, config:ConfigDict, output_dims:int = 32):
        super(AdvancedUpConvolution, self).__init__()
        self.config = config
        input_dims = 128 if self.config["fsam_size"] == 's' else 320
        self.output_dims = output_dims
        self.upsampleing = upsampleconvolution(input_dims, self.output_dims, act=nn.ReLU)    # HW//8 -> HW//4
        
    def forward(self, feature_2d:Tensor):
        feature_2d = F.interpolate(feature_2d, scale_factor=4, mode='bilinear', align_corners=False) # [B, C, H//2, W//2]
        feature_2d = self.upsampleing(feature_2d) # [B, 32, H, W]
        return feature_2d


def apply_edge_mask(scores:Tensor, edge_mask:Tensor, score_threshold:float=0.0, edge_neighbour_size = 7):
    """
    Args:
        scores (Tensor):      [B, 1, H, W]
        edge_mask (Tensor):   [B, 1, H, W]
    """
    scores_mask = (scores > score_threshold).float()
    pred_edge = dilation_operation(scores_mask, kernel_size=3) - scores
    pred_edge = dilation_operation(pred_edge, kernel_size=edge_neighbour_size)
    pred_edge = (pred_edge - edge_mask) > 0.0
    return pred_edge * scores

# endregion

# region: Loss
# def smce_calculate_scores(pk, points, alpha = 0.15, beta = 0.4, eps = 1e-4):
#     '''
#     brief
#     -----
#     计算预测点的置信度目标

#     parameters
#     -----
#     * pk: [pred_num, 2]
#     * points: [gt_num, 2]

#     return
#     ----
#     scores: [pred_num, gt_num+1]
#     '''
#     alpha   = alpha
#     beta    = beta
#     eps     = eps

#     distances = torch.cdist(pk, points)  # 计算每个点与每个 pk 之间的欧几里得距离
#     bg_distances = torch.clamp( -distances.min(dim=-1)[0] + alpha, eps, alpha)
#     distances = torch.cat((distances, bg_distances.unsqueeze(-1)), dim= -1)

#     scores = beta / distances
#     scores = torch.clamp(scores, 0, 1/eps)

#     scores = torch.softmax(scores, dim=-1)

#     return scores


# def smce_calculate_scores(pk: Tensor, points: Tensor, alpha=0.15, beta=0.4, eps=1e-10):
#     """
#     计算预测点的置信度目标 (支持 batched 输入)

#     参数:
#         pk: [B, pred_num, 2] 预测点坐标
#         points: [B, gt_num, 2] ground truth 点坐标
#         alpha (float): 背景分支的距离限制
#         beta (float): 距离转换为得分的平滑系数，越大越陡峭

#     返回:
#         scores: [B, pred_num, gt_num+1]
#     """
#     beta = 2.5 * alpha * beta / 0.4
#     # 计算每个 batch 内预测点与 ground truth 点的欧几里得距离，结果 shape: [B, pred_num, gt_num]
#     distances = torch.cdist(pk, points)
    
#     # 对于每个预测点，找到与所有 ground truth 点中的最小距离，shape: [B, pred_num]
#     min_distances = distances.min(dim=-1)[0]
    
#     # 计算背景分支的距离，并限制在 [eps, alpha] 范围内，shape: [B, pred_num]
#     bg_distances = torch.clamp(-min_distances + alpha, min=eps, max=alpha)
#     bg_distances = bg_distances.unsqueeze(-1)  # shape: [B, pred_num, 1]
    
#     # 将背景距离和原始距离拼接，shape: [B, pred_num, gt_num+1]
#     distances = torch.cat((distances, bg_distances), dim=-1)
    
#     # 根据距离计算得分
#     scores = beta / distances
#     scores = torch.clamp(scores, 0, 1/eps)
    
#     # 使用 softmax 将得分归一化
#     scores = torch.softmax(scores, dim=-1) # shape: [B, pred_num, gt_num+1]
    
#     return scores

# def visualize_smce_scores(points: Tensor, alpha=0.15, beta=0.4, eps=1e-10, pk: Tensor = None):
    """_summary_

    Args:
        points (Tensor): [N, 2]
        alpha (float, optional): . Defaults to 0.15.
        beta (float, optional): . Defaults to 0.4.
        eps (_type_, optional): . Defaults to 1e-4.
    """
    def find_factors(x):
        for b in range(1, x + 1):
            a = np.ceil(x / b)  # 计算最小 a，使得 a * b >= x
            if x > a * (b - 1) and x > (a - 1) * b and b <= a <= 2 * b:
                return int(a), int(b)
        return None  # 理论上不会发生

    lb = torch.min(points, dim=0)[0]
    ub = torch.max(points, dim=0)[0]
    range_ = ub - lb # [2]
    lb -= range_ * 0.1
    ub += range_ * 0.1
    range_ = ub - lb
    step_length = torch.min(range_) / 100

    w_grid, h_grid = torch.meshgrid(torch.linspace(lb[0], ub[0], int(range_[0] / step_length)), 
                                     torch.linspace(lb[1], ub[1], int(range_[1] / step_length)), indexing= "xy") # [H, W], [H, W]
    pk_grid = torch.stack([w_grid.flatten(), h_grid.flatten()], dim=-1) # [H*W, 2]
    pk_grid = pk_grid.to(points.device)
    scores = smce_calculate_scores(pk_grid.unsqueeze(0), points.unsqueeze(0), alpha, beta, eps) # [1, H*W, N+1]
    scores = scores.squeeze(0).cpu().detach().numpy().reshape(h_grid.shape[0], h_grid.shape[1], -1) # [H, W, N+1]

    subpx, subpy = find_factors(scores.shape[-1])
    if pk is not None:
        pk = ((pk - lb) / range_).cpu().numpy() * np.array([scores.shape[1]-1, scores.shape[0]-1])
    _points = ((points - lb) / range_).cpu().numpy() * np.array([scores.shape[1]-1, scores.shape[0]-1])
    for i in range(scores.shape[-1]):
        plt.subplot(subpx, subpy, i+1)
        plt.imshow(scores[:,:,i], cmap="jet")
        plt.scatter(_points[:,0], _points[:,1], c='r', s=10)
        if pk is not None:
            plt.scatter(pk[:,0], pk[:,1], c='g', s=2)
    plt.show()

def _vis_ctt_map(pred_ctt_map:Tensor, gt_ctt_map:Tensor, gt_valid_map_neighborhood, B:int):
    _pred_ctt_map   = pred_ctt_map.cpu().detach().numpy()
    _gt_ctt_map     = gt_ctt_map.cpu().detach().numpy()
    gt_valid_map_neighborhood = gt_valid_map_neighborhood.cpu().detach().numpy()

    plt.subplot(2, 4, 1)
    plt.imshow(gt_valid_map_neighborhood[B,0]*_pred_ctt_map[B, 0])
    plt.subplot(2, 4, 5)
    plt.imshow(_gt_ctt_map[B, 0])
    plt.subplot(2, 4, 2)   
    plt.imshow(gt_valid_map_neighborhood[B,0]*_pred_ctt_map[B, 1])
    plt.subplot(2, 4, 6)
    plt.imshow(_gt_ctt_map[B, 1])
    plt.subplot(2, 4, 3)
    plt.imshow(gt_valid_map_neighborhood[B,0]*_pred_ctt_map[B, 2])
    plt.subplot(2, 4, 7)
    plt.imshow(_gt_ctt_map[B, 2])

    plt.show()

def gaussian_kernel_with_ratio(ksize: int, f: float) -> Tensor:
    """
    生成满足给定中心值比例f的高斯卷积核。

    参数:
    ksize (int): 卷积核的大小（ksize x ksize），应为奇数
    f (float): 中心值和其他所有位置之和的比例系数

    返回:
    Tensor: 高斯卷积核，形状为(ksize, ksize)
    """
    # 确保卷积核大小是奇数
    assert ksize % 2 == 1, "ksize 必须是奇数"

    # 计算目标中心值的占比
    center_weight = f / (1 + f)  # 中心值占整个卷积核和的比例
    other_weight = (1 - center_weight) / (ksize * ksize - 1)  # 其他位置均分剩余的和

    # 生成核的坐标范围（从 -中心 到 +中心）
    center = ksize // 2
    x = torch.arange(-center, center + 1, dtype=torch.float32)
    y = torch.arange(-center, center + 1, dtype=torch.float32)
    x_grid, y_grid = torch.meshgrid(x, y)

    # 使用目标比例计算出合适的sigma
    sigma = np.sqrt(-1 / (2 * np.log(other_weight / center_weight)))

    # 计算高斯函数
    kernel = torch.exp(-(x_grid**2 + y_grid**2) / (2 * sigma**2))
    kernel /= kernel.sum()  # 归一化

    return kernel

def _count_FPandFN(pred:Tensor, gt:Tensor, threshold:float):
    """
    Args:
        pred: [B, H, W]
        gt: [B, H, W]
    """
    pred = (pred > threshold).float()
    gt = (gt > threshold).float()
    TP = torch.sum(pred * gt)
    TN = torch.sum((1 - pred) * (1 - gt))
    FP = torch.sum(pred * (1 - gt))
    FN = torch.sum((1 - pred) * gt)
    return TP, TN, FP, FN

class BinaryFocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2, reduction='mean'):
        """
        Binary Focal Loss implementation for binary classification.

        Args:
            alpha (float): Weighting factor for class balancing (default 0.25).
            gamma (float): Focusing parameter that reduces the loss contribution from easy examples (default 2).
            reduction (str): Specifies the reduction to apply to the output: 'none' | 'mean' | 'sum'.
        """
        super(BinaryFocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, pred_conf, targets):
        """
        Compute the focal loss for binary classification.

        Args:
            pred_conf (Tensor): Logits (before FPsigmoid) of shape (N,).
            targets (Tensor): Ground truth labels of shape (N,), values in {0,1}.

        Returns:
            Tensor: The computed focal loss.
        """
        # Apply sigmoid to logits
        probs = torch.sigmoid(pred_conf)

        # Compute the focal loss for each sample
        p_t = targets * probs + (1 - targets) * (1 - probs)  # Probabilities corresponding to targets
        focal_weight = (1 - p_t) ** self.gamma               # Focal weight

        # Compute standard binary cross entropy loss
        bce_loss = F.binary_cross_entropy_with_logits(pred_conf, targets.float(), reduction='none')

        # Apply focal weight and alpha balancing
        loss = focal_weight * bce_loss
        if self.alpha is not None:
            alpha_weight = self.alpha * targets + (1 - self.alpha) * (1 - targets)
            loss *= alpha_weight

        # Apply reduction
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss

class CFDLoss(torch.nn.Module):
    def __init__(self, cfg: dict):
        super(CFDLoss, self).__init__()
        self.config = cfg
        self.kernel = torch.tensor(gaussian_kernel_with_ratio(5, 0.9), dtype=torch.float32).view(1, 1, 5, 5)
        self.kernel = torch.tile(self.kernel, (4, 1, 1, 1)) # [4, 1, 5, 5]
        self._cost_matrix = torch.tensor(get_cls_score_cost_matrix())
        self.loss_train_mode:str = "duad"

        # self.base_anchor_points = torch.from_numpy(np.load(cfg["anchor_arrows_path"])).to(cfg["device"]).to(torch.float32) # [AN, 2]
        # self.anchor_points = None

        self.focalloss = BinaryFocalLoss(0.2, 4.0)

    def forward(self, 
                pred_ctt_pairs:Tensor,
                pred_mask_8:Tensor,
                gt_ctt_map:Tensor,
                gt_mask:Tensor,
                ):
        """_summary_

        Args:
            pred_ctt_map (Tensor):  [B, 6, H/8, W/8]
            pred_mask_8  (Tensor):  [B, 1, H/8, W/8]
            gt_ctt_map (Tensor):    [B, 3, H, W]
            gt_mask (Tensor):       [B, 1, H, W]

        Returns:
            _type_: _description_
        """
        # x = CFD.pred_ctt_pairs_quantify(pred_ctt_pairs)
        # CttGraspNet.showContactMap_2d(x[0])

        # CttGraspNet.showContactMap_2d(gt_ctt_map[0])

        # mask loss
        gt_mask_8 = (F.interpolate(gt_mask.float(), scale_factor=1/8, mode="bilinear") > 0.0).float() # [B, 1, H/8, W/8]
        mask_loss = F.binary_cross_entropy(pred_mask_8, gt_mask_8, reduction="none") # [B, 1, H/8, W/8]
        # weight_mask = gt_mask_8 * 10
        # weight_mask[weight_mask == 0] = 1
        mask_loss = mask_loss.mean() # [B, 1, H/8, W/8]
        
        gt_ctt_map = gt_ctt_map.to(torch.float32)
        B = pred_ctt_pairs.shape[0]
        H, W = gt_ctt_map.shape[-2:]
        valid_score_threshold = 0.7
        # CttGraspNet.showContactMap_2d(gt_ctt_map[0])
        # foreground_patch = mask_results[0].any(1, keepdim=True) # [B, 1, H, W]
        # # masks = dilation_operation(masks, int(W*0.02)//2+1, shape="rectangular") # [B, 1, H, W]
        # foreground_patch = foreground_patch.view(B, foreground_patch.shape[1], H//8, 8, W//8, 8) # [B, 1, H//8, 8, W//8, 8]
        # foreground_patch = torch.any(foreground_patch, dim=(-1, -3)) # [B, H//8, W//8]
        # foreground_patch = pred_mask_8.view(B, 1, H//8, 8, W//8, 8) # [B, 1, H//8, 8, W//8, 8]
        foreground_patch = pred_mask_8.view(B*H//8*W//8) > 0.5       # [B*H//8*W//8]

        # foreground_patch = foreground_patch.permute(0, 2, 4, 3, 5, 1) # [B, H//8, W//8, 8, 8, 1]
        # foreground_patch = foreground_patch.reshape(B*H//8*W//8, 64).any(-1) # [B*H//8*W//8]

        # set a upper bound for the sum of foreground_patch
        MAX_NBP = int(B*H//8*W//8* 0.4)
        if foreground_patch.sum() > MAX_NBP:
            # 获取所有 True 的索引
            true_indices = torch.nonzero(foreground_patch, as_tuple=True)[0]
            selected_indices = true_indices[torch.randperm(true_indices.size(0))[:MAX_NBP]]  # 随机采样 M 个索引
            foreground_patch = torch.zeros_like(foreground_patch, dtype=torch.bool)  # 创建全 False 的 Tensor
            foreground_patch[selected_indices] = True  # 仅保留采样的索引

        gt_ctt_map = ctt_map_widthangle_to_xy(gt_ctt_map)   # [B, 3, H, W]
        gt_ctt_map = normalize_ctt_map_xy(gt_ctt_map)       # [B, 3, H, W]

        W_grid, H_grid = torch.meshgrid([torch.arange(W), torch.arange(H)], indexing="xy") # [H, W], [H, W]
        W_grid = W_grid.to(gt_ctt_map.device).float() # [H, W]
        H_grid = H_grid.to(gt_ctt_map.device).float() # [H, W]
        start_points = torch.stack([W_grid, H_grid], dim=0).unsqueeze(0).expand(B, 2, H, W) / W     # [B, 2, H, W] `/W` for normalization
        end_points   = start_points + gt_ctt_map[:, 0:2] # [B, 2, H, W]
        tgt_map    = torch.concatenate([gt_ctt_map[:,2:3,...], start_points, end_points], dim=1)  # [B, (score, x1, y1, x2, y2), H, W]
        # [B, 3, H, W] -> [B, 3, H//8, W//8, 8*8]
        tgt_map = tgt_map.view(B, tgt_map.shape[1], H//8, 8, W//8, 8) # [B, 5, H//8, 8, W//8, 8]
        tgt_map = tgt_map.permute(0, 2, 4, 3, 5, 1) # [B, H//8, W//8, 8, 8, 5]
        tgt_map = tgt_map.reshape(B, H//8, W//8, 64, 5) # [B, H//8, W//8, 64, 5]

        unfolded_tgt_map    = tgt_map.view(B*H//8*W//8, 64, 5)[foreground_patch] # [NBP, 64, (score, x1, y1, x2, y2)]
        pred_ctt_pairs      = pred_ctt_pairs.permute(0, 2, 3, 1).reshape(B*H//8*W//8, 6)[foreground_patch] # [NBP, 6]
        patch_center        = unfolded_tgt_map[..., 1:3].mean(dim=-2)               # [NBP, 2]
        
        # 
        valid_pixel         = unfolded_tgt_map[..., 0] > valid_score_threshold      # [NBP, 64]
        valid_pixel_sum     = valid_pixel.sum(-1)                                   # [NBP]
        valid_patch         = valid_pixel_sum > 0                                   # [NBP]
        _offset_start_length = torch.norm(pred_ctt_pairs[..., 2:4], dim=-1)[valid_patch] # [?]
        _offset_end_length   = torch.norm(pred_ctt_pairs[..., 4:6], dim=-1)[valid_patch] # [?]
        _outlier =  (_offset_start_length > torch.mean(_offset_start_length) + 3*torch.std(_offset_start_length)) | \
                    (_offset_end_length   > torch.mean(_offset_end_length)   + 3*torch.std(_offset_end_length)) # [?]
        valid_patch[valid_patch.clone()] = ~_outlier # [NBP]

        _weights            = (unfolded_tgt_map[..., 0] - valid_score_threshold) / (1 - valid_score_threshold) + 1/3 # [NBP, 64]
        _weights[~valid_pixel]          = 0
        unfolded_tgt_map[~valid_pixel]  = 0
        tgt_point = (unfolded_tgt_map * _weights[..., None]).sum(dim=-2) / _weights.sum(dim=-1, keepdim=True) # [NBP, 5]
        tgt_point[_weights.sum(dim=-1) == 0] = 0
        tgt_point[~valid_patch, 0]   = 0.0
        tgt_point[~valid_patch, 1:3] = patch_center[~valid_patch]
        tgt_point[~valid_patch, 3:5] = patch_center[~valid_patch]

        pred_conf   = pred_ctt_pairs[..., 0]          # [NBP]
        pred_ctt_pairs[..., 2:4]  += patch_center # [NBP, 2]
        pred_ctt_pairs[..., 4:6]  += patch_center # [NBP, 2]
         
        conf_loss   = self.focalloss(pred_conf, valid_patch.float())
        # conf_loss   = F.binary_cross_entropy_with_logits(pred_conf, valid_patch.float(), reduction="mean") # [NBP]
        points_loss = F.mse_loss(pred_ctt_pairs[..., 1:][valid_patch], tgt_point[valid_patch], reduction="none") # [NBP, 5]
        points_loss = torch.mean(points_loss, dim=0) # [5]
        # points_loss = F.mse_loss(pred_ctt_map[..., 1:], tgt_point, reduction="none") # [NBP, 5]
        # points_loss = (points_loss * valid_patch[:, None]).sum(0) / valid_patch.sum(0) # []
        score_loss = points_loss[0]
        start_points_loss = points_loss[1:3].mean()
        end_points_loss   = points_loss[3:5].mean()
        
        TP, TN, FP, FN = _count_FPandFN(pred_conf, valid_patch.float(), 0.5)

        return (conf_loss, score_loss * 1e1, start_points_loss * 1e2, end_points_loss * 1e2, mask_loss), {"TP":TP, "TN":TN, "FP":FP, "FN":FN}


# endregion

# region: Dataset
# input:rgb depth gt:mask，cttmaps
# depth Z归一化
# 统一进行数据增强

class CFDDataset_Grasp1B(_Grasp1B_BaseDataset):
    Info = namedtuple("info", ["padding", "half_downsample"])

    def __init__(self, root:str, split:str|list[int], camera:str, **kwargs):
        # super(CFDDataset_Grasp1B, self).__init__(root, split, camera)
        super().__init__(root, split, camera, **kwargs)
        self.down_sampling_input = True
        self.use_zip = True
        self.preprocess_cttmap = True
        self.depth_scale = 0.001
        
        self.zip_dir = os.path.join(self.root, self.__class__.__name__ + "_zip_data")

    @staticmethod
    def half_downsample(map: np.ndarray|Tensor, mode:Literal["nearest", "linear"] = "nearest", HW:tuple[int] = None):
        """_summary_

        Args:
            map (np.ndarray | Tensor): \

        Raises:
            NotImplementedError: _description_
            NotImplementedError: _description_

        Returns:
            _type_: _description_
        """
        if HW is not None:
            map, orig_shape = standardize_map_shape(map, B = 1, S=HW, return_orig_shape=True) # [B, C, H, W]
        
        if isinstance(map, np.ndarray):
            _down_sampled = []
            for m in map:
                m = cvt_map_shape(m, "CS", "SC")
                if mode == "nearest":
                    m = cv2.resize(m, (m.shape[1]//2, m.shape[0]//2), interpolation=cv2.INTER_NEAREST)
                elif mode == "linear":
                    m = cv2.resize(m, (m.shape[1]//2, m.shape[0]//2), interpolation=cv2.INTER_LINEAR)
                else:
                    raise ValueError("mode should be 'nearest' or 'linear' for ndarray type.")
                _down_sampled.append(cvt_map_shape(m, "SC", "CS"))
            _down_sampled = np.stack(_down_sampled, axis=0) # [B, C, H, W]
        elif isinstance(map, Tensor):
            if mode == "nearest":
                _down_sampled = F.interpolate(map, scale_factor=0.5, mode="nearest")
            elif mode == "linear":
                _down_sampled = F.interpolate(map, scale_factor=0.5, mode="bilinear")
            else:
                raise ValueError("mode should be 'nearest' or 'linear' for tensor type.")
                
        if HW is not None:
            _down_sampled = cvt_map_shape(_down_sampled, "BCS", orig_shape) # [B, C, H, W]
        return _down_sampled

    @classmethod
    def _get_padding_params(cls, HW):
        H, W = HW
        target_height = int(W * 0.6)
        total_pad = target_height - H  # 384 - 360 = 24

        # 上下各添加一半padding
        top_pad = total_pad // 2  # 12
        bottom_pad = total_pad - top_pad  # 12

        return top_pad, bottom_pad

    def load_data(self, sceneId:int, annId:int, use_zip:Optional[bool] = None, half_downsample:Optional[bool] = None, return_info:bool = False):
        use_zip             = self.use_zip              if use_zip is None              else use_zip
        # load_target         = self.load_target          if load_target is None          else load_target
        half_downsample     = self.down_sampling_input  if half_downsample is None  else half_downsample
        zip_save_path = os.path.join(self.zip_dir, "scene_{}".format(str(sceneId).rjust(4, '0')), self.camera, "{}.npz".format(str(annId).rjust(4, '0')))
        path_exists = os.path.exists(zip_save_path)
        if not use_zip or not path_exists:
            # load
            rgb         = self.cttgn.loadRGB(sceneId,   self.camera, annId)            # [H, W, 3]
            depth       = self.cttgn.loadDepth(sceneId, self.camera, annId)            # [H, W]
            ctt_map     = self.cttgn.loadContactMap(sceneId,  self.camera, annId)      # [H, W, 3]
            mask        = self.cttgn.loadMask(sceneId, self.camera, annId)             # [H, W]

            # preprocess
            H, W = rgb.shape[:2]
            rgb                     = standardize_map_shape(torch.tensor(rgb), "CS", (H, W))    # [3, H, W]
            depth                   = torch.tensor(depth).float() * self.depth_scale                # [H, W]
            ctt_map:Tensor          = standardize_map_shape(torch.tensor(ctt_map), "CS", (H, W))    # [3, H, W]
            mask                    = torch.tensor(mask).bool().float()                             # [H, W]

            if half_downsample:
                rgb     = self.half_downsample(rgb, "linear", (H, W))           # [3, H/2, W/2]
                depth   = self.half_downsample(depth, "nearest", (H, W))        # [H/2, W/2]
                ctt_map = standardize_map_shape(ctt_map, "BCS", S=(H, W),B=1)   # [1, 3, H, W]
                ctt_map = half_downsample_ctt_map_widthangle(ctt_map)
                ctt_map = cvt_map_shape(ctt_map, "BCS", "CS")                   # [3, H/2, W/2]
                mask    = self.half_downsample(mask, "nearest", (H, W))         # [H/2, W/2]

            depth = depth[None, ...]
            mask  = mask[None, ...] # [1, H/2, W/2]

            top_pad, bottom_pad = self._get_padding_params(depth.shape[-2:])
            padding = (0,0, top_pad, bottom_pad)
            rgb     = torch.nn.functional.pad(rgb,      padding, mode="replicate")
            depth   = torch.nn.functional.pad(depth,    padding, mode="replicate")[0]
            ctt_map = torch.nn.functional.pad(ctt_map,  padding, mode="constant")
            mask    = torch.nn.functional.pad(mask,     padding, mode="constant")[0]
            
            rgb     = cvt_map_shape(rgb, "CS", "SC")        # [H, W, 3]
            ctt_map = cvt_map_shape(ctt_map, "CS", "SC")      # [H, W, 3]

            # rgb: np.ndarray [H, W, 3]
            # depth: Tensor [H, W]
            # ctt_map: Tensor [H, W, 3]
            # mask: Tensor [H, W]

            if use_zip and not path_exists:
                os.makedirs(os.path.dirname(zip_save_path), exist_ok=True)
                np.savez_compressed(zip_save_path, rgb=rgb, depth=depth, ctt_map=ctt_map, mask=mask, padding = np.array(padding), half_downsample = half_downsample)
        else:
            _zip    = np.load(zip_save_path)
            rgb     = _zip['rgb']
            depth   = _zip['depth']
            ctt_map = _zip['ctt_map']
            mask    = _zip['mask']
            padding         = _zip['padding']
            half_downsample = _zip['half_downsample'].item()

            # preprocess
            rgb         = torch.tensor(rgb) # [H, W, 3]
            depth       = torch.tensor(depth)
            ctt_map     = torch.tensor(ctt_map)
            mask        = torch.tensor(mask).bool() # [1, H, W]

            if (to_cover := depth.shape[0] == 1):
                depth = depth[0]
            if (to_cover := ctt_map.shape[0] == 3):
                ctt_map = ctt_map.permute(1, 2, 0) # [3, H, W] -> [H, W, 3]
            if (to_cover := mask.shape[0] == 1):
                mask = mask[0]

            if to_cover:
                os.makedirs(os.path.dirname(zip_save_path), exist_ok=True)
                np.savez_compressed(zip_save_path, rgb=rgb, depth=depth, ctt_map=ctt_map, mask=mask, padding = np.array(padding), half_downsample = half_downsample)


        if return_info:
            info    = self.__class__.Info(padding=padding, half_downsample=half_downsample)
            return rgb, depth, ctt_map, mask, info
        else:
            return rgb, depth, ctt_map, mask

    def __getitem__(self, idx:int):
        sceneId, camera, annId = self.get_data_keys(idx)
        rgb, depth, ctt_map, mask = self.load_data(sceneId, annId)

        # if self.augment_args is not None:
        #     rgb, depth, intr, Ts_Cn_in_T, ctt_maps  =\
        #         self.augment(rgb, depth, intr, Ts_Cn_in_T, ctt_maps)

        return rgb, depth, ctt_map, mask

class CFDDataset_Jacquards(torch.utils.data.Dataset):
    resize_ratio = 3/8
    crop_size    = (960, 576) # [W, H]
    
    def __init__(self, dataset_path):
        self.root = dataset_path
        # self._intr        = torch.tensor(np.array([
        #     [1600.0,     0.0,     1024 - 0.5],
        #     [0.0,        1600.0,  1024 - 0.5],
        #     [0.0,        0.0,     1.0]
        # ]))
        self.depth_scale = 1.0
        self.use_zip = True

        # initialize
        self.sample_list = []
        for root, _, files in os.walk(self.root):
            for file in files:
                if file.endswith(".txt"):
                    self.sample_list.append(os.path.join(root, file[:-11]))
        
        self.zip_dir = os.path.join(self.root, self.__class__.__name__ + "_zip_data")
                    
    def to_cfd_size(self, rgb:Tensor, depth:Tensor, grasp:Tensor, mask:Tensor):
        """_summary_

        Args:
            rgb (Tensor): [H, W, 3]
            depth (Tensor): [H, W]
            grasp (Tensor): [N, (cx,cy,a,w,h)]
            mask (Tensor): [H, W]

        Returns:
            _type_: _description_
        """
        resize_ratio = CFDDataset_Jacquards.resize_ratio
        # rgb = cv2.resize(rgb, [int(rgb.shape[0]*resize_ratio), int(rgb.shape[1]*resize_ratio)], 
        #                  interpolation=cv2.INTER_LINEAR)  # [1024, 1024, 3] -> [384, 384, 3]
        # rgb = np.pad(rgb, ((0, 0), (128, 128), (0, 0)), mode='constant', constant_values=0)  # [384, 384, 3] -> [384, 640, 3]
        rgb   = rgb.permute(2, 0, 1)[None, ...] # [H, W, 3] -> [1, 3, H, W]
        rgb   = F.interpolate(rgb, scale_factor=resize_ratio, mode="bilinear") # [1, 3, 1024, 1024] -> [1, 3, 384, 384]
        rgb   = F.pad(rgb, (128, 128, 0, 0), mode='constant', value=0)[0].permute(1, 2, 0)  # [384, 384, 3] -> [384, 640, 3]

        depth = F.interpolate(depth[None, None, ...], scale_factor=resize_ratio, mode="nearest")[0,0] # [384, 384]
        depth = F.pad(depth, (128, 128, 0, 0), mode='constant', value=0)  # [384, 384] -> [384, 640]
        # intr  = intr * resize_ratio
        # intr[..., 0, 2] += 128
        # intr[..., 1, 2] += 0
        # intr[..., 2, 2] = 1.0
        
        # grasp[N, (cx,cy,a,w,h)] -> cttmap
        grasp[:, 0:2] = grasp[:, 0:2] * resize_ratio
        grasp[:, 3:5] = grasp[:, 3:5] * resize_ratio
        grasp[:, 0]  += 128 
        grasp[:, 2]  *= np.pi / 180.0

        mask = F.interpolate(mask[None, None, ...], scale_factor=resize_ratio, mode="nearest")[0,0] # [384, 384]
        mask = F.pad(mask, (128, 128, 0, 0), mode='constant', value=0)  # [384, 384] -> [384, 640]
        mask = mask > 0.5

        return rgb, depth, grasp, mask

    @classmethod
    def to_origin_size(cls, rgb, depth):
        resize_ratio = CFDDataset_Jacquards.resize_ratio
        rgb = rgb[:, 128:128+384]  # [384, 640, 3] -> [384, 384, 3]
        rgb = cv2.resize(rgb, (int(rgb.shape[0]/resize_ratio), int(rgb.shape[1]/resize_ratio)),
                         interpolation=cv2.INTER_LINEAR) # [384, 384, 3] -> [1024, 1024, 3]
        depth = depth[:, 128:128+384]  # [384, 640] -> [384, 384]
        depth = F.interpolate(depth.unsqueeze(0).unsqueeze(0), scale_factor=1/resize_ratio, mode="nearest").squeeze(0).squeeze(0) # [384, 384] -> [1024, 1024]
        return rgb, depth

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        path_       = self.sample_list[idx]
        zip_save_path = os.path.join(self.zip_dir, os.path.relpath(path_,self.root)+".npz")
        path_exists = os.path.exists(zip_save_path)
        if not self.use_zip or not path_exists:
            rgb_path    = path_ + "_RGB.png"
            depth_path  = path_ + "_perfect_depth.tiff"
            grasp_path  = path_ + "_grasps.txt"
            mask_path   = path_ + "_mask.png"

            rgb     = torch.tensor(cv2.cvtColor(cv2.imread(rgb_path), cv2.COLOR_BGR2RGB), dtype=torch.float32) # [H, W, 3]
            depth   = torch.tensor(cv2.imread(depth_path,cv2.IMREAD_UNCHANGED)) # [H, W]
            grasp   = torch.tensor(np.loadtxt(grasp_path,delimiter=';'), dtype=torch.float32) # [N, 5]
            mask    = torch.tensor(cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)) # [H, W]

            rgb, depth, grasp, mask = self.to_cfd_size(rgb, depth, grasp, mask)
            depth = depth * self.depth_scale # [384, 640]
            mask  = mask # [384, 640]
            # grasp -> cttmap
            ctt_map = torch.zeros((*depth.shape[-2:], 3), dtype=torch.float32) # [H, W, 3]
            sx = torch.round(grasp[:, 0] - torch.cos(grasp[:, 2]) * grasp[:, 3] / 2.0).to(torch.int32) # [N]
            sy = torch.round(grasp[:, 1] - torch.sin(grasp[:, 2]) * grasp[:, 3] / 2.0).to(torch.int32) # [N]
            _inrange = (sx >= 0) & (sx < ctt_map.shape[1]) & (sy >= 0) & (sy < ctt_map.shape[0])
            grasp = grasp[_inrange] # [N, 5]
            sx = sx[_inrange] # [N]
            sy = sy[_inrange] # [N]
            ctt_map[sy, sx, torch.full_like(sy, 0)] = grasp[:, 4] # [N]
            ctt_map[sy, sx, torch.full_like(sy, 1)] = grasp[:, 2] # [N]
            ctt_map[sy, sx, torch.full_like(sy, 2)] = 1.0 # [N]
            if self.use_zip and not path_exists:
                os.makedirs(os.path.dirname(zip_save_path), exist_ok=True)
                np.savez_compressed(zip_save_path, rgb=rgb, depth=depth, ctt_map=ctt_map, mask=mask)
        else:
            _zip    = np.load(zip_save_path)
            rgb     = _zip['rgb']
            depth   = _zip['depth']
            ctt_map = _zip['ctt_map']
            mask    = _zip['mask']

            # preprocess
            rgb         = torch.tensor(rgb) # [H, W, 3]
            depth       = torch.tensor(depth)
            ctt_map     = torch.tensor(ctt_map)
            mask        = torch.tensor(mask) # [1, H, W]
            
            if (to_cover := depth.shape[0] == 1):
                depth = depth[0]
            if (to_cover := ctt_map.shape[0] == 3):
                ctt_map = ctt_map.permute(1, 2, 0) # [3, H, W] -> [H, W, 3]
            if (to_cover := mask.shape[0] == 1):
                mask = mask[0]

            if to_cover:
                os.makedirs(os.path.dirname(zip_save_path), exist_ok=True)
                np.savez_compressed(zip_save_path, rgb=rgb, depth=depth, ctt_map=ctt_map, mask=mask)



        # CttGraspNet.showContactMap_2d(ctt_map, rgb = rgb)
        # rgb: np.ndarray [H, W, 3]
        # depth: Tensor [1, H, W]
        # ctt_map: Tensor [3, H, W]
        # mask: Tensor [1, H, W]

        return rgb, depth, ctt_map, mask

def draw_rotated_boxes_on_image(boxes, rgb_image):
    """
    在背景图像上绘制旋转的矩形框。

    参数：
    boxes: 一个形状为 (N, 5) 的 numpy 数组，每一行包含：
        [center_x, center_y, width, height, angle]。
        - center_x, center_y: 矩形中心坐标（单位：像素）
        - width, height: 矩形的宽度和高度（单位：像素）
        - angle: 旋转角度（单位：弧度，顺时针旋转）
    rgb_image: 背景图像（形状为 (H, W, 3) 的 numpy 数组，RGB 图像）
    """
    from matplotlib import patches
    fig, ax = plt.subplots()

    # 显示背景图像
    ax.imshow(rgb_image)
    
    # 绘制每个旋转矩形
    for box in boxes:
        center_x, center_y, angle, width, height = box
        
        cxcxy = np.array([-width/2, -height/2, 1])[:, None] # [3, 1]
        R = np.array([  [np.cos(angle), -np.sin(angle), center_x],
                        [np.sin(angle), np.cos(angle), center_y], 
                        [0, 0, 1]])
        new_cxcxy = R @ cxcxy # [3, 1]

        # 创建一个旋转矩形对象，使用matplotlib的patches模块
        rect = patches.Rectangle(
            (new_cxcxy[0], new_cxcxy[1]),  # 矩形的左下角坐标
            width, height,  # 矩形的宽度和高度
            angle=np.degrees(angle),  # 将角度从弧度转换为度
            linewidth=1,
            edgecolor='r',  # 矩形边框颜色
            facecolor='none'  # 矩形填充颜色（无填充）
        )
        
        # 添加矩形到图形中
        ax.add_patch(rect)

    ax.set_aspect('equal', 'box')  # 保持坐标轴的比例
    plt.title('Rotated Bounding Boxes on Image')
    plt.show()

class CFDDataset(torch.utils.data.Dataset):
    def __init__(self, *datasets:CFDDataset_Grasp1B|CFDDataset_Jacquards, augment_args = None):
        self.datasets = datasets
        self.lengths = [len(dataset) for dataset in datasets]
        self.cum_lengths = np.cumsum(self.lengths)
        
        self.augment_args = augment_args
        
    def __len__(self):
        return sum([len(dataset) for dataset in self.datasets])

    @classmethod
    def augment(cls, rgb:Tensor, depth:Tensor,
                 mask:Tensor,
                 ctt_map:Tensor = None, 
                 intr:Tensor = None,
                 Ts_Cn_in_T:Tensor = None,
                 augment_args = None):
        """
        Args:
            rgb   (Tensor):         [H, W, 3] 
            depth (Tensor):         [H, W]
            # intr  (Tensor):       [3, 3]
            # Ts_Cn_in_T (Tensor):  [4, 4]
            ctt_map (Tensor):       [H, W, 3]
            mask (Tensor):          [H, W]
        """
        H, W = depth.shape[-2], depth.shape[-1]

        # 上下翻转(沿着x翻转)，改变y
        if np.random.rand() < augment_args["flip_rate"]:
            rgb        = torch.flip(rgb,   [0]) # [H, W, 3]
            depth      = torch.flip(depth, [0]) # [H, W]
            mask       = torch.flip(mask,  [0]) # [H, W]

            if intr is not None:
                intr[1, 2] = H - intr[1, 2] - 1
            if Ts_Cn_in_T is not None:
                Ts_Cn_in_T[:, 1] = -Ts_Cn_in_T[:, 1]

            if ctt_map is not None:
                ctt_map             = torch.flip(ctt_map, [0])
                ctt_map[...,1]      = - ctt_map[...,1]
        # 左右翻转(沿着y翻转)，改变x
        if np.random.rand() < augment_args["flip_rate"]:
            rgb        = torch.flip(rgb,   [1])
            depth      = torch.flip(depth, [1]) # [1, H, W]
            mask       = torch.flip(mask,  [1]) # [1, H, W]

            if intr is not None:
                intr[0, 2] = W - intr[0, 2] - 1
            if Ts_Cn_in_T is not None:
                Ts_Cn_in_T[:, 0] = -Ts_Cn_in_T[:, 0]

            if ctt_map is not None:
                ctt_map             = torch.flip(ctt_map, [1])
                ctt_map[...,1]      = np.pi - ctt_map[...,1]
        
        # 噪音
        depth_noise = (1-2*torch.rand(depth.shape, dtype=torch.float32)) * depth * augment_args["depth_noise_percentage"] # [H, W]
        depth       = depth + depth_noise # [H, W]
        rgb         = torch.clip(rgb + (1.0001-2*torch.rand(rgb.shape, dtype=torch.float32)) * augment_args["rgb_noise"], 0, 255)

        # 错位
        shift_x = np.random.randint(-8, 9)
        shift_y = np.random.randint(-8, 9)
        rgb     = torch.roll(rgb,   shifts=(shift_y, shift_x), dims=(0, 1))
        depth   = torch.roll(depth, shifts=(shift_y, shift_x), dims=(0, 1))
        mask    = torch.roll(mask, shifts=(shift_y, shift_x), dims=(0, 1))
        if ctt_map is not None:
            ctt_map = torch.roll(ctt_map, shifts=(shift_y, shift_x), dims=(0, 1))
        if intr is not None:
            intr[0, 2] += shift_x
            intr[1, 2] += shift_y

        results = [x for x in (rgb, depth, mask, ctt_map, intr, Ts_Cn_in_T)]

        return results

    def set_use_zip(self, use_zip:bool):
        for dataset in self.datasets:
            dataset.use_zip = use_zip

    def __getitem__(self, idx:int):
        dataset_i   = np.where(idx < self.cum_lengths)[0][0]
        sub_i       = idx - self.cum_lengths[dataset_i]
        
        rgb, depth, cttmap, mask = self.datasets[dataset_i][sub_i]
        
        if self.augment_args is not None:
            rgb, depth, mask, cttmap, intr, Ts_Cn_in_T = self.augment(rgb, depth, mask, cttmap, augment_args=self.augment_args)
        
        return rgb, depth, cttmap, mask

def collate_fn(batch):
    rgbs, depths, cttmaps, masks = zip(*batch)
    rgbs                            = [x.to(torch.uint8).numpy() for x in rgbs] # [B, H, W, 3]
    depths                          = torch.stack([depth for depth in depths], dim=0) # [B, H, W]
    ctt_maps                        = torch.stack([cttmap for cttmap in cttmaps], dim=0) # [B, H, W, 3]
    masks                           = torch.stack([mask for mask in masks], dim=0) # [B, H, W]
    
    depths      = standardize_map_shape(depths,   "BCS", B = depths.shape[0],   C=1) # [1, 1, H, W]
    ctt_maps    = standardize_map_shape(ctt_maps, "BCS", B = ctt_maps.shape[0], S=depths.shape[-2:]) # [1, 3, H, W]
    masks       = standardize_map_shape(masks,    "BCS", B = masks.shape[0],    C=1) # [1, 1, H, W]
    
    return rgbs, depths, ctt_maps, masks

# endregion

# region: Launcher
class CFD_Trainer(Trainer[CFD, CFDLoss, CFDDataset_Grasp1B]):
    def __init__(self, model, loss_module:LossManager[CFDLoss], train_dataset, val_dataset, config:TrainerConfig):
        super().__init__(model, train_dataset, val_dataset, loss_module, config)
        self.config:TrainerConfig = config
        self.collate_fn = collate_fn

    # def save_model_checkpoints(self, save_dir, timestamp):
    #     return super().save_model_checkpoints(save_dir, timestamp)
    #     torch.save(self.model.state_dict(), os.path.join(save_dir, timestamp + '_moco_localpoints.pth'))

    def run_model(self, datas: tuple[list[np.ndarray], Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]) -> Optional[Tensor]:
        # datas: [rgb, depth, Ts_Cn_in_T]
        rgbs = datas[0]
        depths, gt_ctt_maps, gt_masks = [d.cuda() for d in datas[1:]]

        ctt_pairs, last_feature, mask_results = self.model(rgbs, depths)

        loss = self.criterion(ctt_pairs, mask_results, gt_ctt_maps, gt_masks, BATCHSIZE = len(datas[0]))
        
        return loss
    
class CFD_Predictor(Predictor[CFD, CFDDataset_Grasp1B]):
    def __init__(self, model, config, dataset = None, log_dir=None):
        super().__init__(model, config, dataset, log_dir)

        self.config:TrainerConfig = config
        self.collate_fn = collate_fn
        self.plot_mode = False

        self._visualize_grasp_in_scene = False

        self.model.return_processed_rgbd = True

    def run_model(self, datas: tuple[list[np.ndarray], Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]) -> Optional[Tensor]:
        """
        Args:
            rgb (list[np.ndarray]): list[np.ndarray] B * [H, W, 3]
            depth (Tensor): [B, 1, H, W] or [B, 4, H, W]
            intr (Tensor):  [B, 3, 3]

        Returns:
            Optional[Tensor]: _description_
        """
        # datas: [rgb, depth, Ts_Cn_in_T]
        rgbs = datas[0]
        depths = datas[1].cuda()

        ctt_pairs, last_feature, mask, (new_rgb, new_depth) = self.model(rgbs, depths)

        upsampled_mask = F.interpolate(mask, scale_factor=8, mode="bilinear") # [B, 1, H, W]
        ctt_map = CFD.pred_ctt_pairs_quantify(ctt_pairs) # [B, 3, H//8, W//8]

        return ctt_map, upsampled_mask, ctt_pairs, mask, last_feature

# endregion

if __name__ == "__main__":
    
    # prezip_parallel()
    # anchor_arrow_cluster(36, r"cfg\anchor_arrow.npy")

    from LauncherTemplate import wait_until
    # wait_until("2024-12-1 19:00:00")
    mode = 'predict'
    camera = "realsense"
    weight_path = None
    # weight_path = r"weights\20250408124946_model.pth"
    # weight_path = r"weights\20250428092912_model.pth"
    # weight_path = r"weights\20250428200042_model.pth"

    # cross-domain
    # weight_path = r"weights\20250501214231_model.pth"
    # weight_path = r"weights\20250502082440_model.pth"
    # weight_path = r"weights\20250806121030_model_cfd.pth"
    # weight_path = r"weights\20250823223450_model_cfd.pth"

    weight_path = r"weights\20250824171328_model.pth"


    config = load_yaml(r"cfg\config.yaml")
    config["CPDN_with_offset"] = False # !!!!!!!!!!!!!!!!!
    train_cfg = load_yaml(r"cfg\trainer_config.yaml")
    train_cfg["batch_size"] = 32
    train_cfg["num_workers"] = 4
    train_cfg["saving_period"] = 1
    train_cfg["train_flow"][0]["lr"] = 2e-5
    train_cfg["train_flow"][5]["lr"] = 2e-5
    train_cfg["train_flow"][30]["lr"] = 2e-5
    cfd_net = CFD(config).cuda()
    cfd_loss:LossManager[CFDLoss] = LossManager(CFDLoss(config))
    
    if weight_path is not None:
        weights_data = torch.load(weight_path)
        # if list(weights_data.keys())[0].startswith("duad"):
        #     new_weights_data = {}
        #     for key, value in weights_data.items():
        #         new_weights_data[key[5:]] = value
        #     weights_data = new_weights_data
        cfd_net.load_state_dict(weights_data, strict=False)

    if mode == 'train':
        train_cfg["batch_size"] = 32
        train_cfg["num_workers"] = 4
        # train_dataset   = CFDDataset_Grasp1B(train_cfg["dataset_path"]["Grasp1B"], np.linspace(0,   100, 100, endpoint=False, dtype=np.int32).tolist(), camera, augment_args=train_cfg["augment"])
        # val_dataset     = CFDDataset_Grasp1B(train_cfg["dataset_path"]["Grasp1B"], np.linspace(160, 190, 30,  endpoint=False, dtype=np.int32).tolist(), camera)
        cfd_realsense_train_dataset = CFDDataset_Grasp1B(train_cfg["dataset_path"]["Grasp1B"], np.linspace(0,   100, 100, endpoint=False, dtype=np.int32).tolist(), "realsense")
        cfd_realsense_val_dataset   = CFDDataset_Grasp1B(train_cfg["dataset_path"]["Grasp1B"], np.linspace(100, 130, 30,  endpoint=False, dtype=np.int32).tolist(), "realsense")
        cfd_realsense_train_dataset.use_zip = True
        cfd_realsense_val_dataset.use_zip   = True
        train_dataset   = CFDDataset(cfd_realsense_train_dataset, augment_args=train_cfg["augment"])
        val_dataset     = CFDDataset(cfd_realsense_val_dataset)
        trainer               = CFD_Trainer(cfd_net, cfd_loss, train_dataset, val_dataset, train_cfg)
        trainer.train()
    elif mode == 'train_c':
        train_cfg["batch_size"] = 32
        train_cfg["num_workers"] = 4

        cfd_realsense_train_dataset = CFDDataset_Grasp1B(train_cfg["dataset_path"]["Grasp1B"], np.linspace(0,   100, 100, endpoint=False, dtype=np.int32).tolist(), "realsense")
        cfd_realsense_val_dataset   = CFDDataset_Grasp1B(train_cfg["dataset_path"]["Grasp1B"], np.linspace(100, 130, 30,  endpoint=False, dtype=np.int32).tolist(), "realsense")
        cfd_kinect_train_dataset    = CFDDataset_Grasp1B(train_cfg["dataset_path"]["Grasp1B"], np.linspace(0,   100, 100, endpoint=False, dtype=np.int32).tolist(),  "kinect")
        cfd_kinect_val_dataset      = CFDDataset_Grasp1B(train_cfg["dataset_path"]["Grasp1B"], np.linspace(100, 130, 30,  endpoint=False, dtype=np.int32).tolist(), "kinect")
        cfd_realsense_train_dataset.c = 1
        cfd_realsense_val_dataset.c   = 2
        cfd_kinect_train_dataset.c    = 1
        cfd_kinect_val_dataset.c      = 2
        jcd_train_dataset           = CFDDataset_Jacquards(r"G:\datasets\jacquardv2")
        
        train_dataset   = CFDDataset(cfd_realsense_train_dataset, cfd_kinect_train_dataset, jcd_train_dataset, augment_args=train_cfg["augment"])
        val_dataset     = CFDDataset(cfd_realsense_val_dataset, cfd_kinect_val_dataset)
        # train_dataset.c = 1
        # val_dataset.c   = 2
        # train_dataset.use_zip = True
        # val_dataset.use_zip = True
        # train_dataset._data_idx_list = [9954]
        trainer         = CFD_Trainer(cfd_net, cfd_loss, train_dataset, val_dataset, train_cfg)
        trainer.train()
    elif mode == 'val':
        train_dataset   = CFDDataset_Grasp1B(train_cfg["dataset_path"]["Grasp1B"], np.linspace(0,   100, 100, endpoint=False, dtype=np.int32).tolist(), camera, augment_args=train_cfg["augment"])
        val_dataset     = CFDDataset_Grasp1B(train_cfg["dataset_path"]["Grasp1B"], np.linspace(100, 130, 30,  endpoint=False, dtype=np.int32).tolist(), camera)
        train_dataset.use_zip = True
        val_dataset.use_zip   = True
        trainer               = CFD_Trainer(cfd_net, cfd_loss, train_dataset, val_dataset, train_cfg)
        trainer.logger.set_logger_on(False)
        trainer.val()
    elif mode == 'test':        
        # train_dataset   = DUADDataset(train_cfg["dataset_path"]["Grasp1B"], np.linspace(0,   100, 100, endpoint=False, dtype=np.int32).tolist(), camera)
        # val_dataset     = DUADDataset(train_cfg["dataset_path"]["Grasp1B"], np.linspace(100, 130, 30, endpoint=False, dtype=np.int32).tolist(), camera)
        train_dataset   = CFDDataset_Grasp1B(train_cfg["dataset_path"]["Grasp1B"], np.linspace(0,   100, 2, endpoint=False, dtype=np.int32).tolist(), camera, augment_args=train_cfg["augment"])
        val_dataset     = CFDDataset_Grasp1B(train_cfg["dataset_path"]["Grasp1B"], np.linspace(100, 130, 2, endpoint=False, dtype=np.int32).tolist(), camera)

        train_dataset.use_zip = True
        val_dataset.use_zip = True
        trainer         = CFD_Trainer(cfd_net, cfd_loss, train_dataset, val_dataset, train_cfg)
        trainer.train()
    elif mode == 'flow_test':
        train_cfg["num_workers"] = 0
        train_cfg["shuffle_training"] = True
        train_cfg["batch_size"] = 8
        cfd_realsense_train_dataset = CFDDataset_Grasp1B(train_cfg["dataset_path"]["Grasp1B"], np.linspace(0,   100, 100, endpoint=False, dtype=np.int32).tolist(), "realsense")
        cfd_realsense_val_dataset   = CFDDataset_Grasp1B(train_cfg["dataset_path"]["Grasp1B"], np.linspace(100, 130, 30,  endpoint=False, dtype=np.int32).tolist(), "realsense")
        cfd_kinect_train_dataset    = CFDDataset_Grasp1B(train_cfg["dataset_path"]["Grasp1B"], np.linspace(0,   100, 100, endpoint=False, dtype=np.int32).tolist(),  "kinect")
        cfd_kinect_val_dataset      = CFDDataset_Grasp1B(train_cfg["dataset_path"]["Grasp1B"], np.linspace(100, 130, 30,  endpoint=False, dtype=np.int32).tolist(), "kinect")
        jcd_train_dataset           = CFDDataset_Jacquards(r"G:\datasets\jacquardv2")
        
        # train_dataset   = CFDDataset(cfd_realsense_train_dataset, cfd_kinect_train_dataset, jcd_train_dataset, augment_args=train_cfg["augment"])
        train_dataset   = CFDDataset(jcd_train_dataset, augment_args=train_cfg["augment"])
        val_dataset     = CFDDataset(cfd_realsense_val_dataset, cfd_kinect_val_dataset)
        # train_dataset.c = 1
        # val_dataset.c   = 2
        train_dataset.set_use_zip(False)
        val_dataset.set_use_zip(False)
        # train_dataset._data_idx_list = [9954]
        trainer         = CFD_Trainer(cfd_net, cfd_loss, train_dataset, val_dataset, train_cfg)
        trainer.logger.set_logger_on(False)
        trainer.train()
    elif mode == "pre_zip":
        train_cfg["num_workers"] = 4
        train_cfg["shuffle_training"] = False
        train_cfg["batch_size"] = 1
        cfd_realsense_train_dataset = CFDDataset_Grasp1B(train_cfg["dataset_path"]["Grasp1B"], np.linspace(0,   100, 100, endpoint=False, dtype=np.int32).tolist(), "realsense")
        cfd_realsense_val_dataset   = CFDDataset_Grasp1B(train_cfg["dataset_path"]["Grasp1B"], np.linspace(100, 130, 30,  endpoint=False, dtype=np.int32).tolist(), "realsense")
        cfd_kinect_train_dataset    = CFDDataset_Grasp1B(train_cfg["dataset_path"]["Grasp1B"], np.linspace(0,   100, 100, endpoint=False, dtype=np.int32).tolist(),  "kinect")
        cfd_kinect_val_dataset      = CFDDataset_Grasp1B(train_cfg["dataset_path"]["Grasp1B"], np.linspace(100, 130, 30,  endpoint=False, dtype=np.int32).tolist(), "kinect")
        jcd_train_dataset           = CFDDataset_Jacquards(r"G:\datasets\jacquardv2")
        
        train_dataset   = CFDDataset(jcd_train_dataset, augment_args=train_cfg["augment"])
        val_dataset     = CFDDataset(cfd_realsense_val_dataset, cfd_kinect_val_dataset)
        # train_dataset.c = 1
        # val_dataset.c   = 2
        # train_dataset._data_idx_list = [9954]
        trainer         = CFD_Trainer(cfd_net, cfd_loss, train_dataset, val_dataset, train_cfg)
        trainer.logger.set_logger_on(False)
        trainer.train(without_model=True)
    elif mode == "val_test":
        train_cfg["num_workers"] = 0
        train_cfg["shuffle_training"] = True
        train_dataset   = CFDDataset_Grasp1B(train_cfg["dataset_path"]["Grasp1B"], np.linspace(100, 130, 30, endpoint=False, dtype=np.int32).tolist(), camera, augment_args=train_cfg["augment"])
        val_dataset     = CFDDataset_Grasp1B(train_cfg["dataset_path"]["Grasp1B"], np.linspace(100, 190, 90, endpoint=False, dtype=np.int32).tolist(), camera)
        # train_dataset.c = 1
        # val_dataset.c   = 2
        train_dataset.use_zip = True
        val_dataset.use_zip = True
        trainer         = CFD_Trainer(cfd_net, cfd_loss, train_dataset, val_dataset, train_cfg)
        trainer.logger.set_logger_on(False)
        trainer.val()
    elif mode == 'predict':
        train_cfg["batch_size"] = 1
        train_cfg["num_workers"] = 0
        cfd_realsense_val_dataset   = CFDDataset_Grasp1B(train_cfg["dataset_path"]["Grasp1B"], np.linspace(100, 130, 30,  endpoint=False, dtype=np.int32).tolist(), "realsense")
        cfd_realsense_val_dataset.use_zip   = True
        cfd_realsense_val_dataset._data_idx_list = [0 + 256 * x for x in range(0, 190)]
        val_dataset     = CFDDataset(cfd_realsense_val_dataset)
        predictor               = CFD_Predictor(cfd_net, train_cfg, val_dataset)
        predictor.predict_all()

    elif mode == 'predict_one':
        pred_cfg = load_yaml(r"cfg\trainer_config.yaml")

        rgb = cv2.imread(r"G:\datasets\ycbv_test_all\test\000048\rgb\000600.png")
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (640, 480), interpolation=cv2.INTER_LINEAR)
        x = (480 - 384) // 2
        rgb = rgb[x:x+384, :, :]
        depth = cv2.imread(r"G:\datasets\ycbv_test_all\test\000048\depth\000600.png", cv2.IMREAD_UNCHANGED)
        depth = cv2.resize(depth, (640, 480), interpolation=cv2.INTER_NEAREST)
        depth = depth[x:x+384, :]
        depth = torch.tensor(depth).unsqueeze(0).float() * 0.001 # [1, H, W]
        
        rgbs = [rgb]
        depths = [depth]
        depths = torch.stack(depths, dim=0) # [B, 1, H, W]

        pred_cfg["num_workers"] = 0
        predictor = CFD_Predictor(cfd_net, pred_cfg)
        ctt_pairs, last_feature, mask_results = predictor.predict_one([rgbs, depths])

        mask = mask_results[0] # [B, 1, H, W]
        ctt_map = CFD.pred_ctt_pairs_quantify(ctt_pairs * (mask_results>0.5), conf_threshold=0.5) # [B, 3, H, W]
        # CttGraspNet.showContactMap_2d(ctt_map[0], rgb=(mask_results>0.7).detach().cpu().numpy()[0,0])
        CttGraspNet.showContactMap_2d(ctt_map[0], rgb=rgb, sample_num=1000)
        print("ctt_map.shape", ctt_map.shape)

    elif mode.startswith('predict_and_eval'):
        pred_cfg = load_yaml(r"cfg\trainer_config_pred.yaml")
        pred_cfg["num_workers"] = 4

        val_dataset     = CFDDataset_Grasp1B(pred_cfg["dataset_path"], np.linspace(100, 130, 30, endpoint=False, dtype=np.int32).tolist(), camera)
        val_dataset.use_zip = True
        predictor = LPC_Predictor(cfd_net, pred_cfg, val_dataset, output_dir=pred_output_dir)
        predictor.predict_all()

        raise RuntimeError("predict_and_eval mode was removed with the standalone eval.py workflow.")

        