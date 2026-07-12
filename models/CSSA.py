### CSSA: contact space seimantics Aggregation 

import torch
import torch.nn.functional as F
import torch.nn as nn
from torch import Tensor
import warnings
import types
from torch.nn.modules.module import _EXTRA_STATE_KEY_SUFFIX

from torch.nn import Module

from collections import OrderedDict, namedtuple
import itertools
import functools

import torch
from torch._prims_common import DeviceLikeType
import torch.utils.hooks as hooks

from torch import Tensor, device, dtype
from typing import Union, Tuple, Any, Callable, Iterator, Set, Optional, overload, TypeVar, Mapping, Dict, List
from typing_extensions import Self
from torch.utils._python_dispatch import is_traceable_wrapper_subclass


import numpy as np
import pytorch3d
from pytorch3d.ops import knn_points, knn_gather, ball_query
from typing_extensions import deprecated
from tqdm import tqdm
import os
from typing import Iterable, Optional, Generic, TypeVar, Union, List, Tuple, Optional, Literal, Any, TypedDict
import time
from matplotlib import pyplot as plt    
import open3d as o3d
from scipy.spatial.transform import Rotation as R
from functools import partial
from pytorch3d.ops import sample_farthest_points, ball_query


from LauncherTemplate import Trainer, TrainFlow, TrainFlowKW, TrainerConfig, LossManager, load_yaml
from LauncherTemplate import Predictor

import abc
import cv2
from ruamel.yaml import YAML
import json
import pickle
import shutil

from DatasetTemplate import JsonIO

try:
    from utils import CombinedTensor, CombinedArrayLike, depth_to_pcd_map, depth_to_normal_map, point_cloud_to_depth_map, project_point_cloud, \
    batch_mask_slice, batch_mask_slice_max_seq_zero, stack_unequal_length, generate_length_mask, concat_stacked_unequal_length, resort_sorted_arg_in_group, first_in_group, sum_in_group, torch_dilate, \
        visualize_arrows, visualize_points, visualize_3dbbox_frame, visualize_points_by_sphere, standardize_map_shape, cvt_map_shape, generate_length_mask,\
        _CudaSectionTimer
    from contact_grasp import ContactGraspGroup, ContactGrasp, CttGraspNet, get_attr_contact_grasp, get_attr_grasp_group,\
        GRASP_HEIGHT, MAX_GRIPPER_ROLL, GraspGroup, _ArrayLike_distinguish, _norm_factory, \
        transform_points, calc_contact_family_width, build_contact_grasp_from_cttpoints, gen_discretized_gripper, convert_cttgg_to_gg, visualize_contact_family
    from UNet3D import UNet3D, Conv3D_Block
    from data_utils import _Grasp1B_BaseDataset
    from CFD import CFDDataset, CFDDataset_Grasp1B
    from pointnet_utils import PointNetEncoder

except ImportError:
    from models.utils import CombinedTensor, CombinedArrayLike, depth_to_pcd_map, depth_to_normal_map, point_cloud_to_depth_map, project_point_cloud, \
    batch_mask_slice, batch_mask_slice_max_seq_zero, stack_unequal_length, generate_length_mask,concat_stacked_unequal_length, resort_sorted_arg_in_group, first_in_group, sum_in_group, torch_dilate, \
        visualize_arrows, visualize_points, visualize_3dbbox_frame, visualize_points_by_sphere, standardize_map_shape, cvt_map_shape, generate_length_mask,\
        _CudaSectionTimer
    from models.contact_grasp import ContactGraspGroup, ContactGrasp, CttGraspNet, get_attr_contact_grasp, get_attr_grasp_group,\
        GRASP_HEIGHT, MAX_GRIPPER_ROLL, GraspGroup, _ArrayLike_distinguish, _norm_factory, \
        transform_points, calc_contact_family_width, build_contact_grasp_from_cttpoints, gen_discretized_gripper, convert_cttgg_to_gg, visualize_contact_family
    from models.UNet3D import UNet3D, Conv3D_Block
    from models.data_utils import _Grasp1B_BaseDataset
    from models.CFD import CFDDataset, CFDDataset_Grasp1B
    from models.pointnet_utils import PointNetEncoder

ArrayLike = TypeVar("ArrayLike", np.ndarray, Tensor)

def _shape_align(array_1: ArrayLike, array_2: ArrayLike, D_shape_length: int = 1) -> tuple[ArrayLike, ArrayLike]:
    """
    Make the shape of two ArrayLike objects the same by broadcasting.

    Args:
        array_1 (ArrayLike): [..., *D_shape] or [*D_shape].
        array_2 (ArrayLike): [..., *D_shape] or [*D_shape].
        D_shape_length (int): The length of the *D_shape dimension. Defaults to 1.

    Returns:
        Tuple[ArrayLike, ArrayLike]: Two arrays with shapes aligned to [..., *D_shape].
    """
    assert type(array_1) == type(array_2), "The two arrays should be of the same type."
    _module = torch if _ArrayLike_distinguish(array_1) == "torch" else np
    _broadcast = torch.broadcast_tensors if _module == torch else np.broadcast_arrays

    if array_1.ndim == D_shape_length and array_2.ndim == D_shape_length:
        pass
    else:
        if array_1.ndim == D_shape_length and array_2.ndim > D_shape_length:
            array_1 = array_1.reshape(*[1 for _ in range(array_2.ndim - D_shape_length)], *array_1.shape)
        elif array_2.ndim == D_shape_length and array_1.ndim > D_shape_length:
            array_2 = array_2.reshape(*[1 for _ in range(array_1.ndim - D_shape_length)], *array_2.shape)
        elif array_1.shape == array_2.shape:
            pass
        else:
            raise ValueError("Invalid input shapes :{} and {}".format(array_1.shape, array_2.shape))
        array_1, array_2 = _broadcast(array_1, array_2)
    return array_1, array_2

def chart_distance(domain1:ArrayLike, domain2:ArrayLike) -> ArrayLike:
    """calculate the distance between two contact grasps. 
    The distance is defined as the smaller sum of the distances between the contact points.

    Args:
        ctt1 (ArrayLike): [..., 11] or [11] / [..., 6] or [6] / [..., 2, 3] or [2, 3]
        ctt2 (ArrayLike): [..., 11] or [11] / [..., 6] or [6] / [..., 2, 3] or [2, 3]

    Returns:
        ArrayLike: [] or [...]
    """
    def calc_nearer_distance(ctt1_points:ArrayLike, ctt2_points:ArrayLike):
        """
        Args:
            ctt1_points (ArrayLike): [..., 2, 3]
            ctt2_points (ArrayLike): [..., 2, 3]
        """
        dist1 = _sum(_norm(ctt1_points - ctt2_points, dim=-1), -1) # [...]
        dist2 = _sum(_norm(ctt1_points - ctt2_points[..., [1, 0], :], dim=-1), -1) # [...]
        dist = _stack([dist1, dist2], -1) # [..., 2]
        if _module == torch:
            dist = torch.min(dist, -1).values
        else:
            dist = np.min(dist, -1)
        return dist
    
    _module = torch if _ArrayLike_distinguish(domain1) == "torch" else np
    _norm = _norm_factory(_module)
    _sum  = torch.sum if _module == torch else np.sum
    _stack = torch.stack if _module == torch else np.stack

    if domain1.shape[-1] == 11:
        domain1, domain2 = _shape_align(domain1, domain2)  # [..., 11]
        points_1 = get_attr_contact_grasp(domain1, 'contact_points') # [2, 3] or [..., 2, 3]
        points_2 = get_attr_contact_grasp(domain2, 'contact_points') # [2, 3] or [..., 2, 3]
    elif domain1.shape[-1] == 6:
        domain1, domain2 = _shape_align(domain1, domain2)  # [..., 11]
        points_1 = domain1.reshape(*domain1.shape[:-1], 2, 3) # [..., 2, 3]
        points_2 = domain2.reshape(*domain2.shape[:-1], 2, 3) # [..., 2, 3]
    elif domain1.shape[-2:] == (2, 3):
        domain1, domain2 = _shape_align(domain1, domain2, 2)  # [..., 2, 3]
        points_1, points_2 = domain1, domain2
    else:
        raise ValueError("Invalid input shapes :{} and {}".format(domain1.shape, domain2.shape))
    
    dist = calc_nearer_distance(points_1, points_2) # [] or [...]
    return dist

def quatify_normal(normals:Tensor, grid_size = 3) -> ArrayLike:
    """voxelizes the normal direction

    Args:
        normals (Tensor): [..., 3]
        grid_size (int, optional): grid_size. Defaults to 3.

    Returns:
        quatified_normals (Tensor): [..., 3]
    """
    # quatify the normal direction
    grid_size = int(grid_size)
    assert grid_size % 2 == 1, "The grid size should be an odd number."
    offset = grid_size // 2

    preshape_dim = normals.dim() - 1

    grid_normals:Tensor = torch.stack(torch.meshgrid(
        torch.arange(-offset, offset + 1, device=normals.device),
        torch.arange(-offset, offset + 1, device=normals.device),
        torch.arange(-offset, offset + 1, device=normals.device)
    ), dim=-1).reshape(-1, 3).float()  # [grid_size**3, 3]
    grid_normals_normed = grid_normals / torch.norm(grid_normals, dim=-1, keepdim=True)  # [grid_size**3 - 1, 3]
    _valid = ~grid_normals_normed.isnan().any(-1)
    grid_normals_normed = grid_normals_normed[_valid]
    grid_normals        = grid_normals[_valid]

    grid_normals_normed = grid_normals_normed.reshape([ *[1 for _ in range(preshape_dim)], grid_size**3 - 1, 3]) # [..., grid_size**3 - 1, 3]
    grid_normals        = grid_normals.reshape([ *[1 for _ in range(preshape_dim)], grid_size**3 - 1, 3]) # [..., grid_size**3 - 1, 3]
    normals = normals.unsqueeze(-2) # [..., 1, 3]
    normals, grid_normals_normed = torch.broadcast_tensors(normals, grid_normals_normed) # [..., grid_size**3 - 1, 3]
    _, grid_normals              = torch.broadcast_tensors(normals, grid_normals) # [..., grid_size**3 - 1, 3]
    _prod = torch.sum(normals * grid_normals_normed, -1) # [..., grid_size**3 - 1]
    maxarg = torch.argmax(_prod, -1) # [...]
    maxarg = maxarg.unsqueeze(-1).unsqueeze(-1).expand(*[-1 for _ in range(preshape_dim)], -1, 3) # [..., 1, 3]

    quatified_normals = grid_normals.gather(-2, maxarg).squeeze(-2).to(torch.int32) # [B, X*Y*Z, 3]

    return quatified_normals

def build_volume(points:Tensor, valid_length:Tensor, 
              voxel_size:int, 
              origin:Tensor,
              xyzrange:Iterable[float],
              normal:Optional[Tensor] = None,
              color:Optional[Tensor] = None,
              feature:Optional[Tensor] = None,
              feature_expand_mode:Literal["nearest", "mean"] = "mean",
              ):
    """_summary_

    Args:
        points (Tensor): [B, N, 3]
        valid_length (Tensor): [B]
        volume_size (int): the size of the voxel grid
        origin (Tensor): [B, 1, (xmin, ymin, zmin)]
        xyzrange (Tensor): (xrange, yrange, zrange)
        normal (Optional[Tensor], optional): [B, N, 3]. Defaults to None.
        color (Optional[Tensor], optional): [B, N, 3]. Defaults to None.
        feature (Optional[Tensor], optional): [B, N, D]. Defaults to None.
        feature_expand_mode (Literal["nearest", "mean"], optional): Defaults to "nearest".
    """
    Knn = 5
    assert points.dim() == 3 and points.size(-1) == 3, "points should be in shape [B, N, 3]"

    device = points.device
    B = points.size(0)
    N = points.size(1)
    xmin, ymin, zmin = origin.split(1, dim=-1) # [B, 1]
    xsteps = torch.linspace(0, xyzrange[0], int(torch.round(xyzrange[0] / voxel_size)) + 1, device=device) # [X]
    ysteps = torch.linspace(0, xyzrange[1], int(torch.round(xyzrange[1] / voxel_size)) + 1, device=device) # [Y]
    zsteps = torch.linspace(0, xyzrange[2], int(torch.round(xyzrange[2] / voxel_size)) + 1, device=device) # [Z]
    X, Y, Z = xsteps.size(0), ysteps.size(0), zsteps.size(0)

    grid_x, grid_y, grid_z = torch.meshgrid(xsteps, ysteps, zsteps) # [X, Y, Z]
    grid = torch.stack([grid_x, grid_y, grid_z], dim=-1).view(-1, 3) # [X*Y*Z, 3]
    grid = grid.unsqueeze(0) + origin # [B, X*Y*Z, 3]

    dist, idx, nn = knn_points(grid, points, K=Knn, return_nn=True, lengths2=valid_length) # [B, X*Y*Z, Knn], [B, X*Y*Z, Knn], [B, X*Y*Z, Knn, 3]
    # dist is squared distance, need to be sqrt
    dist = torch.mean(torch.sqrt(dist), -1) # [B, X*Y*Z]

    offset = nn - grid[..., None, :] # [B, X*Y*Z, Knn, 3]

    dist    = dist.view(B, X, Y, Z)
    grid    = grid.view(B, X, Y, Z, 3)
    offset  = offset.view(B, X, Y, Z, Knn, 3)

    if normal is not None:
        assert normal.dim() == 3 and normal.size(-1) == 3, "normals should be in shape [B, N, 3]"
        normal = knn_gather(normal, idx) # [B, X*Y*Z, Knn, 3]
        normal = normal.view(B, X, Y, Z, Knn, 3) # [B, X, Y, Z, Knn, 3]

        prod = - torch.sign(torch.sum(normal * offset, dim=(-2, -1))) # [B, X, Y, Z]
        normal = torch.mean(normal, dim=-2) # [B, X, Y, Z, 3]
        dist = dist * prod
    offset = torch.mean(offset, dim=-2) # [B, X, Y, Z, 3]

    if color is not None:
        assert color.dim() == 3 and color.size(-1) == 3, "color should be in shape [B, N, 3]"
        color = knn_gather(color, idx) # [B, X*Y*Z, Knn, 3]
        color = torch.mean(color, dim=-2) # [B, X*Y*Z, 3]
        color = color.view(B, X, Y, Z, 3)

    # density
    # density = torch.zeros_like(dist) # [B*K, X, Y, Z]
    # _voxel_size = grid[0, 1, 0, 0, 0] - grid[0, 0, 0, 0, 0]
    # volume_coord = ((points + _voxel_size/2 - origin) / _voxel_size).to(torch.int32) # [B, N, 3]
    # volume_coord = volume_coord.reshape(-1, 3) # [B*N, 3]
    # Bi = torch.arange(points.shape[0], device=device).repeat_interleave(points.shape[1]) # [B*N]
    # volume_ind = torch.concatenate([Bi[:, None], volume_coord], dim=-1) # [B*N, 4]
    # valid_voxel_mask =    generate_length_mask(valid_length, points.shape[1]).flatten() # [B*N]
    # valid_voxel_mask &=   torch.all(torch.stack([volume_ind[:, 1] >= 0, volume_ind[:, 1] < X, volume_ind[:, 2] >= 0, volume_ind[:, 2] < Y, volume_ind[:, 3] >= 0, volume_ind[:, 3] < Z]), dim=0)

    # uniqued, count = torch.unique(volume_ind[valid_voxel_mask], dim=0, return_counts=True) # [?, 4], [?]
    # _valid = torch.all(torch.stack([uniqued[:, 1] >= 0, uniqued[:, 1] < X, uniqued[:, 2] >= 0, uniqued[:, 2] < Y, uniqued[:, 3] >= 0, uniqued[:, 3] < Z]), dim=0) # [?, 4]
    # uniqued = uniqued[_valid]
    # count = count[_valid].float()
    # density[uniqued[:, 0], uniqued[:, 1], uniqued[:, 2], uniqued[:, 3]] = count # [B*K, X, Y, Z]
    # voxel size（注意：你这里 volume_size 实际上是 voxel_size，名字容易误导）
    
    _voxel_size = grid[0, 1, 0, 0, 0] - grid[0, 0, 0, 0, 0]
    voxel = _voxel_size  # 标量或 [3]

    coord = ((points + voxel/2 - origin) / voxel).to(torch.int64)  # [B,N,3]
    mask  = generate_length_mask(valid_length, N)                  # [B,N]
    mask &= (
        (coord[..., 0] >= 0) & (coord[..., 0] < X) &
        (coord[..., 1] >= 0) & (coord[..., 1] < Y) &
        (coord[..., 2] >= 0) & (coord[..., 2] < Z)
    )

    # linear idx in [0, B*X*Y*Z)
    lin = (torch.arange(B, device=device)[:,None] * (X*Y*Z)
        + coord[...,0] * (Y*Z)
        + coord[...,1] * Z
        + coord[...,2])                                         # [B,N]

    lin = lin[mask]                                                # [?]
    counts = torch.bincount(lin, minlength=B*X*Y*Z).float()
    density = counts.view(B, X, Y, Z)


    if feature is not None:
        assert feature.ndim == 3 and feature.shape[:2] == points.shape[:2], "feature should be in shape [B, N, D]"
        if feature_expand_mode == "nearest":
            feature_volume = knn_gather(feature, idx) # [B, X*Y*Z, D]
            feature_volume = torch.mean(feature_volume, dim=-2) # [B, X*Y*Z, D]
            feature_volume = feature_volume.view(B, X, Y, Z, feature.size(-1))
        elif feature_expand_mode == "mean":
            D = feature.size(-1)
            feat_sum = torch.zeros((B*X*Y*Z, D), device=device, dtype=feature.dtype)
            feat_cnt = torch.zeros((B*X*Y*Z,),  device=device, dtype=torch.float32)

            lin2 = lin  # 上面算出来的线性 idx，[?]
            f    = feature[mask]  # [? ,D]

            feat_sum.index_add_(0, lin2, f)
            feat_cnt.index_add_(0, lin2, torch.ones_like(lin2, dtype=torch.float32))

            feat_mean = feat_sum / feat_cnt.clamp_min(1.0).unsqueeze(-1)
            feature_volume = feat_mean.view(B, X, Y, Z, D)


            # feature_volume      = torch.zeros((B, X, Y, Z, feature.size(-1)), device=device) # [B, X, Y, Z, D]
            # valid_feature       = feature.reshape(B*N, feature.size(-1))[valid_voxel_mask] # [?, D]
            # serial_volume_ind   = (volume_ind[valid_voxel_mask] * torch.tensor([X*Y*Z, Y*Z, Z, 1], device=volume_ind.device)[None, :]).sum(dim=-1) # [?]
            # _argsort = torch.argsort(serial_volume_ind, dim=0) # [B*N]
            # serial_volume_ind   = serial_volume_ind[_argsort] # [B*N]
            # valid_feature       = valid_feature[_argsort] # [B*N, D]
            # feature_sum, g_serial_volume_inds, counts = sum_in_group(serial_volume_ind, valid_feature) # [GN, D]
            # mean_feature        = feature_sum / counts.unsqueeze(-1) # [GN, D]

            # feature_volume      = torch.zeros((B, X, Y, Z, feature.size(-1)), device=device) # [B, X, Y, Z, D]
            # valid_feature       = feature.reshape(B*N, feature.size(-1))[valid_voxel_mask] # [?, D]
            # serial_volume_ind   = (volume_ind[valid_voxel_mask] * torch.tensor([X*Y*Z, Y*Z, Z, 1], device=volume_ind.device)[None, :]).sum(dim=-1) # [?]
            # _argsort = torch.argsort(serial_volume_ind, dim=0) # [B*N]
            # sorted_valid_feature        = valid_feature[_argsort] 
            # sorted_serial_volume_ind    = serial_volume_ind[_argsort]
            # _, g_serial_volume_inds, g_counts   = first_in_group(sorted_serial_volume_ind, return_counts=True, return_group_ids=True) # [GN]

            # _stacked_feature, _padding          = stack_unequal_length(sorted_valid_feature, number="max", counts=g_counts) # [GN, max_length, D], [GN, max_length]
            # mean_feature                        = torch.sum(_stacked_feature, dim=1) / g_counts.unsqueeze(-1) # [GN, D]

            # g_volume_ind = torch.stack([g_serial_volume_inds//(X*Y*Z), g_serial_volume_inds//(Y*Z)%X, g_serial_volume_inds//(Z)%Y, g_serial_volume_inds%Z], dim=-1) # [GN, 4]
            # feature_volume[g_volume_ind[:, 0], g_volume_ind[:, 1], g_volume_ind[:, 2], g_volume_ind[:, 3]] = mean_feature # [B, X, Y, Z, D]
        else:
            raise ValueError("Invalid feature_expand_mode: {}".format(feature_expand_mode))
    else:
        feature_volume = None

    return_values = [dist, grid, normal, color, offset, density, feature_volume]

    return return_values, idx

def line_bbox_intersection(line:Tensor, volume_bbox_3d:Tensor):
    """
    计算一组直线与3D包围盒的交点。
    
    Args:
        line (Tensor): [..., N, 6]        直线的起点和终点 [..., (x0, y0, z0, x1, y1, z1)]
        volume_bbox_3d(Tensor): [..., 6]  3D包围盒的最小坐标  [..., (x_min, y_min, z_min, x_max, y_max, z_max)]
    
    Returns:
        intersections (Tensor): (B, K, 2, 3) 每条直线与包围盒的两个交点
        valid_mask (Tensor): (B, K, 2) 交点是否有效的掩码
    """
    DEVICE = line.device    
    N, _ = line.shape[-2:]
    SHAPE = line.shape[:-2] # ...

    line = torch.reshape(line, (-1, N, 6)) # [?, N, 6]
    volume_bbox_3d = torch.reshape(volume_bbox_3d, (-1, 6)) # [?, 6]
    
    # 解析直线参数
    # p0 = line[..., :3]  # 直线起点 (B, K, 3)
    # d = line[..., 3:]   # 直线方向 (B, K, 3)

    line_start = line[:, :, None, :3].tile(1, 1, 6, 1) # [?, N, 6, 3]
    line_end   = line[:, :, None, 3:].tile(1, 1, 6, 1) # [?, N, 6, 3]
    line_direc = line_end - line_start # [B, N, 6, 3]

    faces = volume_bbox_3d[:, None, :].tile(1, N, 1) # [B, N, 6]
    _mask = torch.concatenate([torch.eye(3), torch.eye(3)], dim=0).to(line.device)[None, None, ...] # [1, 1, 6, 3]
    t = (faces - torch.sum(line_start * _mask, dim=-1)) / torch.sum(line_direc* _mask, dim=-1) # [?, N, 6]
    # avoid coincident intersections
    coincident_mask = torch.diff(t, dim=-1, append=torch.zeros((*t.shape[:-1], 1), device=DEVICE)) == 0 # [?, N, 6]
    t[coincident_mask] += 1e10
    
    intersections = line_start + line_direc * t[..., None] # [?, N, 6, 3]

    _inrange =  torch.all((intersections > volume_bbox_3d[:, None, None, :3] - 1e-6), dim=-1) &\
                torch.all((intersections < volume_bbox_3d[:, None, None, 3:] + 1e-6), dim=-1) # [?, N, 6] the intersection should locate in the range of the volume

    # get in range results
    _ct = CombinedTensor(shape=intersections.shape[:-1], intersections = intersections, t = t) # [?, N, 6]
    _result_ct, padding_mask = \
        batch_mask_slice(_ct.reshape((-1, 6)), 
                        _inrange.reshape((-1, 6)), number=2) # [?*N, 2, 3], [?*N, 2]
    intersections   = _result_ct.get_element("intersections")
    t               = _result_ct.get_element("t") # [?*N, 2]

    sorted_idx = torch.argsort(t, dim=-1) # [?*N, 2]
    intersections = torch.gather(intersections, -2, sorted_idx.unsqueeze(-1).expand(-1, -1, 3)) # [?*N, 2, 3]
    intersections = intersections.reshape((-1, N, 2, 3))  # [?, N, 2, 3]
    padding_mask  = padding_mask.reshape((-1, N, 2))             # [?, N, 2]

    intersections = intersections.reshape((*SHAPE, N, 2, 3)) # [..., N, 2, 3]
    padding_mask = padding_mask.reshape((*SHAPE, N, 2))      # [..., N, 2]
    valid_mask   = ~padding_mask # [..., N, 2] indicate whether the intersection is valid, if sum(valid_mask, -1) == 0, the intersection is invalid
    valid_mask   = valid_mask.all(-1)
    
    return intersections, valid_mask

def force_closure_score(contacts:ArrayLike, normals:ArrayLike) -> ArrayLike:
    """calculate the minimum friction coefficient for force closure. score = 1.1 - minimum_friction_coefficient

    Args:
        contacts (ArrayLike): [..., 2, 3]
        normals (ArrayLike):  [..., 2, 3]
    """
    _module = torch if _ArrayLike_distinguish(contacts) == "torch" else np
    _norm = _norm_factory(_module)
    
    line = contacts[..., 0, :] - contacts[..., 1, :]
    line    = line / _norm(line, dim=-1, keepdim=True) # [..., 3]
    normals = normals / _norm(normals, dim=-1, keepdim=True) # [..., 2, 3]
    tan_angle1 = _module.tan(_module.arccos(_module.sum(normals[..., 0, :] * line, -1)))
    tan_angle2 = _module.tan(_module.arccos(_module.sum(normals[..., 1, :] * line, -1)))
    angles = _module.stack((_module.abs(tan_angle1), _module.abs(tan_angle2)), 0)
    if _module == torch:
        score_calaculated = 1.1 - torch.max(angles, dim=0).values
    else:
        score_calaculated = 1.1 - np.max(angles, axis=0)
    score_calaculated = _module.clip(score_calaculated, 0, 1)
    return score_calaculated

class ExpandingAttenuationFunction():
    def __init__(self, a:float = 1000, b:float=0.0001, outer_flat = 2):
        from scipy.special import lambertw
        self.a:float = float(a)
        self.b:float = float(b)
        self.c:float = float(-np.log(b/np.log(a))/np.log(a))
        self.d:float = np.power(a, -self.c) + self.b * self.c
        self.outer_flat = outer_flat

    def __call__(self, x:ArrayLike, tolerance = None):
        _module = torch if _ArrayLike_distinguish(x) == "torch" else np
        pow =   torch.pow   if _module == torch else np.power
        if _module == torch:
            zeros_like = partial(torch.zeros_like, device=x.device, dtype=x.dtype)
            clone = torch.clone
        else:
            zeros_like = np.zeros_like
            clone = np.copy
        
        a,b,c,d = self.a, self.b, self.c, self.d
        x = clone(x)

        x[x > 0] = x[x > 0] / self.outer_flat
        if tolerance is None:
            tolerance = (0,0)
        assert tolerance[0] <= tolerance[1], "The first element of tolerance should be less than the second element."
        stage_1 = x < tolerance[0]
        stage_2 = (x >= tolerance[0]) & (x <= tolerance[1])
        stage_3 = x > tolerance[1]
        x[stage_1] -= tolerance[0]
        x[stage_2] = 0
        x[stage_3] -= tolerance[1]

        y = d / (pow(a, -(c + x)) + b * (c + x))

        return y

def gen_3d_sobel_kernel(kernel_size):
    assert kernel_size == 3 or kernel_size == 5 or kernel_size == 7, "The kernel size should be 3 or 5 or 7."
    if kernel_size == 3:
        coeff = torch.tensor([-1, 0, 1], dtype=torch.float32)
        multi = torch.tensor([1, 2, 1], dtype=torch.float32)
        delta = 2
    elif kernel_size == 5:
        coeff = torch.tensor([1, -8, 0, 8, -1], dtype=torch.float32)
        multi = torch.tensor([1, 4, 6, 4, 1], dtype=torch.float32) 
        delta = 12
    elif kernel_size == 7:
        coeff = torch.tensor([-1, 9, -45, 0, 45, -9, 1], dtype=torch.float32)
        multi = torch.tensor([1, 6, 15, 20, 15, 6, 1], dtype=torch.float32)
        delta = 60
    # multi = multi/kernel_size**2
    grid  = torch.stack(torch.meshgrid([multi, multi]), 0) # [2, k, k]
    grid  = torch.min(grid, dim=0)[0] # [k, k]
    grid  = grid / torch.sum(grid) / delta

    sobel_x = coeff[:, None, None].tile(1, kernel_size, kernel_size) # [k, k, k]
    sobel_x = sobel_x * grid[None, ...] # [k, k, k]

    sobel_y = sobel_x.permute(1, 0, 2)
    sobel_z = sobel_x.permute(2, 1, 0)  
 
    return sobel_x, sobel_y, sobel_z # [k, k, k]

def calc_table_batch(points:Tensor, points_padding_mask:Tensor, step = 0.003, c:Optional[list[int]] = None, max_table_pn = None, table_range = None):
    """_summary_

    Args:
        points (Tensor): [B, N, 3]
        normals (Tensor): [B, N, 3]
        step (float, optional): _description_. Defaults to 0.003.
        colors (Optional[ArrayLike], optional): _description_. Defaults to None.
        c (Optional[list[int]], optional): _description_. Defaults to None.
        return_table_only (bool, optional): _description_. Defaults to False.
        max_table_pn (_type_, optional): _description_. Defaults to None.
        table_range (_type_, optional): [B, 4]. Defaults to None.

    Returns:
        _type_: _description_
    """
    device = points.device
    points[points_padding_mask] = torch.nan # [B, N, 3]
    points[points_padding_mask] = torch.nanmean(points, dim=1, keepdim=True).tile(1, points.shape[1], 1)[points_padding_mask] # [B, N, 3]
    if table_range is None:
        table_range = torch.stack([torch.min(points[..., 0], dim=-1)[0], 
                                torch.min(points[..., 1], dim=-1)[0], 
                                torch.max(points[..., 0], dim=-1)[0], 
                                torch.max(points[..., 1], dim=-1)[0]], dim=-1) # [B, 4]
    xmin = table_range[..., 0] # [B]
    ymin = table_range[..., 1] # [B]
    xmax = table_range[..., 2] # [B]
    ymax = table_range[..., 3] # [B]

    if isinstance(step, float):
        step = torch.full_like(xmax, step, dtype=torch.float32)
    assert isinstance(step, Tensor), "The type of step should be float or Tensor."

    if isinstance(max_table_pn, int):
        max_table_pn = torch.full_like(xmax, max_table_pn, dtype=torch.int32)
    assert isinstance(max_table_pn, Tensor) or max_table_pn is None, "The type of max_table_pn should be int or None."

    if max_table_pn is not None:
        count = ((xmax - xmin) / step) * ((ymax - ymin) / step) # [B]
        _out_of_range = count > max_table_pn
        step[_out_of_range] = (torch.sqrt(((xmax - xmin) * (ymax - ymin)) / max_table_pn))[_out_of_range]

    x_step_num = ((xmax - xmin) / step).ceil().to(torch.int32) # [B]
    y_step_num = ((ymax - ymin) / step).ceil().to(torch.int32) # [B]
    valid_length = y_step_num * x_step_num # [B]
    MAX_N = torch.max(valid_length) + 1 # 
    B     = table_range.shape[0]
    orig_ind = torch.arange(MAX_N, device=device)
    x_ind    = torch.zeros((B, MAX_N), device=device)
    y_ind    = orig_ind[None, :].repeat(B, 1) # [B, MAX_N]
    y_step_loop_num = torch.ceil(MAX_N / y_step_num).to(torch.int32) # [B] 在orig_ind上总共的x循环次数，例如0001112223 -> 4次 0000111122 -> 3次, x_step_loop_num >= y_step_num
    
    length_mask, inc_ind = generate_length_mask(y_step_loop_num, torch.max(y_step_loop_num), return_indices=True)
    _n_ind = inc_ind[length_mask] * y_step_num.repeat_interleave(y_step_loop_num) # [?]
    _b_ind = torch.arange(B, device=device).repeat_interleave(y_step_loop_num) # [?]
    x_ind[_b_ind, _n_ind] = 1 
    x_ind = torch.cumsum(x_ind, dim=-1) - 1 # [B, MAX_N]
    y_ind = y_ind - x_ind * y_step_num[:, None] # [B, MAX_N]

    x_coord = xmin[:, None] + x_ind * step[:, None] # [B, MAX_N]
    y_coord = ymin[:, None] + y_ind * step[:, None] # [B, MAX_N]

    tables = torch.stack([x_coord, y_coord, torch.zeros_like(x_coord)], dim=-1) # [B, MAX_N, 3]
    tables_normals = torch.tile(torch.tensor([[[0, 0, 1]]], dtype=torch.float32, device=device), (B, MAX_N, 1)) # [B, MAX_N, 3]
    if c is not None:
        assert c.ndim == 1 and c.shape[0] == 3, "The shape of c should be [3]."
        c = torch.tensor(c, dtype=torch.float32, device=device)
    else:
        c = torch.tensor([0,0,0], dtype=torch.float32, device=device)
    tables_colors = c[None, None, :].repeat(B, MAX_N, 1) # [B, MAX_N, 3]

    tables_aug_pcd = torch.cat([tables, tables_normals, tables_colors], dim=-1) # [B, MAX_N, 9]
    table_padding_mask = ~generate_length_mask(valid_length, MAX_N) # [B, MAX_N]
    
    return tables_aug_pcd, table_padding_mask


def diff_filtering(tensor:Tensor, delta:float, dim=0, constant_mode:Literal["mean", "start", "end"] = "mean"):
    """Applies delta filtering to the input tensor.

    Args:
        tensor (Tensor): [..., N] (when dim=-1)
        delta (float): The delta value to apply.
        dim (int, optional): The dimension to apply the filtering. Defaults to 0.

    Returns:
        Tensor: The filtered tensor.
    """
    tensor = tensor.transpose(-1, dim) # [..., N]
    DEVICE = tensor.device
    N = tensor.shape[-1]
    NDIM = tensor.ndim


    diff = torch.diff(tensor, dim=-1) # [..., N-1]

    out_upper = diff > delta  # [..., N - 1]
    out_lower = diff < -delta # [..., N - 1]

    out_value = torch.zeros_like(diff, device=DEVICE) # [..., N-1]
    out_value[out_upper] = diff[out_upper] - delta # [..., N-1]
    out_value[out_lower] = diff[out_lower] + delta # [..., N-1]

    out_value_r = out_value * torch.linspace(1, 0, N-1, device=DEVICE) # [N-1]
    out_value_l = out_value * torch.linspace(0, 1, N-1, device=DEVICE) # [N-1]
    out_value_r_mat = out_value_r[..., None].tile(*[1 for _ in range(NDIM)], N-1) # [..., N-1, N-1]
    out_value_l_mat = out_value_l[..., None].tile(*[1 for _ in range(NDIM)], N-1) # [..., N-1, N-1]
    out_value_mat   = torch.stack([out_value_r_mat, out_value_r_mat, out_value_l_mat, out_value_l_mat], dim=0) # [4, ..., N-1]

    capacity_plus = torch.clamp(   delta - diff, 0, 2*delta)
    capacity_plus = capacity_plus[...,None,:].tile(*[1 for _ in range(NDIM-1)], N-1, 1) # [..., N-1, N-1]
    capacity_minus = (capacity_plus - 2*delta)
    capacity     = torch.stack([capacity_plus, capacity_minus, capacity_plus, capacity_minus]) # [4, N-1, N-1]

    valid     = torch.stack([
        torch.triu(out_value_r_mat  > 0, diagonal= 1).bool(), 
        torch.triu(out_value_r_mat  < 0, diagonal= 1).bool(),
        torch.tril(out_value_l_mat  > 0, diagonal=-1).bool(), 
        torch.tril(out_value_l_mat  < 0, diagonal=-1).bool()]) # [4, N-1, N-1]
    
    sign      = torch.tensor([1, -1, 1, -1], dtype=torch.float32, device=DEVICE)[:, None, None].tile(1, N-1, N-1) # [4, N-1, N-1]
    diag      = torch.eye(N-1, dtype=torch.bool, device=DEVICE)[None, ...].tile(4, 1, 1) # [4, N-1, N-1]
    for nd in range(0, NDIM-1):
        sign = sign[:, None, ...]
        diag = diag[:, None, ...]
    # [4, ..., N-1, N-1]
    sign    = torch.tile(sign,      (1, *tensor.shape[0:-1], 1, 1)) # [4, ..., N-1, N-1]
    diag    = torch.tile(diag,      (1, *tensor.shape[0:-1], 1, 1)) # [4, ..., N-1, N-1]

    capacity[diag] = 0 # [4, N-1, N-1]

    cum_right   = torch.cumsum(capacity[:2], dim=-1) # [2, ..., N-1, N-1]
    cum_left    = torch.flip(torch.cumsum(torch.flip(capacity[2:], (-1,)), dim=-1), (-1,)) # [2, ..., N-1, N-1]
    cum         = torch.concatenate([cum_right, cum_left], dim=0) # [4, ..., N-1, N-1]

    cum         -= cum[diag].reshape(4, *tensor.shape[0:-1], N-1, 1).tile(1,*[1 for _ in range(NDIM-1)], 1, N-1) # [4, ..., N-1, N-1]

    diffusion_value = torch.zeros((4, *tensor.shape[0:-1], N-1, N-1), dtype=torch.float32, device=DEVICE) # [4, ..., N-1, N-1]
    # diffusion_value[0][valid[0]] = capacity_plus[valid[0]]
    # diffusion_value[1][valid[1]] = capacity_minus[valid[1]]
    # diffusion_value[2][valid[2]] = capacity_plus[valid[2]]
    # diffusion_value[3][valid[3]] = capacity_minus[valid[3]]

    diffusion_value[valid] = capacity[valid]
    overflow = ((cum * sign) > (out_value_mat*sign)) & valid #  [4, ..., N-1, N-1]

    diffusion_value[overflow]  = 0

    _r_diffusion_value  = diffusion_value[:2, ...].reshape(-1, N-1, N-1)    # [-1, N-1, N-1]
    _l_diffusion_value  = diffusion_value[2:, ...].reshape(-1, N-1, N-1)    # [-1, N-1, N-1]
    _r_overflow         = torch.reshape(overflow[:2, ...], (-1, N-1, N-1))  # [-1, N-1, N-1]
    _l_overflow         = torch.reshape(overflow[2:, ...], (-1, N-1, N-1))  # [-1, N-1, N-1]
    _r_cum              = cum[:2, ...].reshape(-1, N-1, N-1)                # [-1, N-1, N-1]
    _l_cum              = cum[2:, ...].reshape(-1, N-1, N-1)                # [-1, N-1, N-1]
    _out_value_r        = out_value_r.reshape(-1, N-1).tile(2, 1)           # [-1, N-1]
    _out_value_l        = out_value_l.reshape(-1, N-1).tile(2, 1)           # [-1, N-1]

    r_b_idx, r_row_idx, r_colume_idx    = torch.where(_r_overflow[:, ...])
    _ind    = r_b_idx * (N-1) * (N-1) + r_row_idx * (N-1) + r_colume_idx
    _g_idx  = r_b_idx * (N-1) + r_row_idx
    _argsort = torch.argsort(_ind)
    r_b_idx       = r_b_idx[_argsort]
    r_row_idx     = r_row_idx[_argsort]
    r_colume_idx  = r_colume_idx[_argsort]
    fst_idx  = first_in_group(_g_idx)
    r_overflow_b_idx          = r_b_idx[fst_idx]   
    r_overflow_row_idx        = r_row_idx[fst_idx]
    r_overflow_colume_idx     = r_colume_idx[fst_idx]

    l_b_idx, l_row_idx, l_colume_idx    = torch.where(_l_overflow[:, ...])
    _ind    = l_b_idx * (N-1) * (N-1) + l_row_idx * (N-1) + l_colume_idx
    _g_idx  = l_b_idx * (N-1) + l_row_idx
    _argsort = torch.argsort(_ind)
    l_b_idx       = l_b_idx[_argsort]
    l_row_idx     = l_row_idx[_argsort]
    l_colume_idx  = l_colume_idx[_argsort]
    fst_idx  = first_in_group(_g_idx, backward=True)
    l_overflow_b_idx          = l_b_idx[fst_idx]
    l_overflow_row_idx        = l_row_idx[fst_idx]
    l_overflow_colume_idx     = l_colume_idx[fst_idx]

    _r_diffusion_value[r_overflow_b_idx, r_overflow_row_idx, r_overflow_colume_idx]    =\
            _out_value_r[r_overflow_b_idx, r_overflow_row_idx] - _r_cum[r_overflow_b_idx, r_overflow_row_idx, r_overflow_colume_idx-1]
    _l_diffusion_value[l_overflow_b_idx, l_overflow_row_idx, l_overflow_colume_idx]    =\
            _out_value_l[l_overflow_b_idx, l_overflow_row_idx] - _l_cum[l_overflow_b_idx, l_overflow_row_idx, l_overflow_colume_idx+1]
    
    _diffusion_value = torch.concatenate([_r_diffusion_value, _l_diffusion_value], dim=0) # [4, ..., N-1, N-1]

    _diffusion_value = torch.reshape(_diffusion_value, (4, *tensor.shape[0:-1], N-1, N-1)) # [4, ..., N-1, N-1]

    _diffusion_value = torch.sum(_diffusion_value, dim=(0,-2)) # [..., N-1]

    diff = torch.clamp(diff + _diffusion_value, -delta, delta) # [..., N-1]

    diff = torch.cat([torch.zeros_like(diff[..., :1]), diff], dim=-1) # [..., N]
    new_tensor = torch.cumsum(diff, dim=-1) # [..., N]

    if constant_mode == "mean":
        C0 = torch.mean(tensor, dim = -1, keepdim=True)         # [..., 1]
        C1 = torch.mean(new_tensor, dim = -1, keepdim=True)     # [..., 1]
        new_tensor = new_tensor - C1 + C0
    elif constant_mode == "start":
        C0 = tensor[..., :1] # [..., 1]
        new_tensor = new_tensor - new_tensor[..., :1] + C0
    elif constant_mode == "end":
        C0 = tensor[..., -1:]
        new_tensor = new_tensor - new_tensor[..., -1:] + C0
    else:
        raise ValueError("Invalid constant_mode: {}".format(constant_mode))

    new_tensor = new_tensor.transpose(-1, dim) # [N, ...]

    return new_tensor

import math
import torch
from typing import Dict, Tuple, Optional


class _TableCacheLikeCalc:
    """
    Cache base xy0 (anchored at origin) that matches calc_table_batch() exactly
    for the case table_range is given.

    Key: (vx, vy, step, max_table_pn, device)
    Value:
      base_xy0:      [MAX_N, 2] float32, where:
                     x = floor(i / yN) * eff_step
                     y = (i % yN)      * eff_step
      base_pad_mask: [MAX_N] bool, True means padding
      eff_step:      float32 scalar used after max_table_pn adjustment
      xN, yN, valid_length, MAX_N: ints
    """
    _cache: Dict[Tuple, Tuple[torch.Tensor, torch.Tensor, float, int, int, int, int]] = {}

    @staticmethod
    def _key(vx: float, vy: float, step: float, max_table_pn: Optional[int], device: torch.device):
        return (round(vx, 6), round(vy, 6), round(float(step), 6),
                int(max_table_pn) if max_table_pn is not None else -1, str(device))

    @classmethod
    def get_base(cls, vx: float, vy: float, step: float,
                 device: torch.device,
                 max_table_pn: Optional[int] = None):
        key = cls._key(vx, vy, step, max_table_pn, device)
        if key in cls._cache:
            return cls._cache[key]

        dtype = torch.float32
        step_t = torch.tensor(float(step), device=device, dtype=dtype)

        # ---- mimic calc_table_batch's step adjustment when max_table_pn is used ----
        eff_step = step_t
        if max_table_pn is not None:
            count = (vx / eff_step) * (vy / eff_step)
            if bool(count > max_table_pn):
                eff_step = torch.sqrt(torch.tensor((vx * vy) / max_table_pn, device=device, dtype=dtype))

        # ---- mimic x_step_num/y_step_num/valid_length/MAX_N ----
        xN = int(torch.ceil(torch.tensor(vx, device=device, dtype=dtype) / eff_step).to(torch.int32).item())
        yN = int(torch.ceil(torch.tensor(vy, device=device, dtype=dtype) / eff_step).to(torch.int32).item())
        valid_length = xN * yN
        MAX_N = valid_length + 1  # exactly like calc_table_batch (max(valid_length)+1)

        # ---- build indices with y fastest (matches your x_ind/y_ind construction) ----
        idx = torch.arange(MAX_N, device=device, dtype=torch.int64)               # [MAX_N]
        x_ind = torch.div(idx, yN, rounding_mode="floor").to(dtype)              # [MAX_N] float32
        y_ind = (idx - (idx // yN) * yN).to(dtype)                               # [MAX_N] float32

        base_xy0 = torch.stack([x_ind * eff_step, y_ind * eff_step], dim=-1)     # [MAX_N,2] float32
        base_pad_mask = idx >= valid_length                                      # [MAX_N] bool (last is True)

        cls._cache[key] = (base_xy0, base_pad_mask,
                           float(eff_step.item()), xN, yN, valid_length, MAX_N)
        return cls._cache[key]


class LocalVolume(CombinedTensor["LocalVolume", Literal["volume", "augpcd"]]):

    VOLUME_KW = Literal["dist", "point", "normal", "color", "offset", "density"]
    VOLUME_SLICE:dict[VOLUME_KW, list[int]] = {"dist": [0], "point": [1, 2, 3], "normal": [4,5,6], "color": [7,8,9], "offset": [10,11,12], "density": [13]}
    
    VOLUME_C = sum([len(v) for v in VOLUME_SLICE.values()])
    AUG_PCD_KW = Literal["point", "normal", "color"]
    AUG_PCD_SLICE:dict[AUG_PCD_KW, list[int]] = {"point": [0, 1, 2], "normal": [3, 4, 5], "color": [6, 7, 8]}
    AUG_PCD_D = sum([len(v) for v in AUG_PCD_SLICE.values()])
    chart_radius = 0.01
    conf_radius = 0.005
    SME_delta   = chart_radius - conf_radius
    SME_eta     = chart_radius

    CONTACT_NEIGHBOR_CPU  = None
    CONTACT_NEIGHBOR_CUDA = None

    _sdf_normal_kernel = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # self.BK = self.shape[0]
        # self.A  = self.volume.shape[-2]
        self.cube_shape = self.volume.shape[-4:-1]
        _volume = self.volume.reshape(-1, self.cube_shape[0], self.cube_shape[1], self.cube_shape[2], self.VOLUME_C) # [?, X, Y, Z, D]
        self.voxel_size = _volume[0,1,0,0,1] - _volume[0,0,0,0,1] # []
        _volume_origin = self.get_Volume_item(_volume, "point")[:,0,0,0] # [BK, 3]
        self.volume_origin = torch.reshape(_volume_origin, (*self.shape, 3)) # [..., 3]
        self.chart_radius = 0.01
        self.conf_radius  = 0.005
        
        self.SME_delta = self.chart_radius - self.conf_radius
        self.SME_eta   = self.chart_radius

        self._init_contact_neighbor()

    @classmethod
    def _init_contact_neighbor(cls, neighbor_size = 3):
        if cls.CONTACT_NEIGHBOR_CPU is not None:
            return
        assert isinstance(neighbor_size, int) and neighbor_size % 2 == 1, "The neighbor_size should be an odd integer."
        assert neighbor_size == 3, "The neighbor_size should be 3. The algorithm is not implemented for other sizes."
        
        offset = neighbor_size//2
        cls.CONTACT_NEIGHBOR_CPU = torch.zeros((3,3,3, 9, 3), dtype=torch.int32) # [3, 3, 3, neighbor_num, 3]
        neighbor_cube = torch.stack(torch.meshgrid(torch.arange(-offset, offset+1), torch.arange(-offset, offset+1), torch.arange(-offset, offset+1)), dim=-1) # [neighbor_size, neighbor_size, neighbor_size, 3]
        neighbor_cube = torch.reshape(neighbor_cube, (-1, 3)) # [neighbor_num, 3]
        contact_cube  = torch.stack(torch.meshgrid(torch.arange(-1, 2), torch.arange(-1, 2), torch.arange(-1, 2)), dim=-1) # [3, 3, 3, 3]
        contact_cube  = torch.reshape(contact_cube, (-1, 3)) # [27, 3]
        for ijk in contact_cube:
            if ijk[0] == 0 and ijk[1] == 0 and ijk[2] == 0:
                continue
            ijk = ijk.float()
            p = ijk / 2
            p = - p / torch.norm(p) * 0.5
            n = ijk
            vectors = neighbor_cube - p
            # vectors = neighbor_cube.float()
            inner = torch.sum(vectors * n, dim=-1) < -1e-6
            inner_cube = neighbor_cube[inner] 
            if ijk[0] != 0 and ijk[1] != 0 and ijk[2] != 0:
                # 重采样
                inner_cube = inner_cube[~(torch.sum(inner_cube * n, dim=-1) == -3)]
            # ###
            # pcd = o3d.geometry.PointCloud()
            # pcd.points = o3d.utility.Vector3dVector(inner_cube.cpu().numpy())

            # arrow = visualize_arrows(torch.tensor([0, 0, 0], dtype=torch.float32).unsqueeze(0), ijk.unsqueeze(0), scale=0.2)

            # o3d.visualization.draw_geometries([pcd, *arrow])

            # ###
            
            cls.CONTACT_NEIGHBOR_CPU[int(ijk[0]+1), int(ijk[1]+1), int(ijk[2]+1)] = inner_cube # [neighbor_num, 3]
        cls.CONTACT_NEIGHBOR_CUDA = cls.CONTACT_NEIGHBOR_CPU.cuda()

    @classmethod
    def _query_contact_neighbor(cls, contact:Tensor, direction:Tensor, 
                                volume:Optional[Tensor] = None, 
                                BK: Optional[Tensor] = None):
        """_summary_

        Args:
            contact (Tensor): [..., 3]
            direction (Tensor): [..., 3]
            volume (Tensor): [BK, X, Y, Z, ?]
            BK (Tensor): [...]

        Returns:
            _type_: _description_
        """
        if cls.CONTACT_NEIGHBOR_CPU is None:
            raise ValueError("The contact neighbor should be initialized first.")
        if contact.device == torch.device("cpu"):
            VC = cls.CONTACT_NEIGHBOR_CPU[direction[..., 0]+1, direction[..., 1]+1, direction[..., 2]+1]    # [..., neighbor_num, 3]
        else:
            VC = cls.CONTACT_NEIGHBOR_CUDA[direction[..., 0]+1, direction[..., 1]+1, direction[..., 2]+1]   # [..., neighbor_num, 3]
        contact = contact.unsqueeze(-2).expand(*contact.shape[:-1], VC.shape[-2], 3) # [..., 1, 3] -> [..., neighbor_num, 3]
        VC = VC + contact # [..., neighbor_num, 3]
        out_range = ((VC < 0) | (VC >= volume.shape[-2])).any(-1) # [..., neighbor_num]
        VC[out_range] = contact[out_range] # [..., neighbor_num, 3]
        if volume is not None or BK is not None:
            assert volume is not None and BK is not None, "The volume and BK should be provided together."
            BK = BK.unsqueeze(-1)
            BK = torch.tile(BK, (*[1 for _ in range(len(BK.shape[:-1]))], VC.shape[-2])) # [..., neighbor_num]
            queried = volume[BK, VC[..., 0], VC[..., 1], VC[..., 2]] # [..., neighbor_num, ?]
            return VC, queried
        else:
            return VC

    @property
    def volume(self):
        return self.get_element("volume") # [BK, X, Y, Z, D]
    
    @property
    def augpcd(self):
        return self.get_element("augpcd") # [BK, M, 9]

    @classmethod
    def create(cls, volume:Tensor, augpcd:Tensor):
        """_summary_

        Args:
            volume (Tensor): [..., X, Y, Z, D]
            augpcd (Tensor): [..., M, 9]

        Returns:
            _type_: _description_
        """
        obj = cls(shape = volume.shape[:-4], volume = volume, augpcd = augpcd)
        return obj

    def save(self, path):
        volume = self.volume.cpu().numpy()
        augpcd = self.augpcd.cpu().numpy()
        np.savez(path, volume=volume, augpcd=augpcd)

    @classmethod
    def load(self, path, device = "cpu"):
        data = np.load(path)
        volume = torch.tensor(data["volume"], device=device)
        augpcd = torch.tensor(data["augpcd"], device=device)
        return self.create(volume, augpcd)

    @classmethod
    def sample_from_augpcd(cls, 
                           sample_centers:Tensor, 
                           augpcd:Tensor, 
                           max_local_pcd_num:int, 
                           volume_size:float|Tensor, 
                           voxel_size:int,
                           augpcd_length:Tensor|int = None,
                           augpcd_kw:Optional[list[AUG_PCD_KW]] = None, 
                           pcd_feature:Optional[Tensor] = None,
                           table_step:float = -1, 
                           volume_filtering = False):
        """
        Sample the local shape from the augmented point cloud.

        Args:
            sample_centers (int):  [B, K, 3] or [K, 3]
            augpcd (Tensor): [B, N, 9] or [N, 9]
            max_local_pcd_num (int): the maximum number of points in the local shape
            volume_size (Tensor|float): the size of the volume to sample, can be a float or a Tensor of shape [3]
            voxel_size (float): _description_
            augpcd_length (Tensor): [B] or []
            augpcd_kw (list[AUG_PCD_KW]): _description_
            pcd_feature (Tensor): [B, N, C] or [N, C]

        Returns:
            volume(Tensor):      [B, K, X, Y, Z, VOLUME_C]
            local_pcd(Tensor):    [B, K, max_local_pcd_num, 9]
        """
        if augpcd_kw is None:
            assert augpcd.shape[-1] == 9, "The last dim of augpcd should be 9."
            augpcd_kw = cls.AUG_PCD_SLICE.keys()
        else:
            augpcd = cls.standardize_augpcd(augpcd, augpcd_kw) # [..., 9]

        device = augpcd.device
        _timer = _CudaSectionTimer(device=device, enabled=False)

        ### find points in the sphere centered at the sample centers
        if augpcd_length is None:
            augpcd_length = int(augpcd.shape[-2])
        if isinstance(augpcd_length, int):
            augpcd_length = torch.tensor(augpcd_length, device=device)
            if sample_centers.dim() == 3:
                augpcd_length = augpcd_length.unsqueeze(0).tile(sample_centers.shape[0]) # [B]
        assert (sample_centers.dim() == 2 and augpcd.dim() == 2 and augpcd_length.dim() == 0) or\
               (sample_centers.dim() == 3 and augpcd.dim() == 3 and augpcd_length.dim() == 1), "The dim of augpcd and sample_centers should be 2."
        if (unsqueezed := sample_centers.dim() == 2 and augpcd.dim() == 2):
            sample_centers  = sample_centers.unsqueeze(0) # [B, K, 3]
            augpcd          = augpcd.unsqueeze(0) # [B, N, 9]
            augpcd_length   = augpcd_length.unsqueeze(0) # [B]
        augpcd_length_mask = generate_length_mask(augpcd_length, augpcd.shape[1]).unsqueeze(1) # [B, 1, N]

        if isinstance(volume_size, float):
            volume_size = torch.tensor([volume_size, volume_size, volume_size], device=device) # [3]
        
        diag_length = torch.sqrt(torch.sum(volume_size ** 2))

        B, N, _ = augpcd.shape
        K = sample_centers.shape[1]

        _timer.start("mask computation")
        distances = torch.cdist(sample_centers, cls.get_AugPcd_item(augpcd, "point")) # [B, K, N]
        mask      = distances < diag_length / 2    # [B, K, N]
        mask      = torch.logical_and(mask, augpcd_length_mask)         # [B, K, N]
        mask      = (distances.max() - distances) * mask.float()        # [B, K, N]
        # print("mask time: ", time.time() - start)
        # start = time.time()
        # knn_points(sample_centers, augpcd[:,:,:3], lengths2=augpcd_length, K=max_local_pcd_num, )
        # print("knn_points time: ", time.time() - start)
        augpcd  = augpcd[:,None,:,:].tile(1, K, 1, 1).reshape(B*K, N, augpcd.shape[-1]) # [B*K, N, 9]
        mask    = mask.reshape(B*K, N) # [B*K, N]
        _timer.stop("mask computation")

        _timer.start("batch_mask_slice pcd")
        # print("batch_mask_slice time: ", time.time() - start)
        if pcd_feature is not None:
            bk = B * K
            base_b = torch.arange(bk, device=mask.device) // K   # [B*K]
            _pcd_feature_bk = pcd_feature.index_select(0, base_b) # [B*K, N, F]（仍会拷贝，但比 tile 更可控）

            _cbd = torch.cat([augpcd, _pcd_feature_bk], dim=-1) # [B*K, N, 9+F]
            _cbd_local, padding_mask = batch_mask_slice(_cbd, mask, max_local_pcd_num, select_mode="seq", padding_mode="zeros") # [B*K, max_local_pcd_num, 9+F]
            local_pcd           = _cbd_local[:, :, :9] # [B*K, max_local_pcd_num, 9]
            local_pcd_feature   = _cbd_local[:, :, 9:] # [B*K, max_local_pcd_num, F]

            # local_pcd, padding_mask = batch_mask_slice(augpcd, mask, max_local_pcd_num, select_mode="seq", padding_mode="zeros") # [B*K, max_local_pcd_num, 9]
            
            # _pcd_feature_bk = pcd_feature[:,None,:,:].tile(1, K, 1, 1).reshape(B*K, N, pcd_feature.shape[-1]) # [B*K, N, F]
            # local_pcd_feature, _ = batch_mask_slice(_pcd_feature_bk, mask, max_local_pcd_num, select_mode="seq", padding_mode="zeros") # [B*K, max_local_pcd_num, F]
        else:
            local_pcd, padding_mask = batch_mask_slice(augpcd, mask, max_local_pcd_num, select_mode="seq", padding_mode="zeros") # [B*K, max_local_pcd_num, 9]
        _timer.stop("batch_mask_slice pcd")

        _timer.start("add table")
        if table_step > 0:
            # under_table = local_pcd[..., 2] < voxel_size*0.2
            # _local_pcd_z = local_pcd[..., 2].clone()
            # _local_pcd_z[under_table] = voxel_size*0.2
            # local_pcd[..., 2] = _local_pcd_z

            # _table_range_lb = sample_centers - volume_size[None, None, :]/2 # [B, K, 3]
            # _table_range_ub = sample_centers + volume_size[None, None, :]/2 
            # _table_range = torch.concatenate([_table_range_lb[..., :2], _table_range_ub[..., :2]], dim=-1) # [B, K, 4]
            # _table_range = _table_range.reshape(B*K, 4) # [B*K, 4]
            # table_aug_pcd, table_padding_mask = calc_table_batch(local_pcd[..., :3], padding_mask, 
            #                                                        step=table_step, table_range=_table_range) #  [B*K, table_num, 9], [B*K, table_num]

            zmin = voxel_size * 0.2
            local_pcd[..., 2].clamp_(min=zmin)

            BK = B * K
            centers_bk = sample_centers.reshape(BK, 3)

            # volume_size 处理：保证 vx/vy 是常量（与你片段1的 volume_size[None,None,:] 广播等价）
            # 如果你的 volume_size 其实是 [3] Tensor，下面直接取前两维即可
            if not isinstance(volume_size, torch.Tensor):
                volume_size_t = torch.tensor([volume_size, volume_size, volume_size],
                                            device=local_pcd.device, dtype=torch.float32)
            else:
                volume_size_t = volume_size.to(device=local_pcd.device, dtype=torch.float32)

            vx = float(volume_size_t[0].item())
            vy = float(volume_size_t[1].item())

            # ---- 关键：锚定在 xmin/ymin（与 calc_table_batch 的 x_coord/y_coord 公式一致）----
            xmin = (centers_bk[:, 0].to(torch.float32) - vx / 2.0)  # [BK]
            ymin = (centers_bk[:, 1].to(torch.float32) - vy / 2.0)  # [BK]

            # 如果你在原调用里 max_table_pn 传了，就把这里的 None 改成相同的值
            max_table_pn = None  # e.g., 4096

            # ---- 从缓存取 base（完全复刻 calc_table_batch 的索引/长度/顺序）----
            base_xy0, base_pad1d, eff_step, xN, yN, valid_length, MAX_N = _TableCacheLikeCalc.get_base(
                vx=vx, vy=vy,
                step=float(table_step),
                device=local_pcd.device,
                max_table_pn=max_table_pn
            )  # base_xy0:[MAX_N,2] float32, base_pad1d:[MAX_N] bool

            # ---- 构造 table_aug_pcd: [BK, MAX_N, 9] float32（与 calc_table_batch 输出 dtype 一致）----
            table_aug_pcd = torch.zeros((BK, MAX_N, 9), device=local_pcd.device, dtype=torch.float32)

            # xy：base_xy0 + [xmin, ymin]
            table_aug_pcd[..., 0] = base_xy0[None, :, 0] + xmin[:, None]
            table_aug_pcd[..., 1] = base_xy0[None, :, 1] + ymin[:, None]

            # z：必须为 0（与 calc_table_batch 一致）
            table_aug_pcd[..., 2] = 0.0

            # normals：固定 (0,0,1)
            table_aug_pcd[..., 3] = 0.0
            table_aug_pcd[..., 4] = 0.0
            table_aug_pcd[..., 5] = 1.0

            # colors：默认 (0,0,0)，本来就是 0，无需赋值
            # table_aug_pcd[..., 6:9] = 0

            # padding mask：与 calc_table_batch 一致（最后 1 位必为 True）
            table_padding_mask = base_pad1d[None, :].expand(BK, MAX_N).clone()  # [BK, MAX_N]

            local_pcd, input_wt_padding_mask = concat_stacked_unequal_length([local_pcd, table_aug_pcd], 
                                                                                    [padding_mask, table_padding_mask], 
                                                                                    number=max_local_pcd_num+table_aug_pcd.shape[1])  
            # [B, max_local_pcd_num + table_num, 9], [B, max_local_pcd_num + table_num]
            if local_pcd_feature is not None:
                table_pcd_feature = torch.zeros((table_aug_pcd.shape[0], table_aug_pcd.shape[1], local_pcd_feature.shape[2]), device=table_aug_pcd.device) # [B, TN, F]
                local_pcd_feature, _ = concat_stacked_unequal_length([local_pcd_feature, table_pcd_feature], [padding_mask, table_padding_mask], number=max_local_pcd_num+table_aug_pcd.shape[1])  # [B, N, F]
            padding_mask            = input_wt_padding_mask
            max_local_pcd_num       = max_local_pcd_num + table_aug_pcd.shape[1]
        valid_length = (~padding_mask).sum(-1) # [B*K]
        origin = sample_centers.reshape(B*K, 1, 3) - volume_size[None, None, :]/2 # [B*K, 1, 3]
        _timer.stop("add table")

        _timer.start("build volume")
        (dist, grid, normal, color, offset, density, feature), idx = build_volume(cls.get_AugPcd_item(local_pcd, "point"), valid_length,
                                       voxel_size = voxel_size, 
                                       origin = origin, 
                                       xyzrange=volume_size, 
                                       normal=cls.get_AugPcd_item(local_pcd, "normal") if "normal" in augpcd_kw else None, 
                                       color=cls.get_AugPcd_item(local_pcd, "color") if "color" in augpcd_kw else None,
                                       feature=local_pcd_feature
                                       ) # [B*K, X, Y, Z], [B*K, X, Y, Z, 3], [B*K, X, Y, Z, 3], [B*K, X, Y, Z]
        _timer.stop("build volume")
        X,Y,Z = dist.shape[1:4]
        ### build volume
        # density = torch.zeros_like(dist) # [B*K, X, Y, Z]
        # _voxel_size = grid[0, 1, 0, 0, 0] - grid[0, 0, 0, 0, 0]
        # volume_coord = ((cls.get_AugPcd_item(local_pcd, "point") + _voxel_size/2 - origin) / _voxel_size).to(torch.int32) # [BK, M, 3]
        # volume_coord = volume_coord.reshape(-1, 3) # [BK*M, 3]
        # Bi = torch.arange(B*K, device=device).repeat_interleave(local_pcd.shape[1]) # [BK*M]
        # volume_ind = torch.concatenate([Bi[:, None], volume_coord], dim=-1) # [BK*M, 4]

        # uniqued, count = torch.unique(volume_ind, dim=0, return_counts=True) # [?, 4], [?]
        # _valid = torch.all(torch.stack([uniqued[:, 1] >= 0, uniqued[:, 1] < X, uniqued[:, 2] >= 0, uniqued[:, 2] < Y, uniqued[:, 3] >= 0, uniqued[:, 3] < Z]), dim=0)
        # uniqued = uniqued[_valid]
        # count = count[_valid].float()
        # density[uniqued[:, 0], uniqued[:, 1], uniqued[:, 2], uniqued[:, 3]] = count # [B*K, X, Y, Z]
        # LocalVolume.visualize_sdf(dist[0,...,None], grid[0])

        _timer.start("volume filtering")
        if volume_filtering:
            # 修改，以表面点为常数项的锚点
            x_filered = diff_filtering(dist, voxel_size, dim=1, constant_mode="mean") # [B*K, X, Y, Z]
            y_filered = diff_filtering(dist, voxel_size, dim=2, constant_mode="mean") # [B*K, X, Y, Z]
            z_filered = diff_filtering(dist, voxel_size, dim=3, constant_mode="start") # [B*K, X, Y, Z]
            new_dist = (x_filered + y_filered + z_filered) / 3 # [B*K, X, Y, Z]
            dist = new_dist # [B*K, X, Y, Z]
        volume = LocalVolume.build_Volume(
            "dist", "point", "normal", "color", "offset", "density",  
            tensor=[dist.unsqueeze(-1), grid, normal, color, offset, density.unsqueeze(-1)]) # [B*K, X, Y, Z, VOLUME_C]
        _timer.stop("volume filtering")

        volume      = volume.view(B, K, X, Y, Z, cls.VOLUME_C) # [B, K, X, Y, Z, VOLUME_C]
        local_pcd   = local_pcd[..., :9].view(B, K, max_local_pcd_num, cls.AUG_PCD_D) # [B, K, max_local_pcd_num, 9]
        if feature is not None:
            feature = feature.view(B, K, X, Y, Z, -1) # [B, K, max_local_pcd_num, C]
        
        if unsqueezed:
            volume      = volume.squeeze(0)
            local_pcd   = local_pcd.squeeze(0)

        _timer.report(prefix="[CUDA TIMER] ")

        return cls.create(volume, local_pcd), feature

    @classmethod
    def visualize_volume(cls, volume:Tensor, aug_pcd:Tensor = None, show_arrows = False):
        """visualize the volume

        Args:
            volume (Tensor): _description_
            aug_pcd (Tensor): _description_
        """

        dist:np.ndarray    = volume[..., cls.get_VolumeC_slice("dist")].reshape(-1).cpu().numpy()       # [X*Y*Z]
        grid:np.ndarray    = volume[..., cls.get_VolumeC_slice("point")].reshape(-1, 3).cpu().numpy()   # [X*Y*Z, 3]
        offset:np.ndarray  = volume[..., cls.get_VolumeC_slice("offset")].reshape(-1, 3).cpu().numpy()  # [X*Y*Z, 3]
        density:np.ndarray = volume[..., cls.get_VolumeC_slice("density")].reshape(-1).cpu().numpy()    # [X*Y*Z]

        colormap = np.array(plt.get_cmap("viridis").colors) # 选择颜色映射 [256, 3]
        colors = colormap[((dist - dist.min()) / (dist.max() - dist.min()) * 255).astype(np.int32)] # [X*Y*Z, 3]

        VoxelSize = grid[1, 2] - grid[0, 2]
        geos = []

        spheres = o3d.geometry.TriangleMesh()
        for i in range(len(dist)):
            sphere = o3d.geometry.TriangleMesh.create_sphere(radius=VoxelSize/8 * np.cbrt(density[i]+1), resolution=5)
            sphere.translate(grid[i])
            sphere.paint_uniform_color(colors[i])
            spheres += sphere
        geos.append(spheres)
        
        if show_arrows:
            arrows = visualize_arrows(grid, offset, radius=VoxelSize/40, return_geometry=True)
            geos.extend(arrows)

        if aug_pcd is not None:
            geos.extend(visualize_points(
                cls.get_AugPcd_item(aug_pcd, "point"), 
                cls.get_AugPcd_item(aug_pcd, "normal"), 
                cls.get_AugPcd_item(aug_pcd, "color"),
                normal_length=VoxelSize/2, return_geometry=True))

        o3d.visualization.draw_geometries(geos)

    @classmethod
    def sdf_to_normal(cls, sdf:Tensor, normal_kernel_size = 5):
        """_summary_

        Args:
            sdf (Tensor): [B, X, Y, Z, 1] or [X, Y, Z, 1]
            normal_kernel_size (int, optional): _description_. Defaults to 5.
        """
        sdf = standardize_map_shape(sdf, "BCS", C = 1, S_ndim=3) # [B, 1, X, Y, Z]

        if cls._sdf_normal_kernel is None or cls._sdf_normal_kernel[0].device != sdf.device or cls._sdf_normal_kernel[0].shape[-1] != normal_kernel_size:
            cls._sdf_normal_kernel = torch.stack(gen_3d_sobel_kernel(normal_kernel_size), 0)[:, None, ...] # [3, 1, k, k, k]
            cls._sdf_normal_kernel = cls._sdf_normal_kernel.to(sdf.device)
        normal    = F.conv3d(sdf, cls._sdf_normal_kernel, padding=normal_kernel_size//2) # [B, 3, X, Y, Z]
        normal    = normal / torch.norm(normal, dim=1, keepdim=True) # [B, 3, X, Y, Z]
        normal    = normal.permute(0, 2, 3, 4, 1) # [B, X, Y, Z, 3]
        return normal

    @classmethod
    def sdf_to_pcd_old(cls, sdf:Tensor, coord:Tensor, sdf_threshold = 0.004, scale_factor = 4, normal_kernel_size = 5,
                       return_normal:bool = False):
        """_summary_

        Args:
            sdf (Tensor): [B, X, Y, Z, 1] or [X, Y, Z, 1]
            coord (Tensor): [B, X, Y, Z, 3] or [X, Y, Z, 3]
            sdf_threshold (float, optional): _description_. Defaults to 0.004.
            scale_factor (int, optional): _description_. Defaults to 4.
            normal_kernel_size (int, optional): _description_. Defaults to 5.
        """
        # 0.036 / 1000
        sdf, orig_shape = standardize_map_shape(sdf, "BCS", C = 1, S_ndim=3, return_orig_shape=True) # [B, 1, X, Y, Z]
        coord = standardize_map_shape(coord, "BCS", C = 3, S_ndim=3) # [B, 3, X, Y, Z]
        sdf   = F.interpolate(sdf,   scale_factor=4, mode='trilinear', align_corners=True) # [B, 1, sX, sY, sZ]
        coord = F.interpolate(coord, scale_factor=4, mode='trilinear', align_corners=True) # [B, 3, sX, sY, sZ] 0.000013 s

        # 0.135 / 1000
        B = sdf.shape[0]

        surf_mask = (torch.abs(sdf) < sdf_threshold/scale_factor) # [B, 1, sX, sY, sZ]
        surf_mask = torch.permute(surf_mask, (0, 2, 3, 4, 1)).squeeze(-1) # [B, sX, sY, sZ, 1]

        # 计算法向
        if cls._sdf_normal_kernel is None or cls._sdf_normal_kernel[0].device != sdf.device or cls._sdf_normal_kernel[0].shape[-1] != normal_kernel_size:
            cls._sdf_normal_kernel = torch.stack(gen_3d_sobel_kernel(normal_kernel_size), 0)[:, None, ...] # [3, 1, k, k, k]
            cls._sdf_normal_kernel = cls._sdf_normal_kernel.to(sdf.device)
        normal    = F.conv3d(sdf, cls._sdf_normal_kernel, padding=normal_kernel_size//2) # [B, 3, sX, sY, sZ]
        normal    = normal / torch.norm(normal, dim=1, keepdim=True) # [B, 3, sX, sY, sZ]
        # 1.85 / 1000
        _coord  = coord.permute(0, 2, 3, 4, 1) # [B, sX, sY, sZ, 3]
        _normal = normal.permute(0, 2, 3, 4, 1) # [B, sX, sY, sZ, 3]

        mask_shape = surf_mask.shape[1:]
        B = _coord.shape[0]
        batch_number     = torch.sum(surf_mask, dim=(tuple(np.arange(1, 1+len(mask_shape), dtype=np.int64).tolist()))).int() # [B]
        number = torch.max(batch_number).int().item() # scalar

        aug_pcd = torch.zeros((B, number, 6), device=_coord.device, dtype=_coord.dtype)
        valid_mask = generate_length_mask(batch_number, number) # [B, max_number]
        aug_pcd[valid_mask] = torch.cat([_coord[surf_mask], _normal[surf_mask]], dim=-1)
        aug_pcd     = LocalVolume.standardize_augpcd(aug_pcd, ["point", "normal"]) # [B, ?, 9]

        aug_pcd = cvt_map_shape(aug_pcd, "BSC", orig_shape)
        result = []
        result.append(aug_pcd)
        if aug_pcd.ndim == 2:
            result.append(torch.sum(valid_mask))
        elif aug_pcd.ndim == 3:
            result.append(torch.sum(valid_mask, dim=-1))
        else:
            raise ValueError("The aug_pcd should be 2 or 3 dim.")
        if return_normal:
            result.append(_normal) # [B, sX, sY, sZ, 3]
        return tuple(result) if len(result) > 1 else result[0]

    @classmethod
    def sdf_to_pcd(
        cls,
        sdf: torch.Tensor,
        coord: torch.Tensor,
        sdf_threshold: float = 0.004,
        scale_factor: int = 4,
        normal_kernel_size: int = 5,
        use_hi_normal_conv: bool = True,
    ):
        """
        与你上一个“优化版”逻辑一致，只新增 CUDA 精确计时（用你已 import 的 _CudaSectionTimer）。
        输出不变：aug_pcd, valid_count(或 per-batch valid_count)
        """
        ### WARNING， 修改了use_hi_normal_conv，导致结果和之前不会完全一致
        device = sdf.device
        _timer = _CudaSectionTimer(device=device, enabled=False)

        # ---- 0) 标准化形状 ----
        _timer.start("standardize_map_shape")
        sdf, orig_shape = standardize_map_shape(
            sdf, "BCS", C=1, S_ndim=3, return_orig_shape=True
        )  # [B,1,X,Y,Z]
        coord = standardize_map_shape(coord, "BCS", C=3, S_ndim=3)             # [B,3,X,Y,Z]
        _timer.stop("standardize_map_shape")

        dtype = sdf.dtype

        # ---- 1) 只上采样 sdf ----
        _timer.start("interp_sdf")
        sdf_hi = F.interpolate(
            sdf, scale_factor=scale_factor, mode="trilinear", align_corners=True
        )  # [B,1,sX,sY,sZ]
        _timer.stop("interp_sdf")

        B, _, sX, sY, sZ = sdf_hi.shape

        # ---- 2) surface mask ----
        _timer.start("surf_mask")
        thr = sdf_threshold / float(scale_factor)
        surf_mask = (sdf_hi.abs() < thr).squeeze(1)  # [B,sX,sY,sZ]
        _timer.stop("surf_mask")

        # ---- 3) kernel cache（只在必要时生成）----
        _timer.start("sobel_kernel_cache")
        need_kernel = (
            cls._sdf_normal_kernel is None
            or cls._sdf_normal_kernel.device != device
            or cls._sdf_normal_kernel.dtype != dtype
            or cls._sdf_normal_kernel.shape[-1] != normal_kernel_size
        )
        if need_kernel:
            k = torch.stack(gen_3d_sobel_kernel(normal_kernel_size), 0)[:, None, ...]  # [3,1,k,k,k]
            cls._sdf_normal_kernel = k.to(device=device, dtype=dtype)
        _timer.stop("sobel_kernel_cache")

        # ---- 4) conv3d + normalize ----
        if use_hi_normal_conv:
            _timer.start("conv3d_normal")
            normal = F.conv3d(
                sdf_hi, cls._sdf_normal_kernel, padding=normal_kernel_size // 2
            )  # [B,3,sX,sY,sZ]
            inv = torch.rsqrt((normal * normal).sum(1, keepdim=True).clamp_min(1e-12))
            normal = normal * inv
            _timer.stop("conv3d_normal")
        else:
            _timer.start("conv3d_normal_low")
            normal_low = F.conv3d(sdf, cls._sdf_normal_kernel, padding=normal_kernel_size // 2)  # [B,3,X,Y,Z]
            inv = torch.rsqrt((normal_low * normal_low).sum(1, keepdim=True).clamp_min(1e-12))
            normal_low = normal_low * inv
            _timer.stop("conv3d_normal_low")

            _timer.start("interp_normal")
            normal = F.interpolate(normal_low, scale_factor=scale_factor, mode="trilinear", align_corners=True)  # [B,3,sX,sY,sZ]
            # 上采样后再归一化一次更稳
            inv = torch.rsqrt((normal * normal).sum(1, keepdim=True).clamp_min(1e-12))
            normal = normal * inv
            _timer.stop("interp_normal")

        # ---- 5) 推 origin/step（轴对齐规则网格假设）----
        _timer.start("coord_basis")
        X, Y, Z = coord.shape[-3], coord.shape[-2], coord.shape[-1]
        c000 = coord[..., 0, 0, 0]  # [B,3]

        # 防御：X/Y/Z 可能为1
        c100 = coord[..., 1, 0, 0] if X > 1 else c000
        c010 = coord[..., 0, 1, 0] if Y > 1 else c000
        c001 = coord[..., 0, 0, 1] if Z > 1 else c000

        # 轴向基向量（假设轴对齐；否则需要用三基向量线性组合）
        ex = (c100 - c000) / float(scale_factor)  # [B,3]
        ey = (c010 - c000) / float(scale_factor)  # [B,3]
        ez = (c001 - c000) / float(scale_factor)  # [B,3]
        _timer.stop("coord_basis")

        # ---- 6) nonzero 取 surface voxel indices ----
        _timer.start("surf_nonzero")
        nz = surf_mask.nonzero(as_tuple=False)  # [M,4] => (b,x,y,z)
        _timer.stop("surf_nonzero")

        if nz.numel() == 0:
            _timer.start("empty_return")
            empty = torch.zeros((B, 0, 9), device=device, dtype=dtype)
            empty = cvt_map_shape(empty, "BSC", orig_shape)
            if empty.ndim == 2:
                out = (empty, torch.tensor(0, device=device))
            else:
                out = (empty, torch.zeros((B,), device=device, dtype=torch.int64))
            _timer.stop("empty_return")
            _timer.report(prefix="[CUDA TIMER] ")
            return out

        # ---- 7) gather pts / normals ----
        _timer.start("gather_pts_normals")
        b_idx = nz[:, 0]  # [M]
        ix = nz[:, 1].to(torch.float32)
        iy = nz[:, 2].to(torch.float32)
        iz = nz[:, 3].to(torch.float32)

        # pts: [M,3]
        c0 = c000[b_idx]  # [M,3]
        pts = c0 + ix[:, None] * ex[b_idx] + iy[:, None] * ey[b_idx] + iz[:, None] * ez[b_idx]

        # normals: [M,3]
        # normal: [B,3,sX,sY,sZ]
        nrm = normal[b_idx, :, nz[:, 1], nz[:, 2], nz[:, 3]]  # [M,3]
        _timer.stop("gather_pts_normals")

        # ---- 8) bincount counts & allocate ----
        _timer.start("bincount_alloc")
        counts = torch.bincount(b_idx, minlength=B).to(torch.int64)  # [B]
        maxN = int(counts.max().item())
        aug6 = torch.zeros((B, maxN, 6), device=device, dtype=dtype)
        pad_mask = torch.ones((B, maxN), device=device, dtype=torch.bool)  # True=pad
        _timer.stop("bincount_alloc")

        # ---- 9) pack per batch（一个小B循环，通常不大）----
        _timer.start("pack_loop")
        # 为了避免每次都在 Python 里累加 offset 产生潜在同步，这里用前缀和算每段起点
        # 注意：counts 在 GPU 上，.tolist() 会同步；这里用一次同步换来更直观/稳定写入
        # 若你非常在意同步，可改成纯张量化（更复杂）。
        counts_cpu = counts.tolist()
        offsets = [0]
        for n in counts_cpu:
            offsets.append(offsets[-1] + n)

        for b in range(B):
            n = counts_cpu[b]
            if n == 0:
                continue
            sl = slice(offsets[b], offsets[b + 1])
            aug6[b, :n, :3] = pts[sl]
            aug6[b, :n, 3:] = nrm[sl]
            pad_mask[b, :n] = False
        _timer.stop("pack_loop")

        # ---- 10) standardize_augpcd + reshape back ----
        _timer.start("standardize_augpcd+cvt_map_shape")
        aug_pcd = LocalVolume.standardize_augpcd(aug6, ["point", "normal"])  # [B,maxN,9]
        aug_pcd = cvt_map_shape(aug_pcd, "BSC", orig_shape)
        valid_count = (~pad_mask).sum(-1)  # [B]
        _timer.stop("standardize_augpcd+cvt_map_shape")

        _timer.start("return_pack")
        if aug_pcd.ndim == 2:
            out = (aug_pcd, valid_count.sum())
        elif aug_pcd.ndim == 3:
            out = (aug_pcd, valid_count)
        else:
            raise ValueError("The aug_pcd should be 2 or 3 dim.")
        _timer.stop("return_pack")

        _timer.report(prefix="[CUDA TIMER] ")
        return out
    
    @classmethod
    def visualize_sdf(cls, sdf:Tensor, coord:Tensor, aug_pcd:Tensor = None, sdf_threshold = 0.004, interpolate = True, return_geometry = False):
        """_summary_

        Args:
            sdf (Tensor): [X, Y, Z, 1]
            coord (Tensor): [X, Y, Z, 3]
            aug_pcd (Tensor, optional): [M, 9]. Defaults to None.
            sdf_threshold (float, optional): _description_. Defaults to 0.002.
            interpolate (bool, optional): _description_. Defaults to False.
        """
        if interpolate:
            scale_factor = 4
        else:
            scale_factor = 1
        sdf_augpcd, valid_length = cls.sdf_to_pcd_old(sdf, coord, sdf_threshold=sdf_threshold, scale_factor = scale_factor)

        sdfpcd_geo = visualize_points(
            cls.get_AugPcd_item(sdf_augpcd, "point"),
            cls.get_AugPcd_item(sdf_augpcd, "normal"),
            normal_length=0.01, return_geometry=True)
        
        if aug_pcd is not None:
            pcd_geo = visualize_points(cls.get_AugPcd_item(aug_pcd, "point"), return_geometry=True)
        else:
            pcd_geo = []
        
        geos = [*sdfpcd_geo, *pcd_geo]
        if return_geometry:
            return geos
        o3d.visualization.draw_geometries(geos)


    @classmethod
    def get_VolumeC_slice(cls, *kw:VOLUME_KW):
        index = []

        for k in kw:
            assert k in cls.VOLUME_SLICE.keys(), "The key should be in {}".format(cls.VOLUME_SLICE.keys())
            index.extend(cls.VOLUME_SLICE[k])
        return index

    @classmethod
    def get_Volume_item(cls, volume:Union[Tensor, "LocalVolume"], *kw:VOLUME_KW):
        if isinstance(volume, cls):
            volume = volume.volume
        if len(kw) == 0:
            return volume
        sliced = volume[..., cls.get_VolumeC_slice(*kw)]
        return sliced
        
    @classmethod
    def build_Volume(cls, *keys:VOLUME_KW, tensor:list[Tensor]):
        """_summary_

        Args:
            **kwargs (dict[VOLUME_KW, Tensor]): _description_

        Returns:
            _type_: _description_
        """
        assert all([k in cls.VOLUME_SLICE.keys() for k in keys]), "The keys should be in {}".format(cls.VOLUME_SLICE.keys())
        tensor_dict:dict[LocalVolume.VOLUME_KW, Tensor] = dict(zip(keys, tensor))

        tensors = [tensor_dict[k] for k in cls.VOLUME_SLICE.keys()]
        volume = torch.cat(tensors, dim=-1)
        return volume
        
    @classmethod
    def grid_sample_from_Volume_old(cls, volume_coord:Tensor, volume:Tensor, sample_points:Tensor):
        """_summary_

        Args:
            volume_coord (Tensor):    [..., X, Y, Z, (x,y,z)]
            volume (Tensor):          [..., X, Y, Z, C]
            sample_points (Tensor):   [..., D, H, W, (x,y,z)]
            * make sure `volume_points`, `volume` and `grid` in the same coordinate system on the corresponding dimensions.

        Returns:
            _type_: [..., D, H, W, C]

        Note:
            grid input for F.grid_sample should be in the range of [-1, 1]. However, this normalization range is nor the border of the volume.
            ┌──────────┐
            │  ┌────┐  │
            │  │    │  │
            │  a────┘  │
            b──────────┘
            the inner cube is the volume, which defines the border. The outer cube is the normalization range.
            for example, if the volume's shape is [1, 2, 2, 2, 3], [-1, 1] represents point `b`, not represents point `a`.
        """
        assert volume_coord.shape[-1] == 3, "The last dim of volume_points should be 3."
        assert sample_points.shape[-1] == 3, "The last dim of grid should be 3."
        assert volume_coord.shape[:-4] == sample_points.shape[:-4] == volume.shape[:-4], "The shape of grid and volume should be the same."

        SHAPE = volume.shape[:-4] # ...

        volume_ranges = torch.stack([volume_coord[..., 0,0,0,:], volume_coord[..., -1,-1,-1,:]], dim=-2) # [..., 2, 3]
        step = (volume_ranges[..., 1, :] - volume_ranges[..., 0, :]) / (volume.shape[-2] - 1) # [..., 3]
        volume_ranges[..., 0, :] -= step / 2
        volume_ranges[..., 1, :] += step / 2

        volume_0 = volume_ranges[..., 0, :].unsqueeze(-2).unsqueeze(-2).unsqueeze(-2) # [..., 1, 1, 1, 3]
        volume_1 = volume_ranges[..., 1, :].unsqueeze(-2).unsqueeze(-2).unsqueeze(-2) # [..., 1, 1, 1, 3]
        normalized_grid     = ((sample_points - volume_0) / (volume_1 - volume_0) -0.5) * 2 # [..., X, Y, Z, 3] in [-1, 1]
        
        normalized_grid[..., (0,1,2)] = normalized_grid[..., (2,1,0)] # [..., X, Y, Z, 3]

        volume = volume.reshape(-1, *volume.shape[-4:]) # [?, X, Y, Z, C]
        volume = torch.permute(volume, [0, 4, 1, 2, 3]) # [?, C, X, Y, Z]
        normalized_grid = normalized_grid.reshape(-1, *normalized_grid.shape[-4:]) # [?, X, Y, Z, 3]

        sampled = F.grid_sample(volume, normalized_grid, mode="bilinear", padding_mode="border") # [?, C, X, Y, Z]
        sampled = torch.permute(sampled, [0, 2,3,4,1]) # [..., X, Y, Z, C]
        sampled = torch.reshape(sampled, [*SHAPE, *sampled.shape[1:]]) # [..., X, Y, Z, C]

        return sampled

    @classmethod
    def grid_sample_from_Volume(
        cls,
        volume_coord: torch.Tensor,   # [..., X, Y, Z, 3]
        volume: torch.Tensor,         # [..., X, Y, Z, C]
        sample_points: torch.Tensor,  # [..., D, H, W, 3]
        *,
        align_corners: bool = False,  # 默认与 F.grid_sample 默认一致
    ):
        assert volume_coord.shape[-1] == 3
        assert sample_points.shape[-1] == 3
        assert volume_coord.shape[:-4] == sample_points.shape[:-4] == volume.shape[:-4]

        SHAPE = volume.shape[:-4]   # batch-like leading dims
        X, Y, Z, C = volume.shape[-4], volume.shape[-3], volume.shape[-2], volume.shape[-1]

        # ---- 1) ranges（尽量少中间张量）----
        # 角点：[..., 3]
        vmin = volume_coord[..., 0, 0, 0, :]
        vmax = volume_coord[..., -1, -1, -1, :]

        # step：你这里用了 (volume.shape[-2]-1) = Z-1（原代码如此）
        # 如果你的网格在 xyz 三轴分辨率不同，建议分别用 (X-1,Y-1,Z-1)
        # 为了保持原语义，这里仍照你原写法：用 Z
        denom = (volume.shape[-2] - 1)
        step = (vmax - vmin) / denom  # [..., 3]

        # 扩 half-step：让 [-1,1] 对应体素外边界
        v0 = vmin - step * 0.5        # [..., 3]
        v1 = vmax + step * 0.5        # [..., 3]

        # ---- 2) 归一化 grid：[..., D,H,W,3] ----
        # (p - v0) / (v1-v0) -> [0,1] -> [-1,1]
        span = (v1 - v0)
        inv_span = torch.reciprocal(span)  # [..., 3]

        # 广播到 sample_points：把 v0/inv_span reshape 成 [...,1,1,1,3]
        v0_b = v0[..., None, None, None, :]
        inv_b = inv_span[..., None, None, None, :]

        grid = (sample_points - v0_b) * inv_b  # [0,1]
        grid = grid * 2.0 - 1.0                # [-1,1]

        # xyz -> zyx（grid_sample 3D 需要 (x,y,z) 对应 (W,H,D)；你原来交换顺序）
        grid = grid.flip(-1)  # (x,y,z)->(z,y,x)

        # ---- 3) 变形为 grid_sample 需要的 [N,C,D,H,W] & [N,D,H,W,3] ----
        # 把前面的 SHAPE 全部拍扁成 N
        # volume: [..., X,Y,Z,C] -> [N,C,X,Y,Z]
        vol = volume.reshape(-1, X, Y, Z, C).permute(0, 4, 1, 2, 3)

        # grid: [..., D,H,W,3] -> [N,D,H,W,3]
        grd = grid.reshape(-1, *grid.shape[-4:])

        # ---- 4) grid_sample ----
        sampled = F.grid_sample(
            vol, grd,
            mode="bilinear",
            padding_mode="border",
            align_corners=align_corners,
        )  # [N,C,D,H,W]

        # ---- 5) reshape 回来：[..., D,H,W,C] ----
        sampled = sampled.permute(0, 2, 3, 4, 1).reshape(*SHAPE, *sample_points.shape[-4:-1], C)
        return sampled

    @classmethod
    def grid_sample_from_UnionVolume(cls, volume_coord:Tensor, volume:Tensor, sample_points:Tensor):
        """_summary_

        Args:
            volume_coord (Tensor):    [B, U, X, Y, Z, (x,y,z)]
            volume (Tensor):          [B, U, X, Y, Z, C]
            sample_points (Tensor):   [B, D, H, W, (x,y,z)]
            * make sure `volume_points`, `volume` and `grid` in the same coordinate system on the corresponding dimensions.

        Returns:
            _type_: [B, D, H, W, C]
        """
        U = volume.shape[-5]
        volume_ranges = torch.stack([volume_coord[:, :,0,0,0,:], volume_coord[:, :,-1,-1,-1,:]], dim=-2)    # [B, U, 2, 3]
        volume_ranges = volume_ranges[:, None, None, None, :, :] # [B, U, 1, 1, 1, 2, 3]
        sample_points = sample_points[:, None, :, :, :, :].tile(1, volume.shape[-5], 1, 1, 1, 1)              # [B, U, D, H, W, 3]

        in_range      = (sample_points >= volume_ranges[:, 0, :]).all(-1) &\
                        (sample_points <= volume_ranges[:, 1, :]).all(-1) # [B, U, D, H, W]
        not_in_any    = torch.all(~in_range, dim=-4) # [B, D, H, W]
        dist_to_volume = torch.abs(sample_points.unsqueeze(-2) - volume_ranges).min((-1, -2)) # [B, U, D, H, W]
        dist_to_volume = torch.permute(dist_to_volume, [0, 2, 3, 4, 1]) # [B, D, H, W, U]
        NIA_dist_to_volume = dist_to_volume[not_in_any]  # [?, U]
        NIA_U_ind          = torch.argmin(NIA_dist_to_volume, dim=-1) # [?]
        Seq_ind            = torch.arange(NIA_U_ind.numel(), device=NIA_U_ind.device) # [?]
        NIA_U_mask         = torch.zeros(dist_to_volume.shape[:-1], device=dist_to_volume.device, dtype=torch.bool) # [B, D, H, W, U]
        NIA_U_mask[not_in_any][Seq_ind, NIA_U_ind] = True       # [B, D, H, W, U]
        NIA_U_mask = torch.permute(NIA_U_mask, [0, 4, 1, 2, 3]) # [B, U, D, H, W]

        # not_in_any_nearest_ind [:, D, H, W]
        sampled       = cls.grid_sample_from_UnionVolume(volume_coord, volume, sample_points)  # [B, U, D, H, W, C]

        result        = torch.zeros_like(sampled[:, 0, ...]) # [B, D, H, W, C]

        result[~not_in_any] = ((sampled * in_range.unsqueeze(-1)).sum(1) / in_range.unsqueeze(-1).sum(1))[~not_in_any] # [B, D, H, W, C]
        result[not_in_any]  = sampled[NIA_U_mask]

        return result # [B, D, H, W, C]


    @classmethod
    def get_AugPcdC_slice(cls, *kw:AUG_PCD_KW):
        index = []

        for k in kw:
            assert k in cls.AUG_PCD_SLICE.keys(), "The key should be in {}".format(cls.AUG_PCD_SLICE.keys())
            index.extend(cls.AUG_PCD_SLICE[k])
        return index
    
    @classmethod
    def get_AugPcd_item(cls, augpcd:Union[Tensor, "LocalVolume"], *kw:AUG_PCD_KW):
        if isinstance(augpcd, cls):
            augpcd = augpcd.augpcd
        if len(kw) == 0:
            return augpcd
        
        sliced = augpcd[..., cls.get_AugPcdC_slice(*kw)]
        return sliced
    
    @classmethod
    def standardize_augpcd(cls, augpcd:Tensor, augpcd_kw:Optional[list[AUG_PCD_KW]]):
        """_summary_

        Args:
            augpcd (Tensor): [..., 3] or [..., 6] or [..., 9]
            augpcd_kw (Optional[list[AUG_PCD_KW]]): specify the order of the augpcd

        Returns:
            augpcd (Tensor): [..., 9]
        """
        assert all([x in cls.AUG_PCD_SLICE.keys() for x in augpcd_kw ]), "The augpcd_kw should be in {}".format(cls.AUG_PCD_SLICE.keys())
        assert len(set(augpcd_kw)) == len(augpcd_kw), "The augpcd_kw should be unique."
        assert augpcd.shape[-1] == len(augpcd_kw) * 3, "The last dim of augpcd should be 3 times the length of augpcd_kw."
        pre_shape = augpcd.shape[:-1]
        _dict = {}
        for i, kw in enumerate(augpcd_kw):
            _dict[kw] = augpcd[..., i*3:(i+1)*3] # [..., 3]
        for kw in cls.AUG_PCD_SLICE.keys():
            if kw not in _dict:
                _dict[kw] = torch.zeros((*pre_shape, 3), device=augpcd.device, dtype=augpcd.dtype)
        augpcd = torch.cat([_dict[kw] for kw in cls.AUG_PCD_SLICE.keys()], dim=-1) # [..., 9]
        return augpcd

    @classmethod
    def transform_augpcd(cls, augpcd:Tensor, Ts:Tensor, copy = False):
        if copy:
            augpcd = augpcd.clone()
        assert Ts.shape[-2:] == (4, 4), "The shape of Ts should be [..., 4, 4]."
        points = cls.get_AugPcd_item(augpcd, "point")
        normals = cls.get_AugPcd_item(augpcd, "normal")
        points  = transform_points(points, Ts, "T")
        normals = transform_points(normals, Ts, "R")
        augpcd[..., cls.get_AugPcdC_slice("point")] = points
        augpcd[..., cls.get_AugPcdC_slice("normal")] = normals
        return augpcd

    # region: calculate the intersection of one line and the cube
    def calc_intersection_with_line(self, lines:Tensor):
        """
        Calculate the intersection of the lines and the cube.

        Args:
            lines (Tensor): [BK, N, 6] (start, direction)

        Returns:
            intersection (Tensor): [BK, 6] (intersection_1, intersection_2)
        """
        device = lines.device
        # B = lines.shape[0]
        # A = self.A
        _voxel_size     = self.voxel_size
        cube_range      = _voxel_size * self.cube_shape  # [3]
        volume_origin = self.volume_origin # [BK, 3]
        volume_diag = torch.tensor([cube_range], device=device, dtype=torch.float32) + volume_origin # [BK, 3]
        volume_bbox_3d = torch.cat([volume_origin, volume_diag], dim=-1) # [BK, 6]
        intersections, valid_mask = line_bbox_intersection(lines, volume_bbox_3d) # [BK, N, 2, 3], [BK, N, 2]
        return intersections, valid_mask
    # endregion

    # region: calculate the score of the points in the field
    def gen_volume_face_connect_lines(self, min_length = None, ignore_line_on_surface = False):
        """
        Generate the lines connecting the face voxels of the volume.
        
        Args:
            min_length (int): the minimum length of the line
            ignore_line_on_surface (bool): whether to ignore the line on the surface
        """
        x,y,z = torch.meshgrid(
            torch.arange(0, self.cube_shape[0], device=self.device, dtype=torch.int32), 
            torch.arange(0, self.cube_shape[1], device=self.device, dtype=torch.int32), 
            torch.arange(0, self.cube_shape[2], device=self.device, dtype=torch.int32)) # [X, Y, Z]
        coord = torch.stack([x, y, z], dim=-1).view(-1, 3) # [X*Y*Z, 3]
        ### select the voxels on the surface
        on_surface = torch.stack([
            coord[..., 0] == 0, coord[..., 0] == self.cube_shape[0] - 1, 
            coord[..., 1] == 0, coord[..., 1] == self.cube_shape[1] - 1, 
            coord[..., 2] == 0, coord[..., 2] == self.cube_shape[2] - 1
        ], dim=-1) # [X*Y*Z, 6]
        face_voxels = torch.any(on_surface, dim=-1) # [X*Y*Z]
        face_voxels = coord[face_voxels] # [?, 3] = [FN, 3]
        FN = face_voxels.shape[0]
        comb = torch.combinations(torch.arange(FN), r=2) # [FN*(FN-1)/2, 2] 
        endpoints = face_voxels[comb] # [FN*(FN-1)/2, 2, 3]
        start = endpoints[:, 0] # [FN*(FN-1)/2, 3]
        end = endpoints[:, 1] # [FN*(FN-1)/2, 3]

        ### calculate the line
        delta = end - start # [..., 3]
        abs_d = torch.abs(delta)  # [..., 3]
        sign  = torch.sign(delta) # [..., 3]
        Length = torch.max(abs_d, dim = -1).values # [...]

        valid_mask = torch.ones([FN*(FN-1)//2], dtype=torch.bool, device=self.device) # [FN*(FN-1)/2]
        if min_length is not None:
            assert min_length <= max(self.cube_shape), "The min_length should be less than or equal to max(self.cube_shape)."
            _valid_mask = Length >= min_length
            valid_mask = torch.logical_and(valid_mask, _valid_mask)
        if ignore_line_on_surface:
            # 若某个连线的同一直线上有长度更长的线段，则删除那个直线。
            face_on_surface = on_surface[torch.any(on_surface, dim=-1)]
            _on_surface = face_on_surface[comb] # [FN*(FN-1)/2, 2, 6]
            count = torch.sum(_on_surface, dim=-1) # [FN*(FN-1)/2, 2]
            _and = torch.logical_and(_on_surface[:, 0], _on_surface[:, 1]) # [FN*(FN-1)/2, 6]
            _and_count = torch.sum(_and, dim=-1) # [FN*(FN-1)/2]
            _valid_mask = torch.all((count - _and_count[..., None]) > 0, dim=-1) # [FN*(FN-1)/2]
            # _valid_mask = torch.sum(_xor, dim=-1) >= count # ？想一下到底应该怎么定义
            valid_mask = torch.logical_and(valid_mask, _valid_mask)

        delta = delta[valid_mask] # [FN*(FN-1)/2, 3]
        abs_d = abs_d[valid_mask] # [FN*(FN-1)/2, 3]
        sign  = sign[valid_mask] # [FN*(FN-1)/2, 3]
        start = start[valid_mask] # [FN*(FN-1)/2, 3]
        end   = end[valid_mask] # [FN*(FN-1)/2, 3]
        Length = Length[valid_mask] # [FN*(FN-1)/2]
            
        # Ensure axis0 is the longest axis
        axis_sort = torch.argsort(abs_d, descending=True, dim=-1)  # Sort in descending order [..., 3]
        abs_d   = torch.gather(abs_d, -1, axis_sort) # [..., 3]
        sign    = torch.gather(sign, -1, axis_sort) # [..., 3]
        start   = torch.gather(start, -1, axis_sort) # [..., 3]
        end     = torch.gather(end, -1, axis_sort) # [..., 3]
        orig_sort = torch.argsort(axis_sort, -1)  # Indices of the sorted order [..., 3]

        _length_arange = torch.linspace(0, 1, max(self.cube_shape), device=self.device, dtype=torch.float32) # [length]
        _length_arange = torch.reshape(_length_arange, [*[1 for _ in range(len(abs_d.shape)-1)], max(self.cube_shape)]) # [..., length]
        _length_arange = torch.round(_length_arange * Length[..., None]).to(torch.int32) # [..., length]

        err1 = 2 * abs_d[..., 1:2] * _length_arange + abs_d[..., 0:1] # [..., length]
        err2 = 2 * abs_d[..., 2:3] * _length_arange + abs_d[..., 0:1] # [..., length]

        inc1 = torch.div(err1, 2 * abs_d[..., 0:1], rounding_mode='floor') # [..., length]
        inc2 = torch.div(err2, 2 * abs_d[..., 0:1], rounding_mode='floor') # [..., length]

        coord1 = inc1 * sign[..., 1:2] + start[..., 1:2] # [..., length]
        coord2 = inc2 * sign[..., 2:3] + start[..., 2:3] # [..., length]

        coord0 = _length_arange * sign[..., 0:1] + start[..., 0:1] # [..., length]

        voxel_on_line_coord = torch.stack([coord0, coord1, coord2], dim=-1)  # [..., length, 3]
        voxel_on_line_coord = torch.gather(voxel_on_line_coord, -1, orig_sort.unsqueeze(-2).expand_as(voxel_on_line_coord)) # [..., length, 3]

        return voxel_on_line_coord # [..., length, 3]
    
    @staticmethod
    def gather_voxel_on_line(volume, voxel_on_line_coord:Tensor):
        """
        Gather the voxels on the line connecting the start and end points.

        Args:
            volume (Tensor): Tensor of shape [BK, X, Y, Z, ?], representing the volume.
            voxel_on_line_coord (Tensor): Tensor of shape [BK, LN, length, 3], representing the voxels on the line.

        Returns:
            Tensor: Tensor of shape [BK, LN, length, ?], representing the voxels on the line.
        """
        BK, LN, length = voxel_on_line_coord.shape[:3]

        BK_i = torch.arange(volume.shape[0], device=volume.device).repeat_interleave(voxel_on_line_coord.shape[1]) # [BK*LN]
        BK_i = BK_i.reshape(BK, LN, 1).tile(1, 1, length) # [BK, LN, length]
        voxel_on_line = volume[BK_i, voxel_on_line_coord[..., 0], voxel_on_line_coord[..., 1], voxel_on_line_coord[..., 2]] # [BK, LN, length, ?]
        
        
        return voxel_on_line # [BK, LN, length, ?]

    @classmethod
    def _show_chart_domain(cls,chart_domain, normals, intersections, points, with_coord_sys=False, return_geos = False):

        ### chart_domain
        chart_domain_sphere = []
        for i in range(chart_domain.shape[0]):
            for j in range(2):
                geo = o3d.geometry.TriangleMesh.create_sphere(radius=0.0005)
                geo.translate(chart_domain[i, j].cpu().numpy())
                if j == 0:
                    geo.paint_uniform_color([1, 0, 0])
                else:
                    geo.paint_uniform_color([0, 1, 0])
                chart_domain_sphere.append(geo)

        cut_planes      = []
        normals_geos    = []
        for i in range(normals.shape[0]):
            for j in range(2):
                plane_geo = o3d.geometry.TriangleMesh.create_box(width=0.01, height=0.01, depth=0.0001)
                plane_geo.translate(np.array([-0.005, -0.005, 0]))
                plane_geo.translate(chart_domain[i, j].cpu().numpy())
                geo = o3d.geometry.TriangleMesh.create_arrow(cylinder_radius=0.0002, cone_radius=0.0004, cylinder_height=0.005, cone_height=0.005)
                geo.translate(chart_domain[i, j].cpu().numpy())
                rotation        = R.align_vectors([normals[i, j].cpu().numpy()], [[0, 0, 1]])[0]
                rotation_matrix = rotation.as_matrix()
                geo.rotate(rotation_matrix, center=chart_domain[i, j].cpu().numpy())
                plane_geo.rotate(rotation_matrix, center=chart_domain[i, j].cpu().numpy())
                if j == 0:
                    geo.paint_uniform_color([1, 0, 0])
                else:
                    geo.paint_uniform_color([0, 1, 0])
                normals_geos.append(geo)
                cut_planes.append(plane_geo)
        ### intersections
        intersections_sphere = []
        for i in range(intersections.shape[0]):
            for j in range(2):
                geo = o3d.geometry.TriangleMesh.create_sphere(radius=0.001)
                geo.translate(intersections[i, j].cpu().numpy())
                if j == 0:
                    geo.paint_uniform_color([1, 0, 1])
                else:
                    geo.paint_uniform_color([0, 1, 1])
                intersections_sphere.append(geo)
        ### points
        point_1_geo = o3d.geometry.TriangleMesh.create_sphere(radius=0.002)
        point_1_geo.translate(points[0].cpu().numpy())
        point_1_geo.paint_uniform_color([1, 0, 1])
        point_2_geo = o3d.geometry.TriangleMesh.create_sphere(radius=0.002)
        point_2_geo.translate(points[1].cpu().numpy())
        point_2_geo.paint_uniform_color([0, 1, 1])

        geos = [*chart_domain_sphere, *intersections_sphere, *cut_planes, *normals_geos, point_1_geo, point_2_geo]
        if with_coord_sys:
            coord_sys = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.01)
            geos.append(coord_sys)
        
        if return_geos:
            return geos
        else:
            o3d.visualization.draw_geometries(geos)

    @classmethod
    def _extract(cls, 
                 chart_domain:Tensor, 
                 chart_scores:Tensor,
                 normals:Tensor,
                 chart_calculated_scores:Tensor,
                 extract_U:int,
                 length1:Optional[list[int]] = None, 
                 length2:Optional[list[int]] = None
                ):
        """
        Args:
            chart_domain (_type_): _description_
            chart_scores (_type_): _description_
            normals (_type_): _description_
            chart_calculated_scores (_type_): _description_
            length1 (Optional[list[int]], optional): _description_. Defaults to None.
            length2 (Optional[list[int]], optional): _description_. Defaults to Noneextract_U=0.
        """
        def mask_undefined(length, dim, in_range):
            length = torch.tensor(length, device=points.device, dtype=torch.int32)
            length_cumsum = torch.cumsum(length, dim=-1)
            length_cumsum[1:] = length_cumsum[:-1].clone()
            length_cumsum[0] = 0
            _num = torch.sum(length, dim=-1)
            bi = torch.arange(B, device=points.device, dtype=torch.int32).repeat_interleave(length) # [_num]
            leni = torch.arange(_num, device=points.device, dtype=torch.int32) - length_cumsum.repeat_interleave(length) # [_num]
            temp = torch.zeros_like(in_range)
            temp = torch.swapaxes(temp, 1, dim)
            temp[bi, leni] = True
            temp = torch.swapaxes(temp, 1, dim)
            in_range[:] = in_range * temp

        B = points.shape[0]
        M = points.shape[1]
        N = chart_domain.shape[-3]
        
        _chart_domain_vector = chart_domain[:,:,0] - chart_domain[:,:,1] # [B, N, 3]
        _chart_domain_distance = torch.norm(_chart_domain_vector, dim=-1)  # [B, N]
        _chart_domain_center = (chart_domain[:,:,0] + chart_domain[:,:,1]) / 2 # [B, N, 3]
        points_vector = points[:,:,0] - points[:,:,1] # [B, M, 3]
        points_distance = torch.norm(points_vector, dim=-1) # [B, M]
        points_center = (points[:,:,0] + points[:,:,1]) / 2 # [B, M, 3]

        points_vector, _chart_domain_vector = torch.broadcast_tensors(points_vector.unsqueeze(2), _chart_domain_vector.unsqueeze(1)) # [B, M, N, 3]
        points_distance, _chart_domain_distance = torch.broadcast_tensors(points_distance.unsqueeze(2), _chart_domain_distance.unsqueeze(1)) # [B, M, N]

        min_cos2angle  = _chart_domain_distance**2 / (_chart_domain_distance**2 + (2*cls.chart_radius)**2) # [B, M, N]
        min_cos2angle  = torch.clamp(min_cos2angle, min=0.75, max=1.0)
        cos2angle      = torch.square(torch.sum(points_vector * _chart_domain_vector, dim=-1) / (points_distance * _chart_domain_distance)) # [B, M, N]

        in_range  = cos2angle > min_cos2angle # [B, M, N]
        if length1 is not None:
            mask_undefined(length1, 2, in_range)
        if length2 is not None:
            mask_undefined(length2, 1, in_range)

        distances = torch.cdist(points_center, _chart_domain_center) # [B, M, N]
        in_range_distance = (torch.max(distances) - distances) * in_range.float() # [B, M, N]
        
        _cbn = CombinedTensor(  chart_domain = torch.tile(chart_domain.unsqueeze(1), (1,M,1,1,1)), 
                                chart_scores = torch.tile(chart_scores.unsqueeze(1), (1,M,1)),
                                normals = torch.tile(normals.unsqueeze(1), (1,M,1,1,1)),
                                chart_calculated_scores = torch.tile(chart_calculated_scores.unsqueeze(1), (1,M,1)), 
                                shape=(B, M, N))
        _cbn = _cbn.reshape([B*M, N])

        _cbn, padding_mask = batch_mask_slice(_cbn, in_range_distance.reshape([B*M, N]),
                            number=extract_U, select_mode="seq", padding_mode="zeros") # [B*M, N, 2, 3], [B*M, N] -> [B*M, U, 2, 3]

        chart_domain, chart_scores, normals, chart_calculated_scores = _cbn.get_element("chart_domain", "chart_scores", "normals", "chart_calculated_scores") 
        # [B*M, U, 2, 3], [B*M, U], [B*M, U, 2, 3], [B*M, U]
        return chart_domain, chart_scores, normals, chart_calculated_scores, padding_mask, in_range_distance 
        
    @classmethod
    def soft_mutually_exclusive_coefficient(cls, intersections:Tensor, chart_domain:Tensor, invalid_mask = None):
        """calculate the soft mutually exclusive coefficient of the intersections

        Args:
            intersections (Tensor): [M, U, 2, 3]
            chart_domain (Tensor):  [M, U, 2, 3]
            invalid_mask (Tensor, optional): [M, U]. Defaults to None.

        Returns:
            _type_: _description_
        """
        distances = chart_distance(intersections, chart_domain)   # [M, U]
        distances = torch.clamp(distances - cls.conf_radius, min=0) # [M, U] the distance between the intersection point and the chart domain confident circle
        if invalid_mask is not None:
            distances[invalid_mask] = 1e10
        augmented_distances = torch.zeros((distances.shape[0], distances.shape[1] + 1, ), 
                                          device=distances.device, dtype=distances.dtype) # [M, U+1]
        augmented_distances[:, :-1] = distances
        augmented_distances[:, -1]  = torch.clamp(cls.SME_delta - torch.min(distances, dim=-1).values, min=0) 
        augmented_distances += 1e-10
        raw = cls.SME_eta / augmented_distances
        sme = torch.softmax(raw, -1) # [M, U+1]
        return sme

    @classmethod
    def calculate_score_from_charts(cls,
                              points:Tensor, 
                              chart_domain:Tensor, 
                              normals:Tensor, 
                              expanding_attenuation = False,
                              chart_scores:Optional[Tensor] = None, 
                              chart_calculated_scores:Optional[Tensor] = None,
                              show = False
                              ):
        """calculate the score of the points in the field

        Args:
            points (Tensor):          [BM, 2, 3]
            chart_domain (Tensor):    [BM, U, 2, 3] 
            normals (Tensor):         [BM, U, 2, 3] 
            chart_scores (Tensor):    [BM, U]  
            chart_calculated_scores (Tensor): [BM, U]     

        Raises:
            ValueError: _description_
            NotImplementedError: _description_

        Returns:
            _type_: _description_
        """

        BM = points.shape[0]
        U = chart_domain.shape[-3]

        if chart_scores is not None and chart_calculated_scores is None:
            chart_calculated_scores = force_closure_score(chart_domain, normals) # [B, U]
        elif chart_scores is None and chart_calculated_scores is not None:
            raise ValueError("The chart_scores should not be None when chart_calculated_scores is not None.")
        elif chart_scores is None and chart_calculated_scores is None:
            chart_scores            = torch.ones(chart_domain.shape[:-2], device=points.device, dtype=points.dtype)
            chart_calculated_scores = torch.ones(chart_domain.shape[:-2], device=points.device, dtype=points.dtype)
        elif chart_scores is not None and chart_calculated_scores is not None:
            pass
        
        assert points.shape == (BM, 2, 3), "The shape of points should be [BM, 2, 3]."
        assert chart_domain.shape == (BM, U, 2, 3), "The shape of chart_domain should be [BM, U, 2, 3]."
        assert normals.shape      == (BM, U, 2, 3), "The shape of normals should be [BM, U, 2, 3]."
        assert chart_scores.shape == (BM, U), "The shape of chart_scores should be [BM, U]."
        assert chart_calculated_scores.shape == (BM, U), "The shape of chart_calculated_scores should be [BM, U]."
        padding_mask = torch.zeros([BM, U], dtype=torch.bool, device=points.device) # [BM, U]

        ### 2. make chart defining points ordered
        inner_product   = torch.sum(normals[:, :, 0, :] * normals[:, 0:1, 0, :], dim=-1) # [M, U] 
        # reverse the order of the charts that has minus inner product
        _order_reversing   = inner_product < 0 # [M, U]
        chart_domain[_order_reversing] = chart_domain[_order_reversing][:, [1, 0], :] # [U, 2, 3]
        normals[_order_reversing]      = normals[_order_reversing][:, [1, 0], :]      # [U, 2, 3]

        _order_reversing_points = torch.sum((points[:, 1] - points[:, 0]) * normals[:, 0, 0, :], dim=-1) > 0 # [M]
        points[_order_reversing_points] = points[_order_reversing_points][:, [1,0]] # [M, 2, 3]

        ### 3. calculate intersection of the queryline and the cutplanes
        # 直线上的点：points[0] (假设给定的points是直线上的两个点)
        p_line = points[:, 0] # [M, 3]
        p_line = p_line[:, None, None, :].tile(1, U, 2, 1) # [M, U, 2, 3]
        # 直线的方向向量：points[1] - points[0]
        Direction = points[:, 1] - points[:, 0] # [M, 3]
        Direction = Direction[:, None, None, :].tile(1, U, 2, 1) # [M, U, 2, 3]
        # 计算分子和分母
        numerator   = torch.sum(normals * (chart_domain - p_line), dim=-1)   # [M, U, 2]
        denominator = torch.sum(normals * Direction, dim=-1)                 # [M, U, 2]
        # 检查是否平行（即分母为零）
        t = torch.where(denominator.abs() > 1e-9, numerator / denominator, torch.tensor(float('nan')))   # [M, U, 2]
        # 计算交点
        intersections = p_line + t.unsqueeze(-1) * Direction  # [M, U, 2, 3]

        ### 4. calculate the score of the point in each chart
        calculated_scores = force_closure_score(intersections, normals) # [M, U]
        calculated_scores = calculated_scores / chart_calculated_scores * chart_scores # [M, U]
        calculated_scores[torch.isnan(calculated_scores)] = 0
        calculated_scores[torch.isinf(calculated_scores)] = 0

        ### 5. calculate the influence factor at the intersection point of each chart.
        sme = cls.soft_mutually_exclusive_coefficient(intersections, chart_domain, padding_mask) # [M, U + 1]

        ### 6. calculate the final score of the point by weighted sum of the scores of the charts.
        manifold_score = torch.sum(calculated_scores * sme[:, :-1], dim=-1) / torch.sum(sme, dim=-1) # [M]

        ### 7. Expanding from 4D manifold to 6D space
        if expanding_attenuation:
            # `t` of the chart_domain is 0 and 1, respectively.
            points_t = torch.tensor([0.0, 1.0], device=points.device, dtype=points.dtype) # [2]
            points_t = points_t[None, :].tile(BM, 1) # [M, 2]
            t[padding_mask] = 0
            delta_t  = points_t - torch.sum(t, 1) / torch.sum(~padding_mask, 1, keepdim=True) # [M, 2]
            delta_t[:, 0] = -delta_t[:, 0] # [M, 2]
            delta_distance                  = delta_t * torch.norm(points[:, 1] - points[:, 0], dim=-1, keepdim=True)   # [M, 2]
            delta_distance[torch.isnan(delta_distance)] = 1e10
            expanding_attenuation_factor    = ExpandingAttenuationFunction(a=100, b=0.0001, outer_flat=20)(delta_distance*1000, tolerance=(0.5, 1)) # [M, 2]
            expanding_attenuation_factor    = expanding_attenuation_factor[:, 0] * expanding_attenuation_factor[:, 1] # [M]
            expanding_score = manifold_score * expanding_attenuation_factor # [M]
        else:
            expanding_score = manifold_score

        expanding_score[expanding_score.isnan()] = 0    

        if show:
            # _valid_idx = torch.where(expanding_score > 0.3)[0]
            _valid_idx = torch.where(expanding_score > -1)[0]
            for _idx in _valid_idx[torch.linspace(0, _valid_idx.shape[0]-1, 40, dtype=torch.int32)]:
                print(f"expanding_score: {expanding_score[_idx]}, idx: {_idx}")
                print(f"points: {points[_idx]}")
                geos = cls._show_chart_domain(chart_domain[_idx], normals[_idx], intersections[_idx], points[_idx], with_coord_sys=False, return_geos=True)

                if isinstance(show, tuple):
                    orig_index, augpcd = show
                    pcd = o3d.geometry.PointCloud()
                    pcd.points = o3d.utility.Vector3dVector(augpcd[orig_index[0][_idx]].cpu().numpy())
                    geos.append(pcd)

                o3d.visualization.draw_geometries(geos)
                    
        
        return expanding_score # [BM]

    @classmethod
    def _dilate_sdf_dist(cls, sdf_dist:Tensor, tolarence):
        """dilate the sdf distance

        Args:
            sdf_dist (Tensor): [...]

        Returns:
            sdf_dist (Tensor): [...]
        """
        _posi       = sdf_dist > tolarence
        _nega       = sdf_dist < -tolarence
        _neut       = torch.logical_not(_posi | _nega)
        sdf_dist[_posi] -= tolarence
        sdf_dist[_nega] += tolarence
        sdf_dist[_neut] = 0

        return sdf_dist

    @classmethod
    def _get_intersection_ind(cls, line_dist:Tensor, tolerance:float, mode:Literal["all", "first", "forward_first"] = "all"):
        """
        Args:
            line_dist (Tensor): [..., length, 1]

        Returns:
            forward_intersection_mask (Tensor): [..., length]
            backward_intersection_mask (Tensor): [..., length]
        """
        ### 重新考虑，应该查出每组抓取，一个直线上可能有多个抓取，应当全部提取
        def scan(line_dists:Tensor, positive_contact = True):
            """_summary_

            Args:
                line_dists (Tensor): [PS, length] 
                positive_contact (bool, optional) Defaults to True.
            """
            line_dists = line_dists.unsqueeze(1).tile(1, 2, 1) # [PS, 2, length]
            signed_line_dists = torch.sign(line_dists)  # 二值化 [PS, 2, length]
            signed_line_dists[:, 0, :][signed_line_dists[:, 0, :] == 0] = -1
            signed_line_dists[:, 1, :][signed_line_dists[:, 1, :] == 0] = 1

            kernel = torch.tensor([
                [[1, -1]],  # 卷积核1
                [[-1, 1]]  # 卷积核2
            ], dtype=line_dist.dtype, device=signed_line_dists.device)  # [2, 1, 2]

            ### conv, find contact points
            output = F.conv1d(signed_line_dists, weight=kernel, groups=2, padding=0)  # 不加 padding [PS, 2, length-1]
            Fwd_ctt = F.pad(output[:, 0, :], (0, 1), mode='constant', value=0)  # [PS, length]
            Bwd_ctt = F.pad(output[:, 1, :], (1, 0), mode='constant', value=0)  # [PS, length]
            line_idx = torch.arange(output.shape[0], device=line_dists.device, dtype=torch.int32) # [PS]
            _Fwd_mask = Fwd_ctt > 0
            _Bwd_mask = Bwd_ctt > 0
            Fwd_count = torch.sum(_Fwd_mask, dim=-1, dtype=torch.int32) # [PS]
            Bwd_count = torch.sum(_Bwd_mask, dim=-1, dtype=torch.int32) # [PS]
            Fwd_line_idx = torch.repeat_interleave(line_idx, Fwd_count, dim=0) # [FITRN]
            Bwd_line_idx = torch.repeat_interleave(line_idx, Bwd_count, dim=0) # [BITRN]
            Fwd_ind = torch.stack(torch.where(_Fwd_mask), dim=-1).to(torch.int32) # [FITRN, 2] FITRN >= PS
            Bwd_ind = torch.stack(torch.where(_Bwd_mask), dim=-1).to(torch.int32) # [BITRN, 2] BITRN >= PS
            
            ### combine
            # Fwd
            corrisponding_bwd_count = Bwd_count[Fwd_line_idx] # [FITRN]
            Fwd_ind = Fwd_ind.repeat_interleave(corrisponding_bwd_count, dim=0) # [COMBINED, 2]
            # Bwd
            corrisponding_fwd_count = Fwd_count[Bwd_line_idx] # [BITRN]
            Bwd_ind = Bwd_ind.repeat_interleave(corrisponding_fwd_count, dim=0) # [COMBINED, 2]
            _Bwd_ind_ind = torch.arange(Bwd_ind.shape[0], device=Bwd_ind.device, dtype=torch.int32) # [BITRN]
            _stage_cum = torch.cumsum(corrisponding_bwd_count[corrisponding_bwd_count > 0], dim=-1)
            _stage_cum = torch.roll(_stage_cum, 1)
            _stage_cum[0] = 0
            _stage = torch.zeros_like(_Bwd_ind_ind, dtype=torch.int32)
            _stage[_stage_cum] = torch.roll(Bwd_count[Fwd_line_idx][corrisponding_bwd_count>0], 1)
            _stage[_stage_cum[0]] = 0
            _stage = torch.cumsum(_stage, dim=-1)

            _base = torch.zeros_like(_stage, dtype=torch.int32)
            _all_count = Bwd_count * Fwd_count
            _all_count = _all_count[_all_count > 0]
            _base_cum = torch.cumsum(_all_count, dim=-1)
            _base_cum = torch.roll(_base_cum, 1)
            _base_cum[0] = 0
            _base[_base_cum] = torch.roll(_all_count, 1)
            _base[_base_cum[0]] = 0
            _base = torch.cumsum(_base, dim=-1)

            sorted_arg = torch.argsort((_Bwd_ind_ind - _stage + _base), dim=-1)
            Bwd_ind = Bwd_ind[sorted_arg]
            
            CombinedInd = torch.stack([Fwd_ind, Bwd_ind], dim=1) # [COMBINED, (f, b), (line_idx, point_idx)]
            
            ### filter
            valid = (CombinedInd[..., 1, 1] - CombinedInd[..., 0, 1]) > 0
            CombinedInd = CombinedInd[valid]

            return CombinedInd

        length, D = line_dist.shape[-2:]
        assert D == 1, "The shape of line_dist should be [..., length, 1]."

        line_dist = torch.reshape(line_dist, [-1, length, D]) # [PS, length, D] 
        line_dists = line_dist[..., 0].clone() # [PS, length]
        line_dists = cls._dilate_sdf_dist(line_dists, tolerance)

        # GraspCttInd = scan(line_dists) # [COMBINED, (f, b), (line_idx, point_idx)]
        line_dists = line_dists.unsqueeze(1).tile(1, 2, 1) # [PS, 2, length]
        signed_line_dists = torch.sign(line_dists)  # 二值化 [PS, 2, length]
        signed_line_dists[:, 0, :][signed_line_dists[:, 0, :] == 0] = -1
        signed_line_dists[:, 1, :][signed_line_dists[:, 1, :] == 0] = 1

        kernel = torch.tensor([
            [[1, -1]],  # 卷积核1
            [[-1, 1]]  # 卷积核2
        ], dtype=line_dist.dtype, device=signed_line_dists.device)  # [2, 1, 2]

        ### conv, find contact points
        output = F.conv1d(signed_line_dists, weight=kernel, groups=2, padding=0)  # 不加 padding [PS, 2, length-1]
        Fwd_ctt = F.pad(output[:, 0, :], (0, 1), mode='constant', value=0)  # [PS, length]
        Bwd_ctt = F.pad(output[:, 1, :], (1, 0), mode='constant', value=0)  # [PS, length]
        line_idx = torch.arange(output.shape[0], device=line_dists.device, dtype=torch.int32) # [PS]
        _Fwd_mask = Fwd_ctt > 0
        _Bwd_mask = Bwd_ctt > 0
        Fwd_count = torch.sum(_Fwd_mask, dim=-1, dtype=torch.int32) # [PS]
        Bwd_count = torch.sum(_Bwd_mask, dim=-1, dtype=torch.int32) # [PS]
        # first_contact_only = True
        if mode == "all":
            Fwd_line_idx = torch.repeat_interleave(line_idx, Fwd_count, dim=0) # [FITRN]
            Bwd_line_idx = torch.repeat_interleave(line_idx, Bwd_count, dim=0) # [BITRN]
            Fwd_ind = torch.stack(torch.where(_Fwd_mask), dim=-1).to(torch.int32) # [FITRN, 2] FITRN >= PS
            Bwd_ind = torch.stack(torch.where(_Bwd_mask), dim=-1).to(torch.int32) # [BITRN, 2] BITRN >= PS
            # Fwd
            corrisponding_bwd_count = Bwd_count[Fwd_line_idx] # [FITRN]
            Fwd_ind = Fwd_ind.repeat_interleave(corrisponding_bwd_count, dim=0) # [COMBINED, 2]
            # Bwd
            corrisponding_fwd_count = Fwd_count[Bwd_line_idx] # [BITRN]
            Bwd_ind = Bwd_ind.repeat_interleave(corrisponding_fwd_count, dim=0) # [COMBINED, 2]
            _Bwd_ind_ind = torch.arange(Bwd_ind.shape[0], device=Bwd_ind.device, dtype=torch.int32) # [BITRN]
            _stage_cum = torch.cumsum(corrisponding_bwd_count[corrisponding_bwd_count > 0], dim=-1)
            _stage_cum = torch.roll(_stage_cum, 1)
            _stage_cum[0] = 0
            _stage = torch.zeros_like(_Bwd_ind_ind, dtype=torch.int32)
            _stage[_stage_cum] = torch.roll(Bwd_count[Fwd_line_idx][corrisponding_bwd_count>0], 1)
            _stage[_stage_cum[0]] = 0
            _stage = torch.cumsum(_stage, dim=-1)

            _base = torch.zeros_like(_stage, dtype=torch.int32)
            _all_count = Bwd_count * Fwd_count
            _all_count = _all_count[_all_count > 0]
            _base_cum = torch.cumsum(_all_count, dim=-1)
            _base_cum = torch.roll(_base_cum, 1)
            _base_cum[0] = 0
            _base[_base_cum] = torch.roll(_all_count, 1)
            _base[_base_cum[0]] = 0
            _base = torch.cumsum(_base, dim=-1)

            sorted_arg = torch.argsort((_Bwd_ind_ind - _stage + _base), dim=-1)
            Bwd_ind = Bwd_ind[sorted_arg]
        elif mode == "first":
            Valid_mask = (Fwd_count > 0) & (Bwd_count > 0) # [PS]
            # Valid_line_idx = line_idx[Valid_mask] # [COMBINED]
            _Fwd_mask[~Valid_mask] = False
            _Bwd_mask[~Valid_mask] = False
            Fwd_ind = torch.stack(torch.where(_Fwd_mask), dim=-1).to(torch.int32) # [FITRN, 2] FITRN >= PS
            Bwd_ind = torch.stack(torch.where(_Bwd_mask), dim=-1).to(torch.int32) # [BITRN, 2] BITRN >= PS
            Fwf_ind_line_idx = Fwd_ind[:, 0] # [FITRN]
            Fwd_ind = Fwd_ind[first_in_group(Fwf_ind_line_idx)] # [COMBINED, 2]
            Bwd_ind_line_idx = Bwd_ind[:, 0] # [BITRN]
            Bwd_ind = Bwd_ind[first_in_group(Bwd_ind_line_idx, backward=True)] # [COMBINED, 2]
        elif mode == "forward_first":
            Valid_mask = (Fwd_count > 0) & (Bwd_count > 0) # [PS]
            # 排除bwd在fwd之前的情况
            _Bwd_mask_reversed  = _Bwd_mask.clone()
            _Bwd_mask_reversed  = torch.flip(_Bwd_mask_reversed, dims=[-1]) # [PS, length]
            _Bwd_mask_reversed  = torch.cumsum(_Bwd_mask_reversed, dim=-1) # [PS, length]
            _Bwd_mask_reversed  = torch.flip(_Bwd_mask_reversed, dims=[-1]).bool() # [PS, length]
            _Fwd_mask_m         = torch.cumsum(_Fwd_mask, dim=-1).bool() # [PS, length]
            _Fwd_mask_m         = ~_Fwd_mask_m # [PS, length]
            Valid_mask = Valid_mask & (_Fwd_mask_m.sum(-1) < _Bwd_mask_reversed.sum(-1)) # [PS]
            _Bwd_mask          = (~_Fwd_mask_m) & _Bwd_mask

            _Fwd_mask[~Valid_mask] = False
            _Bwd_mask[~Valid_mask] = False
            Fwd_ind = torch.stack(torch.where(_Fwd_mask), dim=-1).to(torch.int32) # [FITRN, 2] FITRN >= PS
            Bwd_ind = torch.stack(torch.where(_Bwd_mask), dim=-1).to(torch.int32) # [BITRN, 2] BITRN >= PS
            Fwf_ind_line_idx = Fwd_ind[:, 0] # [FITRN]
            Fwd_ind = Fwd_ind[first_in_group(Fwf_ind_line_idx)] # [COMBINED, 2]
            Bwd_ind_line_idx = Bwd_ind[:, 0] # [BITRN]
            Bwd_ind = Bwd_ind[first_in_group(Bwd_ind_line_idx)] # [COMBINED, 2]
        else:
            raise NotImplementedError(f"mode {mode} is not implemented.")


        GraspCttInd = torch.stack([Fwd_ind, Bwd_ind], dim=1) # [COMBINED, (f, b), (line_idx, point_idx)]
        
        ### filter
        valid = (GraspCttInd[..., 1, 1] - GraspCttInd[..., 0, 1]) > 0
        GraspCttInd = GraspCttInd[valid]

        return GraspCttInd

    # @classmethod
    # def _get_intersection_points(cls, BK_, GraspCttInd:Tensor, line_dist:Tensor, line_coord:Tensor):
    #     """_summary_

    #     Args:
    #         BK_ (Tensor):         [COMBINED]  \in [0, LN)
    #         GraspCttInd (Tensor): [COMBINED, (f, b), (line_idx, point_idx)]
    #         line_dist (Tensor):   [LN, length, 1]
    #         line_coord (Tensor):  [LN, length, 3]
    #     """
    #     line_info = torch.concatenate([line_dist, line_coord], dim=-1) # [LN, length, 4]

    #     FwdVC_0   = line_info[GraspCttInd[..., 0, 0], GraspCttInd[..., 0, 1]]     # [COMBINED, 4] VC for Volume Coord
    #     FwdVC_1   = line_info[GraspCttInd[..., 0, 0], GraspCttInd[..., 0, 1] + 1] # [COMBINED, 4] VC for Volume Coord
    #     BwdVC_0   = line_info[GraspCttInd[..., 1, 0], GraspCttInd[..., 1, 1]]     # [COMBINED, 4] VC for Volume Coord
    #     BwdVC_1   = line_info[GraspCttInd[..., 1, 0], GraspCttInd[..., 1, 1] - 1] # [COMBINED, 4] VC for Volume Coord

    #     _unique, _length = torch.unique(BK_[..., 0], return_counts=True)
    #     length = torch.zeros(len(_unique), device=GraspCttInd.device, dtype=torch.int64)
    #     length[_unique] = _length

    #     # combine the forward and backward intersection points to batchized tensor
    #     MAXLEN = torch.max(length).item()
    #     Itrs      = torch.stack([FwdVC_0, FwdVC_1, BwdVC_0, BwdVC_1], dim=-2) # [COMBINED, 4, 4]
    #     Itrs, Itrs_padding_mask = length_equalize_and_stack(Itrs, number=MAXLEN, padding_mode="zeros", count=length) # [BK, MAXLEN, 4, ("dist", "point")], [BK, MAXLEN]
    #     FwdItrs_0_B, FwdItrs_1_B, BwdItrs_0_B, BwdItrs_1_B = [x.squeeze(-2) for x in torch.split(Itrs, 1, dim=-2)] # 4 * [BK, MAXLEN, ("dist", "point")]
    #     FwdItrs_B = (torch.abs(FwdItrs_0_B[..., 0:1]) * FwdItrs_1_B[..., 1:4] + torch.abs(FwdItrs_1_B[..., 0:1]) * FwdItrs_0_B[..., 1:4]) /\
    #          (torch.abs(FwdItrs_0_B[..., 0:1]) + torch.abs(FwdItrs_1_B[..., 0:1])) # [BK, MAXLEN, 3] weighted sum
    #     BwdItrs_B = (torch.abs(BwdItrs_0_B[..., 0:1]) * BwdItrs_1_B[..., 1:4] + torch.abs(BwdItrs_1_B[..., 0:1]) * BwdItrs_0_B[..., 1:4]) /\
    #          (torch.abs(BwdItrs_0_B[..., 0:1]) + torch.abs(BwdItrs_1_B[..., 0:1])) # [BK, MAXLEN, 3]

    #     return FwdItrs_B, BwdItrs_B, Itrs_padding_mask # [BK, MAXLEN, 3], [BK, MAXLEN, 3]

    #     # knn points
    #     _, Fdwidx, FwdNeighbor = knn_points(FwdItrs_B, self.get_AugPcd_item(self, "point"), K = K, lengths1=length, return_nn=True) # [BK, MAXLEN, K, 3]
    #     _, Bwdidx, BwdNeighbor = knn_points(BwdItrs_B, self.get_AugPcd_item(self, "point"), K = K, lengths1=length, return_nn=True) # [BK, MAXLEN, K, 3]
    #     FwdNeighbor_normals = knn_gather(self.get_AugPcd_item(self, "normal"), Fdwidx) # [BK, MAXLEN, K, 3]
    #     BwdNeighbor_normals = knn_gather(self.get_AugPcd_item(self, "normal"), Bwdidx) # [BK, MAXLEN, K, 3]
        
    #     # -> []

    @classmethod
    def _get_intersection_points(cls, GraspCttInd:Tensor, line_dist:Tensor, line_coord:Tensor, line_normals:Optional[Tensor] = None):
        """_summary_

        Args:
            GraspCttInd (Tensor): [COMBINED, (f, b), (line_idx, point_idx)] COMBINED < LN
            line_dist (Tensor):   [LN, length, 1]
            line_coord (Tensor):  [LN, length, 3]
        """
        line_idx_f = GraspCttInd[..., 0, 0].to(torch.int64)
        pidx_f     = GraspCttInd[..., 0, 1].to(torch.int64)
        line_idx_b = GraspCttInd[..., 1, 0].to(torch.int64)
        pidx_b     = GraspCttInd[..., 1, 1].to(torch.int64)

        # dist: [LN,length,1], coord: [LN,length,3]
        f0_d = line_dist[line_idx_f, pidx_f]         # [C,1]
        f1_d = line_dist[line_idx_f, pidx_f + 1]
        b0_d = line_dist[line_idx_b, pidx_b]
        b1_d = line_dist[line_idx_b, pidx_b - 1]

        f0_p = line_coord[line_idx_f, pidx_f]        # [C,3]
        f1_p = line_coord[line_idx_f, pidx_f + 1]
        b0_p = line_coord[line_idx_b, pidx_b]
        b1_p = line_coord[line_idx_b, pidx_b - 1]

        # weighted interpolation (保持你原公式)
        af0 = f0_d.abs(); af1 = f1_d.abs()
        FwdItrs = (af0 * f1_p + af1 * f0_p) / (af0 + af1 + 1e-12)

        ab0 = b0_d.abs(); ab1 = b1_d.abs()
        BwdItrs = (ab0 * b1_p + ab1 * b0_p) / (ab0 + ab1 + 1e-12)

        if line_normals is not None:
            f0_n = line_normals[line_idx_f, pidx_f]        # [C,3]
            f1_n = line_normals[line_idx_f, pidx_f + 1]
            b0_n = line_normals[line_idx_b, pidx_b]
            b1_n = line_normals[line_idx_b, pidx_b - 1]
            FwdItrs_n = (af0 * f1_n + af1 * f0_n) / (af0 + af1 + 1e-12)
            BwdItrs_n = (ab0 * b1_n + ab1 * b0_n) / (ab0 + ab1 + 1e-12)
            return (FwdItrs, BwdItrs), (FwdItrs_n, BwdItrs_n) # [COMBINED, 3], [COMBINED, 3], [COMBINED, 3], [COMBINED, 3]
            # -> []
        else:
            return (FwdItrs, BwdItrs) # [COMBINED, 3], [COMBINED, 3]
            # -> []

    @classmethod
    def _calculate_score(cls, 
                         augpcd:Tensor, 
                         FwdItrs_B:Tensor, 
                         BwdItrs_B:Tensor, 
                         Itrs_padding_mask:Tensor):
        """_summary_

        Args:
            augpcd (Tensor): [BK, N, 3]
            FwdItrs_B (Tensor): [BK, MAXLEN, 3]
            BwdItrs_B (Tensor): [BK, MAXLEN, 3]
            Itrs_padding_mask (Tensor): [BK, MAXLEN]
        """
        BK = augpcd.shape[0]
        assert BK == FwdItrs_B.shape[0] == BwdItrs_B.shape[0] == Itrs_padding_mask.shape[0], "The shape of augpcd, FwdItrs_B, BwdItrs_B, Itrs_padding_mask should be the same."
        assert FwdItrs_B.shape == BwdItrs_B.shape, "The shape of FwdItrs_B and BwdItrs_B should be the same."
        assert FwdItrs_B.shape[:2] == Itrs_padding_mask.shape, "The shape of FwdItrs_B and Itrs_padding_mask should be the same."
        
        K = 3
        MAXLEN = FwdItrs_B.shape[1]
        length = torch.sum(~Itrs_padding_mask, -1) # [BK]
        
        # knn points
        _, Fdwidx, FwdNeighbor = knn_points(FwdItrs_B, cls.get_AugPcd_item(augpcd, "point"), K = K, lengths1=length, return_nn=True) # [BK, MAXLEN, K, 3]
        _, Bwdidx, BwdNeighbor = knn_points(BwdItrs_B, cls.get_AugPcd_item(augpcd, "point"), K = K, lengths1=length, return_nn=True) # [BK, MAXLEN, K, 3]
        FwdNeighbor_normals = knn_gather(cls.get_AugPcd_item(augpcd, "normal"), Fdwidx) # [BK, MAXLEN, K, 3]
        BwdNeighbor_normals = knn_gather(cls.get_AugPcd_item(augpcd, "normal"), Bwdidx) # [BK, MAXLEN, K, 3]
        
        ### calculate score
        # combine the forward and backward intersections as charts
        FwdNeighbor_cat = torch.cat([FwdNeighbor, FwdNeighbor_normals], dim=-1) # [BK, MAXLEN, K, 6]
        BwdNeighbor_cat = torch.cat([BwdNeighbor, BwdNeighbor_normals], dim=-1) # [BK, MAXLEN, K, 6]
        FwdNeighbor_cat = FwdNeighbor_cat.unsqueeze(-2).tile(1,1,1,K,1) # [BK, MAXLEN, K, K, 6]
        BwdNeighbor_cat = BwdNeighbor_cat.unsqueeze(-3).tile(1,1,K,1,1) # [BK, MAXLEN, K, K, 6]

        charts = torch.stack([FwdNeighbor_cat, BwdNeighbor_cat], dim=-2)    # [BK, MAXLEN, K, K, 2, 6]
        charts = torch.reshape(charts, [BK, MAXLEN, K*K, 2, 6])         # [BK, MAXLEN, K*K, 2, 6]
        points = torch.stack([FwdItrs_B, BwdItrs_B], dim=-2)                # [BK, MAXLEN, 2, 3]

        index = torch.where((~Itrs_padding_mask)) # 2 * [?]
        _points = points[index] # [COMBINED, 2, 3]
        _charts = charts[index] # [COMBINED, 2, 6]
        score = cls.calculate_score_from_charts(_points, _charts[..., :3], _charts[..., 3:]) # [COMBINED]

        return score, _points

    @classmethod
    def calcuate_contact_point(cls, line_dist:Tensor, line_coord:Tensor, voxel_size:float, return_idx = False, line_normal:Tensor=None):
        """_summary_

        Args:
            line_dist (Tensor):   [BK, LN, length, 1]
            line_coord (Tensor):  [BK, LN, length, 3]
            voxel_size (float):         voxel size

        Returns:
            ctt_ptn_estimation (Tensor): [BK, LN, MAX_STEP_NUM, 3]
            valid_mask (Tensor): [BK, LN]
        """
        BK, LN, length, _ = line_dist.shape
        device = line_dist.device
        dtype  = line_dist.dtype

        GraspCttInd = cls._get_intersection_ind(line_dist, voxel_size/4, "forward_first") # [COMBINED, (f, b), (line_idx, point_idx)]
        # BK_ind          = torch.arange(BK, device=device, dtype=torch.int32)[:, None].tile(1, LN).reshape((-1,)) # [BK*LN]
        # BK_ind = BK_ind[GraspCttInd[..., 0, 0]] # [COMBINED]

        flat = GraspCttInd[..., 0, 0].to(torch.int64)   # [COMBINED]
        BK_ind = (flat // LN).to(torch.int64)
        LN_idx = (flat - BK_ind * LN).to(torch.int64)   # 或 flat % LN
        
        if line_normal is not None:
            _line_normal = line_normal.reshape((-1, length, 3))
            (FwdItrs, BwdItrs), (FwdItrs_n, BwdItrs_n) =    cls._get_intersection_points(GraspCttInd, 
                                                            line_dist.reshape((-1, length, 1)), 
                                                            line_coord.reshape((-1, length, 3)),
                                                            _line_normal) # [COMBINED, 3], [COMBINED, 3]
            Itrs    = torch.stack([FwdItrs, BwdItrs], dim=-2) # [COMBINED, 2, 3]
            Itrs_n  = torch.stack([FwdItrs_n, BwdItrs_n], dim=-2) # [COMBINED, 2, 3]

            ctt_ptn_estimation = torch.zeros([BK, LN, 2, 3], device=device, dtype=dtype) # [BK, LN]
            ctt_normal_estimation = torch.zeros([BK, LN, 2, 3], device=device, dtype=dtype) # [BK, LN]
            valid_mask         = torch.zeros([BK, LN], device=device, dtype=torch.bool) # [BK, LN]
            LN_idx = GraspCttInd[..., 0, 0]%LN
            ctt_ptn_estimation[BK_ind, LN_idx]      = Itrs
            ctt_normal_estimation[BK_ind, LN_idx]   = Itrs_n
            valid_mask[BK_ind, LN_idx]              = True

            if return_idx:
                return ctt_ptn_estimation, ctt_normal_estimation, valid_mask, (BK_ind, LN_idx)
            else:
                return ctt_ptn_estimation, ctt_normal_estimation, valid_mask
        else:
            (FwdItrs, BwdItrs) =    cls._get_intersection_points(GraspCttInd, 
                                                            line_dist.reshape((-1, length, 1)), 
                                                            line_coord.reshape((-1, length, 3))) # [COMBINED, 3], [COMBINED, 3]
            Itrs    = torch.stack([FwdItrs, BwdItrs], dim=-2) # [COMBINED, 2, 3]

            ctt_ptn_estimation = torch.zeros([BK, LN, 2, 3], device=device, dtype=dtype) # [BK, LN]
            valid_mask         = torch.zeros([BK, LN], device=device, dtype=torch.bool) # [BK, LN]
            LN_idx = GraspCttInd[..., 0, 0]%LN
            ctt_ptn_estimation[BK_ind, LN_idx]   = Itrs
            valid_mask[BK_ind, LN_idx]           = True

            if return_idx:
                return ctt_ptn_estimation, valid_mask, (BK_ind, LN_idx)
            else:
                return ctt_ptn_estimation, valid_mask

    @classmethod
    def calculate_score_for_sampled_lines(cls, augpcd, line_dist:Tensor, line_coord:Tensor, voxel_size:float):
        """_summary_

        Args:
            augpcd    (Tensor):   [BK, N, 3]
            line_dist (Tensor):   [BK, LN, length, 1]
            line_coord (Tensor):  [BK, LN, length, 3]

        Returns:
            line_scores (Tensor): [BK, LN]
            ctt_ptn_estimation (Tensor): [BK, LN, 2, 3]
        """
        # BK, LN, length, _ = line_dist.shape
        # device = line_dist.device
        # dtype  = line_dist.dtype

        # GraspCttInd = cls._get_intersection_ind(line_dist, voxel_size, True) # [COMBINED, (f, b), (line_idx, point_idx)]
        # BK_ind          = torch.arange(BK, device=device, dtype=torch.int32)[:, None].tile(1, LN).reshape((-1,)) # [BK*LN]
        # BK_ind = BK_ind[GraspCttInd[..., 0, 0]] # [COMBINED]
        
        # FwdItrs, BwdItrs = cls._get_intersection_points(GraspCttInd, line_dist.reshape((-1, length, 1)), line_coord.reshape((-1, length, 3))) # [COMBINED, 3], [COMBINED, 3]
        # Itrs = torch.stack([FwdItrs, BwdItrs], dim=-2) # [COMBINED, 2, 3]

        # _unique, _length = torch.unique(BK_ind, return_counts=True) # [BK]
        # length = torch.zeros(BK, device=GraspCttInd.device, dtype=torch.int64)
        # length[_unique] = _length
        # MAXLEN = torch.max(length).item()
        # Itrs, Itrs_padding_mask = length_equalize_and_stack(Itrs, number=MAXLEN, padding_mode="zeros", count=length) # [BK, MAXLEN, 2, 3], [BK, MAXLEN]
        # FwdItrs_B, BwdItrs_B = Itrs[..., 0, :], Itrs[..., 1, :]
        # # combine the forward and backward intersection points to batchized tensor
        
        # score, ctt_ptn = cls._calculate_score(augpcd, FwdItrs_B, BwdItrs_B, Itrs_padding_mask) # [COMBINED], [COMBINED, 2, 3]

        # line_scores = torch.zeros([BK, LN], device=device, dtype=dtype) # [BK, LN]
        # ctt_ptn_estimation = torch.zeros([BK, LN, 2, 3], device=device, dtype=dtype) # [BK, LN]

        # line_scores[BK_ind, GraspCttInd[..., 0, 0]%LN]         = score
        # ctt_ptn_estimation[BK_ind, GraspCttInd[..., 0, 0]%LN]  = ctt_ptn
        # return line_scores, ctt_ptn_estimation

        BK, LN, length, _ = line_dist.shape
        device = line_dist.device
        dtype  = line_dist.dtype

        ctt_ptn_estimation, valid_mask, (BK_ind, LN_idx) = cls.calcuate_contact_point(line_dist, line_coord, 0, return_idx=True) # [BK, LN, 2, 3], [BK, LN]
        Itrs, Itrs_padding_mask = batch_mask_slice(ctt_ptn_estimation, valid_mask, number=torch.max(valid_mask.sum(-1)).item()) # [BK, MAXLEN, 2, 3]
        FwdItrs_B, BwdItrs_B = Itrs[..., 0, :], Itrs[..., 1, :] # [BK, MAXLEN, 3], [BK, MAXLEN, 3]

        score, ctt_ptn = cls._calculate_score(augpcd, FwdItrs_B, BwdItrs_B, Itrs_padding_mask) # [COMBINED], [COMBINED, 2, 3]
        line_scores = torch.zeros([BK, LN], device=device, dtype=dtype) # [BK, LN]
        line_scores[BK_ind, LN_idx]         = score
        ctt_ptn_estimation = torch.zeros([BK, LN, 2, 3], device=device, dtype=dtype) # [BK, LN]
        ctt_ptn_estimation[BK_ind, LN_idx]  = ctt_ptn

        return line_scores, ctt_ptn_estimation

    @classmethod
    def calculate_score_for_sampled_lines_new(cls, line_dist:Tensor, line_coord:Tensor, line_normal:Tensor):
        """_summary_

        Args:
            line_dist (Tensor):   [BK, LN, length, 1]
            line_coord (Tensor):  [BK, LN, length, 3]
            line_normal (Tensor):  [BK, LN, length, 3]

        Returns:
            line_scores (Tensor): [BK, LN]
            ctt_ptn_estimation (Tensor): [BK, LN, 2, 3]
        """
        # BK, LN, length, _ = line_dist.shape
        # device = line_dist.device
        # dtype  = line_dist.dtype

        # GraspCttInd = cls._get_intersection_ind(line_dist, voxel_size, True) # [COMBINED, (f, b), (line_idx, point_idx)]
        # BK_ind          = torch.arange(BK, device=device, dtype=torch.int32)[:, None].tile(1, LN).reshape((-1,)) # [BK*LN]
        # BK_ind = BK_ind[GraspCttInd[..., 0, 0]] # [COMBINED]
        
        # FwdItrs, BwdItrs = cls._get_intersection_points(GraspCttInd, line_dist.reshape((-1, length, 1)), line_coord.reshape((-1, length, 3))) # [COMBINED, 3], [COMBINED, 3]
        # Itrs = torch.stack([FwdItrs, BwdItrs], dim=-2) # [COMBINED, 2, 3]

        # _unique, _length = torch.unique(BK_ind, return_counts=True) # [BK]
        # length = torch.zeros(BK, device=GraspCttInd.device, dtype=torch.int64)
        # length[_unique] = _length
        # MAXLEN = torch.max(length).item()
        # Itrs, Itrs_padding_mask = length_equalize_and_stack(Itrs, number=MAXLEN, padding_mode="zeros", count=length) # [BK, MAXLEN, 2, 3], [BK, MAXLEN]
        # FwdItrs_B, BwdItrs_B = Itrs[..., 0, :], Itrs[..., 1, :]
        # # combine the forward and backward intersection points to batchized tensor
        
        # score, ctt_ptn = cls._calculate_score(augpcd, FwdItrs_B, BwdItrs_B, Itrs_padding_mask) # [COMBINED], [COMBINED, 2, 3]

        # line_scores = torch.zeros([BK, LN], device=device, dtype=dtype) # [BK, LN]
        # ctt_ptn_estimation = torch.zeros([BK, LN, 2, 3], device=device, dtype=dtype) # [BK, LN]

        # line_scores[BK_ind, GraspCttInd[..., 0, 0]%LN]         = score
        # ctt_ptn_estimation[BK_ind, GraspCttInd[..., 0, 0]%LN]  = ctt_ptn
        # return line_scores, ctt_ptn_estimation

        BK, LN, length, _ = line_dist.shape
        device = line_dist.device
        dtype  = line_dist.dtype

        ctt_ptn_estimation, ctt_normal_estimation, valid_mask, (BK_ind, LN_idx) = cls.calcuate_contact_point(line_dist, line_coord, 0, return_idx=True, line_normal=line_normal) # [BK, LN, 2, 3], [BK, LN]
        ctt_ptn_cbn = torch.cat([ctt_ptn_estimation, ctt_normal_estimation], dim=-1) # [BK, LN, 2, 6]
        Itrs, Itrs_padding_mask = batch_mask_slice(ctt_ptn_cbn, valid_mask, number=torch.max(valid_mask.sum(-1)).item()) # [BK, MAXLEN, 2, 6]
        FwdItrs_B, BwdItrs_B    = Itrs[..., 0, :3], Itrs[..., 1, :3] # [BK, MAXLEN, 3], [BK, MAXLEN, 3]
        FwdItrs_nB, BwdItrs_nB  = Itrs[..., 0, 3:], Itrs[..., 1, 3:] # [BK, MAXLEN, 3], [BK, MAXLEN, 3]

        # 计算分数
        # 计算连线方向
        line = BwdItrs_B - FwdItrs_B  # [BK, MAXLEN, 3]
        line = line / (torch.norm(line, dim=-1, keepdim=True) + 1e-12)
        # 计算两端法向与连线的夹角
        Fwd_dot = torch.sum(FwdItrs_nB * (-line), dim=-1)  # [BK, MAXLEN]
        Bwd_dot = torch.sum(BwdItrs_nB * line, dim=-1)  # [BK, MAXLEN]
        # 取夹角较大者，计算其tan值，作为分数
        max_dot = torch.min(Fwd_dot, Bwd_dot)  # [BK, MAXLEN]
        score = 1.1 - (torch.sqrt(1 - max_dot**2) + 1e-12) / torch.abs(max_dot)  # [BK, MAXLEN]
        score = torch.clamp(score, min=0.0, max=1.1)
        line_scores = torch.zeros([BK, LN], device=device, dtype=dtype) # [BK, LN]
        line_scores[BK_ind, LN_idx]         = score[~Itrs_padding_mask][:]

        points = torch.stack([FwdItrs_B, BwdItrs_B], dim=-2)                # [BK, MAXLEN, 2, 3]
        index = torch.where((~Itrs_padding_mask)) # 2 * [?]
        _points = points[index] # [COMBINED, 2, 3]
        ctt_ptn_estimation = torch.zeros([BK, LN, 2, 3], device=device, dtype=dtype) # [BK, LN]
        ctt_ptn_estimation[BK_ind, LN_idx]  = _points

        # score, ctt_ptn = cls._calculate_score(augpcd, FwdItrs_B, BwdItrs_B, Itrs_padding_mask) # [COMBINED], [COMBINED, 2, 3]
        # # TODO ctt_ptn 和 FwdItrs_B, BwdItrs_B 还不完全一样，注意Itrs_padding_mask的含义
        # # line_scores = torch.zeros([BK, LN], device=device, dtype=dtype) # [BK, LN]
        # # line_scores[BK_ind, LN_idx]         = score
        
        # ctt_ptn_estimation = torch.zeros([BK, LN, 2, 3], device=device, dtype=dtype) # [BK, LN]
        # ctt_ptn_estimation[BK_ind, LN_idx]  = ctt_ptn

        return line_scores, ctt_ptn_estimation


    def calculate_score_for_all_lines(self, random_sample_lines_ratio = None):
        """"""
        ### 计算voxels连线与点云表面的交点，也即分数流形的坐标
        def get_intersection_in_volume(volume, volume_coord, GraspCttInd):
            """_summary_

            Args:
                volume (Tensor):       [BK, X, Y, Z, ?]
                volume_coord (Tensor): [BK, LN, length, 3]
                GraspCttInd (Tensor):  [COMBINED, 2, 2] [COMBINED, (f, b), (line_idx, point_idx)]
            """
            Bi = GraspCttInd[..., 0, 0] // LN   # [COMBINED]
            Li = GraspCttInd[..., 0, 0] % LN    # [COMBINED]
            Bi = Bi[:, None].tile(1, 4) # [COMBINED, 4]
            Li = Li[:, None].tile(1, 4) # [COMBINED, 4]
            FwdCttInd_0 = GraspCttInd[..., 0, 1] # [COMBINED]
            FwdCttInd_1 = FwdCttInd_0 + 1
            BwdCttInd_0 = GraspCttInd[..., 1, 1]
            BwdCttInd_1 = BwdCttInd_0 - 1
            CttInd = torch.stack([FwdCttInd_0, FwdCttInd_1, BwdCttInd_0, BwdCttInd_1], dim=-1) # [COMBINED, 4]

            VC = volume_coord[Bi, Li, CttInd] # [COMBINED, 4, 3]

            intersection = volume[Bi, VC[..., 0], VC[..., 1], VC[..., 2]] # [COMBINED, 4, ?]
            return intersection
        # visualize_points(self.get_AugPcd_item(self.augpcd, "point")[0], self.get_AugPcd_item(self.augpcd, "normal")[0], normal_length=0.01)
        K = 3
        DENSTIY_THRESHOLD = 0.001

        volume_coord = self.gen_volume_face_connect_lines(min_length = max(self.cube_shape)//2, ignore_line_on_surface = True) # [FN*(FN-1)/2, length, 3] = [LN, length, 3]
        LN = volume_coord.shape[0]
        if random_sample_lines_ratio:
            LNS = int(LN * random_sample_lines_ratio)
            sampled_indices = torch.randperm(LN)[:LNS]
            volume_coord = volume_coord[sampled_indices]
            LN = LNS
        volume_coord = torch.tile(volume_coord.unsqueeze(0), (self.BK, 1, 1, 1)) # [BK, LN, length, 3]                      
        line_dist    = self.gather_voxel_on_line(self.get_Volume_item(self, "dist"), volume_coord)  # [BK, LN, length, 1]    
        BK_          = torch.arange(self.BK, device=self.device, dtype=torch.int32)[:, None].tile(1, volume_coord.shape[1]).reshape((-1,)) # [BK*LN]

        GraspCttInd = self._get_intersection_ind(line_dist, self.voxel_size) # [COMBINED, (f, b), (line_idx, point_idx)]

        # query intersection points
        BK_ = BK_[GraspCttInd[..., 0, 0]] # [COMBINED]
        BK_ = BK_[:, None].tile(1, 2) # [COMBINED, 2]
        Itrs = get_intersection_in_volume(self.get_Volume_item(self, "dist", "point"), volume_coord, GraspCttInd) # [COMBINED, 4, ("dist", "point")]

        volume_coord_ = torch.reshape(volume_coord, (-1, volume_coord.shape[2], volume_coord.shape[3])) # [BK*LN, length, 3]
        FwdVC_0   = volume_coord_[GraspCttInd[..., 0, 0], GraspCttInd[..., 0, 1]] # [COMBINED, (f,), 3] VC for Volume Coord
        FwdVC_1   = volume_coord_[GraspCttInd[..., 0, 0], GraspCttInd[..., 0, 1] + 1] # [COMBINED, (f,), 3] VC for Volume Coord
        BwdVC_0   = volume_coord_[GraspCttInd[..., 1, 0], GraspCttInd[..., 1, 1]] # [COMBINED, (b,), 3] VC for Volume Coord
        BwdVC_1   = volume_coord_[GraspCttInd[..., 1, 0], GraspCttInd[..., 1, 1] - 1]
        FwdVC   = FwdVC_0.clone()
        FwdVC[torch.abs(Itrs[:, 0, 0]) > torch.abs(Itrs[:, 1, 0])] = FwdVC_1[torch.abs(Itrs[:, 0, 0]) > torch.abs(Itrs[:, 1, 0])]
        BwdVC   = BwdVC_0.clone()
        BwdVC[torch.abs(Itrs[:, 2, 0]) > torch.abs(Itrs[:, 3, 0])] = BwdVC_1[torch.abs(Itrs[:, 2, 0]) > torch.abs(Itrs[:, 3, 0])]
        ctt_VC = torch.stack([FwdVC, BwdVC], dim=-2) # [COMBINED, 2, 3]
        _unique, _length = torch.unique(BK_[..., 0], return_counts=True)
        length = torch.zeros((self.BK,), device=self.device, dtype=torch.int64)
        length[_unique] = _length

        # combine the forward and backward intersection points to batchized tensor
        MAXLEN = torch.max(length).item()
        # _comb_Itrs = torch.stack([FwdItrs_0, FwdItrs_1, BwdItrs_0, BwdItrs_1], dim=-1) # [?, 4, 4]
        Itrs, Itrs_padding_mask = stack_unequal_length(Itrs, number=MAXLEN, padding_mode="zeros", counts=length) # [BK, MAXLEN, 4, ("dist", "point")]
        FwdItrs_0_B, FwdItrs_1_B, BwdItrs_0_B, BwdItrs_1_B = [x.squeeze(-2) for x in torch.split(Itrs, 1, dim=-2)] # 4 * [BK, MAXLEN, ("dist", "point")]
        FwdItrs_B = (torch.abs(FwdItrs_0_B[..., 0:1]) * FwdItrs_1_B[..., 1:4] + torch.abs(FwdItrs_1_B[..., 0:1]) * FwdItrs_0_B[..., 1:4]) /\
             (torch.abs(FwdItrs_0_B[..., 0:1]) + torch.abs(FwdItrs_1_B[..., 0:1])) # [BK, MAXLEN, 3] weighted sum
        BwdItrs_B = (torch.abs(BwdItrs_0_B[..., 0:1]) * BwdItrs_1_B[..., 1:4] + torch.abs(BwdItrs_1_B[..., 0:1]) * BwdItrs_0_B[..., 1:4]) /\
             (torch.abs(BwdItrs_0_B[..., 0:1]) + torch.abs(BwdItrs_1_B[..., 0:1])) # [BK, MAXLEN, 3]

        # knn points
        _, Fdwidx, FwdNeighbor = knn_points(FwdItrs_B, self.get_AugPcd_item(self, "point"), K = K, lengths1=length, return_nn=True) # [BK, MAXLEN, K, 3]
        _, Bwdidx, BwdNeighbor = knn_points(BwdItrs_B, self.get_AugPcd_item(self, "point"), K = K, lengths1=length, return_nn=True) # [BK, MAXLEN, K, 3]
        FwdNeighbor_normals = knn_gather(self.get_AugPcd_item(self, "normal"), Fdwidx) # [BK, MAXLEN, K, 3]
        BwdNeighbor_normals = knn_gather(self.get_AugPcd_item(self, "normal"), Bwdidx) # [BK, MAXLEN, K, 3]
        
        ### calculate score
        # combine the forward and backward intersections as charts
        FwdNeighbor_cat = torch.cat([FwdNeighbor, FwdNeighbor_normals], dim=-1) # [BK, MAXLEN, K, 6]
        BwdNeighbor_cat = torch.cat([BwdNeighbor, BwdNeighbor_normals], dim=-1) # [BK, MAXLEN, K, 6]
        FwdNeighbor_cat = FwdNeighbor_cat.unsqueeze(-2).tile(1,1,1,K,1) # [BK, MAXLEN, K, K, 6]
        BwdNeighbor_cat = BwdNeighbor_cat.unsqueeze(-3).tile(1,1,K,1,1) # [BK, MAXLEN, K, K, 6]

        charts = torch.stack([FwdNeighbor_cat, BwdNeighbor_cat], dim=-2)    # [BK, MAXLEN, K, K, 2, 6]
        charts = torch.reshape(charts, [self.BK, MAXLEN, K*K, 2, 6])        # [BK, MAXLEN, K*K, 2, 6]
        points = torch.stack([FwdItrs_B, BwdItrs_B], dim=-2)                # [BK, MAXLEN, 2, 3]

        index = torch.where((~Itrs_padding_mask)) # 2 * [?]
        _points = points[index] # [COMBINED, 2, 3]
        _charts = charts[index] # [COMBINED, 2, 6]
        score = self.calculate_score_from_charts(_points, _charts[..., :3], _charts[..., 3:]) # [COMBINED]
        # score = self.calculate_score_from_charts(_points, _charts[..., :3], _charts[..., 3:], show=(index, self.augpcd[..., :3])) # [COMBINED]

        ### collision detection
        ctt_dir = torch.stack([FwdNeighbor_normals[..., 0, :], BwdNeighbor_normals[..., 0, :]], dim=-2) # [BK, MAXLEN, 2, 3] only use the first neighbor
        ctt_dir = ctt_dir[~Itrs_padding_mask] # [COMBINED, (f, b), 3]
        ctt_dir = quatify_normal(ctt_dir, 3)  # [COMBINED, (f, b), 3]
        ctt_dir = (-ctt_dir).to(torch.int32)
        (ctt_fw_neighbor, ctt_fw_neighbor_dist) =\
            self._query_contact_neighbor(
                ctt_VC, 
                ctt_dir, 
                self._dilate_sdf_dist(self.get_Volume_item(self, "dist").squeeze(-1).clone(), self.voxel_size / 4), 
                BK_) # [COMBINED, (f, b), neighbor_num, 3], [COMBINED, (f, b), neighbor_num]
        collision_count = torch.sum(ctt_fw_neighbor_dist <= DENSTIY_THRESHOLD, (-1, -2))
        collision_mask  = collision_count > 2 # [COMBINED]
        
        line_id = GraspCttInd[..., 0, 0] # [COMBINED]
        score_temp = score.clone()
        score_temp[collision_mask] = 0
        _sorted_score_idx = torch.argsort(score_temp, descending=True)       # [COMBINED]
        _sorted_score_idx = resort_sorted_arg_in_group(line_id, _sorted_score_idx)   # [COMBINED]
        
        # 排除同一直线上的多个抓取，只保留分数最高的。
        score = score[_sorted_score_idx] # [COMBINED]
        best, best_line_id = first_in_group(line_id, return_group_ids=True) # [BEST]
        
        results = torch.zeros((self.BK * LN, 1 + 1 + 2), dtype=torch.float32, device=self.device) # [BK, LN, (score, collision, ctt_idx(2))]
        results[best_line_id, 0]    = score[best]
        results[best_line_id, 1]    = collision_mask[best].float()
        results[best_line_id, 2:4] = GraspCttInd[best][:, :, 1].float()
        
        results = torch.reshape(results, (self.BK, LN, -1)) # [BK, LN, 4]

        # self.visualize_volume(self.volume[0], self.augpcd[0])
        ##visualize
        # _dists = line_dist[..., 0].reshape(-1, line_dist.shape[-2])[GraspCttInd[..., 0, 0]]
        # for b, vc, nvc, d, normal, cc, s in zip(BK_, ctt_VC, ctt_fw_neighbor, _dists, ctt_dir, collision_count, score):
        #     b = b[0]
        #     pcd = self.augpcd[b].clone()
        #     o3dpcd = o3d.geometry.PointCloud()
        #     o3dpcd.points = o3d.utility.Vector3dVector(pcd[..., :3].cpu().numpy())

        #     tc1  = self.volume[b, vc[0, 0], vc[0, 1], vc[0, 2], self.get_VolumeD_slice("point")] # [3]
        #     tc2  = self.volume[b, vc[1, 0], vc[1, 1], vc[1, 2], self.get_VolumeD_slice("point")] # [3]

        #     spheres = []
        #     sphere_1 = o3d.geometry.TriangleMesh.create_sphere(radius=0.0015)
        #     sphere_1.translate(tc1.cpu().numpy())
        #     sphere_1.paint_uniform_color([1, 0, 0])
        #     sphere_2 = o3d.geometry.TriangleMesh.create_sphere(radius=0.0015)
        #     sphere_2.translate(tc2.cpu().numpy())
        #     sphere_2.paint_uniform_color([0, 0, 1])
        #     spheres.append(sphere_1)
        #     spheres.append(sphere_2)

        #     arrow1 = visualize_arrows(tc1, normal[0] / 100, scale=0.002)
        #     arrow2 = visualize_arrows(tc2, normal[1] / 100, scale=0.002)

        #     nvc = torch.reshape(nvc, (-1, 3))
        #     for _nvc in nvc:
        #         _tnvc = self.volume[b, _nvc[0], _nvc[1], _nvc[2], self.get_VolumeD_slice("point")] # [3]
        #         sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.001)
        #         sphere.translate(_tnvc.cpu().numpy())
        #         sphere.paint_uniform_color([0.5, 0.5, 0.5])
        #         spheres.append(sphere)

        #     print("score: ", s)
        #     print(d)
        #     print(cc)
        #     o3d.visualization.draw_geometries([*spheres, o3dpcd] + arrow1 + arrow2)

        # ### 
        if random_sample_lines_ratio:
            return results, volume_coord, sampled_indices # [BK, LN, 4], [BK, LN, length, 3]
        else:
            return results, volume_coord

    # endregion

def down_sample_scene():#
    from pytorch3d.ops import sample_farthest_points, estimate_pointcloud_normals
    import os
    from tqdm import tqdm

    cttgn = CttGraspNet(os.path.dirname(DSS_DIR))
    
    for sceneId in tqdm(range(0, 190)):    
        name = "{:03d}".format(sceneId)
        objs = cttgn.loadSceneModel(sceneId, "kinect", 0, align=True) # [N, 3]
        scene   = np.concatenate([np.array(x.points) for x in objs], axis=0) # [N, 3]
        normals = np.concatenate([np.array(x.normals) for x in objs], axis=0)
        scene   = torch.tensor(scene, dtype=torch.float32, device='cuda')[None, ...] # [1, N, 3]
        normals = torch.tensor(normals, dtype=torch.float32, device='cuda')[None, ...] # [1, N, 3]
        
        K = int(scene.shape[1]) // 128 # 4096 * 6 = 24576

        _, index = sample_farthest_points(scene, K = K)
        points = scene[0, index][0]
        normals = normals[0, index][0]

        os.makedirs(DSS_DIR, exist_ok=True)
        np.savez(os.path.join(DSS_DIR, name), points=points.cpu().numpy(),
                  normals=normals.cpu().numpy())

# region: network


def _load_from_state_dict(module_obj:Module, state_dict, prefix, local_metadata, strict,
                            missing_keys, unexpected_keys, error_msgs):
    r"""Copy parameters and buffers from :attr:`state_dict` into only this module, but not its descendants.

    This is called on every submodule
    in :meth:`~torch.nn.Module.load_state_dict`. Metadata saved for this
    module in input :attr:`state_dict` is provided as :attr:`local_metadata`.
    For state dicts without metadata, :attr:`local_metadata` is empty.
    Subclasses can achieve class-specific backward compatible loading using
    the version number at `local_metadata.get("version", None)`.
    Additionally, :attr:`local_metadata` can also contain the key
    `assign_to_params_buffers` that indicates whether keys should be
    assigned their corresponding tensor in the state_dict.

    .. note::
        :attr:`state_dict` is not the same object as the input
        :attr:`state_dict` to :meth:`~torch.nn.Module.load_state_dict`. So
        it can be modified.

    Args:
        state_dict (dict): a dict containing parameters and
            persistent buffers.
        prefix (str): the prefix for parameters and buffers used in this
            module
        local_metadata (dict): a dict containing the metadata for this module.
            See
        strict (bool): whether to strictly enforce that the keys in
            :attr:`state_dict` with :attr:`prefix` match the names of
            parameters and buffers in this module
        missing_keys (list of str): if ``strict=True``, add missing keys to
            this list
        unexpected_keys (list of str): if ``strict=True``, add unexpected
            keys to this list
        error_msgs (list of str): error messages should be added to this
            list, and will be reported together in
            :meth:`~torch.nn.Module.load_state_dict`
    """
    for hook in module_obj._load_state_dict_pre_hooks.values():
        hook(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

    persistent_buffers = {k: v for k, v in module_obj._buffers.items() if k not in module_obj._non_persistent_buffers_set}
    local_name_params = itertools.chain(module_obj._parameters.items(), persistent_buffers.items())
    local_state = {k: v for k, v in local_name_params if v is not None}
    assign_to_params_buffers = local_metadata.get("assign_to_params_buffers", False)
    use_swap_tensors = torch.__future__.get_swap_module_params_on_conversion()

    for name, param in local_state.items():
        key = prefix + name
        if key in state_dict:
            input_param = state_dict[key]
            if not torch.overrides.is_tensor_like(input_param):
                error_msgs.append(f'While copying the parameter named "{key}", '
                                    'expected torch.Tensor or Tensor-like object from checkpoint but '
                                    f'received {type(input_param)}'
                                    )
                continue

            # This is used to avoid copying uninitialized parameters into
            # non-lazy modules, since they dont have the hook to do the checks
            # in such case, it will error when accessing the .shape attribute.
            is_param_lazy = torch.nn.parameter.is_lazy(param)
            # Backward compatibility: loading 1-dim tensor from 0.3.* to version 0.4+
            if not is_param_lazy and len(param.shape) == 0 and len(input_param.shape) == 1:
                input_param = input_param[0]

            if not is_param_lazy and input_param.shape != param.shape:
                # local shape should match the one in checkpoint
                ### OVERRIDE
                padding_shape = []
                for i in range(len(param.shape)):
                    if i == 1:
                        assert param.shape[i] > input_param.shape[i], f"only the input channel can be different, but {param.shape} != {input_param.shape}"
                        padding_shape.append(param.shape[i] - input_param.shape[i])
                    else:
                        assert param.shape[i] == input_param.shape[i], f"only the input channel can be different, but {param.shape} != {input_param.shape}"
                        padding_shape.append(input_param.shape[i])

                _padding = torch.zeros(padding_shape, device=input_param.device, dtype=input_param.dtype)
                nn.init.kaiming_normal_(
                    _padding,
                    mode="fan_out",
                    nonlinearity="relu"
                )
                
                input_param = torch.concatenate(
                    [input_param, _padding], dim=1
                )

                # error_msgs.append('size mismatch for {}: copying a param with shape {} from checkpoint, '
                #                     'the shape in current model is {}.'
                #                     .format(key, input_param.shape, param.shape))
                # continue

            if param.is_meta and not input_param.is_meta and not assign_to_params_buffers:
                warnings.warn(f'for {key}: copying from a non-meta parameter in the checkpoint to a meta '
                                'parameter in the current model, which is a no-op. (Did you mean to '
                                'pass `assign=True` to assign items in the state dictionary to their '
                                'corresponding key in the module instead of copying them in place?)')

            try:
                with torch.no_grad():
                    if use_swap_tensors:
                        new_input_param = param.module_load(input_param, assign=assign_to_params_buffers)
                        if id(new_input_param) == id(input_param) or id(new_input_param) == id(param):
                            raise RuntimeError("module_load returned one of self or other, please .detach() "
                                                "the result if returning one of the inputs in module_load")
                        if (isinstance(param, torch.nn.Parameter)):
                            if not isinstance(new_input_param, torch.nn.Parameter):
                                new_input_param = torch.nn.Parameter(new_input_param, requires_grad=param.requires_grad)
                            else:
                                new_input_param.requires_grad_(param.requires_grad)
                        torch.utils.swap_tensors(param, new_input_param)
                        del new_input_param
                    elif assign_to_params_buffers:
                        # Shape checks are already done above
                        if (isinstance(param, torch.nn.Parameter)):
                            if not isinstance(input_param, torch.nn.Parameter):
                                input_param = torch.nn.Parameter(input_param, requires_grad=param.requires_grad)
                            else:
                                input_param.requires_grad_(param.requires_grad)
                        setattr(module_obj, name, input_param)
                    else:
                        param.copy_(input_param)
            except Exception as ex:
                action = "swapping" if use_swap_tensors else "copying"
                error_msgs.append(f'While {action} the parameter named "{key}", '
                                    f'whose dimensions in the model are {param.size()} and '
                                    f'whose dimensions in the checkpoint are {input_param.size()}, '
                                    f'an exception occurred : {ex.args}.'
                                    )
        elif strict:
            missing_keys.append(key)

    extra_state_key = prefix + _EXTRA_STATE_KEY_SUFFIX
    if getattr(module_obj.__class__, "set_extra_state", Module.set_extra_state) is not Module.set_extra_state:
        if extra_state_key in state_dict:
            module_obj.set_extra_state(state_dict[extra_state_key])
        elif strict:
            missing_keys.append(extra_state_key)
    elif strict and (extra_state_key in state_dict):
        unexpected_keys.append(extra_state_key)

    if strict:
        for key in state_dict.keys():
            if key.startswith(prefix) and key != extra_state_key:
                input_name = key[len(prefix):]
                input_name = input_name.split('.', 1)[0]  # get the name of param/buffer/child
                if input_name not in module_obj._modules and input_name not in local_state:
                    unexpected_keys.append(key)


class Conv1d_Block(torch.nn.Module):
    def __init__(self, inp_feat, out_feat, kernel=3, stride=1, padding=1, ):
        super(Conv1d_Block, self).__init__()
        self.conv1d = torch.nn.Conv1d(inp_feat, out_feat, kernel_size=kernel, stride=stride, padding=padding)
        self.bn = torch.nn.BatchNorm1d(out_feat)
        self.activation = torch.nn.ReLU()

    def forward(self, x:Tensor):
        x = self.conv1d(x)
        x = self.bn(x)
        x = self.activation(x)
        return x

class AttentionPooling(torch.nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn_weights = torch.nn.Linear(hidden_dim, 1)

    def forward(self, features, mask):
        mask = mask.unsqueeze(-1)  # [B, N] → [B, N, 1]
        attn_scores = self.attn_weights(features).squeeze(-1)  # [B, N]
        attn_scores = attn_scores.masked_fill(mask.squeeze(-1) == 1, float("-inf"))
        attn_probs = F.softmax(attn_scores, dim=1)  # [B, N]
        attn_probs = attn_probs.unsqueeze(-1)  # [B, N, 1]
        return (features * attn_probs).sum(dim=1)  # [B, C]

class _Base_GPCDataset(torch.utils.data.Dataset, abc.ABC):
    dss_dir_name = "downsampled_scenes"

    def __init_subclass__(cls, *args, **kwargs):
        super().__init_subclass__(*args, **kwargs)
        def init_decorator(init_func):
            def new_init(self:_Base_GPCDataset, *args, **kwargs):
                init_func(self, *args, **kwargs)
                if self._check_completion and self.__class__ == cls:
                    self._generate_down_sample_scene()
            return new_init
        cls.__init__ = init_decorator(cls.__init__)

    def __init__(self, root, check_completion = True, _return_input_2d = False, **kwargs):
        super().__init__()
        self.root = root
        # super().__init__(**kwargs)
        self.zip_dir = os.path.join(self.root, self.__class__.__name__ + "_zip_data")
        self.use_zip = True

        self.DSS_DIR = os.path.join(self.root, self.dss_dir_name) # downsampled scenes dir
        self.scene_cache:dict[int, tuple[Tensor, Tensor]] = {}
        self.scene_cache_unused_count:dict[int, int] = {}

        self._return_input_2d = _return_input_2d

        self.SKIP_SAMPLE = 1

        self._check_completion = check_completion

        # if check_completion:
        #     self._generate_down_sample_scene()

    @staticmethod
    def _pca_2d_transform(points: torch.Tensor):
        """
        对2D点云进行PCA，找到正交主轴，并将点云变换到主轴坐标系下。

        参数:
            points: (N, 2) 形状的2D点云数据张量

        返回:
            mean: (2,) 点云的均值（质心）
            components: (2, 2) 主轴矩阵，每列是一个单位向量（按主成分顺序排序）
            explained_variance: (2,) 每个主轴对应的特征值
            transformed: (N, 2) 点云在主轴坐标系下的新表示
        """
        # 1. 去中心化
        mean = points.mean(dim=0)
        centered = points - mean

        # 2. 协方差矩阵
        cov = centered.T @ centered / (points.shape[0] - 1)

        # 3. 特征分解
        eigvals, eigvecs = torch.linalg.eigh(cov)

        # 4. 降序排序
        idx = torch.argsort(eigvals, descending=True)
        eigvals = eigvals[idx]
        eigvecs = eigvecs[:, idx]

        # 5. 变换到主轴坐标系
        transformed = centered @ eigvecs

        return mean, eigvecs, eigvals, transformed

    @classmethod
    def calc_input_aug_pcd(cls, rgb: Tensor, depth: Tensor, intr: Tensor, Ts_Cn_in_T: Tensor,
                                crop_bbox: Tensor, sample_num: int = 2**17, depth_scale: float = 0.001, 
                                radius: float = 0.06, add_table = False, feature:Optional[Tensor] = None):
        """_summary_

        Args:
            rgb (Tensor): [H, W, 3] or [B, H, W, 3]
            depth (Tensor): [H, W] or [B, H, W]
            intr (Tensor): [3, 3] or [B, 3, 3]
            Ts_Cn_in_T (Tensor): [4, 4] or [B, 4, 4]
            crop_bbox (Tensor): [4] or [6] or [B, 4] or [B, 6] or [H, W] or [B, H, W]
            crop_type (Literal[&quot;2d&quot;, &quot;3d&quot;], optional): Defaults to &quot;3d&quot;. # [x1, y1, x2, y2] or [x1, y1, z1, x2, y2, z2]
            sample_num (int, optional): _description_. Defaults to 2**16. or [B]

        Returns:
            _type_: _description_
        """

        device = rgb.device
        assert rgb.device == depth.device == intr.device == Ts_Cn_in_T.device == crop_bbox.device, "The device of input should be the same."

        single_scene = False
        if len(rgb.shape) == 3:
            assert rgb.ndim == 3 and rgb.shape[-1] == 3, "The shape of rgb should be [H, W, 3] if the input is single scene."
            assert depth.ndim == 2 or depth.ndim == 3, "The shape of depth should be [H, W] if the input is single scene."
            assert intr.shape == (3, 3), "The shape of intr should be [3, 3] if the input is single scene."
            assert Ts_Cn_in_T.shape == (4, 4), "The shape of Ts_Cn_in_T should be [4, 4] if the input is single scene."
            rgb         = rgb[None, ...]        # [1, H, W, 3]
            depth       = depth[None, ..., None]# [1, H, W, 1]
            intr        = intr[None, ...]       # [1, 3, 3]
            Ts_Cn_in_T  = Ts_Cn_in_T[None, ...] # [1, 4, 4]
            crop_bbox   = crop_bbox[None, ...]  # [1, 4] or [1, 6]
            single_scene = True
        elif len(rgb.shape) == 4:
            assert rgb.ndim == 4 and rgb.shape[-1] == 3, "The shape of rgb should be [B, H, W, 3] if the input is batched scenes."
            assert depth.ndim == 3 or depth.ndim == 4, "The shape of depth should be [B, H, W] if the input is batched scenes."
            assert intr.ndim == 3 and intr.shape[-2:] == (3, 3), "The shape of intr should be [3, 3] if the input is batched scenes."
            assert Ts_Cn_in_T.ndim == 3 and  Ts_Cn_in_T.shape[-2:] == (4, 4), "The shape of Ts_Cn_in_T should be [4, 4] if the input is batched scenes."
            if depth.shape[0] == rgb.shape[0] == 1 and depth.ndim == 3:
                depth = depth[..., None]

        B, H, W = rgb.shape[:3]
        if crop_bbox.shape[-1] == 4:
            crop_type = "2d"
        elif crop_bbox.shape[-1] == 6:
            crop_type = "3d"
        elif crop_bbox.shape[-2:] == (H, W):
            crop_type = "2d_mask"
        else:
            raise ValueError("Invalid shape of crop_bbox.")

        ### load input scene
        normal_map, pcd_map = depth_to_normal_map(depth.float(), intr.float(), depth_scale, return_pcd_map=True)  # [B, H, W, 3]
        rgb = rgb.reshape(B, -1, 3)  # [B, H*W, 3]
        normal = normal_map.reshape(B, -1, 3)  # [B, H*W, 3]
        pcd = pcd_map.reshape(B, -1, 3)  # [B, H*W, 3]
        
        # move the points under the table to the table surface
        inv_Ts_Cn_in_T = torch.inverse(Ts_Cn_in_T)
        table_plane_orig = inv_Ts_Cn_in_T[..., :3, 3] # [B, 3]
        table_plane_norm = transform_points(torch.tensor(np.array([0, 0, 1.0]), device=device, dtype=torch.float32)[None, :], inv_Ts_Cn_in_T, "R") # [B, 3]
        offset_plane_point1 = table_plane_orig - table_plane_norm * 0.1
        _t1 = torch.sum(table_plane_orig * table_plane_norm, dim=-1, keepdim=True) / torch.sum(pcd*table_plane_norm.unsqueeze(1), dim=-1)  # [B, H*W]
        _t2 = torch.sum(offset_plane_point1 * table_plane_norm, dim=-1, keepdim=True) / torch.sum(pcd*table_plane_norm.unsqueeze(1), dim=-1)  # [B, H*W]
        underneath          = (_t1 < 1.0) & (_t2 > 1.0)  # [B, H*W, 3]
        underneath_faraway  = _t2 < 1.0
        pcd[underneath]     = pcd[underneath]*_t1[underneath].unsqueeze(-1)
        pcd[underneath_faraway] = 0.0
        pcd_map  = torch.reshape(pcd, (B, H, W, 3))  # [B, H, W, 3]

        input_aug_pcd = torch.cat([pcd, normal, rgb], dim=-1)  # [B, H*W, 9]
        Ts_Cn_in_T = Ts_Cn_in_T.to(dtype=torch.float32)  # [B, 4, 4]

        if crop_type == "2d" or crop_type == "2d_mask":
            if crop_type == "2d":
                assert  torch.all(crop_bbox[:, 0] < crop_bbox[:, 2]) and \
                        torch.all(crop_bbox[:, 1] < crop_bbox[:, 3]), "Invalid 2d crop_bbox."
                _border = 5
                crop_bbox = crop_bbox.long()
                crop_bbox[..., 0] -= _border
                crop_bbox[..., 1] -= _border
                crop_bbox[..., 2] += _border
                crop_bbox[..., 3] += _border
                crop_bbox = torch.clip(crop_bbox,  torch.tensor([0, 0, 0, 0], device=device), torch.tensor([W, H, W, H], device=device))
                _inrange_mask = torch.zeros_like(depth, dtype=torch.bool, device=device) # [B, H, W]

                y_grid, x_grid = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing="ij") # [H, W]

                # 扩展网格用于 batch 计算
                x_grid = x_grid.unsqueeze(0).expand(B, -1, -1)  # [B, H, W]
                y_grid = y_grid.unsqueeze(0).expand(B, -1, -1)  # [B, H, W]

                # 判断像素是否在 bbox 内
                in_x = (x_grid >= crop_bbox[:, None, None, 0]) & (x_grid < crop_bbox[:, None, None, 2])
                in_y = (y_grid >= crop_bbox[:, None, None, 1]) & (y_grid < crop_bbox[:, None, None, 3])

                _inrange_mask = in_x & in_y  # [B, H, W]
            else:
                _inrange_mask = crop_bbox

            _inrange = _inrange_mask.reshape(B, -1)  # [B, H*W]
        elif crop_type == "3d":
            assert  torch.all(crop_bbox[:, 0] < crop_bbox[:, 3]) and \
                    torch.all(crop_bbox[:, 1] < crop_bbox[:, 4]) and \
                    torch.all(crop_bbox[:, 2] < crop_bbox[:, 5]), "Invalid 3d crop_bbox."
            # 旋转到桌面坐标系
            input_aug_pcd = LocalVolume.transform_augpcd(input_aug_pcd, Ts_Cn_in_T)
            # 裁剪
            _points = input_aug_pcd[..., LocalVolume.get_AugPcdC_slice("point")]  # [B, H*W, 3]
            _inrange = (_points[..., 0] > crop_bbox[..., 0] - radius) & \
                       (_points[..., 1] > crop_bbox[..., 1] - radius) & \
                       (_points[..., 2] > crop_bbox[..., 2] - radius) & \
                       (_points[..., 0] < crop_bbox[..., 3] + radius) & \
                       (_points[..., 1] < crop_bbox[..., 4] + radius) & \
                       (_points[..., 2] < crop_bbox[..., 5] + radius)  # [B, H*W]

        # # 点云降采样 带权重的随机采样
        # depth_mag_x, depth_mag_y = torch.gradient(depth, dim=(-3, -2))  # [B, H, W, 1], [B, H, W, 1]
        # depth_mag = torch.sqrt(depth_mag_x**2 + depth_mag_y**2 + 1e-9)  # [B, H, W, 1]
        # outlier_threshold = depth_mag[depth_mag < 100].mean() + 2 * depth_mag[depth_mag < 100].std()

        # probability = depth_mag.clone()  # [H, W]
        # probability[probability > outlier_threshold] = 0
        # probability = probability / probability.sum()  # [H, W]
        # probability = probability.reshape(B, -1)  # [B, H*W]
        # probability[~_inrange] = 0
        # if isinstance(sample_num, Tensor):
        #     sample_num = torch.mean(sample_num.float()).long().item()
        # _sampled_idx = torch.multinomial(probability, sample_num, replacement=False)

        # input_aug_pcd = torch.gather(input_aug_pcd, 1, _sampled_idx[..., None].expand(-1, -1, 9))  # [B, N, 9]

        # 修改桌面下方较近的点，排除桌面下方的点
        _inrange = _inrange & (depth > 0).reshape(B, -1) & (~normal_map.isnan().any(-1)).reshape(B, -1) # [B, H*W]
        input_aug_pcd_sample_num = int(sample_num*0.85) if add_table else sample_num
        input_aug_pcd, input_padding_mask = batch_mask_slice(input_aug_pcd, _inrange, number=input_aug_pcd_sample_num, select_mode="random")  # [B, N, 9], [B, N]
        if feature is not None:
            feature, _ = batch_mask_slice(feature, _inrange, number=input_aug_pcd_sample_num)  # [B, N, F], [B, N]
        if crop_type == "2d" or crop_type == "2d_mask":
            # 旋转到桌面坐标系
            input_aug_pcd[..., :9] = LocalVolume.transform_augpcd(input_aug_pcd[..., :9], Ts_Cn_in_T)
        # 添加桌面
        if add_table:
            table_aug_pcd, table_padding_mask = \
                calc_table_batch(input_aug_pcd[..., LocalVolume.get_AugPcdC_slice("point")],
                                input_padding_mask,
                                step=0.003,
                                max_table_pn=sample_num - ((~input_padding_mask).sum(-1))) # [B, TN, 9], [B, TN]

            input_aug_pcd_wt, input_wt_padding_mask = concat_stacked_unequal_length([input_aug_pcd, table_aug_pcd], [input_padding_mask, table_padding_mask], number=sample_num)  # [B, sample_num, 9] or [B, sample_num, 9+F]
            if feature is not None:
                table_pcd_feature = torch.zeros((table_aug_pcd.shape[0], table_aug_pcd.shape[1], feature.shape[2]), device=table_aug_pcd.device) # [B, TN, F]
                pcd_feature_wt, _ = concat_stacked_unequal_length([feature, table_pcd_feature], [input_padding_mask, table_padding_mask], number=sample_num)  # [B, N, F]
        else:
            pcd_feature_wt          = feature
            input_aug_pcd_wt        = input_aug_pcd
            input_wt_padding_mask   = input_padding_mask

        # table_aug_pcd_list = []
        # for b in range(B):
        #     points, normals, colors = cls.add_table(
        #         input_aug_pcd[b][[~input_padding_mask[b]]][:, LocalVolume.get_AugPcdC_slice("point")],
        #         input_aug_pcd[b][[~input_padding_mask[b]]][:, LocalVolume.get_AugPcdC_slice("normal")],
        #         step=0.003,
        #         colors=input_aug_pcd[b][[~input_padding_mask[b]]][:, LocalVolume.get_AugPcdC_slice("color")],
        #         return_table_only = True,
        #         max_table_pn=input_padding_mask[b].sum()
        #     )
        #     table_aug_pcd = torch.cat([points, normals, colors], dim=-1)  # [INPUT_PN, 9]  with table
        #     table_aug_pcd_list.append(table_aug_pcd)
        # table_aug_pcd, table_padding_mask       = stack_unequal_length(table_aug_pcd_list, sample_num)  # [B, N, 9]
        # input_aug_pcd_wt, input_wt_padding_mask = concat_stacked_unequal_length([input_aug_pcd, table_aug_pcd], [input_padding_mask, table_padding_mask], number=sample_num)  # [B, N, 9]
        # input_aug_pcd_wt, input_wt_padding_mask = input_aug_pcd, input_padding_mask

        input_wt_valid_mask = (~input_wt_padding_mask)
        if single_scene:
            input_aug_pcd_wt = input_aug_pcd_wt[0]
            input_wt_valid_mask = input_wt_valid_mask[0]
            pcd_map = pcd_map[0]
            pcd_feature_wt = pcd_feature_wt[0] if feature is not None else None

        if feature is not None:
            return input_aug_pcd_wt, input_wt_valid_mask, pcd_map, pcd_feature_wt
        else:
            return input_aug_pcd_wt, input_wt_valid_mask, pcd_map

    @abc.abstractmethod
    def _get_down_sampled_scene_path(self, sceneId:int):
        pass

    @abc.abstractmethod
    def _get_down_sampled_scene_visibility_path(self, sceneId:int, annId:int):
        pass

    @abc.abstractmethod
    def _img_size(self):
        pass

    @abc.abstractmethod
    def _load_objs(self, sceneId:int, load_mesh = True, return_obj_ids:bool = False) -> tuple[list[o3d.geometry.TriangleMesh], list[int]]:
        # return tuple[Mesh]
        pass

    @abc.abstractmethod
    def load_rgb(self, sceneId:int, annId:int) -> str:
        """_summary_

        Args:
            sceneId (int): _description_
            annId (int): _description_

        Returns:
            str: _description_
        """
        pass
    
    @abc.abstractmethod
    def load_depth(self, sceneId:int, annId:int) -> str:
        """_summary_

        Args:
            sceneId (int): _description_
            annId (int): _description_

        Returns:
            str: _description_
        """
        pass

    @abc.abstractmethod
    def load_intr(self, sceneId:int):
        # return ndarray [3, 3]
        pass

    @abc.abstractmethod
    def load_mask(self, sceneId:int, annId:int, scene_mask:bool = True) -> np.ndarray:
        """_summary_

        Args:
            sceneId (int): _description_
            annId (int): _description_

        Returns:
            np.ndarray: _description_
        """
        pass

    @abc.abstractmethod
    def load_T_Cn_in_T(self, sceneId:int, annId:int):
        pass

    @abc.abstractmethod
    def get_save_path(self, save_folder:str, idx:int) -> str:
        pass

    @abc.abstractmethod
    def _get_scene_list(self)->list[int]:
        pass
    
    @abc.abstractmethod
    def _get_annId_num(self, sceneId:int)->int:
        pass

    def load_down_sampled_scene(self, sceneId):
        if sceneId not in self.scene_cache:
            path = self._get_down_sampled_scene_path(sceneId)
            data = np.load(path)
            points:Tensor  = torch.tensor(data['points'],  dtype=torch.float32)
            normals:Tensor = torch.tensor(data['normals'], dtype=torch.float32)
            self.scene_cache[sceneId] = (points, normals)
        else:
            points, normals = self.scene_cache[sceneId]

        to_clear_scene = []
        for k, v in self.scene_cache_unused_count.items():
            if k == sceneId:
                self.scene_cache_unused_count[k] = 0
            else:
                self.scene_cache_unused_count[k] += 1
            if v > 100:
                to_clear_scene.append(k)
        for k in to_clear_scene:
            del self.scene_cache_unused_count[k]

        tgt = points, normals, None
        return tgt

    def load_down_sampled_scene_visibility(self, sceneId, annId):
        # DSS_DIR = os.path.join(self.root, self.dss_dir_name)
        # path = os.path.join(DSS_DIR, '{}_visible'.format(str(sceneId).zfill(4)), self.camera, "{}.npy".format(str(annId).zfill(4)))
        dss_visib_save_path = self._get_down_sampled_scene_visibility_path(sceneId, annId)
        dss = np.load(dss_visib_save_path, allow_pickle=True)
        actually_visible = torch.tensor(dss['actually_visible'], dtype=torch.bool)
        to_infer = torch.tensor(dss['to_infer'], dtype=torch.float32)
        return actually_visible, to_infer

    def _generate_down_sample_scene(self, cover:Literal["all", "visib", "not"] = "not"):
        from pytorch3d.ops import sample_farthest_points, ball_query
        from tqdm import tqdm
        DSS_DIR = self.DSS_DIR # downsampled scenes dir
        
        MAX_NUM = 16384 * 2

        for sceneId in tqdm(self._get_scene_list(), desc="Generating downsampled scenes for {}...".format(self.__class__.__name__)):
            dss_save_path       = self._get_down_sampled_scene_path(sceneId)
            dss_visib_save_path = [self._get_down_sampled_scene_visibility_path(sceneId, x) for x in range(self._get_annId_num(sceneId))]
            if os.path.exists(dss_save_path) and all([os.path.exists(p) for p in dss_visib_save_path]) and not (cover == "all" or cover == "visib"):
                continue
            
            annId_num       = self._get_annId_num(sceneId)
            objs, scene_obj_ids   = self._load_objs(sceneId, load_mesh = True, return_obj_ids=True) # [N, 3]
            scene_obj_ids = torch.tensor(scene_obj_ids, dtype=torch.int32, device='cuda') # [N]
            OBJNUM = len(objs)
            # coord_sys = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1, origin=[0, 0, 0])
            # o3d.visualization.draw_geometries(objs + [coord_sys])
            intr            = self.load_intr(sceneId)
            intr            = torch.tensor(intr, dtype=torch.float32, device='cuda')[None, ...]     # [1, 3, 3]
            scenes_list  = []
            normals_list = []
            obj_id_list = []
            for i, geo in enumerate(objs):
                if isinstance(geo, o3d.geometry.TriangleMesh):
                    geo_points  = np.asarray(geo.vertices)
                    geo_normals = np.asarray(geo.vertex_normals)
                elif isinstance(geo, o3d.geometry.PointCloud):
                    geo_points  = np.asarray(geo.points)
                    geo_normals = np.asarray(geo.normals)
                else:
                    raise ValueError("Invalid geometry type.")
                geo_points  = torch.tensor(geo_points, dtype=torch.float32, device='cuda') # [N, 3]
                geo_normals = torch.tensor(geo_normals, dtype=torch.float32, device='cuda')
                scenes_list.append(geo_points)
                normals_list.append(geo_normals) # [N, 3]
                obj_id_list.append(torch.full((len(geo_points),), scene_obj_ids[i], dtype=torch.int32, device='cuda')) # [N]

            if cover == "all" or not os.path.exists(dss_save_path):
                scenes  = torch.concatenate(scenes_list, axis=0)  # [N, 3]
                normals = torch.concatenate(normals_list, axis=0) # [N, 3]
                obj_ids = torch.concatenate(obj_id_list, axis=0)  # [N]

                K = max(int(scenes.shape[1]) // 128, MAX_NUM) # 4096 * 4 = 16384
                if scenes.shape[0] // 50 > MAX_NUM:
                    pre_slice_idx = torch.randperm(scenes.shape[0])[:scenes.shape[0]//5]
                    pre_slice_idx = torch.sort(pre_slice_idx)[0] # [DS]
                    scenes      = scenes[pre_slice_idx]
                    normals     = normals[pre_slice_idx]
                    obj_ids     = obj_ids[pre_slice_idx]
                _, index = sample_farthest_points(scenes[None, ...], K = K)
                index = torch.sort(index[0])[0]
                down_sampled_points     = scenes[index]  # [DS, 3]
                down_sampled_normals    = normals[index] # [DS, 3]
                down_sampled_obj_ids    = obj_ids[index] # [DS]
                # _argsort = torch.argsort(down_sampled_obj_ids)
                # down_sampled_points     = down_sampled_points[_argsort] # [DS, 3]
                # down_sampled_normals    = down_sampled_normals[_argsort] # [DS, 3]
                # down_sampled_obj_ids    = down_sampled_obj_ids[_argsort] # [DS]
                os.makedirs(os.path.dirname(dss_save_path), exist_ok=True)
                np.savez(dss_save_path, points= down_sampled_points.cpu().numpy(),
                        normals= down_sampled_normals.cpu().numpy(),
                        obj_ids = down_sampled_obj_ids.cpu().numpy())
            else:
                dss = np.load(dss_save_path)
                down_sampled_points     = torch.tensor(dss['points'], dtype=torch.float32, device='cuda') # [DS, 3]
                down_sampled_normals    = torch.tensor(dss['normals'], dtype=torch.float32, device='cuda') # [DS, 3]
                down_sampled_obj_ids    = torch.tensor(dss['obj_ids'], dtype=torch.int32, device='cuda') # [DS]

            down_sampled_start_idx, down_sampled_start_idx_counts  = first_in_group(down_sampled_obj_ids, return_counts=True) # [OBJNUM]

            for annId in tqdm(range(annId_num), leave=False, desc="Generating downsampled scene visibility for {}...".format(self.__class__.__name__)):
                # view_obj_ids = [x["obj_id"] for x in self._gt_list[sceneId][annId]]
                
                dss_visib_save_path = self._get_down_sampled_scene_visibility_path(sceneId, annId)
                if os.path.exists(dss_visib_save_path) and not (cover == "visib" or cover == "all"):
                    continue            

                T_Cn_in_T   = self.load_T_Cn_in_T(sceneId, annId) # [4, 4]
                T_Cn_in_T   = torch.tensor(T_Cn_in_T, dtype=torch.float32, device='cuda')[None, ...] # [1, 4, 4]

                obj_depth_list = []
                for i in range(OBJNUM):
                    geo_points = scenes_list[i]

                    _depth, new_intr   =\
                          point_cloud_to_depth_map(geo_points[None, :], T_Cn_in_T, intr, maps_size=self._img_size(sceneId), 
                                depth_scale=1.0, super_proj_ratio=8, max_pooling_rate=4) # [1, H, W], [1, 3, 3]
                    _depth = _depth[0]    # [H, W]
                    new_intr  = new_intr[0]     # [3, 3]
                    obj_depth_list.append(_depth)
                depth, min_indices = torch.min(torch.stack(obj_depth_list, dim=0), dim=0) # [H, W] scene_depth
                mask = scene_obj_ids[min_indices]
                mask[depth == torch.inf] = 0

                actually_visible_list = []
                to_infer_list = []

                data_mask   = self.load_mask(sceneId, annId, scene_mask=False) # [H, W]
                for i, oi in enumerate(scene_obj_ids):
                    _depth      = obj_depth_list[i]
                    single_mask = _depth != torch.inf

                    _data_mask  = data_mask[i].astype(np.uint8) # [H, W]
                    _data_mask  = cv2.resize(_data_mask, (depth.shape[1], depth.shape[0]), interpolation=cv2.INTER_NEAREST).astype(np.bool_) # [H, W]
                    _data_mask  = torch.tensor(_data_mask, dtype=torch.bool, device='cuda') # [H, W]
                    _mask  = (mask == oi) & _data_mask
                    visible_mask  = (mask == oi) & _data_mask

                    # _mask dilation
                    # get bbox of _mask
                    _nonzero = torch.nonzero(_mask)
                    if _nonzero.shape[0] < 8:
                        _actually_visible = torch.zeros(down_sampled_start_idx_counts[i], dtype=torch.bool, device='cuda')
                        _to_infer = torch.zeros(down_sampled_start_idx_counts[i], dtype=torch.bool, device='cuda')
                    else:
                        _,_,_, _nonzero = self._pca_2d_transform(_nonzero.float())
                        _bbox_h = torch.max(_nonzero[:, 0]) - torch.min(_nonzero[:, 0])
                        _bbox_w = torch.max(_nonzero[:, 1]) - torch.min(_nonzero[:, 1])
                        # kernel_size = torch.round(torch.min(torch.stack([_bbox_h, _bbox_w])) / 6) * 2 + 1
                        # _mask = torch_dilate(_mask[None, None, ...], kernel_size=kernel_size.item(), kernel_shape="circle")[0,0] # [1, 1, H, W]

                        kernel_size = torch.round(torch.min(torch.stack([_bbox_h, _bbox_w]))*1.2)
                        dilated = _mask.clone()
                        coeff_map = torch.zeros_like(_mask, dtype=torch.float32) # [H, W]
                        coeff_map[_mask] = 1.0 # [H, W]
                        for ki in range(int(kernel_size.item())):
                            _dilated = (torch_dilate(dilated[None, None, ...], kernel_size=3, kernel_shape="circle")[0,0].float() - dilated.float()) > 0.0# [H, W]
                            coeff_map[_dilated] = 1.0 - (ki+1) / kernel_size.item() # [H, W]
                            dilated = dilated | _dilated # [H, W]

                        # xx, yy = torch.meshgrid(torch.arange(kernel_size).to(_mask.device), torch.arange(kernel_size).to(_mask.device))
                        # rr = (xx - kernel_size//2)**2 + (yy - kernel_size//2)**2
                        # rr = (rr.max() - rr)**2
                        # rr = (rr / rr.sum()).float().unsqueeze(0).unsqueeze(0).to(_mask.device)

                        # _copy_mask = _mask.clone()
                        # _copy_mask = (torch_dilate(_copy_mask[None, None, ...], kernel_size=3, kernel_shape="circle")[0,0].float() - _mask.float()) > 0.0 # [H, W]

                        # dilated = torch.nn.functional.conv2d(_copy_mask[None, None, ...].float(), rr, padding="same")[0,0]
                        coeff_map[~single_mask] = 0
                        coeff_map[_mask] = 0
                        coeff_map /= coeff_map.max()
                        coeff_map[_mask] = 1
                        _mask = coeff_map > 0.0 # [H, W]

                        neighbor_mask = (dilated).float() - (visible_mask).float()
                        invisible_mask = (single_mask).float() - neighbor_mask.float() - visible_mask.float() # [H, W]

                        _H, _W  = _depth.shape[-2:]
                        obj_dss = down_sampled_points[down_sampled_start_idx[i]:down_sampled_start_idx[i]+down_sampled_start_idx_counts[i]] # [ODS, 3]
                        proj_pos, in_field = project_point_cloud(new_intr, (_H, _W), transform_points(obj_dss, torch.inverse(T_Cn_in_T)))  # [ODS, 3], [ODS]
                        u = torch.floor(proj_pos[..., 0]).long()    # [ODS]
                        v = torch.floor(proj_pos[..., 1]).long()    # [ODS]
                        z = proj_pos[..., 2]           # [ODS]

                        u[~in_field] = 0
                        v[~in_field] = 0
                        # u, v, z = u[in_field], v[in_field], z[in_field]
                        _depth[~_mask] = torch.inf
                        z_ref   = _depth[v, u] # [ODS]
                        z_ref[~in_field] = torch.inf
                        coeff   = coeff_map[v, u] # [ODS]
                        coeff[~in_field] = 0.0

                        # actually visible
                        _actually_visible    = (z < z_ref + 0.005) & (z > z_ref - 0.005) # [ODS]

                        if _actually_visible.sum() < 8:
                            _to_infer = _actually_visible.clone().float()
                        else:
                            _obj_actually_visible = obj_dss[_actually_visible] # [ODS, 3]
                            _,_,_, _obj_actually_visible = self._pca_2d_transform(_obj_actually_visible[:, :2])
                            _x_range, _y_range = _obj_actually_visible[:, 0].max() - _obj_actually_visible[:, 0].min(), _obj_actually_visible[:, 1].max() - _obj_actually_visible[:, 1].min()
                            _to_infer_z_range  = torch.min(torch.stack([_x_range, _y_range])) * 2.0
                            # to_infer
                            # _to_infer            = (z < z_ref + 0.08) & (z > z_ref - 0.003) # [ODS]
                            _to_infer          = 1 - torch.clamp((z - z_ref)/_to_infer_z_range, 0, 1) # (z < z_ref + _to_infer_z_range) & (z > z_ref - 0.003)
                            _to_infer[z_ref == torch.inf] = 0.0 # [ODS]
                            _to_infer[_actually_visible] = 1.0
                            _to_infer *= coeff # [ODS]
                    actually_visible_list.append(_actually_visible)
                    to_infer_list.append(_to_infer)

                actually_visible = torch.cat(actually_visible_list, dim=0) # [DS]
                to_infer = torch.cat(to_infer_list, dim=0) # [DS]
                
                assert actually_visible.shape[0] == down_sampled_points.shape[0], "The shape of actually_visible should be [DS]."
                assert to_infer.shape[0] == down_sampled_points.shape[0], "The shape of to_infer should be [DS]."

                os.makedirs(os.path.dirname(dss_visib_save_path), exist_ok=True)
                np.savez(dss_visib_save_path,
                        actually_visible = actually_visible.cpu().numpy(),
                        to_infer         = to_infer.cpu().numpy().astype(np.float16))

    @classmethod
    def _generate_sdf_file(cls, points:Tensor, normals:Tensor, save_path:str):
        """Generate SDF file from points and normals.

        Args:
            points (Tensor): [N, 3] points.
            normals (Tensor): [N, 3] normals.
            save_path (str): Path to save the SDF file.
        """
        STEP_NUM = 100

        aug_pcd = LocalVolume.standardize_augpcd(
            torch.cat((points, normals), dim=-1), ["point", "normal"]) # [N, 9]

        # bbox
        x_min, x_max = points[:, 0].min(), points[:, 0].max()
        y_min, y_max = points[:, 1].min(), points[:, 1].max()
        z_min, z_max = points[:, 2].min(), points[:, 2].max()

        volume_size = float(torch.tensor([x_max - x_min, y_max - y_min, z_max - z_min], device=points.device, dtype=points.dtype).max() * 10 / 9 )
        center      = torch.tensor([(x_min + x_max) / 2, (y_min + y_max) / 2, (z_min + z_max) / 2],
                        device=points.device, dtype=points.dtype)[None, :] # [3, ]
        voxel_size  = volume_size / STEP_NUM
        start       = center - volume_size / 2

        tgt_lv, _         = LocalVolume.sample_from_augpcd(center, aug_pcd, 
                    2**20, volume_size, voxel_size)
        tgt_local_volume  = tgt_lv.volume[:, :STEP_NUM, :STEP_NUM, :STEP_NUM, :] # [1, X, Y, Z, C]
        X, Y, Z, _ = tgt_local_volume.shape[-4:] 
        sdf = tgt_local_volume[..., LocalVolume.get_VolumeC_slice("dist")] # [1, X, Y, Z, 1]
        sdf = torch.reshape(sdf, (X, Y, Z)) # [X, Y, Z]
        sdf = torch.swapaxes(sdf, 0, -1).flatten()    # [Z*Y*X]

        # save
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'w') as f:        
            # save sdf
            f.write("{} {} {}\n".format(STEP_NUM, STEP_NUM, STEP_NUM))
            f.write("{} {} {}\n".format(start[0,0].item(), start[0,1].item(), start[0,2].item()))
            f.write("{}\n".format(voxel_size))

            data_str = "\n".join(np.char.mod('%.7f', sdf.cpu().numpy()))
            f.write(data_str + "\n")

    @abc.abstractmethod
    def _zip_save_path(self, sceneId:int, annId:int) -> str:
        pass
    
    @abc.abstractmethod
    def _load_input_2d(self, sceneId:int, annId:int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # rgb : np.ndarray [H, W, 3]
        # depth : Tensor [H, W]
        # intr : Tensor [3, 3]
        # Ts_Cn_in_T : Tensor [4, 4]
        # mask : Tensor [H, W] bool
        pass

    def load_data(self, sceneId, annId):
        use_zip         = self.use_zip and not self._return_input_2d
        zip_save_path   = self._zip_save_path(sceneId, annId)
        path_exists     = os.path.exists(zip_save_path)

        if not use_zip or not path_exists:
            rgb, depth, intr, Ts_Cn_in_T, mask, depth_scale, ctt_map = self._load_input_2d(sceneId, annId)

            if not self._return_input_2d:
                input_aug_pcd, input_valid_mask, pcd_map =\
                    self.calc_input_aug_pcd(rgb, depth, intr, Ts_Cn_in_T, mask, depth_scale=depth_scale)
                # visualize_points(input_aug_pcd[:, :3], input_aug_pcd[:, 3:6], normal_length=0.001)
                if use_zip and not path_exists:
                    os.makedirs(os.path.dirname(zip_save_path), exist_ok=True)
                    np.savez_compressed(zip_save_path, 
                                        input_aug_pcd   = input_aug_pcd, 
                                        input_valid_mask= input_valid_mask)
        else:
            _zip    = np.load(zip_save_path)
            input_aug_pcd   = _zip['input_aug_pcd']
            input_valid_mask= _zip['input_valid_mask']

            input_aug_pcd   = torch.tensor(input_aug_pcd, dtype=torch.float32) # [N, 9]
            input_valid_mask= torch.tensor(input_valid_mask, dtype=torch.bool) # [N]

        tgt_points, tgt_normals, _   = self.load_down_sampled_scene(sceneId)
        tgt_aug_pcd = torch.cat((tgt_points, tgt_normals), dim=-1) # [N, 6]
        tgt_aug_pcd = LocalVolume.standardize_augpcd(tgt_aug_pcd, ["point", "normal"]) # [N, 9]
        actually_visible, to_infer = self.load_down_sampled_scene_visibility(sceneId, annId) # [N]

        if self._return_input_2d:
            return rgb, depth, intr, Ts_Cn_in_T, mask, depth_scale, ctt_map, \
                tgt_aug_pcd, actually_visible, to_infer
        else:
            return input_aug_pcd, input_valid_mask, \
                    tgt_aug_pcd, actually_visible, to_infer

class GPCDataset_Grasp1B(_Base_GPCDataset):
    def __init__(self, root:str, split:str|list[int], camera:str, check_completion:bool = True):
        self.cfd_dataset = CFDDataset_Grasp1B(root=root, split=split, camera=camera)
        super().__init__(root=root, check_completion=check_completion)

    @property
    def depth_scale(self): 
        return self.cfd_dataset.depth_scale
    
    @depth_scale.setter
    def depth_scale (self, value:float):
        self.cfd_dataset.depth_scale = value

    @property
    def cttgn(self):
        return self.cfd_dataset.cttgn
    
    @property
    def camera(self):
        return self.cfd_dataset.camera

    def _get_down_sampled_scene_path(self, sceneId):
        return os.path.join(self.DSS_DIR, "{:04d}.npz".format(sceneId))

    def _get_down_sampled_scene_visibility_path(self, sceneId, annId):
        save_path = os.path.join(self.DSS_DIR,
                "{}_visible".format("{:04d}".format(sceneId)),
                self.camera,
                "{}.npz".format(str(annId).zfill(4)))
        return save_path

    def _img_size(self, sceneId):
        return (720, 1280)

    def _load_objs(self, sceneId, load_mesh = True, return_obj_ids = False):
        # return tuple[Mesh]
        model_list, (obj_id_list, pose_list) = self.cttgn.loadSceneModel(sceneId, self.camera, 0, align=True, load_mesh = load_mesh, return_obj_infos_list=return_obj_ids) # [N, 3]
        return model_list, obj_id_list

    def load_rgb(self, sceneId, annId):
        return self.cttgn.loadRGB(sceneId, self.camera, annId) # [H, W, 3]
    
    def load_depth(self, sceneId, annId):
        return self.cttgn.loadDepth(sceneId, self.camera, annId) # [H, W]

    def load_intr(self, sceneId):
        # return ndarray [3, 3]
        return self.cttgn.load_intr(sceneId, self.camera)

    def load_mask(self, sceneId, annId, scene_mask = True):
        mask = self.cttgn.loadMask(sceneId, self.camera, annId) # [H, W]
        if scene_mask:
            return mask > 0
        else:
            mask_list = []
            obj_id_list, _ = self.cttgn.loadSceneModelAnnotation(sceneId, self.camera, annId)
            for oi in obj_id_list:
                _mask = mask == oi+1
                mask_list.append(_mask)
            return mask_list

    def load_T_Cn_in_T(self, sceneId, annId):
        return self.cttgn.load_CCS_in_Table(sceneId, self.camera, annId) # [4, 4]
    
    def _get_scene_list(self)->list[int]:
        return self.cfd_dataset.sceneIds
    
    def _get_annId_num(self, sceneId):
        return 256

    def _zip_save_path(self, sceneId:int, annId:int) -> str:
        return os.path.join(self.zip_dir, "scene_{}".format(str(sceneId).rjust(4, '0')), self.camera, "{}.npz".format(str(annId).rjust(4, '0')))
    
    def _load_input_2d(self, sceneId:int, annId:int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # rgb : np.ndarray [H, W, 3]
        # depth : Tensor [H, W]
        # intr : Tensor [3, 3]
        # Ts_Cn_in_T : Tensor [4, 4]
        # mask : Tensor [H, W] bool

        rgb, depth, ctt_map, mask, info = self.cfd_dataset.load_data(sceneId, annId, self.use_zip, return_info=True)
        _,_,top_pad, bottom_pad = info.padding
        # load
        intr        = self.cttgn.load_intr(sceneId, self.camera)                         # [3, 3]
        Ts_Cn_in_T  = self.cttgn.load_CCS_in_Table(sceneId, self.camera, annId)     # [4, 4]
        
        # preprocess
        H, W = rgb.shape[:2]
        intr:Tensor             = torch.tensor(intr) # [3, 3]
        Ts_Cn_in_T:Tensor       = torch.tensor(Ts_Cn_in_T) 

        if info.half_downsample:
            intr = intr / 2
            intr[..., 2, 2] = 1.0    # [3, 3]           

        intr[..., 1, 2] += top_pad

        rgb = torch.tensor(rgb, dtype=torch.float32) # [H, W, 3]

        depth = depth.squeeze(0).float() # [H, W]
        mask  = mask.squeeze(0).bool()  # [H, W]
        intr  = intr.float() # [3, 3]
        Ts_Cn_in_T = Ts_Cn_in_T.float()

        return rgb, depth, intr, Ts_Cn_in_T, mask, 1.0, ctt_map

    def __len__(self):
        return len(self.cfd_dataset)

    def __getitem__(self, idx:int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        sceneId, camera, annId = self.cfd_dataset.get_data_keys(idx)
        return self.load_data(sceneId, annId)

    def get_save_path(self, save_folder:str, idx:int|tuple[int, str, int]) -> str:
        if isinstance(idx, int):
            sceneId, camera, annId = self.cfd_dataset.get_data_keys(idx)
        else:
            sceneId, camera, annId = idx
        save_path = os.path.join(save_folder, 
                                 self.__class__.__name__,
                                "scene_{}".format(str(sceneId).zfill(4)),
                                camera,
                                "{}.npy".format(str(int(annId)).zfill(4)))
        return save_path

    # def __getitem__(self, idx):
    #     sceneId, camera, annId = self.get_data_keys(idx)
    #     use_zip             = self.use_zip              if use_zip is None              else use_zip
    #     down_sampling_input = self.down_sampling_input  if down_sampling_input is None  else down_sampling_input
    #     zip_save_path = os.path.join(self.zip_dir, "scene_{}".format(str(sceneId).rjust(4, '0')), camera, "{}.npz".format(str(annId).rjust(4, '0')))
    #     path_exists = os.path.exists(zip_save_path)

    #     top_pad, bottom_pad = padding
    #     if not use_zip or not path_exists:
    #         # load
    #         intr        = self.cttgn.load_intr(sceneId, camera)                         # [3, 3]
    #         Ts_Cn_in_T  = self.cttgn.load_CCS_in_Table(sceneId, camera, annId)     # [4, 4]

    #         # preprocess
    #         H, W = rgb.shape[:2]
    #         intr:Tensor             = torch.tensor(intr) # [3, 3]
    #         Ts_Cn_in_T:Tensor       = torch.tensor(Ts_Cn_in_T) 

    #         if down_sampling_input:
    #             intr = intr / 2
    #             intr[..., 2, 2] = 1.0    # [3, 3]           

    #         intr[..., 1, 2] += top_pad
            
    #         input_aug_pcd, input_valid_mask, pcd_map =\
    #             self.calc_input_aug_pcd(rgb, depth, intr, Ts_Cn_in_T, mask, depth_scale=0.001)

    #         if use_zip and not path_exists:
    #             os.makedirs(os.path.dirname(zip_save_path), exist_ok=True)
    #             np.savez_compressed(zip_save_path, 
    #                                 input_aug_pcd   = input_aug_pcd, 
    #                                 input_valid_mask= input_valid_mask)

    #         if use_zip and not path_exists:
    #             os.makedirs(os.path.dirname(zip_save_path), exist_ok=True)
    #             np.savez_compressed(zip_save_path, intr=intr, Ts_Cn_in_T=Ts_Cn_in_T)
    #     else:
    #         _zip    = np.load(zip_save_path)
    #         # rgb     = _zip['rgb']
    #         # depth   = _zip['depth']
    #         intr    = _zip['intr']
    #         Ts_Cn_in_T = _zip['Ts_Cn_in_T']
    #         # mask    = _zip['mask']

    #         # preprocess
    #         # depth       = torch.tensor(depth)
    #         intr        = torch.tensor(intr)
    #         Ts_Cn_in_T  = torch.tensor(Ts_Cn_in_T)
    #         # mask        = torch.tensor(mask).bool() # [1, H, W]

    #     tgt_points, tgt_normals, _   = self.load_down_sampled_scene(sceneId, add_table = False)
    #     tgt_aug_pcd = torch.cat((tgt_points, tgt_normals), dim=-1) # [N, 6]
    #     tgt_aug_pcd = LocalVolume.standardize_augpcd(tgt_aug_pcd, ["point", "normal"]) # [N, 9]
    #     tgt_visibility = self.load_down_sampled_scene_visibility(sceneId, annId) # [N]
    #     T_augment_mat = self._get_aug_Tmat()

    #     # rgb : np.ndarray [H, W, 3]
    #     # depth : Tensor [1, H, W]
    #     # intr : Tensor [3, 3]
    #     # Ts_Cn_in_T : Tensor [4, 4]
    #     # mask : Tensor [1, H, W]
    #     # tgt_aug_pcd : Tensor [N, 9]
    #     # tgt_visibility : Tensor [N]
    #     # T_augment_mat : Tensor [4, 4]

    #     return input_aug_pcd, input_valid_mask, \
    #             tgt_aug_pcd, tgt_visibility, T_augment_mat

class _Base_BOP(_Base_GPCDataset):
    class gt_dict(TypedDict):
        cam_R_m2c: np.ndarray
        cam_t_m2c: np.ndarray
        obj_id: int
        
    class info_dict(TypedDict):
        cam_K:      np.ndarray
        cam_R_w2c:  np.ndarray
        cam_t_w2c:  np.ndarray
        depth_scale: float
    
    class _gated_list(list):
        def __init__(self, *args, dataset, **kwargs):
            super().__init__(*args, **kwargs)
            self.dataset:GPCDataset_Tless = dataset
        
        def __getitem__(self, index):
            value = super().__getitem__(index)
            if value is None:
                self.dataset._load_annotation(index)
                value = super().__getitem__(index)
            return value
        
        def gate(self):
            self._gated = True
    
    _SUBSET_NAMES = []
    SCALER        = 0.001 # mm -> m

    _SCENEID_ZFILL      = 6
    _ANNID_ZFILL        = 6
    _MASK_OBJID_ZFILL   = 6
    _OBJID_ZFILL        = 2
    models_sub_dir      = "my_models_cad_subdivided"
    _ANN_START = 0

    def __init__(self, root, preload_annotation = True, check_completion = True, **kwargs):
        super().__init__(root=root, check_completion=check_completion, **kwargs)

        subsets:list[str] = self._SUBSET_NAMES
        self.annotation_pkl_path = os.path.join(self.root, "annotation.pkl")
        self.models_dir = os.path.join(self.root, self.models_sub_dir)
        self.mask_dir = os.path.join(self.root, "mask_visib")
        
        self._subset_list = []
        self._sceneName_list  = []
        self._annId_num_list = []
        self._obj_cache = {}
        # scan
        for ss in subsets:
            sceneName_list = os.listdir(os.path.join(self.root, ss))
            for s_name in sceneName_list:
                # sceneId = self.sceneId_int(si_str)
                annId_num = len(os.listdir(os.path.join(self.root, ss, s_name, "rgb")))
                self._subset_list.append(ss)
                self._sceneName_list.append(s_name)
                self._annId_num_list.append(annId_num)
        self._annId_num_cum = np.cumsum(self._annId_num_list)
        
        # pre_load yml
        self._gt_list:list[dict[int, list[_Base_BOP.gt_dict]]] =\
            _Base_BOP._gated_list([None for _ in range(len(self._subset_list))], dataset = self)
        self._info_list:list[dict[int, _Base_BOP.info_dict]]   =\
            _Base_BOP._gated_list([None for _ in range(len(self._subset_list))], dataset = self)
        if preload_annotation:
            try:
                with open(self.annotation_pkl_path, 'rb') as f:
                    data = pickle.load(f)
                    self._gt_list   = data['gt_list']
                    self._info_list = data['info_list']
            except:
                for sceneId in tqdm(range(len(self._subset_list))):
                    self._load_annotation(sceneId)
                with open(self.annotation_pkl_path, 'wb') as f:
                    pickle.dump({'gt_list': list(self._gt_list), 'info_list': list(self._info_list)}, f)
        # self._generate_masks()
    
    def obj_path(self, obj_i:int):
        return os.path.join(self.models_dir, "obj_{}.ply".format(str(obj_i).zfill(self._OBJID_ZFILL)))

    @abc.abstractmethod
    def _load_annotation(self, sceneId:int):        
        pass
    
    def load_rgb(self, sceneId:int, annId:int) -> str:
        subset, sceneName = self.get_data_dirs(sceneId)
        path = os.path.join(self.root, subset, sceneName, "rgb", "{}.png".format(str(annId + self._ANN_START).zfill(self._ANNID_ZFILL)))
        bgr = cv2.imread(path, cv2.IMREAD_UNCHANGED) # [H, W, 3]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) # [H, W, 3]
        return rgb
    
    def load_depth(self, sceneId:int, annId:int) -> str:
        subset, sceneName = self.get_data_dirs(sceneId)
        path = os.path.join(self.root, subset, sceneName, "depth", "{}.png".format(str(annId + self._ANN_START).zfill(self._ANNID_ZFILL)))
        return cv2.imread(path, cv2.IMREAD_UNCHANGED) # [H, W]

    def load_mask(self, sceneId:int, annId:int, scene_mask = True) -> np.ndarray:
        subset, sceneName = self.get_data_dirs(sceneId)
        obj_num    = len(self._gt_list[sceneId][annId + self._ANN_START])
        
        # scene_mask = np.zeros(self._img_size(sceneId), dtype=np.bool_)
        mask_list = []
        for i in range(obj_num):
            path = os.path.join(self.root, subset, sceneName, "mask_visib", 
                                "{}_{}.png".format(str(annId + self._ANN_START).zfill(self._ANNID_ZFILL), str(i).zfill(self._MASK_OBJID_ZFILL)))
            mask = cv2.imread(path, cv2.IMREAD_UNCHANGED)    
            _kernel_size = int(np.round(np.min(mask.shape) / 320) * 2 + 1)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((_kernel_size, _kernel_size), np.uint8))
            mask_list.append(mask)
        if scene_mask:
            mask_list = np.sum(np.stack(mask_list, axis=0), axis=0, dtype=np.bool_) # [H, W]
        
        return mask_list

    def depth_scale(self, sceneId:int, annId:int) -> float:
        return self._info_list[sceneId][annId + self._ANN_START]["depth_scale"] * self.SCALER

    def __len__(self):
        return sum(self._annId_num_list) // self.SKIP_SAMPLE

    def _get_data_sceneId(self, idx:int) -> int:
        return np.where(self._annId_num_cum > idx)[0][0]
    
    def get_data_keys(self, idx:int) -> tuple[int, tuple[str, str, int]]:
        """_summary_

        Args:
            idx (int): _description_

        Returns:
            tuple[int, str, int]: _description_
        """
        idx = idx * self.SKIP_SAMPLE
        sceneId     = self._get_data_sceneId(idx)
        subset, sceneName = self.get_data_dirs(sceneId)
        annId       = idx - self._annId_num_cum[sceneId-1] if sceneId > 0 else idx
        return sceneId, (subset, sceneName, annId)
    
    def get_data_dirs(self, sceneId:int):
        subset      = self._subset_list[sceneId]
        sceneName   = self._sceneName_list[sceneId]
        return subset, sceneName

    def load_intr(self, sceneId):
        # return ndarray [3, 3]
        return self._info_list[sceneId][0+self._ANN_START]["cam_K"].reshape(3, 3) # [3, 3]

    def load_T_Cn_in_T(self, sceneId, annId):
        T_T_in_Cn = np.eye(4, dtype=np.float32)
        T_T_in_Cn[:3, :3] = self._info_list[sceneId][annId + self._ANN_START]["cam_R_w2c"].reshape(3, 3)
        T_T_in_Cn[:3, 3]  = self._info_list[sceneId][annId + self._ANN_START]["cam_t_w2c"].reshape(3) * self.SCALER 
        T_Cn_in_T = np.linalg.inv(T_T_in_Cn)
        return T_Cn_in_T
    
    def _load_T_O_in_Cn(self, sceneId:int, annId:int, i:int):
        T_O_in_Cn = np.eye(4, dtype=np.float32)
        T_O_in_Cn[:3, :3] = self._gt_list[sceneId][annId + self._ANN_START][i]["cam_R_m2c"].reshape(3, 3)
        T_O_in_Cn[:3, 3]  = self._gt_list[sceneId][annId + self._ANN_START][i]["cam_t_m2c"].reshape(3) * self.SCALER 
        return T_O_in_Cn
    
    def _load_objs(self, sceneId, annId = 0, in_Cam = True, in_Table = True, load_mesh = True, return_obj_ids = False, _cache_objs = False):
        # return tuple[Mesh]
        gt = self._gt_list[sceneId][annId + self._ANN_START]
        obj_ids = [x["obj_id"] for x in gt]
        mesh_list = []
        if in_Table:
            T_Cn_in_T = self.load_T_Cn_in_T(sceneId, annId) # [4, 4]

        for i, oi in enumerate(obj_ids):
            if oi not in self._obj_cache:
                obj_path = self.obj_path(oi) # [N, 3]
                if load_mesh:
                    geo = o3d.io.read_triangle_mesh(obj_path)
                    if len(geo.vertex_normals) == 0:
                        geo.compute_vertex_normals()
                        o3d.io.write_triangle_mesh(obj_path, geo)
                else:
                    geo = o3d.io.read_point_cloud(obj_path)
                    if len(geo.normals) == 0:
                        geo.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.01, max_nn=30))
                if _cache_objs:
                    self._obj_cache[oi] = geo.__class__(geo)
            else:
                geo = self._obj_cache[oi]
                geo = geo.__class__(geo) # copy the object
                
            geo.scale(self.SCALER, center=(0, 0, 0)) # mm -> m
            if in_Cam:
                T_O_in_Cn = self._load_T_O_in_Cn(sceneId, annId, i) # [4, 4]
            else:
                T_O_in_Cn = np.eye(4, dtype=np.float32)
            if in_Table:
                T = T_Cn_in_T @ T_O_in_Cn # [4, 4]
            else:
                T = T_O_in_Cn
            
            geo.transform(T)
            mesh_list.append(geo)
        if return_obj_ids:
            return mesh_list, obj_ids
        else:
            return mesh_list
    
    def _get_down_sampled_scene_path(self, sceneId):
        subset, sceneName = self.get_data_dirs(sceneId)
        return os.path.join(self.DSS_DIR, subset, sceneName, "scene.npz")

    def _get_down_sampled_scene_visibility_path(self, sceneId, annId):
        return os.path.join(os.path.dirname(self._get_down_sampled_scene_path(sceneId)), "visible", "{}.npz".format(str(annId + self._ANN_START).zfill(self._ANNID_ZFILL)))

    def _get_scene_list(self):
        return range(len(self._subset_list))
    
    def _get_annId_num(self, sceneId):
        return self._annId_num_list[sceneId]
    
    def _zip_save_path(self, sceneId:int, annId:int) -> str:
        return os.path.join(self.zip_dir, "scene_{}".format(str(sceneId).rjust(4, '0')), "{}.npz".format(str(annId + self._ANN_START).rjust(4, '0')))

    def _load_input_2d(self, sceneId:int, annId:int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # rgb : np.ndarray [H, W, 3]
        # depth : Tensor [H, W]
        # intr : Tensor [3, 3]
        # Ts_Cn_in_T : Tensor [4, 4]
        # mask : Tensor [H, W] bool
        rgb     = self.load_rgb(sceneId, annId)
        depth   = self.load_depth(sceneId, annId)
        intr    = self.load_intr(sceneId) # [3, 3]
        Ts_Cn_in_T  = self.load_T_Cn_in_T(sceneId, annId)
        mask    = self.load_mask(sceneId, annId)

        rgb     = torch.tensor(rgb, dtype=torch.float32) # [H, W, 3]
        depth   = torch.tensor(depth, dtype=torch.float32)# [H, W]
        intr    = torch.tensor(intr, dtype=torch.float32)
        Ts_Cn_in_T  = torch.tensor(Ts_Cn_in_T, dtype=torch.float32) # [4, 4]
        mask    = torch.tensor(mask, dtype=torch.bool) # [H, W]

        return rgb, depth, intr, Ts_Cn_in_T, mask, self._info_list[sceneId][annId + self._ANN_START]["depth_scale"] * self.SCALER, None

    def __getitem__(self, idx:int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:

        # rgb : np.ndarray [H, W, 3]
        # depth : Tensor [H, W]
        # intr : Tensor [3, 3]
        # Ts_Cn_in_T : Tensor [4, 4]
        # mask : Tensor [H, W] bool
        # tgt_aug_pcd : Tensor [N, 9]
        # tgt_visibility : Tensor [N]
        # T_augment_mat : Tensor [4, 4]
        sceneId, (subset, sceneName, annId) = self.get_data_keys(idx)
        return self.load_data(sceneId, annId)  

    def get_save_path(self, save_folder:str, idx:int|tuple[int, int]) -> str:
        if isinstance(idx, int):
            sceneId, (subset, sceneName, annId) = self.get_data_keys(idx)
        elif isinstance(idx, tuple) and len(idx) == 2:
            sceneId, annId = idx
            subset, sceneName = self.get_data_dirs(sceneId)
        save_path = os.path.join(save_folder, 
                                 self.__class__.__name__,
                                 subset, 
                                 sceneName, 
                                 "{}.npy".format(str(annId + self._ANN_START).zfill(self._ANNID_ZFILL)))
        return save_path

class GPCDataset_Tless(_Base_BOP):
    """https://cmp.felk.cvut.cz/t-less/download.html
    python t-less_download.py

    Args:
        GPCDataset (_type_): _description_

    Returns:
        _type_: _description_
    """

    # @staticmethod
    # def sceneId_str(sceneId:int) -> str:
    #     return str(sceneId+1).zfill(2)
    
    # @staticmethod
    # def sceneId_int(sceneId:str) -> int:
    #     return int(sceneId) - 1
    _SUBSET_NAMES = ["test_kinect", "test_primesense"]
    _SCENEID_ZFILL      = 2
    _ANNID_ZFILL        = 4
    _MASK_OBJID_ZFILL   = 6
    _OBJID_ZFILL        = 2
    models_sub_dir      = "my_models_cad_subdivided"

    def __init__(self, root, preload_annotation = True, check_completion = True, **kwargs):
        super().__init__(root = root, preload_annotation = preload_annotation, check_completion = check_completion, **kwargs)

        if check_completion:
            self._generate_masks()

    def _load_annotation(self, sceneId):
        subset, scene = self.get_data_dirs(sceneId)
        gt_yml_path = os.path.join(self.root, subset, scene, "gt.yml")
        info_yml_path = os.path.join(self.root, subset, scene, "info.yml")
        
        yaml = YAML(typ='safe')
        with open(gt_yml_path, "r", encoding="utf-8") as f:
            gt_yml = yaml.load(f)
        with open(info_yml_path, "r", encoding="utf-8") as f:
            info_yml = yaml.load(f)

        for k, v in gt_yml.items():
            for obj_gt in v:
                obj_gt["cam_R_m2c"] = np.array(obj_gt["cam_R_m2c"])
                obj_gt["cam_t_m2c"] = np.array(obj_gt["cam_t_m2c"]) # mm -> m
        self._gt_list[sceneId] = gt_yml
        
        for k, v in info_yml.items():
            v["cam_K"]      = np.array(v["cam_K"])
            v["cam_R_w2c"]  = np.array(v["cam_R_w2c"])
            v["cam_t_w2c"]  = np.array(v["cam_t_w2c"]) # mm -> m
        self._info_list[sceneId] = info_yml

    def _generate_masks(self, cover = False):
        for sceneId in tqdm(self._get_scene_list(), desc="Generate masks for {}...".format(self.__class__.__name__)):
            subset, sceneName = self.get_data_dirs(sceneId)     
            mask_dir  = os.path.join(self.root, subset, sceneName, "mask_visib")
            os.makedirs(mask_dir, exist_ok=True)
            intr = self.load_intr(sceneId)
            intr = torch.tensor(intr, dtype=torch.float32, device='cuda')[None, ...]     # [1, 3, 3]
            for annId in tqdm(range(self._annId_num_list[sceneId]), desc="Processing Annotations", leave=False):
                obj_num = len(self._gt_list[sceneId][annId])
                mask_visib_paths = [
                    os.path.join(mask_dir, "{}_{}.png".format(str(annId + self._ANN_START).zfill(self._ANNID_ZFILL), str(i).zfill(self._MASK_OBJID_ZFILL)))
                    for i in range(obj_num)
                ]
                if not cover and all([os.path.exists(x) for x in mask_visib_paths]):
                    continue

                obj_list = self._load_objs(sceneId, annId, in_Table=False, _cache_objs = True) # [N, 3]
                pcd         = [torch.tensor(np.array(x.vertices), dtype=torch.float32, device='cuda')[None, ...] for x in obj_list]
                pcd_oid     = [torch.full_like(x, fill_value=i+1, dtype=torch.int32) for i, x in enumerate(pcd)]
                pcd         = torch.concatenate(pcd, dim=1) # [1, N, 3]
                pcd_oid     = torch.concatenate(pcd_oid, dim=1)[..., 0:1] # [1, N, 1]
                camera_pose = torch.eye(4, dtype=torch.float32, device='cuda')[None, ...] # [1, 4, 4]

                depth_map, _, obj_id_map = point_cloud_to_depth_map(pcd, camera_pose, intr, self._img_size(sceneId), super_proj_ratio=8, max_pooling_rate=1, features=pcd_oid)
                for oi in range(obj_num):
                    mask_visib_path = mask_visib_paths[oi]
                    mask = (obj_id_map == oi + 1)[0,0].to(torch.uint8).cpu().numpy() * 255
                    mask = cv2.resize(mask, (720, 540), interpolation=cv2.INTER_NEAREST)
                    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
                    cv2.imwrite(mask_visib_path, mask)
                
                # # mask_path = os.path.join(mask_dir, "{}.png".format(str(annId).zfill(self._ANNID_ZFILL)))
                # # if not cover and os.path.exists(mask_path):
                # #     continue
                
                # # generate mask_visib for each object
                
                # mask = (~torch.isinf(depth_map)).to(torch.uint8).cpu().numpy()
                # # mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
                # mask = cv2.resize(mask, (720, 540), interpolation=cv2.INTER_NEAREST)
                # mask = mask * 255 # [H, W]
                
                # cv2.imwrite(mask_path, mask)
            self._obj_cache.clear()

    def _remove_masks(self):
        y = input("Remove masks? (y/n): ")
        if y != "y":
            return

        for sceneId in tqdm(self._get_scene_list(), desc="Remove masks for {}...".format(self.__class__.__name__)):
            subset, sceneName = self.get_data_dirs(sceneId)     
            mask_dir  = os.path.join(self.root, subset, sceneName, "mask_visib")
            if os.path.exists(mask_dir):
                shutil.rmtree(mask_dir)

    def _img_size(self, sceneId):
        return (540, 720)

class GPCDataset_YCB(_Base_BOP):
    _SUBSET_NAMES = ["test"]
    _SCENEID_ZFILL      = 6
    _ANNID_ZFILL        = 6
    _MASK_OBJID_ZFILL   = 6
    _OBJID_ZFILL        = 6
    models_sub_dir      = "ycbv_models\models_fine"
    _ANN_START = 1

    def __init__(self, root, preload_annotation = True, check_completion = True, **kwargs):
        super().__init__(root = root, preload_annotation = preload_annotation, check_completion=check_completion, **kwargs)

    def _load_annotation(self, sceneId:int):
        subset, sceneName = self.get_data_dirs(sceneId)
        gt_json_path = os.path.join(self.root, subset, sceneName, "scene_gt.json")
        info_json_path = os.path.join(self.root, subset, sceneName, "scene_camera.json")
        
        gt_json     = JsonIO.load_json(gt_json_path)
        self._gt_list[sceneId] = gt_json
        
        info_json   = JsonIO.load_json(info_json_path)
        self._info_list[sceneId] = info_json

    def _img_size(self, sceneId:int):
        return (480, 640)  
# tless = GPCDataset_Tless(r"G:\datasets\t-less_v2", preload_annotation = True)
# tless.use_zip = False
# tless[0]
# tless._generate_masks(cover=True)
# tless._generate_down_sample_scene(_not_save = True)
class _woTablePose(_Base_BOP):
    """_summary_

    Args:
        _Base_BOP (_type_): _description_
    """
    _INTR_DICT = {}

    def __init__(self, root, preload_annotation=True, check_completion = True, **kwargs):
        super().__init__(root = root, preload_annotation = preload_annotation, check_completion=check_completion, **kwargs)

        if check_completion:
            self._generate_T_w2c()

    @staticmethod
    def get_polygon_mask(image:np.ndarray):
        from matplotlib.path import Path
        fig, ax = plt.subplots()
        ax.set_title("左键点击添加点，右键完成")
        points = []

        image_shape = image.shape
        # 初始化一个空图像用于显示
        ax.imshow(image, cmap='gray')

        # 鼠标点击事件处理函数
        def onclick(event):
            # 左键添加点
            if event.button == 1 and event.inaxes is not None:
                x, y = int(event.xdata), int(event.ydata)
                points.append((x, y))
                ax.plot(x, y, 'ro')
                fig.canvas.draw()
            # 右键结束
            elif event.button == 3 and len(points) >= 3:
                plt.close(fig)

        cid = fig.canvas.mpl_connect('button_press_event', onclick)
        plt.show(block=True)

        # 若没选够点则返回空 mask
        if len(points) < 3:
            print("未选中足够的点")
            return np.zeros(image_shape[:2], dtype=bool)

        # 构建 Path 并生成 mask
        poly_path = Path(points)
        height, width = image_shape[:2]
        x, y = np.meshgrid(np.arange(width), np.arange(height))
        coords = np.stack((x.flatten(), y.flatten()), axis=-1)
        mask = poly_path.contains_points(coords).reshape((height, width))
        return mask

    def _T_w2c_path(self, sceneId:int) -> str:
        subset, sceneName = self.get_data_dirs(sceneId)
        return os.path.join(self.root, "T_w2c", subset, "{}".format(str(sceneId).zfill(self._SCENEID_ZFILL)), "T_w2c.npy")

    def _T_w2c0_path(self, sceneId:int) -> str:
        subset, sceneName = self.get_data_dirs(sceneId)
        return os.path.join(self.root, "T_w2c", subset, "{}".format(str(sceneId).zfill(self._SCENEID_ZFILL)), "T_w2c0.npy")

    def mannul_annotate(self, sceneId:int):
        annId = 0
        rgb = self.load_rgb(sceneId, annId)
        depth = self.load_depth(sceneId, annId)

        subset, sceneName = self.get_data_dirs(sceneId)
        intr  = self._INTR_DICT[subset]

        pcd_map = depth_to_pcd_map(depth, intr, depth_scale=1.0)

        table_mask = self.get_polygon_mask(rgb)

        # 进行手动标注的后续处理
        pts3d = pcd_map[table_mask] # [N, 3]

        # 2. 用 RANSAC 在 pts3d 上拟合平面，排除离群点
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts3d)
        plane_model, inliers = pcd.segment_plane(distance_threshold=5,
                                                ransac_n=3,
                                                num_iterations=1000)
        [a, b, c, d] = plane_model
        inlier_pts = pts3d[inliers]
        # visualize_points(inlier_pts)

        # 3. 用 PCA 确定桌面 XY 轴方向
        centroid = np.mean(inlier_pts, axis=0)
        cov = np.cov((inlier_pts - centroid).T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        # 按特征值从大到小排序
        order = np.argsort(eigvals)[::-1]
        x_axis = eigvecs[:, order[0]]
        y_axis = eigvecs[:, order[1]]
        z_axis = np.cross(x_axis, y_axis)
        z_axis /= np.linalg.norm(z_axis)

        # 确保桌面 Z 轴与相机 Z 轴（[0,0,1]）点积为负
        if np.dot(z_axis, np.array([0, 0, 1])) > 0:
            x_axis = -x_axis
            z_axis = -z_axis

        # 4. 构建桌面坐标系的旋转矩阵 R
        R = np.vstack((x_axis, y_axis, z_axis)).T
        
        # 5. 取点云重心为桌面坐标系原点，计算相机在桌面坐标系下的位姿
        # 相机原点在桌面系下坐标 t = -R * centroid
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = centroid # T in C0

        # 可视化验证
        coord_sys = o3d.geometry.TriangleMesh.create_coordinate_frame(size=100, origin=[0, 0, 0])
        coord_sys.transform(T) # 将坐标系变换到桌面坐标系
        pcd_obj = visualize_points(pts3d, return_geometry=True)
        o3d.visualization.draw_geometries(pcd_obj + [coord_sys])

        # 保存结果
        path = self._T_w2c0_path(sceneId)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.save(path, T) # [4, 4]
        # ...
    
    def _generate_T_w2c(self, sceneIds = None, cover = False):
        """_summary_

        unit: mm

        Raises:
            ValueError: _description_
        """
        sceneIds      = self._get_scene_list() if sceneIds is None else sceneIds

        for sceneId in sceneIds:
            c0_path = self._T_w2c0_path(sceneId)
            if not cover and os.path.exists(c0_path):
                continue
            else:
                self.mannul_annotate(sceneId)

        for sceneId in tqdm(sceneIds, desc="Generate T_w2c for {}...".format(self.__class__.__name__)):
            T_list   = []
            path = self._T_w2c_path(sceneId)

            pcd_in_T = None
            ann_num = self._get_annId_num(sceneId)
            if not cover and os.path.exists(path):
                continue

            for annId in tqdm(range(ann_num), desc="Processing Annotations", leave=False):
                if annId == 0:
                    c0_path = self._T_w2c0_path(sceneId)
                    T = np.load(c0_path, allow_pickle=True) # [4, 4] T in C0
                    # 保存结果
                    T_list.append(T) # T in C0

                    pcd_in_C0_list, obj_ids = self._load_objs(sceneId, annId, in_Table=False, return_obj_ids=True, _cache_objs=True) # [N, 3]
                    pcd_in_T = {}
                    for oi, pcd in zip(obj_ids, pcd_in_C0_list):
                        pcd_in_T[oi] = transform_points(np.array(pcd.vertices)/ self.SCALER , np.linalg.inv(T))  # [N, 3]
                        pcd_in_T[oi] = np.concatenate([pcd_in_T[oi], np.ones((pcd_in_T[oi].shape[0], 1), dtype=np.float32)], axis=1) # [N, 4]
                    # pcd_in_C0 = np.concatenate([np.array(x.vertices) for x in pcd_in_C0_list], axis=0) / self.SCALER # [N, 3]
                    # pcd_in_T = transform_points(pcd_in_C0, np.linalg.inv(T)) # [N, 3]
                    # pcd_in_T = np.concatenate([pcd_in_T, np.ones((pcd_in_T.shape[0], 1), dtype=np.float32)], axis=1) # [N, 4]
                else:
                    pcd_in_Cn, obj_ids       = self._load_objs(sceneId, annId, in_Table=False, return_obj_ids=True) # [N, 3]
                    pcd_in_Cn = np.concatenate([np.array(x.vertices) for x, oi in zip(pcd_in_Cn, obj_ids) if oi in pcd_in_T], axis=0)  / self.SCALER # [N, 3]
                    pcd_in_Cn = np.concatenate([pcd_in_Cn, np.ones((pcd_in_Cn.shape[0], 1), dtype=np.float32)], axis=1) # [N, 4]
                    _pcd_in_T = np.concatenate([pcd_in_T[oi] for oi in obj_ids if oi in pcd_in_T]) # [N, 4]

                    # 最小二乘求解T_T_in_Cn
                    M_T, residuals, rank, s = np.linalg.lstsq(_pcd_in_T, pcd_in_Cn, rcond=None)  # M_T: [4, 4]
                    M = M_T.T  # 转置回来得到 M: [4, 4]
                    T_list.append(M) # T in C0

            self._obj_cache.clear()
                ###
                # pts3d_in_T = transform_points(pts3d, np.linalg.inv(T))
                # coord_sys = o3d.geometry.TriangleMesh.create_coordinate_frame(size=100, origin=[0, 0, 0])
                # pcd_obj = visualize_points(pts3d_in_T, return_geometry=True)
                # o3d.visualization.draw_geometries(pcd_obj + [coord_sys])
                ###
            os.makedirs(os.path.dirname(path), exist_ok=True)
            np.save(path, np.stack(T_list))
            if os.path.exists(self.annotation_pkl_path):
                os.remove(self.annotation_pkl_path)

            T_list.clear()

    def _load_annotation(self, sceneId:int):
        subset, sceneName = self.get_data_dirs(sceneId)
        gt_json_path = os.path.join(self.root, subset, sceneName, "scene_gt.json")
        info_json_path = os.path.join(self.root, subset, sceneName, "scene_camera.json")
        
        gt_json     = JsonIO.load_json(gt_json_path)
        self._gt_list[sceneId] = gt_json
        
        info_json   = JsonIO.load_json(info_json_path)
        ann_num = self._get_annId_num(sceneId)
        T_w2c_path  = self._T_w2c_path(sceneId)
        if not os.path.exists(T_w2c_path):
            self._generate_T_w2c(sceneIds = [sceneId], cover = True)
        T_w2c_list  = np.load(T_w2c_path, allow_pickle=True)
        
        for k, v in info_json.items():
            if k >= ann_num:
                break
            v["cam_R_w2c"]  = T_w2c_list[k][:3, :3] # [3, 3]
            v["cam_t_w2c"]  = T_w2c_list[k][:3, 3]

        self._info_list[sceneId] = info_json

class GPCDataset_HB(_woTablePose):
    _SUBSET_NAMES = ["val_kinect", "val_primesense"]
    _SCENEID_ZFILL      = 6
    _ANNID_ZFILL        = 6
    _MASK_OBJID_ZFILL   = 6
    _OBJID_ZFILL        = 6
    models_sub_dir      = "models"

    def _generate_T_w2c(self, sceneIds = None, cover = False):
        """_summary_

        unit: mm

        Raises:
            ValueError: _description_
        """
        intr_dict = {
            "val_kinect": np.array([[1062.203, 0.0, 971.3832], [0.0, 1060.9691, 540.0661], [0.0, 0.0, 1.0]], dtype=np.float32) ,
            "val_primesense": np.array([[537.4799, 0.0, 318.8965], [0.0, 536.1447, 238.3781], [0.0, 0.0, 1.0]], dtype=np.float32)
        }
        ds = 1.0

        aruco_dict    = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_50)
        parameters    = cv2.aruco.DetectorParameters()
        detector      = cv2.aruco.ArucoDetector(aruco_dict, parameters)
        sceneIds      = self._get_scene_list() if sceneIds is None else sceneIds
        for sceneId in tqdm(sceneIds, desc="Generate T_w2c for {}...".format(self.__class__.__name__)):
            T_list   = []
            pcd_in_T = None
            subset, sceneName = self.get_data_dirs(sceneId)
            ann_num = self._get_annId_num(sceneId)
            path = self._T_w2c_path(sceneId)
            if not cover and os.path.exists(path):
                continue

            for annId in tqdm(range(ann_num), desc="Processing Annotations", leave=False):
                if annId == 0:
                    rgb     = self.load_rgb(sceneId, annId)
                    depth   = self.load_depth(sceneId, annId)
                    intr       = intr_dict[subset]

                    # 生成 3D 点云 map (H x W x 3)
                    pcd_map = depth_to_pcd_map(depth, intr, ds)

                    # 检测 ArUco（使用 ArucoDetector）
                    corners, ids, rejected = detector.detectMarkers(rgb)
                    # 在 rgb 上绘制所有 rejected corners
                    # if rejected is not None:
                    #     for pts in rejected:
                    #         pts2d = pts.reshape(-1, 2).astype(int)
                    #         cv2.polylines(rgb, [pts2d], True, (0, 0, 255), 2)

                    # 1. 从 pcd_map 获取所有 rejected_corners 的三维坐标
                    if rejected is None:
                        raise ValueError("No rejected corners found")
                    pts3d = []
                    for pts in rejected:
                        for u, v in pts.reshape(-1, 2):
                            # 保证坐标在图像范围内
                            if 0 <= v < pcd_map.shape[0] and 0 <= u < pcd_map.shape[1]:
                                xyz = pcd_map[int(v), int(u)]
                                if not np.any(np.isnan(xyz)):
                                    pts3d.append(xyz)
                    pts3d = np.array(pts3d)
                    # if pts3d.shape[0] < 3:
                    #     continue
                    # visualize_points(pts3d)

                    # 2. 用 RANSAC 在 pts3d 上拟合平面，排除离群点
                    pcd = o3d.geometry.PointCloud()
                    pcd.points = o3d.utility.Vector3dVector(pts3d)
                    plane_model, inliers = pcd.segment_plane(distance_threshold=5,
                                                            ransac_n=3,
                                                            num_iterations=1000)
                    [a, b, c, d] = plane_model
                    inlier_pts = pts3d[inliers]
                    # visualize_points(inlier_pts)

                    # 3. 用 PCA 确定桌面 XY 轴方向
                    centroid = np.mean(inlier_pts, axis=0)
                    cov = np.cov((inlier_pts - centroid).T)
                    eigvals, eigvecs = np.linalg.eigh(cov)
                    # 按特征值从大到小排序
                    order = np.argsort(eigvals)[::-1]
                    x_axis = eigvecs[:, order[0]]
                    y_axis = eigvecs[:, order[1]]
                    z_axis = np.cross(x_axis, y_axis)
                    z_axis /= np.linalg.norm(z_axis)

                    # 确保桌面 Z 轴与相机 Z 轴（[0,0,1]）点积为负
                    if np.dot(z_axis, np.array([0, 0, 1])) > 0:
                        x_axis = -x_axis
                        z_axis = -z_axis

                    # 4. 构建桌面坐标系的旋转矩阵 R
                    R = np.vstack((x_axis, y_axis, z_axis)).T
                    
                    # 5. 取点云重心为桌面坐标系原点，计算相机在桌面坐标系下的位姿
                    # 相机原点在桌面系下坐标 t = -R * centroid
                    T = np.eye(4)
                    T[:3, :3] = R
                    T[:3, 3] = centroid

                    # 保存结果
                    T_list.append(T) # T in C0

                    pcd_in_C0_list = self._load_objs(sceneId, annId, in_Table=False, _cache_objs=True) # [N, 3]
                    pcd_in_C0 = np.concatenate([np.array(x.vertices) for x in pcd_in_C0_list], axis=0) / self.SCALER # [N, 3]
                    pcd_in_T = transform_points(pcd_in_C0, np.linalg.inv(T)) # [N, 3]
                    pcd_in_T = np.concatenate([pcd_in_T, np.ones((pcd_in_T.shape[0], 1), dtype=np.float32)], axis=1) # [N, 4]
                else:
                    pcd_in_Cn      = self._load_objs(sceneId, annId, in_Table=False) # [N, 3]
                    pcd_in_Cn = np.concatenate([np.array(x.vertices) for x in pcd_in_Cn], axis=0)  / self.SCALER # [N, 3]
                    pcd_in_Cn = np.concatenate([pcd_in_Cn, np.ones((pcd_in_Cn.shape[0], 1), dtype=np.float32)], axis=1) # [N, 4]
                    # 最小二乘求解T_T_in_Cn
                    M_T, residuals, rank, s = np.linalg.lstsq(pcd_in_T, pcd_in_Cn, rcond=None)  # M_T: [4, 4]
                    M = M_T.T  # 转置回来得到 M: [4, 4]
                    T_list.append(M) # T in C0

            self._obj_cache.clear()
                ###
                # pts3d_in_T = transform_points(pts3d, np.linalg.inv(T))
                # coord_sys = o3d.geometry.TriangleMesh.create_coordinate_frame(size=100, origin=[0, 0, 0])
                # pcd_obj = visualize_points(pts3d_in_T, return_geometry=True)
                # o3d.visualization.draw_geometries(pcd_obj + [coord_sys])
                ###
            os.makedirs(os.path.dirname(path), exist_ok=True)
            np.save(path, np.stack(T_list))
            if os.path.exists(self.annotation_pkl_path):
                os.remove(self.annotation_pkl_path)

            T_list.clear()

    def _img_size(self, sceneId:int):
        subset, _ = self.get_data_dirs(sceneId)
        if subset == "val_kinect":
            return (1080, 1920)
        elif subset == "val_primesense":
            return (480, 640)
        else:
            raise ValueError("Unknown subset: {}".format(subset))

class GPCDataset_LMO(_woTablePose):
    _SUBSET_NAMES = ["test"]
    _INTR_DICT = {"test": np.array([572.4114, 0.0, 325.2611, 0.0, 573.5704, 242.049, 0.0, 0.0, 1.0], dtype=np.float32).reshape(3, 3)}

    _SCENEID_ZFILL      = 6
    _ANNID_ZFILL        = 6
    _MASK_OBJID_ZFILL   = 6
    _OBJID_ZFILL        = 6
    models_sub_dir      = "models"
    
    def __init__(self, root, preload_annotation=True, check_completion=True, **kwargs):
        super().__init__(root, preload_annotation, check_completion=check_completion, **kwargs)

    @classmethod
    def split(cls, root):
        import networkx as nx
        def get_T_in_8(annId):
            obj_Rs = [x["cam_R_m2c"].reshape(3,3) for x in scene_gt[annId]]
            obj_ts = [x["cam_t_m2c"] for x in scene_gt[annId]]
            obj_ids = [x["obj_id"] for x in scene_gt[annId]]
            obj_Ts = []
            for R, t in zip(obj_Rs, obj_ts):
                T = np.eye(4, dtype=np.float32)
                T[:3, :3] = R
                T[:3, 3] = t
                obj_Ts.append(T)
            obj_Ts = np.stack(obj_Ts, axis=0) # [N, 4, 4]

            obj_8_Ts = obj_Ts[obj_ids.index(8)] # [4, 4]

            obj_Ts_in_8 = np.linalg.inv(obj_8_Ts) @ obj_Ts # [N, 4, 4]
            return obj_Ts_in_8

        scene_gt_path = os.path.join(root, r"test\000002\scene_gt.json")
        scene_gt:dict[int, list[_Base_BOP.gt_dict]] = JsonIO.load_json(scene_gt_path)

        splited_scenes = []
        matched_annIds = []

        connect_mat = np.eye(len(scene_gt), dtype=bool)

        for annId in tqdm(range(len(scene_gt))):
            if annId in matched_annIds:
                continue
            obj_Ts_in_8 = get_T_in_8(annId) # [N, 4, 4]

            for annId2 in range(annId+1, len(scene_gt)):
                obj_Ts_in_8_test = get_T_in_8(annId2) # [N, 4, 4]
                if  obj_Ts_in_8.shape[0] == obj_Ts_in_8_test.shape[0] and \
                    np.allclose(obj_Ts_in_8[:,:3,:3], obj_Ts_in_8_test[:,:3,:3], atol=1e-1) and \
                    np.allclose(obj_Ts_in_8[:,:3,3], obj_Ts_in_8_test[:,:3,3], atol=10):
                    connect_mat[annId, annId2] = True
        
        G = nx.from_numpy_array(connect_mat)
        
        # 获取所有连通分量（每个分量是一个set）
        connected_components = list(nx.connected_components(G))
        
        # 转换为列表形式（如：[0, 1, 2]），可选按顺序排序
        splited = [sorted(list(group)) for group in connected_components]

        # 生成分割数据集
        scene_camera_path = os.path.join(root, r"test\000002\scene_camera.json")
        scene_camera:dict[int, list[_Base_BOP.gt_dict]] = JsonIO.load_json(scene_camera_path)
        scene_gt_info = JsonIO.load_json(os.path.join(root, r"test\000002\scene_gt_info.json"))

        new_dir = root + "_splited"
        shutil.copytree(os.path.join(root, "test", "models"), os.path.join(new_dir, "test", "models"), dirs_exist_ok=True)
        si = -1
        for group in splited:
            if len(group) > 8:
                si += 1
                new_scene_camera = {}
                new_scene_gt = {}
                new_scene_gt_info = {}
                os.makedirs(os.path.join(new_dir, "test", str(si).zfill(6)), exist_ok=True)
                os.makedirs(os.path.join(new_dir, "test", str(si).zfill(6), "rgb"), exist_ok=True)
                os.makedirs(os.path.join(new_dir, "test", str(si).zfill(6), "depth"), exist_ok=True)
                os.makedirs(os.path.join(new_dir, "test", str(si).zfill(6), "mask"), exist_ok=True)
                os.makedirs(os.path.join(new_dir, "test", str(si).zfill(6), "mask_visib"), exist_ok=True)
                for new_ai, annId in enumerate(group):
                    shutil.copy(os.path.join(root, "test", "000002", "rgb", "{}.png".format(str(annId).zfill(6))), 
                                os.path.join(new_dir, "test", str(si).zfill(6), "rgb", "{}.png".format(str(new_ai).zfill(6))))
                    shutil.copy(os.path.join(root, "test", "000002", "depth", "{}.png".format(str(annId).zfill(6))),
                                os.path.join(new_dir, "test", str(si).zfill(6), "depth", "{}.png".format(str(new_ai).zfill(6))))
                    
                    obj_ids = [x["obj_id"] for x in scene_gt[annId]]
                    for oi in range(len(obj_ids)):
                        shutil.copy(os.path.join(root,    "test", "000002",         "mask", "{}_{}.png".format(str(annId).zfill(6), str(oi).zfill(6))),
                                    os.path.join(new_dir, "test", str(si).zfill(6), "mask", "{}_{}.png".format(str(new_ai).zfill(6), str(oi).zfill(6))))
                        shutil.copy(os.path.join(root,    "test", "000002",         "mask_visib", "{}_{}.png".format(str(annId).zfill(6), str(oi).zfill(6))),
                                    os.path.join(new_dir, "test", str(si).zfill(6), "mask_visib", "{}_{}.png".format(str(new_ai).zfill(6), str(oi).zfill(6))))

                    new_scene_camera[new_ai]    = scene_camera[annId]
                    new_scene_gt[new_ai]        = scene_gt[annId]
                    new_scene_gt_info[new_ai]   = scene_gt_info[annId]
                JsonIO.dump_json(os.path.join(new_dir, "test", str(si).zfill(6), "scene_camera.json"), new_scene_camera)
                JsonIO.dump_json(os.path.join(new_dir, "test", str(si).zfill(6), "scene_gt.json"), new_scene_gt)
                JsonIO.dump_json(os.path.join(new_dir, "test", str(si).zfill(6), "scene_gt_info.json"), new_scene_gt_info)

    def _img_size(self, sceneId:int):
        return (480, 640)
        

# GPCDataset_LMO.split(r"G:\datasets\lmo_test_all")
# lmo = GPCDataset_LMO(r"G:\datasets\lmo_test_all_splited", preload_annotation=True, check_completion=True)
# ycb = GPCDataset_YCB(r"G:\datasets\ycbv_test_all", preload_annotation=True)


class GPCDataset(torch.utils.data.Dataset):
    def __init__(self, *datasets:_Base_GPCDataset, augment_args = None):
        self.datasets = datasets
        self.lengths = [len(dataset) for dataset in datasets]
        self.cum_lengths = np.cumsum(self.lengths)
        
        self.augment_args = augment_args

        # if self.augment_args is not None:
        #     self.augment_args["flip_rate"] = 0.0

    def __len__(self):
        return sum([len(dataset) for dataset in self.datasets])

    @classmethod
    def _get_aug_Tmat(cls, augment_args:dict = None):
        Tmat = torch.eye(4, dtype=torch.float32)
        if augment_args:
            if augment_args.get("rotate", False):
                Tmat[:3, :3] = torch.tensor(R.from_euler('z', torch.empty(1).uniform_(-np.pi/2, np.pi/2)).as_matrix(), dtype=torch.float32)
            if augment_args.get("flip", False):
                _rand_ = np.random.rand()
                M = torch.eye(4, dtype=Tmat.dtype)
                if _rand_ > 0.0 and _rand_ < 0.20:
                    M[0,0] = -1
                elif _rand_ > 0.20 and _rand_ < 0.40:
                    M[1,1] = -1
                Tmat = torch.matmul(Tmat, M)
        return Tmat

    @classmethod
    def augment(cls, input_aug_pcd:Tensor,
                 augment_args:dict = None):
        """
        Args:
            rgb   (np.ndarray):    [H, W, 3] 
            depth (Tensor):  [1, H, W]
            # intr  (Tensor):  [3, 3]
            # Ts_Cn_in_T (Tensor): [4, 4]
            ctt_map (Tensor): [3+11, H, W]
            mask (Tensor): [1, H, W]
        """
        point_noise     = augment_args.get("point_noise", 0.0)
        normal_noise    = augment_args.get("normal_noise", 0.0)

        input_aug_pcd[..., :3]  += torch.randn_like(input_aug_pcd[..., :3]) * point_noise 
        input_aug_pcd[..., 3:6] += torch.randn_like(input_aug_pcd[..., 3:6]) * normal_noise 
        input_aug_pcd[..., 3:6] = input_aug_pcd[..., 3:6] / torch.norm(input_aug_pcd[..., 3:6], dim=-1, keepdim=True) 

        return input_aug_pcd

    def _clear_zip_(self):
        import shutil
        comfirm = input("Are you sure to delete all zip files? (y/n)")
        if comfirm == "y":
            for dataset in self.datasets:
                zip_dir = dataset.zip_dir
                if os.path.exists(zip_dir):
                    shutil.rmtree(zip_dir)
                    print("Delete zip dir: {}".format(zip_dir))
                else:
                    print("Zip dir not exists: {}".format(zip_dir))

    def pre_load_scenes(self):
        for dataset in tqdm(self.datasets, desc="Preload scenes..."):
            for si in tqdm(dataset._get_scene_list(), desc="Preload scenes", leave=False):
                dataset.load_down_sampled_scene(si)
    
    def set_use_zip(self, use_zip:bool):
        for dataset in self.datasets:
            dataset.use_zip = use_zip

    def set_return_input_2d(self, return_input_2d:bool):
        for dataset in self.datasets:
            dataset._return_input_2d = return_input_2d
    
    def get_return_input_2d(self):
        values = [x._return_input_2d for x in self.datasets]
        assert all(values) or all([not x for x in values]), "All datasets should have the same return_input_2d value"
        return values[0]
        
    def get_sub_dataset_idx(self, idx:int):
        dataset_i:int   = int(np.where(idx < self.cum_lengths)[0][0])
        sub_i:int       = int(idx - self.cum_lengths[dataset_i - 1] if dataset_i > 0 else idx)
        return dataset_i, sub_i

    def __getitem__(self, idx:int):
        dataset_i, sub_i = self.get_sub_dataset_idx(idx)
        # dataset_i   = np.where(idx < self.cum_lengths)[0][0]
        # sub_i       = idx - self.cum_lengths[dataset_i - 1] if dataset_i > 0 else idx
        
        T_augment_mat = self._get_aug_Tmat(self.augment_args)


        if not self.get_return_input_2d():
            input_aug_pcd, input_valid_mask, tgt_aug_pcd, actually_visible, to_infer = self.datasets[dataset_i][sub_i]
            if self.augment_args is not None:
                point_noise     = self.augment_args.get("point_noise", 0.0)
                normal_noise    = self.augment_args.get("normal_noise", 0.0)

                input_aug_pcd[..., :3]  += torch.randn_like(input_aug_pcd[..., :3]) * point_noise 
                input_aug_pcd[..., 3:6] += torch.randn_like(input_aug_pcd[..., 3:6]) * normal_noise 
                input_aug_pcd[..., 3:6] = input_aug_pcd[..., 3:6] / torch.norm(input_aug_pcd[..., 3:6], dim=-1, keepdim=True) 
            return input_aug_pcd, input_valid_mask, tgt_aug_pcd, actually_visible, to_infer, T_augment_mat
        else:
            rgb, depth, intr, Ts_Cn_in_T, mask, depth_scale, ctt_map, \
                tgt_aug_pcd, actually_visible, to_infer = self.datasets[dataset_i][sub_i]
            depth *= depth_scale
            if self.augment_args is not None:
                rgb, depth, mask, ctt_map, intr, Ts_Cn_in_T = CFDDataset.augment(
                    rgb, depth, mask, ctt_map=ctt_map, intr=intr, Ts_Cn_in_T=Ts_Cn_in_T, augment_args=self.augment_args)
            
            return rgb, depth, intr, Ts_Cn_in_T, mask, ctt_map, \
                tgt_aug_pcd, actually_visible, to_infer, T_augment_mat

def collate_fn(batch):
    input_aug_pcd, input_valid_mask, tgt_aug_pcd, actually_visible, to_infer, T_augment_mat = zip(*batch)

    T_augment_mat = torch.stack(T_augment_mat, dim=0) # [B, 4, 4]

    return input_aug_pcd, input_valid_mask, tgt_aug_pcd, actually_visible, to_infer, T_augment_mat

def gpc_datas_to_cuda(datas:list[Tensor]):
    if len(datas) == 6:
        wo_input = False
        input_aug_pcd, input_valid_mask, tgt_aug_pcd, actually_visible, to_infer, T_augment_mat = datas
    elif len(datas) == 4:
        wo_input = True
        tgt_aug_pcd, actually_visible, to_infer, T_augment_mat = datas
    else:
        raise ValueError("Invalid data length: {} for input data of {}".format(len(datas), GPCTrainer.__class__.__name__))
    # convert to cuda tensor
    T_augment_mat  = T_augment_mat.cuda()
    
    if not wo_input:
        input_aug_pcd = [x.cuda() for x in input_aug_pcd]
        input_valid_mask = [x.cuda() for x in input_valid_mask]
        input_aug_pcd, _            = stack_unequal_length(input_aug_pcd, number=2**17) # [B, N, 9]
        input_valid_mask, _         = stack_unequal_length(input_valid_mask, number=2**17) # [B, N]
        input_aug_pcd       = LocalVolume.transform_augpcd(input_aug_pcd,   T_augment_mat) # [B, N, 9]

    tgt_aug_pcd         = [x.cuda() for x in tgt_aug_pcd]
    actually_visible    = [x.cuda() for x in actually_visible]
    to_infer            = [x.cuda() for x in to_infer]
    tgt_aug_pcd, padding_mask   = stack_unequal_length(tgt_aug_pcd,    number=2**17) # [B, N, 9]
    actually_visible, _         = stack_unequal_length(actually_visible, number=2**17) # [B, N]
    to_infer, _                 = stack_unequal_length(to_infer, number=2**17) # [B, N]
    tgt_aug_pcd_length          = torch.sum(~padding_mask, dim=-1) # [B]

    tgt_aug_pcd         = LocalVolume.transform_augpcd(tgt_aug_pcd,     T_augment_mat) # [B, N, 9]
    
    if not wo_input:
        return input_aug_pcd, input_valid_mask, tgt_aug_pcd, actually_visible, to_infer, tgt_aug_pcd_length, T_augment_mat
    else:
        return tgt_aug_pcd, actually_visible, to_infer, tgt_aug_pcd_length, T_augment_mat

# TODO: 传入输入，转化为volume，运行网络。走通之后再写HB的
class GPC(torch.nn.Module):
    # 空间感知与补全
    # input: RGBD + mask（单独训练时以真值传入）
    # 转化：rgbd -> 点云，取maksed points中的fps的点云作
    # 再转化为volume
    # 网络：Unet
    # 输出：sdf + feature
    def __init__(self, config: dict, extra_feature_dim:int = 0):
        super(GPC, self).__init__()
        self.config = config
        
        self.XYZ            = Tensor(self.config["VolumeXYZ"]).to("cuda")
        self.max_pcd_num    = self.config["MAX_PCD_NUM"]
        self.voxel_size     = self.config["voxel_size"]
        self.volume_size    = (self.XYZ-1) * self.voxel_size # [3]
        self.max_step_num = int(max(self.XYZ).item())

        self.unet_feat_channels = self.config.get("unet_feat_channels", [64, 128, 256])
        # self.feature_2d_channels = 32
        self.unet = UNet3D(input_channel_num=LocalVolume.VOLUME_C + extra_feature_dim, 
                           feat_channels=self.unet_feat_channels, output_channel_num=1) # [BK, 11, X, Y, Z] -> [BK, 1, X, Y, Z], [BK, 32, X, Y, Z] A = 16

        def assign__load_from_state_dict(module):
            module._load_from_state_dict = types.MethodType(_load_from_state_dict, module)
            for name, child in module._modules.items():
                if child is not None:
                    assign__load_from_state_dict(child)
        assign__load_from_state_dict(self)
        del assign__load_from_state_dict
        
    def _sample_from_input(self, input_aug_pcd:Tensor, input_aug_pcd_length:Tensor):
        """_summary_

        Args:
            input_aug_pcd (Tensor): [B, N, 9]
            input_aug_pcd_length (Tensor): [B]

        Returns:
            _type_: _description_
        """
        top_k = self.config["volume_per_batch"]
        _random = self._is_training() if hasattr(self, "_is_training") else False

        # exclude outliers
        _pcd = input_aug_pcd[..., :3]
        input_aug_pcd_mask = generate_length_mask(input_aug_pcd_length, input_aug_pcd.shape[1]) # [B, N]
        mean_ = torch.sum(_pcd * input_aug_pcd_mask[..., None], 1, keepdim=True) / input_aug_pcd_length[:, None, None] # [B, 1, 3]
        std   = torch.sqrt(torch.sum((_pcd - mean_)**2 * input_aug_pcd_mask[..., None], 1, keepdim=True) / input_aug_pcd_length[:, None, None]) # [B, 3]

        _pcd_axis_equal = (_pcd - mean_ ) / std # [B, N, 3]
        outlier_mask = torch.norm(_pcd_axis_equal, dim=-1) > 1.5 # [B, N]

        include_pcd, padding_mask = batch_mask_slice(_pcd, ~outlier_mask, number="max") # [B, N', 3], [B, N']

        centers_3d, _   = sample_farthest_points(include_pcd, 
                    torch.sum(~padding_mask,-1), top_k, random_start_point=_random) # [B, top_k, 3]
        centers_3d[..., 2] = self.volume_size[2] / 2 - self.voxel_size
        return centers_3d

    def _input_pcd_to_volume(self, input_aug_pcd, input_aug_pcd_length, centers_3d, input_pcd_feature = None):
        max_pcd_num = self.max_pcd_num
        voxel_size  = self.voxel_size
        volume_size = self.volume_size
        
        input_lv, input_feature    = LocalVolume.sample_from_augpcd(centers_3d, input_aug_pcd,
            max_pcd_num, volume_size, voxel_size, input_aug_pcd_length, table_step=voxel_size/2, pcd_feature=input_pcd_feature) # [B, K, X, Y, Z, D], [B, K, X, Y, Z, F]


        input_volume= input_lv.volume # [B, K, X, Y, Z, D]
        B, K, X, Y, Z = input_volume.shape[:5]
        # volume_range = torch.stack([input_volume[...,  0,  0,  0, LocalVolume.get_VolumeC_slice("point")],
        #                     input_volume[..., -1, -1, -1, LocalVolume.get_VolumeC_slice("point")]], dim=-2) # [B, K, 2, 3]
        input_volume    = torch.reshape(input_volume, (B*K, X, Y, Z, -1)) # [BK, X, Y, Z, D]
        if input_pcd_feature is not None:
            input_feature   = torch.reshape(input_feature, (B*K, X, Y, Z, -1)) # [BK, X, Y, Z, D]
            input_volume    = torch.cat([input_volume, input_feature], dim=-1)

        return input_volume
    
    def tgt_pcd_to_volume(self, 
                          tgt_aug_pcd:Tensor, actually_visible:Tensor, to_infer:Tensor, tgt_aug_pcd_length:Tensor, 
                          centers_3d:Tensor, return_tgt_local_augpcd:bool = False):
        """_summary_

        Args:
            tgt_aug_pcd (Tensor): [B, N, 9]
            actually_visible (Tensor): [B, N] bool
            to_infer (Tensor): [B, N] float
            tgt_aug_pcd_length (Tensor): [B] int
            centers_3d (Tensor): [B, K, 3] float

        Returns:
            tuple[Tensor,Tensor]: tgt_local_volume [ BK, X, Y, Z, C], tgt_local_visible_volume [BK, X, Y, Z, C]
        """
        tgt_lv, to_infer_score         = LocalVolume.sample_from_augpcd(centers_3d, tgt_aug_pcd, 
                    self.max_pcd_num, self.volume_size, self.voxel_size, 
                    tgt_aug_pcd_length, table_step=self.voxel_size/2, pcd_feature=to_infer[..., None], volume_filtering=True)
        tgt_local_volume  = tgt_lv.volume # [B, K, X, Y, Z, C]
        B, K, X, Y, Z = tgt_local_volume.shape[:5]
        tgt_local_volume  = torch.reshape(tgt_local_volume,
                        (B*K, X, Y, Z, -1)) # [BK, X, Y, Z, C]

        density = tgt_local_volume[..., LocalVolume.get_VolumeC_slice("density")]
        density[density > 0] = 1.0
        if not (self.config["sdf_weight_mode"] & 1):
            to_infer_score = torch.reshape(to_infer_score,
                        (B*K, X, Y, Z, -1)) # [BK, X, Y, Z, 1]
            density *= (to_infer_score) # [BK, X, Y, Z, 1]
        tgt_local_volume[..., LocalVolume.get_VolumeC_slice("density")] = density


        # tgt_visible_aug_pcd, _padding = batch_mask_slice(tgt_aug_pcd, actually_visible, number=2**17) # [B, ?, 9]
        # tgt_visible_lv, _  = LocalVolume.sample_from_augpcd(centers_3d, tgt_visible_aug_pcd, 
        #                                                         self.max_pcd_num, self.volume_size, self.voxel_size, 
        #                                                         tgt_aug_pcd_length, table_step=self.voxel_size/2, volume_filtering=True)
        # tgt_local_visible_volume = tgt_visible_lv.volume # [B, K, X, Y, Z, C]
        # tgt_local_visible_volume = torch.reshape(tgt_local_visible_volume,
        #                 (B*K, X, Y, Z, -1)) # [BK, X, Y, Z, C]

        if return_tgt_local_augpcd:
            tgt_local_augpcd  = tgt_lv.augpcd # [B, K, N, 9]
            tgt_local_augpcd  = torch.reshape(tgt_local_augpcd,
                            (B*K, tgt_local_augpcd.shape[2], tgt_local_augpcd.shape[3])) # [BK, N, 9]
            return tgt_local_volume, tgt_local_augpcd # [BK, X, Y, Z, C], [BK, X, Y, Z, C], [BK, N, 9]
        else:
            return tgt_local_volume # [BK, X, Y, Z, C], [BK, X, Y, Z, C], [BK, X, Y, Z, 1]

    def forward(self, input_aug_pcd:Tensor, input_valid_mask:Tensor, centers_3d = None, input_pcd_feature = None):
        """_summary_

        Args:
            input_volume     (Tensor): [BK, X, Y, Z, 11]
            contact_family   (Tensor): [BK, NUMBER, 9]
            contact_family_valid_mask (Tensor): [BK, NUMBER]
        """
        _timer = _CudaSectionTimer(device=input_aug_pcd.device, enabled=False)
        _timer.start("sample_from_input")
        input_aug_pcd_length = torch.sum(input_valid_mask, -1)
        if centers_3d is None:
            centers_3d = self._sample_from_input(input_aug_pcd, input_aug_pcd_length) # [B, K, 3]
        _timer.stop("sample_from_input")
            # centers_3d = input_aug_pcd[
            #     torch.arange(input_aug_pcd.shape[0], device=input_aug_pcd.device).repeat_interleave(4),
            #     torch.randint(0, input_aug_pcd.shape[1], (16,)), 
            #     :3] # [B, 1, 3]
            # centers_3d = centers_3d.reshape(input_aug_pcd.shape[0], 4, 3)
            # centers_3d[..., 2] = self.volume_size[2] / 2 - self.voxel_size

        # b = 0
        # geo = visualize_points_by_sphere(centers_3d[b], radius=0.01, return_geometry=True)
        # pcd = visualize_points(input_aug_pcd[b, :input_aug_pcd_length[b], :3], colors=input_aug_pcd[b, :input_aug_pcd_length[b], 6:9]/255, return_geometry=True)
        # coord = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1, origin=[0, 0, 0])
        # o3d.visualization.draw_geometries(geo + pcd + [coord])
        _timer.start("input_pcd_to_volume")
        input_volume = self._input_pcd_to_volume(
            input_aug_pcd, input_aug_pcd_length, centers_3d, input_pcd_feature) # [BK, X, Y, Z, 11]
        _timer.stop("input_pcd_to_volume")

        _timer.start("standardize_volume")
        ## standardize volume
        BK = input_volume.shape[0]
        _normed_input_volume = input_volume.clone()
        # grid
        grid = _normed_input_volume[..., LocalVolume.get_VolumeC_slice("point")] # [BK, X, Y, Z, 3]
        grid = grid - centers_3d.reshape(BK, 1, 1, 1, 3) # [BK, X, Y, Z, 3]
        _normed_input_volume[..., LocalVolume.get_VolumeC_slice("point")] = grid # [BK, X, Y, Z, 3]
        # color
        color = _normed_input_volume[..., LocalVolume.get_VolumeC_slice("color")] # [BK, X, Y, Z, 3]
        color = color / 255.0 # [BK, X, Y, Z, 3]
        _normed_input_volume[..., LocalVolume.get_VolumeC_slice("color")] = color # [BK, X, Y, Z, 3]
        # density
        density = _normed_input_volume[..., LocalVolume.get_VolumeC_slice("density")] # [BK, X, Y, Z, 1]
        density = torch.clamp(torch.log10(density + 1), 0, 2) / 2 # [BK, X, Y, Z, 1]
        _normed_input_volume[..., LocalVolume.get_VolumeC_slice("density")] = density # [BK, X, Y, Z, 1]
        # normal
        _normed_input_volume = torch.permute(_normed_input_volume, (0, 4, 1, 2, 3)) # [BK, 11, X, Y, Z]
        _timer.stop("standardize_volume")

         # unet

        _timer.start("unet")
        sdf, features = self.unet(_normed_input_volume) # [BK, 1, X, Y, Z], [BK, 64, X, Y, Z]
        features = features[-1]

        sdf             = torch.permute(sdf, (0, 2, 3, 4, 1)) # [BK, X, Y, Z, 1]
        features        = torch.permute(features, (0, 2, 3, 4, 1)) # [BK, X, Y, Z, C]
        _timer.stop("unet")
        # input_volume    = torch.permute(input_volume, (0, 2, 3, 4, 1)) # [BK, X, Y, Z, 11]

        _timer.report()

        return sdf, features, input_volume, centers_3d # [BK, X, Y, Z, 1]

class GPCLoss(torch.nn.Module):
    def __init__(self, config:dict):
        super(GPCLoss, self).__init__()
        self.config = config

        self.XYZ            = Tensor(self.config["VolumeXYZ"]).to("cuda")
        self.max_step_num   = int(max(self.XYZ).item())
        self.max_pcd_num    = self.config["MAX_PCD_NUM"]
        self.voxel_size     = self.config["voxel_size"]
        self.volume_size    = (self.XYZ-1) * self.voxel_size # [3]

        self.LSN            = config.get("line_sample_num" , 16)    # line sample number
        self.CLSN           = config.get("ctt_on_line_sample_num", 16)    # connect line sample number
        self.K              = config.get("volume_per_batch", 4)
        self.NUMBER         = config["contact_family_num_per_volume"]

        # self.smoother = SmoothAsymmetricLoss(alpha=100.0, k=5.0)
        self._dist_weight_threshold = 0.02
        self._dist_weight_max       = 0.4 * torch.norm(self.volume_size) # 0.332...
        self._dist_weight_scaler    = 1.0
        self._density_weights_conv = torch.nn.Conv3d(1, 1, 5, padding='same', padding_mode='replicate', bias=False)
        self._density_weights_conv.weight.requires_grad = False  # 冻结权重
        self._density_weights_conv.weight.data = self.gaussian_3d_kernel(5, 0.8, device="cuda")[None, None, ...]  # 设置权重
        self._density_weight_scaler = 5.0

        self._sdf_normal_conv      = torch.nn.Conv3d(1, 3, 5, padding='same', padding_mode='replicate', bias=False)
        soble_kernel = torch.stack(gen_3d_sobel_kernel(5), dim=0).to("cuda").unsqueeze(1) # [3, 1, 5, 5, 5]
        self._sdf_normal_conv.weight.requires_grad = False  # 冻结权重
        self._sdf_normal_conv.weight.data = soble_kernel

        # 损失应用不同的权重：
        # 1、可见侧附近的点权重更大。
        # 2、不可见的体素是需要推测的，距离可见侧越远的，权重越低。
        # 3、可见的但不在表面附近的体素，距离越远权重越低。

        # 需要：1、距离衰减函数
        # 输入相机坐标，计算哪些是可见体素，不可见体素到可见侧的距离

    @staticmethod
    def gaussian_3d_kernel(kernel_size: int, sigma: float, device='cpu'):
        """
        生成一个 3D 高斯核。
        :param kernel_size: 高斯核的尺寸，必须是奇数。
        :param sigma: 高斯分布的标准差。
        :param device: 计算设备，默认为 'cpu'。
        :return: 归一化的 3D 高斯核，形状为 (kernel_size, kernel_size, kernel_size)。
        """
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size 必须是奇数")
        
        # 生成中心对称的坐标网格
        center = kernel_size // 2
        x, y, z = torch.meshgrid(
            torch.arange(kernel_size, device=device) - center,
            torch.arange(kernel_size, device=device) - center,
            torch.arange(kernel_size, device=device) - center,
            indexing='ij'
        )
        
        # 计算 3D 高斯核
        kernel = torch.exp(-(x**2 + y**2 + z**2) / (2 * sigma**2))
        
        # 归一化
        kernel /= kernel.sum()
        
        return kernel

    # def forward(self, 
    #             pred_sdf:Tensor, 
    #             tgt_volume:Tensor,
    #             tgt_local_visible_volume:Tensor):
    def forward(self, 
            pred_sdf:Tensor, 
            tgt_volume:Tensor):
        """_summary_

        Args:
            pred_sdf (Tensor):                  [BK, X, Y, Z, 1]
            tgt_volume (Tensor):                [BK, X, Y, Z, 11]
        """
        def plot_sdf(b):
            # for i in range(16):
            #     plt.subplot(4, 8, i+1)
            #     plt.imshow(pred_sdf[b,:,:,i,0].detach().cpu().numpy())
            # for i in range(16, 32):


            LocalVolume.visualize_sdf(pred_sdf[b], tgt_volume[b,..., 1:4])
            LocalVolume.visualize_sdf(tgt_volume[b,...,0:1], tgt_volume[b,..., 1:4])

        def plot_density(b):
            coord       = LocalVolume.get_Volume_item(tgt_volume, "point")[b] # [X, Y, Z, 3]
            density     = LocalVolume.get_Volume_item(tgt_volume, "density")[b, ..., 0] # [X, Y, Z]

            density_pcd = density[density > 0]  # [?, 3]
            coord_pcd   = coord[density > 0]    # [?, 3]
            visualize_points_by_sphere(coord_pcd, radius=density_pcd*0.001)
        
        # sdf weight
        density     = LocalVolume.get_Volume_item(tgt_volume, "density") # [BK, X, Y, Z, 1]
        tgt_sdf     = LocalVolume.get_Volume_item(tgt_volume, "dist") # [BK, X, Y, Z, 1]


        density     = torch.clip(density, min=0)
        density     = torch.permute(density, (0, 4, 1, 2, 3)) # [BK, 1, X, Y, Z]
        density     = torch.sqrt(density) # [BK, 1, X, Y, Z]
        
        density_weight = self._density_weights_conv(density) # [BK, 1, X, Y, Z]
        density_weight = torch.permute(density_weight, (0, 2, 3, 4, 1)) # [BK, X, Y, Z, 1]
        density_weight = density_weight * self._density_weight_scaler + 1 # [BK, X, Y, Z, 1]
        
        visible_dist    = torch.abs(LocalVolume.get_Volume_item(tgt_volume, "dist")) # [BK, X, Y, Z, 1]
        visible_dist    = torch.clip(visible_dist - self._dist_weight_threshold, 0, self._dist_weight_max - self._dist_weight_threshold) # [BK, X, Y, Z, 1]
        if self.config["sdf_weight_mode"] & 2:
            visible_weight = 1
        else:
            visible_weight  = 1 - visible_dist / (self._dist_weight_max - self._dist_weight_threshold) # [BK, X, Y, Z, 1]
            visible_weight  = visible_weight * self._dist_weight_scaler + 0.5
        weight          = visible_weight * density_weight
        
        sdf_loss    = torch.nn.functional.mse_loss(pred_sdf, tgt_sdf, reduction='none') # [BK, X, Y, Z, 1]
        sdf_loss    = (sdf_loss * weight).sum((-1, -2, -3, -4)) / weight.sum((-1, -2, -3, -4)) # [BK]
        sdf_loss    = sdf_loss.mean() 

        pred_sdf_normal = self._sdf_normal_conv(pred_sdf.permute(0, 4, 1, 2, 3)) / self.voxel_size # [BK, 3, X, Y, Z]
        tgt_sdf_normal  = self._sdf_normal_conv(tgt_sdf.permute(0, 4, 1, 2, 3))  / self.voxel_size # [BK, 3, X, Y, Z]
        tgt_sdf_normal  = torch.clamp(tgt_sdf_normal, -1, 1)
        sdf_normal_loss = torch.nn.functional.mse_loss(pred_sdf_normal, tgt_sdf_normal, reduction='none') # [BK, 3, X, Y, Z]
        sdf_normal_loss = torch.permute(sdf_normal_loss, (0, 2, 3, 4, 1)) # [BK, X, Y, Z, 3]
        sdf_normal_loss = (sdf_normal_loss * weight).sum((-1, -2, -3, -4)) / weight.sum((-1, -2, -3, -4)) # [BK]
        sdf_normal_loss = sdf_normal_loss.mean()
        # b = 0
        # LocalVolume.visualize_sdf(tgt_sdf[b], LocalVolume.get_Volume_item(tgt_volume, "point")[b], sdf_threshold=0.003)
        
        _neighbor = visible_dist == 0.0
        _error    = torch.abs(pred_sdf -  tgt_sdf)
        _neighbor_error = _error[_neighbor] # [?]
        ALL = _neighbor.sum()
        TP_1        = (_neighbor_error < 0.001).sum()
        TP_3        = (_neighbor_error < 0.003).sum()
        TP_6        = (_neighbor_error < 0.006).sum()
        return (sdf_loss * 1e3, sdf_normal_loss * 5 * 1e-2) , {"ACC_1mm": TP_1/ALL, "ACC_3mm": TP_3/ALL, "ACC_6mm": TP_6/ALL}

        # sdf_loss = torch.tensor(0.0).to(pred_sdf.device)
        # sdf_normal_loss = torch.tensor(0.0).to(pred_sdf.device)
        # return sdf_loss * 2 * 1e2, sdf_normal_loss * 1e-1
        

class GPCTrainer(Trainer[GPC, GPCLoss, GPCDataset]):
    def __init__(self, model, loss_module:LossManager[GPCLoss], train_dataset:GPCDataset, val_dataset:GPCDataset,
                 config):
        super().__init__(model, train_dataset, val_dataset, loss_module, config)
        self.collate_fn = collate_fn

    def run_model(self, datas):
        input_aug_pcd, input_valid_mask, tgt_aug_pcd, actually_visible, to_infer, tgt_aug_pcd_length, _ = \
            gpc_datas_to_cuda(datas) # [B, N, 9], [B, N], [B, N, 9], [B, N], [B]
        ###
        # b = 0
        # input_pcd = visualize_points(input_aug_pcd[b, :input_valid_mask[b].sum(), :3], colors=input_aug_pcd[b, :input_valid_mask[b].sum(), 6:9]/255, return_geometry=True)
        # tgt_pcd   = visualize_points(tgt_aug_pcd[b, :tgt_aug_pcd_length[b], :3], tgt_aug_pcd[b, :tgt_aug_pcd_length[b], 3:6], normal_length=0.01, return_geometry=True)
        # coord     = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1, origin=[0, 0, 0])
        # o3d.visualization.draw_geometries(input_pcd + tgt_pcd + [coord])
        ###

        pred_sdf, features, _, centers_3d = self.model(input_aug_pcd, input_valid_mask) # [BK, X, Y, Z, 11]

        ### 计算目标值
        tgt_local_volume = self.model.tgt_pcd_to_volume(
            tgt_aug_pcd, actually_visible, to_infer, tgt_aug_pcd_length, centers_3d) # [BK, X, Y, Z, 11], [BK, X, Y, Z, 11]
        # tgt_lv, to_infer_score         = LocalVolume.sample_from_augpcd(centers_3d, tgt_aug_pcd, 
        #             self.model.max_pcd_num, self.model.volume_size, self.model.voxel_size, 
        #             tgt_aug_pcd_length, table_step=self.model.voxel_size/2, pcd_feature=to_infer[..., None])
        # tgt_local_volume  = tgt_lv.volume # [B, K, X, Y, Z, C]
        # tgt_local_volume  = torch.reshape(tgt_local_volume,
        #                 (pred_sdf.shape[0], pred_sdf.shape[1], pred_sdf.shape[2], pred_sdf.shape[3], -1)) # [BK, X, Y, Z, C]

        # to_infer_score = torch.reshape(to_infer_score,
        #                 (pred_sdf.shape[0], pred_sdf.shape[1], pred_sdf.shape[2], pred_sdf.shape[3], -1)) # [BK, X, Y, Z, 1]

        # density = tgt_local_volume[..., LocalVolume.get_VolumeC_slice("density")]
        # density[density > 0] = 1.0
        # density *= to_infer_score # [BK, X, Y, Z, 1]
        # tgt_local_volume[..., LocalVolume.get_VolumeC_slice("density")] = density

        # # tgt_local_augpcd  = tgt_lv.augpcd # [B, K, N, 9]
        # # tgt_local_augpcd  = torch.reshape(tgt_local_augpcd,
        # #                 (pred_sdf.shape[0], tgt_local_augpcd.shape[2], tgt_local_augpcd.shape[3])) # [BK, N, 9]

        # tgt_visible_aug_pcd, _padding = batch_mask_slice(tgt_aug_pcd, actually_visible, number=2**17) # [B, ?, 9]
        # tgt_visible_lv, _  = LocalVolume.sample_from_augpcd(centers_3d, tgt_visible_aug_pcd, 
        #                                                            self.model.max_pcd_num, self.model.volume_size, self.model.voxel_size, 
        #                                                            tgt_aug_pcd_length, table_step=self.model.voxel_size/2)
        # tgt_local_visible_volume = tgt_visible_lv.volume # [B, K, X, Y, Z, C]
        # tgt_local_visible_volume = torch.reshape(tgt_local_visible_volume,
        #                 (pred_sdf.shape[0], pred_sdf.shape[1], pred_sdf.shape[2], pred_sdf.shape[3], -1)) # [BK, X, Y, Z, C]

        loss = self.criterion(
            pred_sdf,
            tgt_local_volume)

        return loss


class FeatureProjector(nn.Module):
    def __init__(self, input_dim=10, in_feat_dim=64, out_feat_dim=None, hidden_dim=64):
        super(FeatureProjector, self).__init__()
        if out_feat_dim is None:
            out_feat_dim = in_feat_dim // 4  # 自动压缩到1/4

        self.in_feat_dim = in_feat_dim
        self.out_feat_dim = out_feat_dim

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(inplace=True),
            nn.Linear(hidden_dim, in_feat_dim * out_feat_dim)
        )

    def forward(self, x):
        """
        x: [B, 10] -> 输出: [B, F, F//4]
        """
        B = x.size(0)
        out = self.mlp(x)  # [B, F * F//4]
        out = out.view(B, self.in_feat_dim, self.out_feat_dim)
        return out
    
def init_weights(module):
    if isinstance(module, nn.Linear):
        nn.init.kaiming_normal_(module.weight, nonlinearity='relu')  # 适用于 ReLU 类激活
        if module.bias is not None:
            nn.init.constant_(module.bias, 0)
    elif isinstance(module, nn.BatchNorm1d):
        nn.init.constant_(module.weight, 1)  # 初始化为不改变尺度
        nn.init.constant_(module.bias, 0)

class CSF(torch.nn.Module):
    def __init__(self, cfg: dict, point_feature_dim:int = 64):
        super(CSF, self).__init__()
        self.config = cfg

        self.return_coord_only = cfg.get("return_coord_only", True)

        self.XYZ            = Tensor(self.config["VolumeXYZ"]).to("cuda")
        self.max_pcd_num    = self.config["MAX_PCD_NUM"]
        self.voxel_size     = self.config["voxel_size"]
        self.volume_size    = (self.XYZ-1) * self.voxel_size # [3]
        self.max_step_num = int(max(self.XYZ).item())

        self.LSN  = cfg.get("line_sample_num" , 15)    # line sample number
        self.CLSN = cfg.get("ctt_on_line_sample_num", 64)    # connect line sample number



        # self.input_C        = self.config["unet3d_feat_channels"][0]
        # self.input_proj     = nn.Linear(self.input_C, C)  # 投影到 Transformer 输入维度

        # self.transform_mlp = nn.Sequential(
        #     nn.Linear(9, C),  # 9 = 3x3 旋转矩阵的 Flatten 形式
        #     nn.ReLU(),
        #     nn.Linear(C, C)  # 生成 CxC 变换矩阵
        # )

        # self.encoder_layer      = nn.TransformerEncoderLayer(d_model=self.input_C, nhead=4,)
        # self.transformer        = nn.TransformerEncoder(self.encoder_layer, num_layers=2)

        # self.feature_projector = FeatureProjector(input_dim=10, in_feat_dim=point_feature_dim, out_feat_dim=point_feature_dim//4)

        # # self.pointnet_encoder = PointNetEncoder(True, True, 3+point_feature_dim)

        # self.C1 = 16 
        # self.C2 = 64 
        # self.C3 = 256 

        # self.conv1 = torch.nn.Conv1d(point_feature_dim // 4, self.C1, 1)
        # self.conv2 = torch.nn.Conv1d(self.C1, self.C2, 1)
        # # self.conv3 = torch.nn.Conv1d(self.C2, self.C3, 1)
        # self.bn1 = nn.BatchNorm1d(self.C1)
        # self.bn2 = nn.BatchNorm1d(self.C2)
        # # self.bn3 = nn.BatchNorm1d(self.C3)

        # self.offset_regressor = nn.Sequential(
        #     # nn.LayerNorm(self.C2),
        #     nn.Linear(self.C2, 1),
        #     # nn.ReLU(),
        #     # nn.LayerNorm(32),
        #     # nn.Linear(32, 3)
        # )
  
        # self.score_regressor = nn.Sequential(
        #     nn.Linear(2 * self.C2, 1),
        # )

        # self.conv1.apply(init_weights)
        # self.conv2.apply(init_weights)
        # # self.conv3.apply(init_weights)
        # self.bn1.apply(init_weights)
        # self.bn2.apply(init_weights)
        # # self.bn3.apply(init_weights)

        # self.offset_regressor.apply(init_weights)
        # self.score_regressor.apply(init_weights)

        # self.test_regressor.apply(init_weights)

    def contact_spatial_seq_preparation(self, volume_sdf:Tensor, volume_grid:Tensor, contact_family:Tensor, return_contact_only = True):
        """_summary_

        Args:
            sdf (Tensor): [BK, X, Y, Z, 1]
            input_volume (Tensor): [BK, X, Y, Z, 3]
            contact_family (Tensor): [BK, NUMBER, 9]

        Returns:
            _type_: _description_
        """
        def plot():
            bbox_3d_0 = volume_grid[:,0,0,0] # [BK, 3]
            bbox_3d_1 = bbox_3d_0 + self.volume_size    # [BK, 3]
            bbox_3d_geos = visualize_3dbbox_frame(bbox_3d_0, bbox_3d_1-bbox_3d_0, return_geometry=True)

            geos = visualize_contact_family(contact_family, return_geometry=True)

            token_coord_geos = visualize_points_by_sphere(ctt_lines_sample[0].reshape(-1, 3), radius=0.002, colors=np.array([0.0, 1.0, 0.0]), return_geometry=True)

            o3d.visualization.draw_geometries([*bbox_3d_geos, *geos, *token_coord_geos])

        # def line_cone_intersection(theta: torch.Tensor, start: torch.Tensor, end: torch.Tensor, d: torch.Tensor):
        #     """
        #     计算直线与圆锥的交点
        #     Args:
        #         theta (Tensor): 圆锥母线与 z 轴的夹角 [LSN]
        #         start (Tensor): 圆锥的顶点 [BK, NUMBER, 3]
        #         end (Tensor): 直线的起点 [BK, NUMBER, 3]
        #         d (Tensor): 直线的方向向量 [BK, NUMBER, 3]
        #     Returns:
        #         intersection: 交点 [BK, NUMBER, LSN, 3]
        #     """
        #     # 将角度转换为弧度
        #     theta_rad = torch.deg2rad(theta)  # [LSN]
        #     tan_theta = torch.tan(theta_rad)  # [LSN]

        #     # 计算直线上的点 r0 = end - start
        #     r0 = end - start  # [BK, NUMBER, 3]

        #     # 提取坐标分量
        #     x0, y0, z0 = r0.unbind(-1)  # [BK, NUMBER], [BK, NUMBER], [BK, NUMBER]
        #     dx, dy, dz = d.unbind(-1)  # [BK, NUMBER], [BK, NUMBER], [BK, NUMBER]

        #     # 扩展 tan_theta 以匹配广播形状
        #     tan_theta = tan_theta.view(1, 1, -1)  # [1, 1, LSN]

        #     # 计算二次方程的系数
        #     A = dx.unsqueeze(-1)**2 + dy.unsqueeze(-1)**2 - (dz.unsqueeze(-1) * tan_theta)**2  # [BK, NUMBER, LSN]
        #     B = 2 * x0.unsqueeze(-1) * dx.unsqueeze(-1) + 2 * y0.unsqueeze(-1) * dy.unsqueeze(-1) - 2 * z0.unsqueeze(-1) * dz.unsqueeze(-1) * tan_theta**2  # [BK, NUMBER, LSN]
        #     C = x0.unsqueeze(-1)**2 + y0.unsqueeze(-1)**2 - (z0.unsqueeze(-1) * tan_theta)**2  # [BK, NUMBER, LSN]

        #     # 计算判别式
        #     discriminant = B**2 - 4 * A * C  # [BK, NUMBER, LSN]

        #     start = start.unsqueeze(2).expand(-1, -1, theta.size(0), -1) # [BK, NUMBER, LSN, 3]
        #     r0 = r0.unsqueeze(2).expand(-1, -1, theta.size(0), -1)
        #     d  = d.unsqueeze(2).expand(-1, -1, theta.size(0), -1)
        #     theta_rad = theta_rad.expand(start.size(0), start.size(1), -1) # [BK, NUMBER, LSN]

        #     # 初始化交点张量
        #     intersection = torch.zeros_like(r0)  # [BK, NUMBER, LSN, 3]

        #     # 处理有实数解的情况
        #     mask = discriminant >= 0  # [BK, NUMBER, LSN]
        #     sqrt_discriminant = torch.sqrt(discriminant[mask])  # [M]

        #     # 计算 t 的值
        #     t1 = (-B[mask] + sqrt_discriminant) / (2 * A[mask])  # [M]
        #     t2 = (-B[mask] - sqrt_discriminant) / (2 * A[mask])  # [M]

        #     # 选解
        #     # 计算交点
        #     intersection1 = r0[mask] + t1.unsqueeze(-1) * d[mask] # [M, 3]
        #     intersection2 = r0[mask] + t2.unsqueeze(-1) * d[mask] # [M, 3]
        #     intersection_stack = torch.stack([intersection1, intersection2], dim=1) # [M, 2, 3]
        #     dist_ = torch.norm(start[mask].unsqueeze(1) - intersection_stack, dim=-1) # [M, 2]
        #     # 方向
        #     intersection_stack_side = intersection_stack[..., 2] > 0 # [M, 2]
        #     theta_side = theta_rad[mask] < torch.pi/2 # [M]
        #     correct_side = intersection_stack_side == theta_side.unsqueeze(1) # [M, 2]
        #     dist_[~correct_side] = torch.inf

        #     argmin = torch.argmin(dist_, dim=1) # [M]
        #     intersection_stack = intersection_stack[torch.arange(intersection_stack.size(0)), argmin] # [M, 3]

        #     # 将交点赋值到结果张量中
        #     intersection[mask] = intersection_stack
        #     intersection += start

        #     return intersection, mask

        def line_cone_intersection(pitch_rad: torch.Tensor, start: torch.Tensor, end: torch.Tensor, d: torch.Tensor):
            """
            计算直线与圆锥的交点
            Args:
                theta (Tensor): 圆锥母线与 z 轴的夹角 [BK, NUMBER, LSN]
                start (Tensor): 圆锥的顶点 [BK, NUMBER, 3]
                end (Tensor): 直线的起点 [BK, NUMBER, 3]
                d (Tensor): 直线的方向向量 [BK, NUMBER, 3]
            Returns:
                intersection: 交点 [BK, NUMBER, LSN, 3]
            """
            theta_rad = pitch_rad # [BK, NUMBER, LSN]
            tan_theta = torch.tan(theta_rad)  # [BK, NUMBER, LSN]

            # 计算直线上的点 r0 = end - start
            r0 = end - start  # [BK, NUMBER, 3]

            # 提取坐标分量
            x0, y0, z0 = r0.unbind(-1)  # [BK, NUMBER], [BK, NUMBER], [BK, NUMBER]
            dx, dy, dz = d.unbind(-1)  # [BK, NUMBER], [BK, NUMBER], [BK, NUMBER]

            # 计算二次方程的系数
            A = dx.unsqueeze(-1)**2 + dy.unsqueeze(-1)**2 - (dz.unsqueeze(-1) * tan_theta)**2  # [BK, NUMBER, LSN]
            B = 2 * x0.unsqueeze(-1) * dx.unsqueeze(-1) + 2 * y0.unsqueeze(-1) * dy.unsqueeze(-1) - 2 * z0.unsqueeze(-1) * dz.unsqueeze(-1) * tan_theta**2  # [BK, NUMBER, LSN]
            C = x0.unsqueeze(-1)**2 + y0.unsqueeze(-1)**2 - (z0.unsqueeze(-1) * tan_theta)**2  # [BK, NUMBER, LSN]

            # 计算判别式
            discriminant = B**2 - 4 * A * C  # [BK, NUMBER, LSN]

            start = start.unsqueeze(2).expand(-1, -1, pitch_rad.size(2), -1) # [BK, NUMBER, LSN, 3]
            r0 = r0.unsqueeze(2).expand(-1, -1, pitch_rad.size(2), -1)
            d  = d.unsqueeze(2).expand(-1, -1, pitch_rad.size(2), -1)
            # theta_rad = theta_rad.expand(start.size(0), start.size(1), -1) # [BK, NUMBER, LSN]

            # 初始化交点张量
            intersection = torch.zeros_like(r0)  # [BK, NUMBER, LSN, 3]

            # 处理有实数解的情况
            mask = discriminant >= 0  # [BK, NUMBER, LSN]
            sqrt_discriminant = torch.sqrt(discriminant[mask])  # [M]

            # 计算 t 的值
            t1 = (-B[mask] + sqrt_discriminant) / (2 * A[mask])  # [M]
            t2 = (-B[mask] - sqrt_discriminant) / (2 * A[mask])  # [M]

            # 选解
            # 计算交点
            intersection1 = r0[mask] + t1.unsqueeze(-1) * d[mask] # [M, 3]
            intersection2 = r0[mask] + t2.unsqueeze(-1) * d[mask] # [M, 3]
            intersection_stack = torch.stack([intersection1, intersection2], dim=1) # [M, 2, 3]
            dist_ = torch.norm(start[mask].unsqueeze(1) - intersection_stack, dim=-1) # [M, 2]
            # 方向
            intersection_stack_side = intersection_stack[..., 2] > 0 # [M, 2]
            theta_side = theta_rad[mask] < torch.pi/2 # [M]
            correct_side = intersection_stack_side == theta_side.unsqueeze(1) # [M, 2]
            dist_[~correct_side] = torch.inf

            argmin = torch.argmin(dist_, dim=1) # [M]
            intersection_stack = intersection_stack[torch.arange(intersection_stack.size(0)), argmin] # [M, 3]

            # 将交点赋值到结果张量中
            intersection[mask] = intersection_stack
            intersection += start

            return intersection, mask


        device = volume_sdf.device
        BK      = volume_sdf.shape[0]
        LSN     = self.LSN 
        CLSN    = self.CLSN
        NUMBER  = contact_family.shape[1]

        MAX_WIDTH = 0.10

        # sample contact_family
        grasp_start = contact_family[..., :3]    # [BK, NUMBER, 3]
        grasp_end_1 = contact_family[..., 3:6]   # [BK, NUMBER, 3]
        grasp_end_2 = contact_family[..., 6:9]   # [BK, NUMBER, 3]
        # end_intersection, _mask = line_cone_intersection(torch.linspace(60, 120, LSN, device=device), 
        #                        grasp_start, grasp_end_1, grasp_end_2 - grasp_end_1) # [BK, NUMBER, LSN, 3]
        if self.config["adaptive_calc_pitch"]:
            # 自适应根据contact_family_width 和接触起点的高度，确定俯仰角大小
            contact_family_width    = calc_contact_family_width(contact_family) # [BK, NUMBER]
            contact_start_z         = contact_family[..., 2] # [BK, NUMBER]
            pitch_rad               = torch.asin(torch.clip(contact_start_z - self.config["forbid_pitch_z_threshold"], min=0.00) / (2 * contact_family_width)) # 高度低于15mm不能俯仰，
            pitch_rad               = torch.clip(pitch_rad, min=0.0, max=self.config["max_pitch"] / 180 * torch.pi) # [BK, NUMBER]
            pitch_1                 = torch.pi/2 - pitch_rad # [BK, NUMBER]
        else:
            pitch_rad               = torch.full((BK, NUMBER), np.pi/6, device=device)
            pitch_1                 = torch.pi/2 - pitch_rad # [BK, NUMBER]

        pitch = 2 * pitch_rad[..., None] * torch.linspace(0, 1, LSN, device=device)[None, None, :] + \
            pitch_1[..., None] # [BK, NUMBER, LSN]

        end_intersection, _mask = line_cone_intersection(pitch, 
                               grasp_start, grasp_end_1, grasp_end_2 - grasp_end_1) # [BK, NUMBER, LSN, 3]
        _intersection_dir = end_intersection - grasp_start.unsqueeze(-2)
        _intersection_dir = (_intersection_dir) / torch.norm(_intersection_dir, dim=-1, keepdim=True) # [BK, NUMBER, LSN, 3]
        ctt_lines_sample = torch.linspace(-0.2, 1.2, CLSN, device="cuda")[None, None, None, :, None] *\
            (_intersection_dir.unsqueeze(-2))*MAX_WIDTH + grasp_start.unsqueeze(-2).unsqueeze(-2) # [BK, NUMBER, LSN, CLSN, 3]

        # calculate contact point
        line_dist = LocalVolume.grid_sample_from_Volume(volume_grid, 
                                    volume_sdf, 
                                    ctt_lines_sample) # [BK, NUMBER, LSN, CLSN, 1]
        line_coord = torch.reshape(ctt_lines_sample, (BK, NUMBER*LSN, CLSN, 3)) # [BK, NUMBER*LSN, CLSN, 3]
        line_dist  = torch.reshape(line_dist, (BK, NUMBER*LSN, CLSN, 1))        # [BK, NUMBER*LSN, CLSN, 1]

        ctt_ptn_estimation, ctt_ptn_valid_mask, (BK_ind, LN_idx) = LocalVolume.calcuate_contact_point(line_dist, line_coord, 0, return_idx=True) # [BK, LN, MAX_STEP_NUM, 3], [BK, LN] （LN = NUMBER*LSN）

        # Replace the pair of points that cannot find contact with the points on the end line as the endpoints
        ctt_ptn_estimation[~ctt_ptn_valid_mask] = \
            torch.stack([grasp_start[:,:,None,:].tile(1,1,LSN,1).reshape(BK, NUMBER*LSN, 3), 
                         end_intersection.reshape(BK, NUMBER*LSN, 3)], dim=2)[~ctt_ptn_valid_mask]

        if return_contact_only:
            token_coord = ctt_ptn_estimation
            token_mask  = ctt_ptn_valid_mask[..., None].tile(1, 1, 2)
            return token_coord, token_mask, ctt_lines_sample # [BK, LN, MAX_STEP_NUM, 3], [BK, LN, 2], [BK, NUMBER, LSN, CLSN, 3]

        ### visualization
        # bk = 1
        # n  = 24
        # ctt_ptn_valid_mask_ = torch.reshape(ctt_ptn_valid_mask, (BK, NUMBER, LSN)) # [BK, NUMBER, LSN]
        # line_dist_          = torch.reshape(line_dist, (BK, NUMBER, LSN, CLSN)) # [BK, NUMBER, LSN, CLSN]
        # ctt_ptn_estimation_ = torch.reshape(ctt_ptn_estimation, (BK, NUMBER, LSN, 2, 3)) # [BK, NUMBER, LSN, 2, 3]
        # ctt_ptn_valid_mask_ = torch.reshape(ctt_ptn_valid_mask, (BK, NUMBER, LSN)) # [BK, NUMBER, LSN]
        # line_coord_ = torch.reshape(line_coord, (BK, NUMBER, LSN, CLSN, 3)) # [BK, NUMBER, LSN, CLSN, 3]
        # _intersection_ = torch.reshape(end_intersection, (BK, NUMBER, LSN, 3)) # [BK, NUMBER, LSN, 3]
        # local_geos = LocalVolume.visualize_sdf(volume_sdf[bk], volume_grid[bk], return_geometry=True)
        # line_geos  = visualize_points_by_sphere(line_coord_[bk, n].reshape(-1, 3), radius=0.002, resolution=3, return_geometry=True)
        # contact_family_geo  = visualize_contact_family(contact_family[bk, n], return_geometry=True)
        # ctt_ptn_geo         = visualize_points_by_sphere(ctt_ptn_estimation_[bk, n].reshape(-1, 3), radius=0.005, colors=np.array([0.0, 1.0, 0.0]), return_geometry=True)

        # raw_intersection    = visualize_points_by_sphere(_intersection_[bk, n][~ctt_ptn_valid_mask_[bk, n]].reshape(-1, 3), radius=0.006, colors=np.array([1.0, 0.0, 0.0]), return_geometry=True)
        # o3d.visualization.draw_geometries([*local_geos, *line_geos, *contact_family_geo, *ctt_ptn_geo, *raw_intersection])
        ##

        # equal-step-number sample
        line_length = torch.norm(ctt_ptn_estimation[..., 0, :] - ctt_ptn_estimation[..., 1, :], dim=-1)             # [BK, LN]
        line_dir    = (ctt_ptn_estimation[..., 1, :] - ctt_ptn_estimation[..., 0, :]) / line_length[..., None]      # [BK, LN, 3]
        step_count  = torch.ceil(line_length / self.voxel_size).to(torch.int32) + 3# [BK, LN]
        step_count  = torch.clamp(step_count, 0, self.max_step_num)

        token_coord = torch.zeros((BK, LSN, self.max_step_num, 3), device="cuda") # [BK, LN, MAX_STEP_NUM, 3]
        token_coord = ctt_ptn_estimation[..., 0:1, :] +\
              line_dir[:,:,None,:] * (torch.arange(self.max_step_num, device="cuda")[None, None, :, None] - 1) * self.voxel_size # [BK, LN, MAX_STEP_NUM, 3]
        token_mask      = generate_length_mask(step_count, self.max_step_num)
        token_mask      = torch.reshape(token_mask, (BK, NUMBER*LSN, self.max_step_num)) # [BK, LN, MAX_STEP_NUM]
        token_mask      = token_mask * ctt_ptn_valid_mask[..., None]

        return token_coord, token_mask, ctt_lines_sample # [BK, LN, MAX_STEP_NUM, 3], [BK, LN, MAX_STEP_NUM]

    def calculate_score(self):
        BK = pred_sdf.shape[0]
        K  = self.model.csf_net.config["volume_per_batch"]
        B  = BK // K
        CLSN = 32
        ## LN ?? 
        LN     = tokens_output.shape[0] // BK
        NUMBER  = self.model.csf_net.config["contact_family_num_per_volume"]
        LSN  = self.model.csf_net.LSN

        start_coord = token_coord[:,  0] # [BK*LN, 3]
        end_coord   = token_coord[:, -1]

        ctt_lines_sample = torch.linspace(-0.1, 1.1, CLSN, device=device)[None, :, None] *\
                (end_coord - start_coord)[:, None, :] + start_coord[:, None, :]     # [BK*LN, CLSN, 3]
        ctt_lines_sample = torch.reshape(ctt_lines_sample, (BK, LN, 1, CLSN, 3))   # [BK, NUMBER, LSN, CLSN, 3]

        # tgt
        # tgt_sdf     = LocalVolume.get_Volume_item(tgt_local_volume, "dist") # [BK, X, Y, Z, 1]
        # line_dist = LocalVolume.grid_sample_from_Volume(LocalVolume.get_Volume_item(tgt_local_volume, "point"),
        #                             tgt_sdf,
        #                             ctt_lines_sample) # [BK, NUMBER, LSN, CLSN, 1]
        # line_coord = torch.reshape(ctt_lines_sample, (BK, LN, CLSN, 3)) # [BK, LN, CLSN, 3]
        # line_dist  = torch.reshape(line_dist, (BK, LN, CLSN, 1))        # [BK, LN, CLSN, 1]
        # line_scores, ctt_ptn_estimation =\
        #     LocalVolume.calculate_score_for_sampled_lines(
        #         tgt_local_augpcd, line_dist, line_coord, self.model.csf_net.voxel_size) # -> [BK, LN], [BK, LN, MAX_STEP_NUM, 3]

        pred_sdf    = pred_sdf
        pred_grid   = (volume_points.reshape(*pred_sdf.shape[:-1], 3))
        line_dist = LocalVolume.grid_sample_from_Volume(pred_grid,
                                    pred_sdf,
                                    ctt_lines_sample) # [BK, NUMBER, LSN, CLSN, 1]
        line_coord = torch.reshape(ctt_lines_sample, (BK, LN, CLSN, 3)) # [BK, LN, CLSN, 3]
        line_dist  = torch.reshape(line_dist, (BK, LN, CLSN, 1))        # [BK, LN, CLSN, 1]
        # line_scores, ctt_ptn_estimation =\
        #     LocalVolume.calculate_score_for_sampled_lines(
        #         tgt_local_augpcd, line_dist, line_coord, self.model.csf_net.voxel_size) # -> [BK, LN], [BK, LN, MAX_STEP_NUM, 3]
        pred_augpcd, _ = LocalVolume.sdf_to_pcd_old(pred_sdf, pred_grid, normal_kernel_size=5, sdf_threshold=0.003) # [BK, ?, 3]

        line_scores, ctt_ptn_estimation =\
            LocalVolume.calculate_score_for_sampled_lines(pred_augpcd, line_dist, line_coord, self.model.csf_net.voxel_size) # -> [BK, LN], [BK, LN, MAX_STEP_NUM, 3]

    @classmethod
    def compute_trans(cls, point_pairs):
        """
        输入:
            point_pairs: [B, 2, 3] — 每一对点为 (p1, p2)
        输出:
            R: [B, 3, 3] — 旋转矩阵
            s: [B, 1, 1] — 缩放系数
            t: [B, 1, 3] — 平移向量 (p1)
        """

        p1 = point_pairs[:, 0]  # [B, 3]
        p2 = point_pairs[:, 1]  # [B, 3]
        t = p1.unsqueeze(1)     # [B, 1, 3]

        v = p2 - p1             # [B, 3]
        norm = torch.norm(v, dim=1, keepdim=True)  # [B, 1]
        s = 1.0 / (norm + 1e-8)                     # [B, 1]
        v_normalized = v / (norm + 1e-8)            # [B, 3]

        z_axis = torch.tensor([0.0, 0.0, 1.0], device=point_pairs.device).expand_as(v)  # [B, 3]
        cross = torch.cross(v_normalized, z_axis, dim=1)  # [B, 3]
        dot = (v_normalized * z_axis).sum(dim=1, keepdim=True)  # [B, 1]

        skew = torch.zeros(point_pairs.shape[0], 3, 3, device=point_pairs.device)  # [B, 3, 3]
        skew[:, 0, 1] = -cross[:, 2]
        skew[:, 0, 2] = cross[:, 1]
        skew[:, 1, 0] = cross[:, 2]
        skew[:, 1, 2] = -cross[:, 0]
        skew[:, 2, 0] = -cross[:, 1]
        skew[:, 2, 1] = cross[:, 0]

        eye = torch.eye(3, device=point_pairs.device).unsqueeze(0).repeat(point_pairs.shape[0], 1, 1)
        k = 1.0 / (1 + dot + 1e-8)  # 防止除0
        R = eye + skew + torch.bmm(skew, skew) * k.unsqueeze(-1)

        return R, s.view(-1, 1, 1), t

    def decode(self, points:Tensor, feature:Tensor):
        """_summary_

        Args:
            tokens (Tensor):[BK*LN, N, 3 + C]
        """
        points  = points.clone() # [BK*LN, N, 3]
        points -= points[:, 0:1, :] # [BK*LN, N, 3]
        width  = torch.norm(points[:, -1, :] - points[:, 0, :], dim=-1, keepdim=True)[..., None] # [BK*LN, 1, 1]

        R, s, _         = self.compute_trans(points[:, (0, -1), :]) # [BK*LN, 3, 3], [BK*LN, 1, 1]
        R = R.transpose(-1, -2)
        # points          = torch.bmm(points, R) # [BK*LN, N, 3]
        # points          = points / width # [BK*LN, N, 3]
        # points[width.squeeze(-1,-2) == 0 ] = 0.0
        
        spatial_priori  = torch.concatenate([R.reshape(-1, 9), s.reshape(-1, 1)], dim=-1) # [BK*LN, 10] 
        trans_feat      = self.feature_projector(spatial_priori) # [BK*LN, C, C//4]

        feature = torch.bmm(feature, trans_feat)

        x = feature # [BK*LN, N, C//4]
        # x = torch.concatenate([points, feature], dim=-1) # [BK*LN, N, 3 + C//4]

        x = x.transpose(2, 1) # [B, 3 + C//4, N]

        assert x.shape[-1] == 2
        x = F.leaky_relu(self.bn1(self.conv1(x))) # [B, C1, N]
        x = F.leaky_relu(self.bn2(self.conv2(x))) # [B, C2, N]
        x = x.transpose(2, 1) # [B, N, C2]
        cat_x = torch.concatenate([x[..., 0, :], x[..., 1, :]], dim=1) # [B, 2*C2]

        # x = F.relu(self.bn3(self.conv3(x))) # [B, C3, N]
        # x = torch.max(x, 2, keepdim=True)[0] # [B, C3, 1]
        # _dims = x.shape[-1] * x.shape[-2] # C3
        # x = x.view(-1, _dims) # [B, _dims]

        offset = self.offset_regressor(x).squeeze(-1) # [B, 2]
        score  = self.score_regressor(cat_x) # [B, 1]
        x = torch.concatenate([offset, score], dim=-1) # [B, 3]

        # x = torch.concatenate([points, feature], dim=-1) # [BK*LN, N, 3 + C]
        # x = torch.reshape(x, (x.shape[0], -1)) # [BK*LN, 2*(3 + C)]
        # x = self.test_regressor(x) # [BK*LN, N, 3]

        return x

    def forward(self, 
                volume_sdf:Tensor, 
                volume_grid:Tensor, 
                volume_feature:Tensor, 
                contact_family:Tensor, 
                contact_family_valid_mask:Tensor):
        """_summary_

        Args:
            volume_sdf       (Tensor): [BK, X, Y, Z, 1]
            volume_grid      (Tensor): [BK, X, Y, Z, 3]
            volume_feature   (Tensor): [BK, X, Y, Z, C] or [BK, C, X, Y, Z]
            contact_family   (Tensor): [BK, NUMBER, 9]
            contact_family_valid_mask (Tensor): [BK, NUMBER]
        """
        # if volume_feature.shape[1:4] == volume_sdf.shape[1:4]:
        #     volume_feature = torch.permute(volume_feature, (0, 4, 1, 2, 3)) # [BK, C, X, Y, Z]
        # elif volume_feature.shape[2:5] == volume_sdf.shape[1:4]:
        #     pass
        # else:
        #     raise ValueError("Invalid shape of volume_feature.")

        LSN     = self.LSN # line sample number
        BK, NUMBER = contact_family.shape[:2]
        LN = NUMBER*LSN

        with torch.no_grad():
            token_coord, token_valid_mask, ctt_lines_sample = self.contact_spatial_seq_preparation(
                volume_sdf, volume_grid, contact_family, return_contact_only=True) # [BK, LN, MAX_STEP_NUM, 3], [BK, LN, 2], [BK, LN, MAX_STEP_NUM, CLSN, 3]
            token_coord         = torch.reshape(token_coord, (token_coord.shape[0], token_coord.shape[1], -1, 3))                # [BK, LN, MAX_STEP_NUM, 3]
            token_valid_mask    = torch.reshape(token_valid_mask, (token_valid_mask.shape[0], token_valid_mask.shape[1], -1))    # [BK, LN, 2]
            token_valid_mask    = token_valid_mask.all(-1) # [BK, LN]

            contact_family_valid_mask = contact_family_valid_mask.unsqueeze(-1).tile(1, 1, LSN) # [BK, NUMBER, LSN]
            contact_family_valid_mask = torch.reshape(contact_family_valid_mask, (BK, LN))      # [BK, LN]
            token_valid_mask[~contact_family_valid_mask] = 0

        if self.return_coord_only:
            # tokens_output = torch.zeros((*token_coord.shape[:2], 1), device="cuda") # [BK, LN, 1]
            tokens_output = None
            return tokens_output, token_coord, token_valid_mask, ctt_lines_sample # [BK, X, Y, Z, 1], [BK, LN, 3], [BK, LN, MAX_STEP_NUM, 3], [BK, LN, 2]
        
        tokens_point   = LocalVolume.grid_sample_from_Volume(
            volume_grid, volume_grid, token_coord[..., None, :]) # [BK, LN, MAX_STEP_NUM, 1, 3 + C]
        tokens_feature = LocalVolume.grid_sample_from_Volume(
            volume_grid, volume_feature, token_coord[..., None, :]) # [BK, LN, MAX_STEP_NUM, 1, 3 + C]

        # TODO 由2个点改为含端点的多个点

        tokens_point    = tokens_point.reshape(-1, 2, tokens_point.shape[-1]) # [BK*LN, MAX_STEP_NUM, 3 + C]
        tokens_feature  = tokens_feature.reshape(-1, 2, tokens_feature.shape[-1]) # [BK*LN, MAX_STEP_NUM, 3 + C]
        # tokens = torch.permute(tokens, (0, 2, 1)) # [BK*LN, 3 + C, 2]

        # results = self.pointnet_encoder(tokens) # [BK*LN, C]
        # tokens_output = self.fc(results[0]) # [BK*LN, 3]
        tokens_output = self.decode(tokens_point, tokens_feature) # [BK*LN, 3]
        tokens_output = torch.reshape(tokens_output, (BK, LN, 3)) # [BK, LN, 3]

        # _cb = CombinedTensor(shape=(BK, LN), tokens=tokens, token_coord=token_coord, token_mask=token_valid_mask)
        # _cb, _padding_mask = batch_mask_slice(_cb, token_valid_mask.any(-1), number=LN//4, select_mode="random") # [BK, LN, MAX_STEP_NUM, C]
        # tokens, token_coord, token_valid_mask = _cb.get_element("tokens"), _cb.get_element("token_coord"), _cb.get_element("token_mask")

        # tokens      = torch.reshape(tokens, (BK*LN//4, -1, tokens.shape[-1])) # [BK * LN//4, MAX_STEP_NUM, C]
        # token_coord = torch.reshape(token_coord, (BK*LN//4, -1, 3)) # [BK * LN//4, MAX_STEP_NUM, 3]
        # token_valid_mask  = torch.reshape(token_valid_mask, (BK*LN//4, -1)) # [BK * LN//4, MAX_STEP_NUM]

        # valid_seq_mask = token_valid_mask.any(-1) # [BK * LN//4]
        # # src_key_padding_mask = (~token_valid_mask)[valid_seq_mask] # 
        # fused_features:Tensor = self.transformer(tokens[valid_seq_mask]) # [?, MAX_STEP_NUM, C]

        # # 取平均（或者取第一个 token）
        # fused_vector = fused_features.mean(dim=1)  # [?, C]

        # # 计算最终得分
        # score = self.fc(fused_vector)  # [?, 1]

        # # restore to original shape to trace back the B and K of each contact
        # results = torch.zeros((BK*LN//4, score.shape[-1]), device="cuda")
        # results[valid_seq_mask] = score

        return tokens_output, token_coord, token_valid_mask, ctt_lines_sample # [BK, X, Y, Z, 1], [BK, LN, 3], [BK, LN, MAX_STEP_NUM, 3], [BK, LN, MAX_STEP_NUM, CLSN, 3]

    @classmethod
    def tokens_output_2_ctt(cls, ctt_offset_normalized:Tensor, token_coord:Tensor):
        """_summary_

        Args:
            ctt_offset_normalized (Tensor): [BK, LN, MAX_STEP_NUM, cotact_t(2)]
            token_coord (Tensor):   [BK, LN, MAX_STEP_NUM, 3]
            token_mask (Tensor):    [BK, LN, MAX_STEP_NUM]
        """
        tokens_dir      = token_coord[..., -1, :] - token_coord[..., 0, :] # [BK, LN, 3]
        ctt_offset      = tokens_dir[:, :, None, None, :] * ctt_offset_normalized[..., None]    # [BK, LN, MAX_STEP_NUM, 2, 3]
        ctt_points      = token_coord[:, :, :, None, None, :] + ctt_offset                  # [BK, LN, MAX_STEP_NUM, 2, 3]

        return ctt_points # [BK, LN, MAX_STEP_NUM, 2, 3]
    
    @classmethod
    def ctt_2_tokens_output(cls, ctt_ptn:Tensor, token_coord:Tensor, return_offset:bool = True):
        """_summary_

        Args:
            ctt_points (Tensor):    [BK, LN, MAX_STEP_NUM, 3]
            token_coord (Tensor):   [BK, LN, MAX_STEP_NUM, 3]
            token_mask (Tensor):    [BK, LN, MAX_STEP_NUM]
        """
        MAX_STEP_NUM = token_coord.shape[2]
        tokens_dir      = token_coord[..., -1, :] - token_coord[..., 0, :] # [BK, LN, 3]
        tokens_length   = torch.norm(tokens_dir, dim=-1) # [BK, LN]
        tokens_dir      = tokens_dir / tokens_length[..., None] # [BK, LN, 3]
        tokens_start    = token_coord[..., 0, :] # [BK, LN, 3]
        ctt_ptn_dir     = ctt_ptn - tokens_start[..., None, :] # [BK, LN, MAX_STEP_NUM, 3]

        ctt_offset_normalized = (ctt_ptn_dir * tokens_dir[..., None, :]).sum(-1) / tokens_length[..., None]# [BK, LN, 2]
        if return_offset:
            tokens_t        = torch.linspace(0, 1, MAX_STEP_NUM, device=ctt_ptn.device)[None, None, :, None] # [1, 1, MAX_STEP_NUM, 1]
            ctt_offset_normalized = ctt_offset_normalized[:, :, None, :] - tokens_t     # [BK, LN, MAX_STEP_NUM, 2]

        return ctt_offset_normalized # [BK, LN, MAX_STEP_NUM, 2]

# endregion

# region: loss
class SmoothAsymmetricLoss(torch.nn.Module):
    def __init__(self, alpha=2.0, k=10.0):
        """ 
        alpha: 惩罚过预测的系数
        k: Sigmoid的平滑因子
        """
        super(SmoothAsymmetricLoss, self).__init__()
        self.alpha = alpha
        self.k = k

    def forward(self, predictions:torch, targets:torch):
        diff = predictions - targets
        # 平滑权重
        weights = 1.0 + (self.alpha - 1) * torch.sigmoid(self.k * diff)
        loss = weights * (diff ** 2)
        return loss

class CSFLoss(torch.nn.Module):
    def __init__(self, cfg:dict):
        super(CSFLoss, self).__init__()
        self.config = cfg

        self.XYZ            = Tensor(self.config["VolumeXYZ"]).to("cuda")
        self.max_step_num = int(max(self.XYZ).item())
        self.max_pcd_num    = self.config["MAX_PCD_NUM"]
        self.voxel_size     = self.config["voxel_size"]
        self.volume_size    = (self.XYZ-1) * self.voxel_size # [3]
        
        self.LSN            = cfg.get("line_sample_num" , 16)    # line sample number
        self.CLSN           = cfg.get("ctt_on_line_sample_num", 16)    # connect line sample number
        self.K              = cfg.get("volume_per_batch", 4)
        self.NUMBER         = cfg["contact_family_num_per_volume"]

    def forward(self, 
                tokens_output:Tensor,
                token_coord: Tensor,
                token_valid_mask: Tensor,
                tgt_line_score:Tensor,
                tgt_ctt_ptn_estimation:Tensor):
        """_summary_

        Args:
            tokens_output (Tensor):         [BK, LN, score(1) + ctt_offset(2)]
            token_coord (Tensor):           [BK, LN, MAX_STEP_NUM, 3]
            token_valid_mask (Tensor):            [BK, LN]
            tgt_line_score (Tensor):        [BK, LN]
            tgt_ctt_ptn_estimation (Tensor):[BK, LN, MAX_STEP_NUM, 3]
        """
        def show_token_coord(b):
            pcd = tgt_augpcd[b].detach().cpu().numpy()[..., :3] # [?, 3]
            coord = token_coord[b].detach().cpu().numpy() # [LN, MAX_STEP_NUM, 3]

            tgt_ctt     = ctt_ptn_estimation[b].detach().cpu().numpy()  # [LN, MAX_STEP_NUM, 3]
            tgt_score   = line_scores[b].detach().cpu().numpy()         # [LN]

            pcd_geo = visualize_points(pcd, return_geometry=True)

            colors  = tgt_score[:, None] * np.array([[0.0, 1.0, 0.0]])  # [LN, 3]
            colors  = np.tile(colors[:, None, :], (1, self.max_step_num, 1))  # [LN, MAX_STEP_NUM, 3]
            mask    = token_valid_mask[b].detach().cpu().numpy()  # [LN, MAX_STEP_NUM]
            coord_geo = visualize_points_by_sphere(coord[mask], radius=0.002, colors=colors[mask], return_geometry=True)

            ctt_geo = visualize_points_by_sphere(tgt_ctt.reshape(-1, 3), radius=0.002, colors=np.array([0.1, 0.1, 0.8]), return_geometry=True)

            o3d.visualization.draw_geometries([*pcd_geo, *coord_geo, *ctt_geo])

        # score_loss     = F.mse_loss(tokens_output[..., 0], tgt_line_score, reduction="none")          # [BK, LN]
        # score_loss     = (score_loss * token_valid_mask).sum() / token_valid_mask.sum() # []

        # tgt_offset = tgt_ctt_ptn_estimation - token_coord # [BK, LN, MAX_STEP_NUM, 3]
        # dir_ = token_coord[..., 1:2, :] - token_coord[..., 0:1, :] # [BK, LN, 1, 3]
        # sign = torch.sum(tgt_offset * dir_, dim=-1) # [BK, LN, 2]
        # dist = torch.norm(tgt_offset, dim=-1) # [BK, LN, 2]
        # tgt_offset = sign * dist # [BK, LN, 2]

        # offset_loss = F.mse_loss(tokens_output[..., 1:], tgt_offset, reduction="none")[token_valid_mask] # [?, 2]
        # # offset_loss = (offset_loss * token_valid_mask[..., None]).sum() / token_valid_mask.sum() # []
        # offset_loss = offset_loss.mean() # []
        # score_loss  = 1e-2 * score_loss
        # offset_loss = 1e-2 * offset_loss

        if tokens_output is None:
            score_loss  = torch.tensor(0.0, device=token_coord.device)
            offset_loss = torch.tensor(0.0, device=token_coord.device)
            return (score_loss, offset_loss), {"score_loss": score_loss, "offset_loss": offset_loss}

        eps = 1e-8  # 防止除以0

        dist = torch.norm(tgt_ctt_ptn_estimation[..., (0, -1), :] - token_coord[..., (0, -1), :], dim=-1)  # [BK, LN, MAX_STEP_NUM] 
        positive = (dist < (self.voxel_size * 1)).all(-1)  # [BK, LN]
        TP = positive & token_valid_mask  # [BK, LN]
        FP = ~positive & token_valid_mask  # [BK, LN]

        # -- score loss --
        tgt_line_score[FP] = 0.0
        score_loss = F.mse_loss(tokens_output[..., 0], tgt_line_score, reduction="none")  # [BK, LN]
        score_loss = score_loss[token_valid_mask]
        if score_loss.numel() > 0:
            score_loss = score_loss.mean()
        else:
            score_loss = torch.tensor(0.0, device=tokens_output.device)

        # -- offset loss --
        # 1. 更稳健的方向计算（避免 0 向量）
        dir_ = token_coord[..., 1:2, :] - token_coord[..., 0:1, :]  # [BK, LN, 1, 3]
        dir_norm = torch.norm(dir_, dim=-1, keepdim=True) + eps
        unit_dir = dir_ / dir_norm  # 单位向量

        # 2. offset projection 更清晰稳定
        tgt_offset = tgt_ctt_ptn_estimation - token_coord  # [BK, LN, MAX_STEP_NUM, 3]
        tgt_offset = torch.sum(tgt_offset * unit_dir, dim=-1, keepdim=True)  # [BK, LN, 2, 1]
        tgt_offset[tgt_offset.isnan()] = 0.0

        # dist       = torch.norm(tgt_offset, dim=-1, keepdim=True)  # [BK, LN, 2, 1]
        # tgt_offset = sign_proj * dist  # [BK, LN, 2, 1]

        # 匹配输出形状
        tokens_output_offset = tokens_output[..., 1:].unsqueeze(-1)  # [BK, LN, 2, 1]

        # 3. 稳定地计算 offset loss
        offset_loss_all = F.mse_loss(tokens_output_offset[TP], tgt_offset[TP], reduction="none")  # [TP, 2, 1]
        offset_loss_all = offset_loss_all.squeeze(-1)  # [TP, 2]
        offset_loss = offset_loss_all  # [TP, 2]

        if offset_loss.numel() > 0:
            offset_loss = offset_loss.mean()
        else:
            offset_loss = torch.tensor(0.0, device=tokens_output.device)

        # -- 加权 --
        score_loss  = 1e-2 * score_loss
        # score_loss  = torch.tensor(0.0, device=tokens_output.device)
        # offset_loss = torch.tensor(0.0, device=tokens_output.device)
        offset_loss = 1e-1 * offset_loss


        return (score_loss, offset_loss), {"score_loss": score_loss, "offset_loss": offset_loss}

        # tokens_output = torch.reshape(tokens_output, (BK, LN, 3))  # [BK, LN, 3]
        # token_coord   = torch.reshape(token_coord, (BK, LN, token_coord.shape[-2], 3))      # [BK, LN, MAX_STEP_NUM, 3]
        # token_valid_mask    = torch.reshape(token_valid_mask, (BK, LN, token_valid_mask.shape[-1]))           # [BK, LN, MAX_STEP_NUM]
        # invalid_seq   = ~token_valid_mask.any(-1) # [BK, LN]

        # tokens_output_ctt_tgt = CSSA.ctt_2_tokens_output(ctt_ptn_estimation, token_coord, return_offset=False) # [BK, LN, 2]

        # score_loss      = F.mse_loss(tokens_output[..., 0],  line_scores, reduction="none")          # [BK, LN]
        # ctt_ptn_loss    = F.mse_loss(tokens_output[..., 1:], tokens_output_ctt_tgt,  reduction="none")  # [BK, LN, 2]
        # score_loss[invalid_seq]     = 0.0
        # ctt_ptn_loss[invalid_seq]   = 0.0
        # score_loss      = (score_loss   * (~invalid_seq)).sum()            / (~invalid_seq).sum()
        # ctt_ptn_loss    = (ctt_ptn_loss * (~invalid_seq)[..., None]).sum() / (~invalid_seq).sum()

        # # show_token_coord(0)

        # return score_loss*1e-2, ctt_ptn_loss*1e-2

# endregion

def init_gpc_dataset(train_cfg, return_input_2d = False, grasp1B:Literal["both", "kinect", "realsense"] = "both", additional = True):
    train = []
    val   = []
    if grasp1B == "both" or grasp1B == "kinect":
        ds_g1b_k_train      = GPCDataset_Grasp1B(r"G:\datasets\GraspNet1billion", "train", "kinect")
        ds_g1b_k_val        = GPCDataset_Grasp1B(r"G:\datasets\GraspNet1billion", "test", "kinect")
        train.append(ds_g1b_k_train)
        val.append(ds_g1b_k_val)
    if grasp1B == "both" or grasp1B == "realsense":
        ds_g1b_r_train      = GPCDataset_Grasp1B(r"G:\datasets\GraspNet1billion", "train", "realsense")
        ds_g1b_r_val        = GPCDataset_Grasp1B(r"G:\datasets\GraspNet1billion", "test", "realsense")
        train.append(ds_g1b_r_train)
        val.append(ds_g1b_r_val)
    if additional:
        ds_tless    = GPCDataset_Tless(r"G:\datasets\t-less_v2", check_completion=False)
        ds_hb       = GPCDataset_HB(r"G:\datasets\HB", check_completion=False)
        train.append(ds_tless)
        train.append(ds_hb)
    
    dataset_train     = GPCDataset(*train, augment_args=train_cfg["augment"])
    dataset_val       = GPCDataset(*val)
    dataset_train.pre_load_scenes()
    dataset_train.set_return_input_2d(return_input_2d)
    dataset_val.pre_load_scenes()
    dataset_val.set_return_input_2d(return_input_2d)

    return dataset_train, dataset_val

def init_gpc_dataset(train_cfg, return_input_2d = False, *dataset:Literal["Grasp1B_kinect_train", "Grasp1B_realsense_train", "Grasp1B_kinect_val", "Grasp1B_realsense_val", "Tless", "HB", "YCB", "LMO"], 
        with_augment = False, **_skip_sample:int):
    dataset_list:list[_Base_GPCDataset] = []
    for ds in dataset:
        skip_sample = _skip_sample.get(ds, 1)
        if ds == "Grasp1B_kinect_train":
            ds_g1b_k_train      = GPCDataset_Grasp1B(train_cfg["dataset_path"]["Grasp1B"], "train", "kinect")
            dataset_list.append(ds_g1b_k_train)
        elif ds == "Grasp1B_realsense_train":
            ds_g1b_r_train      = GPCDataset_Grasp1B(train_cfg["dataset_path"]["Grasp1B"], "train", "realsense")
            dataset_list.append(ds_g1b_r_train)
        elif ds == "Grasp1B_kinect_val":
            ds_g1b_k_val        = GPCDataset_Grasp1B(train_cfg["dataset_path"]["Grasp1B"], "test", "kinect")
            dataset_list.append(ds_g1b_k_val)
        elif ds == "Grasp1B_realsense_val":
            ds_g1b_r_val        = GPCDataset_Grasp1B(train_cfg["dataset_path"]["Grasp1B"], "test", "realsense")
            dataset_list.append(ds_g1b_r_val)
        elif ds == "Tless":
            ds_tless    = GPCDataset_Tless(train_cfg["dataset_path"]["Tless"], check_completion=False)
            dataset_list.append(ds_tless)
        elif ds == "HB":
            ds_hb       = GPCDataset_HB(train_cfg["dataset_path"]["HB"], check_completion=False)
            dataset_list.append(ds_hb)
        elif ds == "YCB":
            ds_ycb      = GPCDataset_YCB(train_cfg["dataset_path"]["YCB"], check_completion=False)
            dataset_list.append(ds_ycb)
        elif ds == "LMO":
            ds_lmo      = GPCDataset_LMO(train_cfg["dataset_path"]["LMO"], check_completion=False)
            dataset_list.append(ds_lmo)
        dataset_list[-1].SKIP_SAMPLE = skip_sample # 设置采样间隔

    augment = train_cfg["augment"] if with_augment else None
    dataset     = GPCDataset(*dataset_list, augment_args=augment)
    dataset.pre_load_scenes()
    dataset.set_return_input_2d(return_input_2d)

    return dataset

if __name__ == "__main__":
    cfg = load_yaml(r"cfg\config.yaml")
    train_cfg = load_yaml(r"cfg\trainer_config.yaml")
    mode = "train"
    
    model       = GPC(cfg)
    # model.load_state_dict(torch.load(r"E:\Shared\code\LPG\weights\20250513173448backup_model.pth"))
    criterion   = GPCLoss(cfg)
    
    # ds_g1b_k_train      = GPCDataset_Grasp1B(r"G:\datasets\GraspNet1billion", "train", "kinect")
    # ds_g1b_r_train      = GPCDataset_Grasp1B(r"G:\datasets\GraspNet1billion", "train", "realsense")
    # ds_g1b_k_val        = GPCDataset_Grasp1B(r"G:\datasets\GraspNet1billion", "test", "kinect")
    # ds_g1b_r_val        = GPCDataset_Grasp1B(r"G:\datasets\GraspNet1billion", "test", "realsense")
    # ds_tless    = GPCDataset_Tless(r"G:\datasets\t-less_v2", check_completion=False)
    # ds_hb       = GPCDataset_HB(r"G:\datasets\HB", check_completion=False)
    
    # dataset_train     = GPCDataset(ds_g1b_k_train, ds_g1b_r_train, ds_tless, ds_hb, augment_args=train_cfg["augment"])
    # dataset_val       = GPCDataset(ds_g1b_k_val, ds_g1b_r_val)
    # dataset_train.pre_load_scenes()
    # dataset_val.pre_load_scenes()
    # dataset_train = init_gpc_dataset(train_cfg, False, "Grasp1B_kinect_train", "Grasp1B_realsense_train", "Tless", "HB")
    # dataset_val   = init_gpc_dataset(train_cfg, False, "Grasp1B_kinect_val", "Grasp1B_realsense_val")
    dataset_train   = init_gpc_dataset(train_cfg, False, "Grasp1B_kinect_train")
    dataset_val     = init_gpc_dataset(train_cfg, False, "Grasp1B_kinect_val")

    # dataset     = GPCDataset(ds_hb)
    # dataset.set_use_zip(True)
    
    # dataset._clear_zip_()
    
    if mode == "pre_zip":
        train_cfg["num_workers"] = 4
        train_cfg["batch_size"] = 4
        train_cfg["shuffle_training"] = False
        trainer = GPCTrainer(model, criterion, dataset_train, dataset_val, train_cfg)
        trainer.train(without_model=True)
    elif mode == "flow_test":
        train_cfg["num_workers"] = 0
        train_cfg["batch_size"] = 4
        train_cfg["shuffle_training"] = True
        trainer = GPCTrainer(model, criterion, dataset_train, dataset_val, train_cfg)
        trainer.train()
    elif mode == "train":
        train_cfg["num_workers"] = 4
        train_cfg["batch_size"] = 4
        train_cfg["shuffle_training"] = True
        trainer = GPCTrainer(model, criterion, dataset_train, dataset_val, train_cfg)
        trainer.train()
    elif mode == "val":
        train_cfg["num_workers"]    = 0
        train_cfg["batch_size"]     = 4
        train_cfg["shuffle_training"] = False
        trainer = GPCTrainer(model, criterion, dataset_train, dataset_val, train_cfg)
        trainer.val()