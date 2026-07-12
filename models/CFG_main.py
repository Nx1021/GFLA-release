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
from typing import Literal, Union, Tuple, Any, Callable, Iterator, Set, Optional, overload, TypeVar, Mapping, Dict, List, TypedDict
from collections import OrderedDict, namedtuple
from torch.nn.modules.module import _IncompatibleKeys
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R

import os
import time
import cv2
import torch
from pytorch3d.ops import ball_query
import torchvision.ops as ops
from LauncherTemplate import Trainer, TrainFlow, TrainFlowKW, TrainerConfig, LossManager, load_yaml
from LauncherTemplate.Trainer import collate_fn_decorator
from LauncherTemplate import Predictor, get_gpu_memory
import open3d as o3d
import gc

from functools import partial


ArrayLike = TypeVar("ArrayLike", np.ndarray, Tensor)

try:
    from .resnet_model import BasicBlock, BottleNeck, ResNet
    from .pointnet_utils import PointNetEncoder
    from .utils import resample, depth_to_pcd_map, dilation_operation, point_cloud_to_depth_map, depth_to_o3dmesh, \
        dilation_operation, stack_unequal_length, \
        standardize_map_shape, cvt_map_shape, batch_mask_slice, sample_tensor_by_prob, concat_stacked_unequal_length, generate_length_mask, bitize_boolean_mask, unbitize_boolean_mask,\
        visualize_points, visualize_3dbbox_frame, visualize_arrows, visualize_3dbbox_frame, visualize_3dbbox_grid, visualize_points_by_sphere, visualize_plane, visualize_3dbbox_surface, merge_mesh, \
        score_to_color, CombinedTensor, filling_torch, estimate_intrinsics, first_in_group, _CudaSectionTimer
    from .segment import SegmentLayer
    from .data_utils import _Grasp1B_BaseDataset, swin
    from .contact_grasp import get_attr_contact_grasp, set_attr_contact_grasp, transform_contact_grasp, transform_grasp, \
                        MAX_GRIPPER_ROLL, dexnet_params_to_matrix, transform_points, \
                        normalize_ctt_map_widthangle, denormalize_ctt_map_widthangle, raw_score_map_2_cls_score_map, get_cls_score_cost_matrix, half_downsample_ctt_map_widthangle, \
                        cttmap_2_contact_family, calc_contact_family_width, transform_contact_family, convert_cttgg_to_gg, convert_gg_to_cttgg, visualize_contact_family, ContactGraspGroup, GraspGroup, CttGraspNet,\
                        ctt_map_xy_to_widthangle, ctt_map_widthangle_to_xy, build_contact_grasp_from_cttpoints, gen_discretized_gripper, gen_discretized_gripper_old, visualize_grasp_group_collision
    from .my_grasp_nms import grasp_nms_cpp

    from .CFD import CFD, CFDLoss, CFDDataset_Grasp1B, upsampleconvolution, AdvancedUpConvolution
    from .CSSA import LocalVolume, line_bbox_intersection, calc_table_batch
    from .CSSA import CSF, CSFLoss, LocalVolume, CSFLoss, GPC, GPCLoss, _Base_GPCDataset, GPCDataset, GPCDataset_Grasp1B, _Base_BOP, gpc_datas_to_cuda, init_gpc_dataset
except ImportError:
    from resnet_model import BasicBlock, BottleNeck, ResNet
    from pointnet_utils import PointNetEncoder
    from utils import resample, depth_to_pcd_map, dilation_operation, point_cloud_to_depth_map, depth_to_o3dmesh, \
        dilation_operation, stack_unequal_length, \
        standardize_map_shape, cvt_map_shape, batch_mask_slice, sample_tensor_by_prob, concat_stacked_unequal_length, generate_length_mask, bitize_boolean_mask, unbitize_boolean_mask,\
        visualize_points, visualize_3dbbox_frame, visualize_arrows, visualize_3dbbox_frame, visualize_3dbbox_grid, visualize_points_by_sphere, visualize_plane, visualize_3dbbox_surface, merge_mesh, \
        score_to_color, CombinedTensor, filling_torch, estimate_intrinsics, first_in_group, _CudaSectionTimer
    from segment import SegmentLayer
    from data_utils import _Grasp1B_BaseDataset, swin
    from contact_grasp import get_attr_contact_grasp, set_attr_contact_grasp, transform_contact_grasp, transform_grasp, \
                        MAX_GRIPPER_ROLL, dexnet_params_to_matrix, transform_points, \
                        normalize_ctt_map_widthangle, denormalize_ctt_map_widthangle, raw_score_map_2_cls_score_map, get_cls_score_cost_matrix, half_downsample_ctt_map_widthangle, \
                        cttmap_2_contact_family, calc_contact_family_width, transform_contact_family, convert_cttgg_to_gg, convert_gg_to_cttgg, visualize_contact_family, ContactGraspGroup, GraspGroup, CttGraspNet,\
                        ctt_map_xy_to_widthangle, ctt_map_widthangle_to_xy, build_contact_grasp_from_cttpoints, gen_discretized_gripper, gen_discretized_gripper_old, visualize_grasp_group_collision
    from CFD import CFD, CFDLoss, CFDDataset_Grasp1B, upsampleconvolution, AdvancedUpConvolution
    from CSSA import LocalVolume, line_bbox_intersection, calc_table_batch
    from CSSA import CSF, CSFLoss, LocalVolume, CSFLoss, GPC, GPCLoss, _Base_GPCDataset, GPCDataset, GPCDataset_Grasp1B, _Base_BOP, gpc_datas_to_cuda, init_gpc_dataset
    from my_grasp_nms import grasp_nms_cpp

class Run_model_output(TypedDict):
    pred_sdf:Tensor
    tokens_output:Tensor
    token_coord:Tensor
    token_valid_mask:Tensor
    ctt_lines_sample:Tensor
    volume_points:Tensor
    contact_family_result:Tensor
    contact_family_result_valid_mask:Tensor
    ctt_map:Tensor
    ctt_pairs:Tensor
    upsampled_mask:Tensor
    raw_mask:Tensor
    input_aug_pcd:Tensor
    tgt_local_volume:Tensor
    tgt_local_visible_volume: Tensor

class Run_model_inputs(TypedDict):
    raw_rgb:np.ndarray
    depth:Tensor
    intr:Tensor
    Ts_Cn_in_T:Tensor
    gt_mask:Tensor
    gt_ctt_map:Tensor
    tgt_aug_pcd:Tensor
    actually_visible:Tensor
    to_infer:Tensor
    tgt_aug_pcd_length:Tensor
    T_augment_mat:Tensor

class Run_model_target(TypedDict):
    gt_mask:Tensor
    gt_ctt_map:Tensor
    tgt_local_volume:Tensor
    tgt_local_visible_volume:Tensor
    tgt_line_score:Tensor
    tgt_ctt_ptn_estimation:Tensor

class CFGNet(nn.Module):
    _select_volume_center_from_contact_family_combinations = None

    def __init__(self, cfg):
        super(CFGNet, self).__init__()
        self.config: ConfigDict = cfg
        self.cfd_net = CFD(cfg)
        self.cfd_net.return_processed_rgbd = True
        self.auc     = AdvancedUpConvolution(cfg, 32)
        # self.gfp_net = GFP(cfg)
        self.gpc_net = GPC(cfg, self.auc.output_dims)
        self.csf_net = CSF(cfg, self.gpc_net.unet_feat_channels[0])

        # self.cfd_net = torch.compile(self.cfd_net)
        # self.gpc_net = torch.compile(self.gpc_net)
        # self.csf_net = torch.compile(self.csf_net)

        self.freeze_cfd = False

    def load_state_dict(self, state_dict: Mapping[str, Any],
                        strict: bool = True, assign: bool = False):
        r"""Copy parameters and buffers from :attr:`state_dict` into this module and its descendants.

        If :attr:`strict` is ``True``, then
        the keys of :attr:`state_dict` must exactly match the keys returned
        by this module's :meth:`~torch.nn.Module.state_dict` function.

        .. warning::
            If :attr:`assign` is ``True`` the optimizer must be created after
            the call to :attr:`load_state_dict` unless
            :func:`~torch.__future__.get_swap_module_params_on_conversion` is ``True``.

        Args:
            state_dict (dict): a dict containing parameters and
                persistent buffers.
            strict (bool, optional): whether to strictly enforce that the keys
                in :attr:`state_dict` match the keys returned by this module's
                :meth:`~torch.nn.Module.state_dict` function. Default: ``True``
            assign (bool, optional): When ``False``, the properties of the tensors
                in the current module are preserved while when ``True``, the
                properties of the Tensors in the state dict are preserved. The only
                exception is the ``requires_grad`` field of :class:`~torch.nn.Parameter`s
                for which the value from the module is preserved.
                Default: ``False``

        Returns:
            ``NamedTuple`` with ``missing_keys`` and ``unexpected_keys`` fields:
                * **missing_keys** is a list of str containing the missing keys
                * **unexpected_keys** is a list of str containing the unexpected keys

        Note:
            If a parameter or buffer is registered as ``None`` and its corresponding key
            exists in :attr:`state_dict`, :meth:`load_state_dict` will raise a
            ``RuntimeError``.
        """
        if not isinstance(state_dict, Mapping):
            raise TypeError(f"Expected state_dict to be dict-like, got {type(state_dict)}.")

        missing_keys: List[str] = []
        unexpected_keys: List[str] = []
        error_msgs: List[str] = []

        # copy state_dict so _load_from_state_dict can modify it
        metadata = getattr(state_dict, '_metadata', None)
        state_dict = OrderedDict(state_dict)
        if metadata is not None:
            # mypy isn't aware that "_metadata" exists in state_dict
            state_dict._metadata = metadata  # type: ignore[attr-defined]

        def load(module, local_state_dict, prefix=''):
            local_metadata = {} if metadata is None else metadata.get(prefix[:-1], {})
            if assign:
                local_metadata['assign_to_params_buffers'] = assign
            module._load_from_state_dict(
                local_state_dict, prefix, local_metadata, True, missing_keys, unexpected_keys, error_msgs)
            for name, child in module._modules.items():
                if child is not None:
                    child_prefix = prefix + name + '.'
                    child_state_dict = {k: v for k, v in local_state_dict.items() if k.startswith(child_prefix)}
                    load(child, child_state_dict, child_prefix)  # noqa: F821

            # Note that the hook can modify missing_keys and unexpected_keys.
            incompatible_keys = _IncompatibleKeys(missing_keys, unexpected_keys)
            for hook in module._load_state_dict_post_hooks.values():
                out = hook(module, incompatible_keys)
                assert out is None, (
                    "Hooks registered with ``register_load_state_dict_post_hook`` are not"
                    "expected to return new values, if incompatible_keys need to be modified,"
                    "it should be done inplace."
                )

        load(self, state_dict)
        del load

        if strict:
            if len(unexpected_keys) > 0:
                error_msgs.insert(
                    0, 'Unexpected key(s) in state_dict: {}. '.format(
                        ', '.join(f'"{k}"' for k in unexpected_keys)))
            if len(missing_keys) > 0:
                error_msgs.insert(
                    0, 'Missing key(s) in state_dict: {}. '.format(
                        ', '.join(f'"{k}"' for k in missing_keys)))

        if len(error_msgs) > 0 and strict:
            raise RuntimeError('Error(s) in loading state_dict for {}:\n\t{}'.format(
                               self.__class__.__name__, "\n\t".join(error_msgs)))
        return _IncompatibleKeys(missing_keys, unexpected_keys)

    def run_cfd_net(self, rgb:list[np.ndarray], depth:torch.Tensor):
        import matplotlib.patches as patches
        def draw_bboxes(graspness_map, anchors):
            """
            在图片上绘制 bounding boxes。

            参数：
            - image: [H, W] 或 [H, W, C] 形状的图像
            - bboxes: [K, 4] 形状的 bbox 坐标，格式为 [x1, y1, x2, y2]
            """
            graspness_map = graspness_map.detach().cpu().numpy()[0,0]
            anchors       = anchors.detach().cpu().numpy()[0]

            fig, ax = plt.subplots(1, figsize=(8, 8))
            ax.imshow(graspness_map)
            # 绘制每个 bbox
            for bbox in anchors:
                x1, y1, x2, y2 = bbox
                # 创建一个矩形 patch
                rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2, edgecolor='r', facecolor='none')
                ax.add_patch(rect)
            plt.show()

        _timer = _CudaSectionTimer(device=depth.device, enabled=False)
        _timer.start("cfd_net")
        ctt_pairs, last_feature, mask, (new_rgb, new_depth)  = self.cfd_net(rgb, depth) # [B, 6, H//8, W//8]
        _timer.stop("cfd_net")

        # pred ctt map

        _timer.start("pred_ctt_pairs_quantify")
        with torch.no_grad():
            upsampled_mask = F.interpolate(mask, scale_factor=8, mode="bilinear") # [B, 1, H, W]
            ctt_map = CFD.pred_ctt_pairs_quantify(ctt_pairs) # [B, 3, H//8, W//8]
        _timer.stop("pred_ctt_pairs_quantify")

        _timer.report()

        return ctt_map, upsampled_mask, ctt_pairs, mask, last_feature, new_rgb, new_depth

    @classmethod
    def _calc_contact_family(cls,
                             denormalized_masked_ctt_map: torch.Tensor,
                             pcd_map: torch.Tensor,
                             intrs: torch.Tensor,
                             score_threshold = 0.7):
        """_summary_

        Args:
            denormalized_masked_ctt_map (torch.Tensor): [B, H, W, 3]
            pcd_map (torch.Tensor): [B, H, W, 3]
            intrs (torch.Tensor): _description_

        Returns:
            contact_family, contact_family_valid_mask: [B, MAXNUM, 9], [B, MAXNUM]
        """
        # CttGraspNet.showContactMap_2d(denormalized_masked_ctt_map[0])
        NUMBER = 256
        B, H, W, _ = denormalized_masked_ctt_map.shape

        # 获取 ctt_score_map_
        ctt_score_map_ = denormalized_masked_ctt_map[..., 2].clone()  # [B, H, W]
        ctt_score_map_[ctt_score_map_ < score_threshold] = 0                      # [B, H, W]

        # get grasp family
        contact_family, contact_family_valid_mask =\
                cttmap_2_contact_family(denormalized_masked_ctt_map, pcd_map, SAMPLE_NUM="max", intr=intrs, score_map=ctt_score_map_) # [B, MAXNUM, 9], [B, MAXNUM]

        # exclue the points that are too far from the camera
        z_in_cam = contact_family[:, :, 2] # [B, MAXNUM]
        contact_family_valid_mask &= (z_in_cam > 0.01) & (z_in_cam < 1.6) # [B, MAXNUM]

        return contact_family, contact_family_valid_mask

    @classmethod
    def _get_contact_family_in_volumes(cls, contact_family:torch.Tensor, contact_family_valid_mask:torch.Tensor, volume_ranges:torch.Tensor, NUMBER:int=256, select_mode="random"):
        """_summary_

        Args:
            contact_family (torch.Tensor): [B, MAXNUM, 9]
            contact_family_valid_mask (torch.Tensor): [B, MAXNUM]
            volume_ranges (torch.Tensor): [B, K, 2, 3]
            * MAKE SURE `volume` and `contact_family` are in the same coordinate

        Returns:
            line_family (torch.Tensor): [B, K, NUMBER, 9] in Table coordinate
        """
        ### 过滤得到落在cube内的抓取组
        B = contact_family.shape[0]
        K = volume_ranges.shape[1]
        MAXNUM = contact_family.shape[1]
        # assert NUMBER <= MAXNUM, "The NUMBER should be less than or equal to MAXNUM."
        if NUMBER > MAXNUM:
            contact_family            = torch.cat([contact_family,
                                            torch.zeros((B, NUMBER - MAXNUM, 9), dtype=contact_family.dtype, device=contact_family.device)], dim=1) # [B, NUMBER, 9]
            contact_family_valid_mask = torch.cat([contact_family_valid_mask,
                                            torch.zeros((B, NUMBER - MAXNUM), dtype=contact_family_valid_mask.dtype, device=contact_family_valid_mask.device)], dim=1)
            MAXNUM = NUMBER

        batch_ctt_num            = contact_family_valid_mask.sum(-1) # [B]
        # cube_ctt_num             = torch.clip(torch.ceil(batch_ctt_num / K).long(), max=NUMBER) # [B]
        cube_ctt_num             = torch.full_like(batch_ctt_num, NUMBER) # [B]
        contact_family            = contact_family[:, None, :, :].tile(1, K, 1, 1) # [B, K, MAXNUM, 9]
        contact_family_valid_mask = contact_family_valid_mask[:, None, :].tile(1, K, 1) # [B, K, MAXNUM]
        # contact_family            = torch.reshape(contact_family, (B*K, MAXNUM, 9)) # [BK, MAXNUM, 9]
        # contact_family_valid_mask = torch.reshape(contact_family_valid_mask, (B*K, MAXNUM)) # [BK, MAXNUM]
        ctt_start       = contact_family[..., :3] # [B, K, MAXNUM, 3]
        ctt_end_line    = contact_family[..., 3:] # [B, K, MAXNUM, 6]

        # judge if the grasp family is in the cube
        # volume_points   = LocalVolume.get_Volume_item(volumes, "point") # [B, K, A, A, A, 3]
        volume_start    = volume_ranges[...,  0, :]   # [B, K, 3]
        volume_end      = volume_ranges[..., -1, :]   # [B, K, 3]
        # volume_start    = torch.reshape(volume_start, (B*K, 3)) # [BK, 3]
        # volume_end      = torch.reshape(volume_end, (B*K, 3))   # [BK, 3]

        start_in_range = torch.all((ctt_start > volume_start[..., None, :]) & (ctt_start < volume_end[..., None, :]), dim=-1) # [B, K, MAXNUM]
        intersections, intersections_valid = line_bbox_intersection(ctt_end_line, torch.concat([volume_start, volume_end], dim=-1)) # [B, K, MAXNUM, 2, 3] [B, K, MAXNUM]
        # one grasp family can only be defined in no more than one cube for each batch.
        # 当一个抓取可以被包含在多个volume时，优先放置在最可靠的位置，如果放不下，则放置在其他volume。这其实是一个二分图匹配。
        intersections_dist = torch.norm(intersections[..., 0, :] - intersections[..., 1, :], dim=-1) # [B, K, MAXNUM]
        MAX_DIST = torch.max(intersections_dist) # []
        intersections_dist[~start_in_range] = 0.0
        ctt_in_range = torch.zeros(intersections_dist.shape, dtype=torch.bool, device=intersections_dist.device) # [B, K, MAXNUM]
        for _ in range(K):
            intersections_dist_argmax = torch.argmax(intersections_dist, dim=1) # [B, MAXNUM]
            _temp_mask = torch.zeros_like(ctt_in_range) # [B, K, MAXNUM]
            _Bind = torch.arange(B, device=intersections_dist.device)[:, None].tile(1, MAXNUM) # [B, MAXNUM]
            _Mind = torch.arange(MAXNUM, device=intersections_dist.device)[None, :].tile(B, 1) # [B, MAXNUM]
            _temp_mask[_Bind, intersections_dist_argmax, _Mind] = True
            _temp_mask = _temp_mask & (intersections_dist > 0.0) # [B, K, MAXNUM]
            _temp_mask = _temp_mask.sum(-1) # [B, K]
            _select_num, _cube_ind  = torch.max(_temp_mask, dim=-1) # [B], [B]
            # _select_num = torch.clip(_select_num, max=NUMBER) # [B]
            _select_num = torch.min(_select_num, cube_ctt_num) # [B]
            _Bind = torch.arange(B, device=intersections_dist.device)   # [B]
            _this_intersections_dist = intersections_dist[_Bind, _cube_ind] # [B, MAXNUM]
            _this_ctt_inclusion      = (intersections_dist > 0).sum(1) # [B, MAXNUM]
            _this_intersections_dist[(_this_intersections_dist > 0.0) & (_this_ctt_inclusion == 1)] += MAX_DIST
            selected = torch.argsort(_this_intersections_dist, descending=True, dim=-1, stable=False)[:, :NUMBER] # [B, NUMBER]
            _Bind = _Bind.unsqueeze(-1).tile(1, NUMBER) # [B, NUMBER]
            _cube_ind = _cube_ind.unsqueeze(-1).tile(1, NUMBER) # [B, NUMBER]

            length_mask = generate_length_mask(_select_num, NUMBER) # [B, NUMBER]
            _Bind       = _Bind[length_mask] # [B*NUMBER]
            _cube_ind   = _cube_ind[length_mask] # [B*NUMBER]
            selected    = selected[length_mask] # [B*NUMBER]

            ctt_in_range[_Bind, _cube_ind, selected] = True
            intersections_dist[_Bind, :, selected]  = 0.0
            intersections_dist[_Bind, _cube_ind]    = 0.0

        # end_in_range   = torch.all(intersections_valid, dim=-1) # [B, K, MAXNUM] one grasp family can only be defined in no more than one cube for each batch
        # _end_argmax = torch.zeros_like(end_in_range) # [B, K, MAXNUM]
        # _end_argmax[torch.arange(B, device=end_in_range.device).repeat_interleave(MAXNUM),
        #             intersections_dist_argmax.reshape(-1),
        #             torch.arange(MAXNUM, device=end_in_range.device).repeat(B)] = True
        # end_in_range = end_in_range & _end_argmax

        contact_family_result = torch.concatenate([ctt_start, intersections.reshape(B, K, MAXNUM, 6)], dim=-1) # [B, K, MAXNUM, 9]
        ctt_in_range = ctt_in_range & contact_family_valid_mask # [B, K, MAXNUM]

        contact_family_result, padding_mask = batch_mask_slice(contact_family_result.reshape([B*K, MAXNUM, 9]),
                                                             ctt_in_range.reshape([B*K, MAXNUM]),
                                                             NUMBER, select_mode=select_mode) # [BK, NUMBER, 9]

        contact_family_result             = torch.reshape(contact_family_result, (B, K, NUMBER, 9)) # [B, K, NUMBER, 9]
        contact_family_result_valid_mask  = torch.reshape(~padding_mask, (B, K, NUMBER)) # [B, K, NUMBER]

        return contact_family_result, contact_family_result_valid_mask

    @classmethod
    def _get_contact_family_in_volumes_vA(
        cls,
        contact_family: torch.Tensor,
        contact_family_valid_mask: torch.Tensor,
        volume_ranges: torch.Tensor,
        NUMBER: int = 256,
        select_mode: str = "random",
    ):
        """
        Optimized Version A:
        - preserve original iterative assignment logic
        - replace tile -> expand
        - replace argsort -> topk
        - replace big one-hot temp mask -> scatter_add counting
        """
        B = contact_family.shape[0]
        K = volume_ranges.shape[1]
        MAXNUM = contact_family.shape[1]

        # pad to NUMBER if needed (keeps your original behavior)
        if NUMBER > MAXNUM:
            pad_cf = torch.zeros((B, NUMBER - MAXNUM, 9),
                                 dtype=contact_family.dtype, device=contact_family.device)
            pad_mk = torch.zeros((B, NUMBER - MAXNUM),
                                 dtype=contact_family_valid_mask.dtype, device=contact_family_valid_mask.device)
            contact_family = torch.cat([contact_family, pad_cf], dim=1)  # [B, NUMBER, 9]
            contact_family_valid_mask = torch.cat([contact_family_valid_mask, pad_mk], dim=1)
            MAXNUM = NUMBER

        batch_ctt_num = contact_family_valid_mask.sum(-1)          # [B]
        cube_ctt_num  = torch.full_like(batch_ctt_num, NUMBER)     # [B]  (same as your code)

        # ---------- use expand instead of tile ----------
        contact_family_k = contact_family[:, None, :, :].expand(B, K, MAXNUM, 9)          # [B,K,MAXNUM,9]
        valid_mask_k     = contact_family_valid_mask[:, None, :].expand(B, K, MAXNUM)    # [B,K,MAXNUM]

        ctt_start    = contact_family_k[..., :3]   # [B,K,MAXNUM,3]
        ctt_end_line = contact_family_k[..., 3:]   # [B,K,MAXNUM,6]

        volume_start = volume_ranges[...,  0, :]   # [B,K,3]
        volume_end   = volume_ranges[..., -1, :]   # [B,K,3]

        # start point inside cube
        start_in_range = torch.all(
            (ctt_start > volume_start[..., None, :]) & (ctt_start < volume_end[..., None, :]),
            dim=-1
        )  # [B,K,MAXNUM]

        # intersection with bbox
        intersections, intersections_valid = line_bbox_intersection(
            ctt_end_line, torch.cat([volume_start, volume_end], dim=-1)
        )  # intersections: [B,K,MAXNUM,2,3], intersections_valid: [B,K,MAXNUM]

        # segment length inside bbox
        intersections_dist = torch.norm(intersections[..., 0, :] - intersections[..., 1, :], dim=-1)  # [B,K,MAXNUM]

        # same as your gating: only keep those whose start is in range
        intersections_dist = intersections_dist.masked_fill(~start_in_range, 0.0)

        # global max for bonus
        MAX_DIST = intersections_dist.amax()  # scalar

        # this is your final boolean assignment tensor
        ctt_in_range = torch.zeros_like(intersections_dist, dtype=torch.bool)  # [B,K,MAXNUM]

        # precompute for speed
        batch_idx = torch.arange(B, device=intersections_dist.device)

        for _ in range(K):
            # ------------------------------------------------------------
            # Step 1: for each grasp (MAXNUM), pick its best cube (argmax over K)
            # and count how many grasps prefer each cube (per batch).
            # This replaces the big one-hot _temp_mask construction.
            # ------------------------------------------------------------
            best_k = intersections_dist.argmax(dim=1)                     # [B, MAXNUM]
            best_v = intersections_dist.amax(dim=1)                       # [B, MAXNUM]
            valid  = best_v > 0.0                                         # [B, MAXNUM]

            # counts[b, k] = number of grasps (m) whose best_k[b,m] == k and valid
            counts = torch.zeros((B, K), device=best_k.device, dtype=torch.int32)
            counts.scatter_add_(dim=1, index=best_k, src=valid.to(torch.int32))  # [B,K]

            _select_num, _cube_ind = counts.max(dim=-1)                   # [B], [B]
            _select_num = torch.min(_select_num, cube_ctt_num)            # [B]

            # ------------------------------------------------------------
            # Step 2: within chosen cube, rank grasps by _this_intersections_dist
            # with your "unique inclusion => +MAX_DIST" bonus
            # and pick NUMBER candidates (topk replaces argsort)
            # ------------------------------------------------------------
            _this_intersections_dist = intersections_dist[batch_idx, _cube_ind, :]  # [B,MAXNUM]

            # how many cubes can include each grasp (per batch)
            _this_ctt_inclusion = (intersections_dist > 0.0).sum(dim=1)             # [B,MAXNUM]

            # bonus: if grasp belongs to exactly one cube AND it's positive here, add MAX_DIST
            bonus_mask = (_this_intersections_dist > 0.0) & (_this_ctt_inclusion == 1)
            _this_intersections_dist = _this_intersections_dist + bonus_mask.to(_this_intersections_dist.dtype) * MAX_DIST

            # topk instead of full argsort
            # NOTE: NUMBER may be > MAXNUM; but we padded above so MAXNUM>=NUMBER
            _, selected = torch.topk(_this_intersections_dist, k=NUMBER, dim=-1, largest=True, sorted=False)  # [B,NUMBER]

            # ------------------------------------------------------------
            # Step 3: respect _select_num (per batch) using your length_mask
            # ------------------------------------------------------------
            length_mask = generate_length_mask(_select_num, NUMBER)  # [B, NUMBER] (True for kept)

            # flatten indices (same trick you used)
            Bind_flat = batch_idx[:, None].expand(B, NUMBER)[length_mask]          # [N]
            cube_flat = _cube_ind[:, None].expand(B, NUMBER)[length_mask]          # [N]
            sel_flat  = selected[length_mask]                                       # [N]

            # mark selected as in range
            ctt_in_range[Bind_flat, cube_flat, sel_flat] = True

            # ------------------------------------------------------------
            # Step 4: remove these grasps from further consideration
            # exactly like your original code:
            #   intersections_dist[_Bind, :, selected]  = 0.0
            #   intersections_dist[_Bind, _cube_ind]    = 0.0
            # ------------------------------------------------------------
            intersections_dist[Bind_flat, :, sel_flat] = 0.0
            intersections_dist[Bind_flat, cube_flat, :] = 0.0

        # build output
        contact_family_result = torch.cat(
            [ctt_start, intersections.reshape(B, K, MAXNUM, 6)],
            dim=-1
        )  # [B,K,MAXNUM,9]

        ctt_in_range = ctt_in_range & valid_mask_k  # keep your valid mask gating

        # keep your downstream slicing behavior
        contact_family_result, padding_mask = batch_mask_slice(
            contact_family_result.reshape(B * K, MAXNUM, 9),
            ctt_in_range.reshape(B * K, MAXNUM),
            NUMBER,
            select_mode=select_mode
        )  # [BK,NUMBER,9], padding_mask: [BK,NUMBER]

        contact_family_result = contact_family_result.reshape(B, K, NUMBER, 9)
        contact_family_result_valid_mask = (~padding_mask).reshape(B, K, NUMBER)

        return contact_family_result, contact_family_result_valid_mask

    @classmethod
    def _get_contact_family_in_volumes_vB(
        cls,
        contact_family: torch.Tensor,                  # [B, MAXNUM, 9]
        contact_family_valid_mask: torch.Tensor,       # [B, MAXNUM]
        volume_ranges: torch.Tensor,                   # [B, K, 2, 3]
        NUMBER: int = 256,
        select_mode: str = "random",                   # "random" | "topk"
        eps_inf: float = 1e10,
    ):
        """
        Version B (fast): each grasp family is assigned per-cube by directly selecting top-N (or random-N)
        among valid candidates in that cube, without iterative bipartite-like placement.

        Returns:
            contact_family_result:      [B, K, NUMBER, 9]
            contact_family_valid_mask:  [B, K, NUMBER]  (True = valid)
        """
        device = contact_family.device
        dtype  = contact_family.dtype

        B, MAXNUM, _ = contact_family.shape
        K = volume_ranges.shape[1]

        # ---- pad to NUMBER if needed (keep semantics compatible) ----
        if NUMBER > MAXNUM:
            pad_n = NUMBER - MAXNUM
            contact_family = torch.cat(
                [contact_family,
                 torch.zeros((B, pad_n, 9), dtype=dtype, device=device)],
                dim=1
            )
            contact_family_valid_mask = torch.cat(
                [contact_family_valid_mask,
                 torch.zeros((B, pad_n), dtype=contact_family_valid_mask.dtype, device=device)],
                dim=1
            )
            MAXNUM = NUMBER

        # ---- broadcast without real copy ----
        # contact_family: [B, K, MAXNUM, 9]
        cf  = contact_family[:, None, :, :].expand(B, K, MAXNUM, 9)
        vms = contact_family_valid_mask[:, None, :].expand(B, K, MAXNUM)

        ctt_start    = cf[..., :3]     # [B, K, MAXNUM, 3]
        ctt_end_line = cf[..., 3:]     # [B, K, MAXNUM, 6]

        volume_start = volume_ranges[..., 0, :]    # [B, K, 3]
        volume_end   = volume_ranges[..., 1, :]    # [B, K, 3]
        bbox = torch.cat([volume_start, volume_end], dim=-1)  # [B, K, 6]

        # ---- start point in bbox ----
        start_in_range = torch.all(
            (ctt_start > volume_start[..., None, :]) & (ctt_start < volume_end[..., None, :]),
            dim=-1
        )  # [B, K, MAXNUM]

        # ---- segment/line bbox intersection ----
        # expected:
        #   intersections:      [B, K, MAXNUM, 2, 3]
        #   intersections_valid:[B, K, MAXNUM]
        intersections, intersections_valid = line_bbox_intersection(ctt_end_line, bbox)

        # ---- build score for selection inside each cube ----
        intersections_dist = torch.norm(intersections[..., 0, :] - intersections[..., 1, :], dim=-1)  # [B,K,MAXNUM]

        # candidate validity: must be valid input + start in box + has intersection
        cand_valid = vms & start_in_range & intersections_valid  # [B,K,MAXNUM]

        # Base score = intersection length; invalid => -inf
        neg_inf = -eps_inf
        score = torch.where(cand_valid, intersections_dist, torch.full_like(intersections_dist, neg_inf))

        # Bonus: if a grasp belongs to exactly one cube, prioritize it (mimic your MAX_DIST trick)
        # inclu: [B, MAXNUM] number of cubes with valid intersection for each grasp
        inclu = cand_valid.sum(dim=1)  # [B, MAXNUM]
        # MAX_DIST computed on valid entries only (avoid amax over many zeros)
        max_dist = torch.where(cand_valid, intersections_dist, torch.zeros_like(intersections_dist)).amax()
        unique_bonus = (inclu == 1)[:, None, :].to(score.dtype) * max_dist
        score = torch.where(score > neg_inf / 2, score + unique_bonus, score)  # only add where not -inf

        # ---- select NUMBER per cube ----
        if select_mode.lower() == "random":
            # random among valid: use random keys, invalid => -inf, then topk
            rnd = torch.rand((B, K, MAXNUM), device=device, dtype=score.dtype)
            key = torch.where(cand_valid, rnd, torch.full_like(rnd, neg_inf))
            _, selected = torch.topk(key, k=NUMBER, dim=2, largest=True, sorted=False)  # [B,K,NUMBER]
            # validity after selection (since invalid are -inf, they can still appear if <NUMBER valid)
            sel_key = torch.gather(key, 2, selected)
            valid_sel = sel_key > (neg_inf / 2)
        else:
            # topk by score
            _, selected = torch.topk(score, k=NUMBER, dim=2, largest=True, sorted=False)  # [B,K,NUMBER]
            sel_score = torch.gather(score, 2, selected)
            valid_sel = sel_score > (neg_inf / 2)

        # ---- build final [B,K,MAXNUM,9] then gather to [B,K,NUMBER,9] ----
        # contact_family_result: [B,K,MAXNUM,9] = [start(3), intersection(6)]
        inter6 = intersections.reshape(B, K, MAXNUM, 6)
        contact_family_result_all = torch.cat([ctt_start, inter6], dim=-1)  # [B,K,MAXNUM,9]

        # gather along MAXNUM dim
        gather_idx = selected[..., None].expand(B, K, NUMBER, 9)  # [B,K,NUMBER,9]
        contact_family_result = torch.gather(contact_family_result_all, dim=2, index=gather_idx)  # [B,K,NUMBER,9]

        # padding: invalid selections -> you may want zeros (or keep gathered garbage); here set zeros
        if contact_family_result.numel() > 0:
            contact_family_result = torch.where(
                valid_sel[..., None],
                contact_family_result,
                torch.zeros_like(contact_family_result)
            )

        contact_family_result_valid_mask = valid_sel  # [B,K,NUMBER]
        return contact_family_result, contact_family_result_valid_mask


    def _adjust_contact_family_start(self, contact_family:torch.Tensor, camera_orig:Tensor,
                                     sdf:Tensor, grid:Tensor, threshold=0.004):
        """_summary_

        Args:
            contact_family (torch.Tensor): [BK, NUMBER, 9]
            camera_orig (Tensor): [B, 3] or [BK, 3]
            contact_family_valid_mask (torch.Tensor): [BK, NUMBER]
            sdf (Tensor):   [BK, X, Y, Z, 1]
            grid (Tensor):  [BK, X, Y, Z, 3]
        """
        def visualize(b):
            local_geos = LocalVolume.visualize_sdf(sdf[b], grid[b], return_geometry=True)

            cf = visualize_contact_family(contact_family[b], return_geometry=True)
            new_start = new_contact_family[b][valid_ind[b]][..., :3] # [?, 3]
            ns = visualize_points_by_sphere(new_start, 0.005, colors=np.array([0.0, 1.0, 0.0]), return_geometry=True) # [?, 3]
            o3d.visualization.draw_geometries([*local_geos, *cf, *ns])

        volume_start = grid[..., 0, 0, 0, :]    # [BK, 3]
        volume_end   = grid[..., -1, -1, -1, :] # [BK, 3]
        voxel_size   = (grid[0, 1, 0, 0, 0] - grid[0, 0, 0, 0, 0]).item()
        line_sample_num  = grid.shape[2]*8
        BK, NUMBER = contact_family.shape[:2]

        if camera_orig.shape[0] == contact_family.shape[0]:
            # [BK, 3]
            pass
        elif contact_family.shape[0] % camera_orig.shape[0] == 0:
            # [B, 3]
            camera_orig = camera_orig.repeat_interleave(contact_family.shape[0] // camera_orig.shape[0], 0) # [BK, 3]
        else:
            raise ValueError("The shape of camera_orig is not compatible with contact_family.")
        camera_orig = camera_orig.unsqueeze(1).tile(1, contact_family.shape[1], 1)

        ctt_start       = camera_orig # [BK, NUMBER, 3]
        ctt_start_dir   = contact_family[..., :3] - ctt_start # [BK, NUMBER, 3]
        # extent to table
        t = (-0.01-ctt_start[..., 2]) / ctt_start_dir[..., 2]
        ctt_end         = ctt_start + t[..., None] * ctt_start_dir # [BK, NUMBER, 3]

        intersections, intersections_valid = line_bbox_intersection(torch.concatenate([ctt_start, ctt_end], dim=-1),
                                                                    torch.concat([volume_start, volume_end], dim=-1)) # [BK, NUMBER, 2, 3] [BK, NUMBER, 2]
        line = torch.linspace(0, 1, line_sample_num, device=ctt_start.device).view(1, 1, line_sample_num, 1) # [1, 1, line_sample_num, 1]
        line = intersections[:, :, 0:1, :] + line * (intersections[:, :, 1:2, :] - intersections[:, :, 0:1, :]) # [BK, NUMBER, line_sample_num, 3]

        line_dist = LocalVolume.grid_sample_from_Volume(grid, sdf, line[..., None, :]).squeeze() # [BK, NUMBER, line_sample_num]
        # search first zero point

        # 自适应计算阈值，从+0.003 -0.003
        # 计算射线与原接触点的所在水平面的交点。
        if self.config["adaptive_adjuct_ctt_start"]:
            _inter_dist = calc_contact_family_width(contact_family) # [BK, NUMBER]
            threshold = torch.clip((_inter_dist - 3 * voxel_size) / (3 * voxel_size), -1, 1) * 0.003
        else:
            threshold = torch.full((BK, NUMBER), voxel_size / 2, device=contact_family.device) # [BK, NUMBER]

        # threshold = torch.mean(torch.abs(line_dist)) * 0.5
        signed = torch.sign(line_dist - threshold[..., None]).reshape(-1, 1, line_sample_num) # [BK*NUMBER, 1, line_sample_num]
        conved = F.conv1d(signed, torch.tensor([1.0, -1], device=signed.device).view(1, 1, 2), padding=0).squeeze(1) # [BK*NUMBER, line_sample_num-1]
        ind    = torch.argmax(((conved > 0) | (line[..., :-1, 2].reshape(conved.shape) < 0.01)).float(), dim=-1) # [BK*NUMBER]
        valid_ind = ind.reshape(BK, NUMBER) > 0

        new_ctt_start = (line.reshape(BK*NUMBER, line_sample_num, 3)[torch.arange(BK*NUMBER, device=signed.device), ind, :]).reshape(BK, NUMBER, 3)
        new_contact_family = contact_family.clone()
        new_contact_family[..., :3][valid_ind] = new_ctt_start[valid_ind]

        # b = 0
        # # x = visualize_points_by_sphere(contact_family[b, :, :3], radius = 0.002, colors = np.array([1.0, 0, 0]), return_geometry = True)
        # # y = visualize_points_by_sphere(new_contact_family[b, :, :3], radius = 0.002, colors = np.array([0.0, 1.0, 0]), return_geometry = True)
        # x = visualize_contact_family(contact_family[b], return_geometry=True)
        # # y = visualize_contact_family(new_contact_family[b], return_geometry=True)
        # coord_sys = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.01, origin=(0, 0, 0))
        # local_geos = LocalVolume.visualize_sdf(sdf[b], grid[b], return_geometry=True)
        # o3d.visualization.draw_geometries([*x, coord_sys, *local_geos])

        # # x = visualize_contact_family(contact_family[b], return_geometry=True)
        # y = visualize_contact_family(new_contact_family[b], return_geometry=True)
        # coord_sys = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.01, origin=(0, 0, 0))
        # local_geos = LocalVolume.visualize_sdf(sdf[b], grid[b], return_geometry=True)
        # o3d.visualization.draw_geometries([*y, coord_sys, *local_geos])

        return new_contact_family

    def _adjust_contact_family_start_optimized(
        self,
        contact_family: torch.Tensor,      # [BK, NUMBER, 9]
        camera_orig: torch.Tensor,         # [B,3] or [BK,3]
        sdf: torch.Tensor,                 # [BK, X,Y,Z,1]
        grid: torch.Tensor,                # [BK, X,Y,Z,3]
        threshold=0.004,
        chunk: int = 128,                  # 建议 64/128/256 视显存
    ):
        volume_start = grid[..., 0, 0, 0, :]       # [BK,3]
        volume_end   = grid[..., -1, -1, -1, :]    # [BK,3]
        voxel_size   = (grid[0, 1, 0, 0, 0] - grid[0, 0, 0, 0, 0]).item()
        S = grid.shape[2] * 8
        BK, NUMBER = contact_family.shape[:2]
        device = contact_family.device

        # -------- normalize camera_orig to [BK,3] --------
        if camera_orig.shape[0] == BK:
            pass
        elif BK % camera_orig.shape[0] == 0:
            camera_orig = camera_orig.repeat_interleave(BK // camera_orig.shape[0], dim=0)
        else:
            raise ValueError("camera_orig incompatible.")
        camera_orig = camera_orig.unsqueeze(1).expand(-1, NUMBER, -1)  # tile->expand

        # -------- ray endpoints --------
        ctt_start = camera_orig
        ctt_start_dir = contact_family[..., :3] - ctt_start
        t = (-0.01 - ctt_start[..., 2]) / (ctt_start_dir[..., 2] + 1e-12)  # 防0
        ctt_end = ctt_start + t[..., None] * ctt_start_dir

        # bbox intersection: [BK,NUMBER,2,3]
        intersections, intersections_valid = line_bbox_intersection(
            torch.cat([ctt_start, ctt_end], dim=-1),
            torch.cat([volume_start, volume_end], dim=-1)
        )

        p0 = intersections[:, :, 0, :]   # [BK,NUMBER,3]
        p1 = intersections[:, :, 1, :]   # [BK,NUMBER,3]
        d  = (p1 - p0)                   # [BK,NUMBER,3]

        # -------- adaptive threshold --------
        if self.config["adaptive_adjuct_ctt_start"]:
            _inter_dist = calc_contact_family_width(contact_family)  # [BK,NUMBER]
            thr = torch.clamp((_inter_dist - 3*voxel_size)/(3*voxel_size), -1, 1) * 0.003
        else:
            thr = torch.full((BK, NUMBER), voxel_size/2, device=device, dtype=contact_family.dtype)

        # -------- chunked sampling to reduce peak memory --------
        # we search first index i where (conved>0) or (z<0.01) holds
        found = torch.zeros((BK, NUMBER), dtype=torch.bool, device=device)
        ind   = torch.zeros((BK, NUMBER), dtype=torch.long, device=device)

        # precompute sample ts for each chunk on the fly
        # note: conved is on S-1, so we need at least 2 points per window
        for s0 in range(0, S, chunk):
            s1 = min(S, s0 + chunk)
            # need >=2 points to compute diff
            if s1 - s0 < 2:
                break

            # t in [0,1], shape [1,1,chunk,1]
            tt = torch.linspace(s0/(S-1), (s1-1)/(S-1), (s1-s0), device=device).view(1,1,-1,1)

            # points: [BK,NUMBER,chunk,3]
            pts = p0[:, :, None, :] + tt * d[:, :, None, :]

            # sample sdf: -> [BK,NUMBER,chunk]
            # adapt the last dims to your grid_sample_from_Volume interface
            dist = LocalVolume.grid_sample_from_Volume(grid, sdf, pts[..., None, :]).squeeze(-1).squeeze(-1)

            # signed + diff (replace conv1d)
            signed = torch.sign(dist - thr[..., None])                      # [BK,NUMBER,chunk]
            conved = signed[..., :-1] - signed[..., 1:]                     # [BK,NUMBER,chunk-1]

            zcond = (pts[..., :-1, 2] < 0.01)                                # [BK,NUMBER,chunk-1]
            hit = (conved > 0) | zcond                                       # [BK,NUMBER,chunk-1]

            # only for those not found yet
            hit = hit & (~found[..., None])

            # argmax over last dim gives first True if we ensure only one region?
            # but argmax returns 0 when all False, so we need has_hit
            has_hit = hit.any(dim=-1)                                        # [BK,NUMBER]
            if has_hit.any():
                # first index in this chunk
                local_i = hit.to(torch.int32).argmax(dim=-1)                 # [BK,NUMBER]
                # write only newly found
                new = has_hit & (~found)
                ind[new] = (s0 + local_i[new])
                found[new] = True

            if found.all():
                break

        valid_ind = found  # 等价于你原来 ind>0 的“找到了 crossing”
        # compute new start point at index ind: x = p0 + (ind/(S-1))*d
        tt = (ind.to(contact_family.dtype) / (S-1)).clamp(0, 1)[..., None]   # [BK,NUMBER,1]
        new_ctt_start = p0 + tt * d                                          # [BK,NUMBER,3]

        # write back (use where to avoid boolean advanced indexing write)
        out = contact_family.clone()
        out[..., :3] = torch.where(valid_ind[..., None], new_ctt_start, out[..., :3])
        return out


    @classmethod
    def _select_volume_center_from_contact_family(cls, contact_family:torch.Tensor, contact_family_valid_mask:Tensor,
                                                top_k = 4,
                                                neighbor_range:torch.Tensor = 0.1,
                                                random = False,
                                                down_sample_num:float = 32):
        """_summary_

        Args:
            contact_family (torch.Tensor): [B, N, 9]
            contact_family_valid_mask (torch.Tensor): [B, N]
        """
        import matplotlib.patches as patches
        from pytorch3d.ops import sample_farthest_points
        def draw_bboxes(graspness_map, anchors, b = 0):
            """
            在图片上绘制 bounding boxes。

            参数：
            - image: [H, W] 或 [H, W, C] 形状的图像
            - bboxes: [K, 4] 形状的 bbox 坐标，格式为 [x1, y1, x2, y2]
            """
            graspness_map = graspness_map.detach().cpu().numpy()[b,0]
            anchors       = anchors.detach().cpu().numpy()[b]

            fig, ax = plt.subplots(1, figsize=(8, 8))
            ax.imshow(graspness_map)
            # 绘制每个 bbox
            for bbox in anchors:
                x1, y1, x2, y2 = bbox
                # 创建一个矩形 patch
                rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2, edgecolor='r', facecolor='none')
                ax.add_patch(rect)
            plt.show()
        B = contact_family.shape[0]
        N = contact_family.shape[1]
        device = contact_family.device
        start_point = contact_family[..., :3] # [B, N, 3]
        end_point_1 = contact_family[..., 3:6] # [B, N, 3]
        end_point_2 = contact_family[..., 6:] # [B, N, 3]

        end_point_dir   = end_point_2 - end_point_1 # [B, N, 3]
        _t = (start_point[..., 2] - end_point_1[..., 2]) / end_point_dir[..., 2] # [B, N]
        end_point_estimation = end_point_1 + end_point_dir * _t[..., None] # [B, N, 3]

        points = (start_point + end_point_estimation) / 2 # [B, N, 3]

        ### 丢弃那些附近点少于阈值的点
        dist            = torch.cdist(points, points)       # [B, N, N]
        if random:
            neighbor_num    = (dist < neighbor_range).sum(-1)   # [B, N]
            _num            = torch.sum(contact_family_valid_mask, -1) # [B]
            isolated        = neighbor_num < 0.33 * (_num.unsqueeze(-1) / top_k) # [B, N]
            _valid          = contact_family_valid_mask & ~isolated # [B, N]
            points, padding = batch_mask_slice(points, _valid, number="max") # [B, N, 3]

            selected_centers, _   = sample_farthest_points(points, torch.sum(~padding, -1), top_k, random_start_point=random) # [B, top_k, 3]
        else:
            include_num     = torch.zeros((B, N), dtype=torch.float32, device=device) # [B, N]
            include_flag    = dist < neighbor_range # [B, N, N]
            selected_centers = torch.zeros((B, top_k, 3), dtype=torch.float32, device=device) # [B, top_k]
            Bi = torch.arange(B, device=device)

            # try to find the centers that can cover the most points
            n = 5
            for k in range(top_k):
                if random and k == 0:
                    max_ind = torch.tensor([torch.randint(low=0, high=ub.item(), size=(1,)).item() for ub in contact_family_valid_mask.sum(-1)])
                else:
                    # calculate the score of each point, if a point has been included by other centers, its score will be reduced. `n` controls the reduction rate.
                    _s = (1/n)**(include_num[:, None, :])   # [B, 1, N]
                    include_score = include_flag * _s       # [B, N, N]
                    include_score = torch.sum(include_score, -1) * contact_family_valid_mask # [B, N] the score of each point to be selected as a center
                    max_ind = torch.argmax(include_score, -1) # [B]
                selected_centers[Bi, k, :] = points[Bi, max_ind, :]
                # cumulate
                include_num[Bi, :] += (include_flag[Bi, max_ind, :]).to(torch.float32) # [B, N]
                include_flag[Bi, max_ind, :] = False

        # pcd_geo = visualize_points(points[0], return_geometry=True)
        # center  = visualize_points_by_sphere(selected_centers[0], radius=0.01, colors=np.array([1.0, 0, 0]),
        #                                      resolution=10, return_geometry=True) # [?, 3]
        # o3d.visualization.draw_geometries([*pcd_geo, *center])

        return selected_centers

    def _upsample_2d_feature(self, x:torch.Tensor, primary_features:tuple[torch.Tensor]):
        """_summary_

        Args:
            x (torch.Tensor): [B, C, H//8, W//8]
            primary_features (tuple[torch.Tensor]): [[B, C, H//2, W//2], [B, C, H//4, W//4]]

        Returns:
            torch.Tensor: [B, C, H, W]
        """
        for i, layer in enumerate(self.trconv[:2]):
            # skip connection
            x = layer(x) + primary_features[-(i+1)] # 逐个与上一层融合, layer的输出是上采样的结果：长宽翻倍，通道数减半。这个过程实际上就是decoder的过程
        x = self.trconv[-1](x) # [B, 32, H, W]
        return x

    def _get_mask(self, ctt_map:torch.Tensor, mask_results:tuple[torch.Tensor]):
        """_summary_

        Args:
            ctt_map (torch.Tensor): [B, H, W, 3]
            mask_results (tuple[torch.Tensor]): [B, MAX_OBJ_NUM, H, W]
        """
        score_threshold = 0.7
        xy_ctt_map      = ctt_map_widthangle_to_xy(ctt_map) # [B, H, W, 3]
        grid_x, grid_y  = torch.meshgrid([torch.arange(ctt_map.shape[2], device=ctt_map.device), torch.arange(ctt_map.shape[1], device=ctt_map.device)], indexing="xy") # [H, W], [H, W]
        grid            = torch.stack([grid_x, grid_y], dim=-1).float() # [H, W, 2]
        grid            = grid[None, ...].tile(ctt_map.shape[0], 1, 1, 1) # [B, H, W, 2]
        offset          = xy_ctt_map[..., :2] # [B, H, W, 2]

        valid           = ctt_map[..., 2] > score_threshold # [B, H, W]

        end             = torch.round(grid + offset).to(torch.int32) # [B, H, W, 2]
        B_ind           = torch.arange(ctt_map.shape[0], device=ctt_map.device)[:, None, None].tile(1, ctt_map.shape[1], ctt_map.shape[2]).unsqueeze(-1) # [B, H, W, 1]
        end             = torch.concatenate([B_ind, end], dim=-1) # [B, H, W, 3]
        end             = end[valid] # [?, 3]
        end[:,1]        = torch.clamp(end[:,1], 0, ctt_map.shape[2]-1)
        end[:,2]        = torch.clamp(end[:,2], 0, ctt_map.shape[1]-1)
        canvas          = torch.zeros(xy_ctt_map.shape[:3], device=ctt_map.device, dtype=torch.bool) # [B, H, W]
        canvas[valid]   = True
        canvas[end[:, 0], end[:, 2], end[:, 1]] = True

        mask            = mask_results[0].any(1)                  # [B, H, W]
        mask            = mask | canvas
        mask            = dilation_operation(mask.unsqueeze(1), kernel_size=11).squeeze(1)   # [B, H, W]
        return mask

    def user_input_mark(self, binary_img, seed_point):
        radius = seed_point[2]
        seed_point = seed_point[:2]  # 只取x,y坐标

        # 创建掩码，比输入图像多2个像素边界（OpenCV要求）
        h, w = binary_img.shape
        mask = np.zeros((h + 2, w + 2), np.uint8)

        # floodFill 的参数：image, mask, seedPoint, newVal, ...
        # 注意：mask必须比原图大2（在边界填0）
        filled_img = binary_img.copy().astype(np.uint8)
        retval, _, _, rect = cv2.floodFill(filled_img, mask, seed_point, 255)

        # floodFill 会把连通区域“填充”为 255，所以我们可以用 diff 看出变化
        region = (mask[1:-1, 1:-1] == 1).astype(np.uint8)  # 去掉边框

        # 在seed_point为中心，以radius画圆
        circle_mask = np.zeros_like(binary_img, dtype=np.uint8)
        cv2.circle(circle_mask, seed_point, radius, 1, thickness=-1)
        region = region * circle_mask

        return region

    def modify_depth_by_table(self, depth:Tensor, intr:Tensor, Ts_Cn_in_T:Tensor):
        ### 修改深度图，桌面假设
        T_C2B = torch.inverse(Ts_Cn_in_T) # [B, 4, 4]
        B = depth.shape[0]

        # 法向量和一点（在Base系中）
        n_base = torch.tensor([0, 0, 1.0], device=depth.device)[None, ...].tile(B, 1)  # 法向量 [B, 3]
        p_base = torch.tensor([0, 0, 0, 1.0], device=depth.device)[None, ...].tile(B, 1)  # 齐次点 [B, 4]

        # 转换到相机系
        n_cam = torch.bmm(T_C2B[..., :3, :3] , n_base[..., None])[..., 0] # [B, 3]
        p_cam = torch.bmm(T_C2B, p_base[..., None])[..., 0] # [B, 4]

        a, b, c = n_cam[..., 0], n_cam[..., 1], n_cam[..., 2] # [B]
        d = -torch.bmm(n_cam[..., None, :], p_cam[..., :3, None])[..., 0, 0] # [B]

        fx, fy = intr[..., 0, 0], intr[..., 1, 1]
        cx, cy = intr[..., 0, 2], intr[..., 1, 2] # [B]

        # 生成每个像素的坐标网格
        u, v = np.meshgrid(np.arange(depth.shape[-1]), np.arange(depth.shape[-2]))  # u:x方向, v:y方向 ]
        u = torch.tensor(u, device=depth.device)[None, ...].tile(B, 1, 1) # [B, H, W]
        v = torch.tensor(v, device=depth.device)[None, ...].tile(B, 1, 1) # [B, H, W]

        # 将像素坐标转为相机归一化坐标（假设 z=1）
        x = (u - cx[..., None, None]) / fx[..., None, None] # [B, H, W]
        y = (v - cy[..., None, None]) / fy[..., None, None] # [B, H, W]

        # 平面方程：a*x + b*y + c*z + d = 0 => 解 z
        # 将 x,y,z 视为方向向量方向 (x, y, 1)，并求沿其方向的交点深度
        denominator = a[..., None, None] * x + b[..., None, None] * y + c[..., None, None]
        denominator = denominator[:, None, ...] # [B, 1, H, W]

        # 防止除以0（对于不可见平面区域）
        mask = torch.abs(denominator) > 1e-6
        table_depth = torch.zeros_like(depth) # [B, H, W]
        table_depth[mask] = -(d[:, None, None, None] / denominator)[mask]
        depth = torch.min(torch.stack([depth, table_depth], dim=0), dim=0)[0] # [B, 1, H, W]
        return depth
        ###

    def get_mask_by_table(self, depth:Tensor, intr:Tensor):
        def get_alignment_transform_torch(normal_vec):
            """
            计算将 normal_vec 旋转对齐 Z 轴的旋转矩阵
            """
            normal = normal_vec / torch.norm(normal_vec)
            z_axis = torch.tensor([0., 0., 1.], dtype=torch.float32)
            v = torch.cross(normal, z_axis)
            s = torch.norm(v)
            c = torch.dot(normal, z_axis)

            if s == 0:
                return torch.eye(3)
            vx = torch.tensor([
                [0, -v[2], v[1]],
                [v[2], 0, -v[0]],
                [-v[1], v[0], 0]
            ])
            R = torch.eye(3) + vx + vx @ vx * ((1 - c) / (s ** 2))
            return R

        masks = []
        for (d, i) in zip(depth, intr):
            pcd_map = depth_to_pcd_map(d, i, 1.0)  # 输出 (H, W, 3)
            pcd    = pcd_map.reshape(-1, 3)
            pcd_np = pcd.cpu().numpy()

            pcd_o3d = o3d.geometry.PointCloud()
            pcd_o3d.points = o3d.utility.Vector3dVector(pcd_np)
            pcd_o3d = pcd_o3d.voxel_down_sample(voxel_size=0.005)
            plane_model, inliers = pcd_o3d.segment_plane(distance_threshold=0.005,
                                                        ransac_n=3,
                                                        num_iterations=1000)
            [a, b, c, d] = plane_model
            if c < 0:
                a, b, c, d = -a, -b, -c, -d

            # === 构造旋转矩阵 ===
            normal_vec = torch.tensor([a, b, c], dtype=torch.float32)
            R = get_alignment_transform_torch(normal_vec).cuda()

            # === 点云旋转 + 平移 ===
            pcd_rotated = (R @ pcd.T).T  # 旋转
            distance_to_origin = d / torch.norm(normal_vec)
            pcd_rotated[:, 2] += distance_to_origin  # 平移使平面过原点

            # === 过滤平面下方的点 ===
            threshold = -0.003
            mask = pcd_rotated[:, 2] < threshold

            masks.append(mask)
        # 将所有掩码合并为一个张量
        masks = torch.stack(masks, dim=0)  # [B, H*W]
        masks = masks.reshape(depth.shape[0], depth.shape[2], depth.shape[3])
        return masks.unsqueeze(1)  # [B, 1, H, W]

    def forward(self, raw_rgb:list[np.ndarray|Tensor], depth:Tensor, intr:Tensor, Ts_Cn_in_T:Tensor, usr_input_mark = None):
        score_threshold = 0.7
        B       = len(raw_rgb)
        K       = self.csf_net.config["volume_per_batch"]
        max_pcd_num = self.csf_net.max_pcd_num
        voxel_size  = self.csf_net.voxel_size
        volume_size = self.csf_net.volume_size

        if self.config["modify_depth_by_table"]:
            depth = self.modify_depth_by_table(depth, intr, Ts_Cn_in_T)

        _timer = _CudaSectionTimer(depth.device, enabled=self.config.get("print_timing", False))

        RETURN_DICT:Run_model_output = {}
        # region: CFD
        NUMBER = self.csf_net.config["contact_family_num_per_volume"]

        _timer.start("run_cfd_net")
        if self.freeze_cfd:
            with torch.no_grad():
                ctt_map, upsampled_mask, ctt_pairs, mask, feature_2d, new_rgb, new_depth = \
                    self.run_cfd_net(raw_rgb, depth)
        else:
            ctt_map, upsampled_mask, ctt_pairs, mask, feature_2d, new_rgb, new_depth = \
                self.run_cfd_net(raw_rgb, depth)

        RETURN_DICT["ctt_map"]          = ctt_map
        RETURN_DICT["upsampled_mask"]   = upsampled_mask
        ###
        if self.config["get_mask_by_table"]:
            _upsampled_mask = self.get_mask_by_table(depth, intr) # [B, 1, H, W]
            upsampled_mask = _upsampled_mask * upsampled_mask # [B, 1, H, W]
        if usr_input_mark is not None:
            _upsampled_mask = self.user_input_mark(upsampled_mask[0,0].cpu().numpy() > 0.5, usr_input_mark)
            upsampled_mask = torch.tensor(_upsampled_mask)[None, None, ...].cuda()
        ###
        RETURN_DICT["ctt_pairs"]        = ctt_pairs
        RETURN_DICT["raw_mask"]         = mask
        _timer.stop("run_cfd_net")
        # endregion

        # region: stage 2
        # calculate input_aug_pcd
        new_rgb = new_rgb / 255
        upsampled_mask = upsampled_mask > 0.5
        rgb         = standardize_map_shape(new_rgb,    "BSC", B=B, C=3)
        depth       = standardize_map_shape(new_depth,  "BSC", B=B, C=1)
        ctt_map     = standardize_map_shape(ctt_map,    "BSC", B=B, C=3)    # [B, H, W, 3]
        upsampled_mask        = standardize_map_shape(upsampled_mask,       "BSC", B=B, C=1)     # [B, H, W, 1]
        ctt_map     = ctt_map * upsampled_mask # [B, H, W, 3]
        # CttGraspNet.showContactMap_2d(ctt_map[0], rgb=rgb[0].detach().cpu().numpy())
        # AdvancedUpConvolution
        # feature_2d = self.auc(feature_2d[0], feature_2d[1]) # [B, 32, H, W]
        # feature_2d = torch.reshape(feature_2d, (B, feature_2d.shape[1], -1)) # [B, 32, H*W]
        # feature_2d = torch.permute(feature_2d, (0, 2, 1)) # [B, H*W, 32]
        _timer.start("upsample_2d_feature")
        feature_2d = self.auc(feature_2d[0])
        feature_2d = torch.reshape(feature_2d, (B, feature_2d.shape[1], -1)) # [B, 32, H*W]
        feature_2d = torch.permute(feature_2d, (0, 2, 1)) # [B, H*W, 32]
        _timer.stop("upsample_2d_feature")

        _timer.start("calc_input_aug_pcd")
        input_aug_pcd, input_aug_pcd_length, pcd_map, pcd_feature =\
                _Base_GPCDataset.calc_input_aug_pcd(rgb, depth, intr, Ts_Cn_in_T, upsampled_mask[..., 0],
                    depth_scale=1.0, add_table=False, feature=feature_2d)
        _timer.stop("calc_input_aug_pcd")
        # pcd = visualize_points(input_aug_pcd[0, :, :3], return_geometry = True)
        # coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.01, origin=(0, 0, 0))
        # o3d.io.write_point_cloud("input_aug_pcd.ply", o3d.geometry.PointCloud(o3d.utility.Vector3dVector(input_aug_pcd[0, :, :3].detach().cpu().numpy())))
        # o3d.visualization.draw_geometries([*pcd, coord_frame])
        RETURN_DICT["input_aug_pcd"]       = input_aug_pcd

        # calculate contact_family from ctt_map
        _timer.start("calc_contact_family")
        contact_family, contact_family_valid_mask = self._calc_contact_family(
            ctt_map, pcd_map, intr.to(torch.float32), score_threshold) # [B, MAXNUM, 9], [B, MAXNUM] in Camera coordinate
        contact_family = transform_contact_family(contact_family, Ts_Cn_in_T) # [B, MAXNUM, 9] in Table coordinate
        _timer.stop("calc_contact_family")
        try:
            _random = self._is_training()
        except:
            _random = False
        _timer.start("select_volume_center_from_contact_family")
        centers_3d = self._select_volume_center_from_contact_family(
            contact_family, contact_family_valid_mask,
            top_k = self.csf_net.config["volume_per_batch"],
            neighbor_range = 0.1,
            random = _random) # [B, top_k, 3]
        centers_3d[..., 2] = volume_size[2] / 2 - voxel_size
        _timer.stop("select_volume_center_from_contact_family")

        _timer.start("gpc_net")
        pred_sdf, feature_3d, input_volume, _ = self.gpc_net(input_aug_pcd, input_aug_pcd_length, centers_3d, pcd_feature)
        _timer.stop("gpc_net")
        RETURN_DICT["pred_sdf"]         = pred_sdf
        RETURN_DICT["volume_points"]    = LocalVolume.get_Volume_item(input_volume, "point")
        # endregion

        ###
        # b = 0
        # volume_size
        # bbox_geos           = visualize_3dbbox_grid(centers_3d[b]-volume_size/2, volume_size.unsqueeze(0).tile(self.csf_net.config["volume_per_batch"], 1), grid_size=0.001, return_geometry=True)
        # contact_family_geos   = visualize_contact_family(contact_family[b], return_geometry=True)
        # pcd_geos            = visualize_points(input_aug_pcd[b, :, :3], return_geometry=True)
        # coord_frame         = o3d.geometry.TriangleMesh.create_coordinate_frame(0.1)
        # o3d.visualization.draw_geometries([*bbox_geos, *contact_family_geos, *pcd_geos, coord_frame])
        ###

        # region: stage 3
        _timer.start("get_contact_family_in_volumes")
        volume_range = torch.stack([input_volume[...,  0,  0,  0, LocalVolume.get_VolumeC_slice("point")],
                                    input_volume[..., -1, -1, -1, LocalVolume.get_VolumeC_slice("point")]], dim=-2) # [B, K, 2, 3]
        volume_range = torch.reshape(volume_range, (B, K, 2, 3)) # [B, K, 2, 3]
        # volume_range += centers_3d[:, :, None, :] # [B, K, 2, 3]
        grid = LocalVolume.get_Volume_item(input_volume, "point")

        with torch.no_grad():
            # contact_family_result, contact_family_result_valid_mask =\
            #     self._get_contact_family_in_volumes(contact_family, contact_family_valid_mask, volume_range, NUMBER=NUMBER, select_mode = "random") # [B, K, NUMBER, 9], [B, K, NUMBER] in Table coordinate
            # contact_family_result, contact_family_result_valid_mask =\
            #     self._get_contact_family_in_volumes_vA(contact_family, contact_family_valid_mask, volume_range, NUMBER=NUMBER, select_mode = "random") # [B, K, NUMBER, 9], [B, K, NUMBER] in Table coordinate
            contact_family_result, contact_family_result_valid_mask =\
                self._get_contact_family_in_volumes_vB(contact_family, contact_family_valid_mask, volume_range, NUMBER=NUMBER, select_mode = "random") # [B, K, NUMBER, 9], [B, K, NUMBER] in Table coordinate
            contact_family_result             = torch.reshape(contact_family_result,            (B*K, NUMBER, 9)) # [BK, NUMBER, 9]
            contact_family_result_valid_mask  = torch.reshape(contact_family_result_valid_mask, (B*K, NUMBER)) # [BK, NUMBER]
            # contact_family_result = self._adjust_contact_family_start(contact_family_result, Ts_Cn_in_T[:, :3, 3], pred_sdf, grid)
            contact_family_result = self._adjust_contact_family_start_optimized(contact_family_result, Ts_Cn_in_T[:, :3, 3], pred_sdf, grid)
            # _feature_3d = feature_3d.detach().clone() # [BK, 32, X, Y, Z]
        _timer.stop("get_contact_family_in_volumes")

        _timer.start("csf_net")
        tokens_output, token_coord, token_mask, ctt_lines_sample = self.csf_net(
            pred_sdf.clone().detach(), grid.clone().detach(),
            feature_3d,
            contact_family_result, contact_family_result_valid_mask)

        RETURN_DICT["tokens_output"]            = tokens_output
        RETURN_DICT["token_coord"]              = token_coord
        RETURN_DICT["token_valid_mask"]         = token_mask
        RETURN_DICT["ctt_lines_sample"]         = ctt_lines_sample # [BK, LN, MAX_STEP_NUM, CLSN, 3]
        RETURN_DICT["contact_family_result"]    = contact_family_result
        RETURN_DICT["contact_family_result_valid_mask"] = contact_family_result_valid_mask

        _timer.stop("csf_net")
        # endregion

        _timer.report("[CTT_Grasp_Model]: ")

        # b = 0
        # LocalVolume.visualize_sdf(pred_sdf[b], LocalVolume.get_Volume_item(input_volume, "point")[b], input_aug_pcd[b//2], 0.004, interpolate=True)

        return  RETURN_DICT

    @classmethod
    def ctt_grasp_collision_detection(cls, discretized_gripper, sdf, volume_coord, collision_threshold, finger_width):
        """
        Args:
            discretized_gripper (Tensor): [BK, NUMBER, division*offset_num, PN, 3]
            sdf (Tensor):           [BK, X, Y, Z, 1]
            volume_coord (Tensor):  [BK, X, Y, Z, 3]
        Returns:
            Tensor: [BK, NUMBER, division*offset_num, PN]
        """
        # volume = torch.permute(volume, (0, 4, 1, 2, 3)) # [BK, 1, A, A, A]
        _timer = _CudaSectionTimer(device=discretized_gripper.device, enabled=False)
        _timer.start("grid_sample_from_Volume")
        discretized_gripper_dist = LocalVolume.grid_sample_from_Volume(volume_coord, sdf, discretized_gripper).squeeze(-1) # [BK, NUMBER, division*offset_num, PN, 1]
        _timer.stop("grid_sample_from_Volume")
        # sdf             = torch.reshape(sdf, (B, K, A, A, A, 1))
        # volume_coord    = torch.reshape(volume_coord, (B, K, A, A, A, 3))
        # discretized_gripper = torch.reshape(discretized_gripper, (B, K*NUMBER, approaching_angle_division*offset_num, PN, 3))
        # LocalVolume.grid_sample_from_UnionVolume(volume_coord, sdf, discretized_gripper)

        _timer.start("collision_detection_logic")
        collision_dist = collision_threshold + (finger_width/2)*1.5
        collision = torch.any(discretized_gripper_dist[..., :-1] < collision_dist, dim=-1)  # [BK, NUMBER, division*offset_num]
        empty     = discretized_gripper_dist[..., -1] > ((finger_width/2)*1.5 - collision_threshold)      # [BK, NUMBER, division*offset_num]
        discretized_gripper_min_dist = discretized_gripper_dist[..., :-1].min(dim=-1).values # [BK, NUMBER, division*offset_num]
        _timer.stop("collision_detection_logic")

        _timer.report("[CTT_grasp_collision_detection]: ")

        return collision, empty, discretized_gripper_min_dist

    _cache_offset = {}   # key: (device, dtype, tuple(offset_vals)) -> (offset, offset_comb)
    _cache_angle  = {}   # key: (device, dtype, division, MAX_GRIPPER_ROLL) -> angle_sorted_shifted

    @classmethod
    def _get_offset_and_comb(cls, device, dtype, offset: Optional[list]):
        if offset is None:
            offset_vals = (0.000, 0.004, 0.008, 0.012, 0.016, 0.020)
        else:
            offset_vals = tuple(float(x) for x in offset)

        key = (str(device), str(dtype), offset_vals)
        if key in cls._cache_offset:
            return cls._cache_offset[key]

        off = torch.tensor(offset_vals, device=device, dtype=dtype)
        # [n^2, 2]：所有 (o0,o1) 组合
        off_comb = torch.cartesian_prod(off, off)  # [offset_num, 2]
        cls._cache_offset[key] = (off, off_comb)
        return off, off_comb

    @classmethod
    def _get_angle(cls, device, dtype, division: int, MAX_GRIPPER_ROLL: float):
        key = (str(device), str(dtype), int(division), float(MAX_GRIPPER_ROLL))
        if key in cls._cache_angle:
            return cls._cache_angle[key]

        ang = torch.linspace(-MAX_GRIPPER_ROLL, MAX_GRIPPER_ROLL, division, device=device, dtype=dtype)
        # 小角度优先：按 |ang| 排序
        ang = ang[torch.argsort(ang.abs(), descending=False)]
        # 你的逻辑：+ pi/2
        ang = ang + (np.pi / 2.0)
        cls._cache_angle[key] = ang
        return ang

    @classmethod
    def generate_ctt_grasp(
        cls,
        ctt_ptns: torch.Tensor,   # [BK, NUMBER, 2, 3]
        volume: torch.Tensor,
        approaching_angle_division: int = 5,
        MAX_GRIPPER_ROLL = np.pi/6,
        offset: Optional[list] = None,
        finger_width: float = 0.01,
        finger_height: float = 0.02,
        collision_threshold: float = 0.005,
        return_discretized_gripper: bool = False,
        return_offset_params: bool = False,
        timer_enabled: bool = False,
    ):
        device = ctt_ptns.device
        dtype  = ctt_ptns.dtype
        _timer = _CudaSectionTimer(device=device, enabled=timer_enabled)

        _timer.start("0.meta")
        BK, NUMBER = ctt_ptns.shape[:2]
        _timer.stop("0.meta")

        # ---- (1) offset + offset_comb 缓存 ----
        _timer.start("1.offset_cache")
        offset_t, offset_comb = cls._get_offset_and_comb(device, dtype, offset)
        offset_num = offset_comb.shape[0]
        _timer.stop("1.offset_cache")

        # ---- (2) angle 缓存 ----
        _timer.start("2.angle_cache")
        angle = cls._get_angle(device, dtype, approaching_angle_division, float(MAX_GRIPPER_ROLL))
        _timer.stop("2.angle_cache")

        # ---- (3) dir_unit ----
        _timer.start("3.dir_unit")
        p0 = ctt_ptns[..., 0, :]      # [BK, NUMBER, 3]
        p1 = ctt_ptns[..., 1, :]      # [BK, NUMBER, 3]
        d  = (p1 - p0)                # [BK, NUMBER, 3]
        inv = torch.rsqrt((d * d).sum(dim=-1, keepdim=True).clamp_min(1e-12))
        dir_unit = d * inv            # [BK, NUMBER, 3]
        dir2 = torch.stack((-dir_unit, dir_unit), dim=-2)  # [BK, NUMBER, 2, 3]
        _timer.stop("3.dir_unit")

        # ---- (4) build shifted ctt points (expand + broadcast) ----
        _timer.start("4.build_ctt_ptns_shifted")
        base = ctt_ptns[:, :, None, None, :, :].expand(BK, NUMBER, approaching_angle_division, offset_num, 2, 3)
        off  = offset_comb[None, None, None, :, :, None]  # [1,1,1,offset_num,2,1]
        dir2_b = dir2[:, :, None, None, :, :].expand(BK, NUMBER, approaching_angle_division, offset_num, 2, 3)
        base = base + dir2_b * off
        _timer.stop("4.build_ctt_ptns_shifted")

        # ---- (5) approach_angle ----
        _timer.start("5.approach_angle")
        approach_angle = angle[None, None, :, None].expand(BK, NUMBER, approaching_angle_division, offset_num)
        _timer.stop("5.approach_angle")

        # ---- (6) build grasp ----
        _timer.start("6.build_contact_grasp")
        ctt_grasp = build_contact_grasp_from_cttpoints(base, approach_angle=approach_angle)  # [BK,NUMBER,div,off,11]
        ctt_grasp = ctt_grasp.reshape(BK, NUMBER, approaching_angle_division * offset_num, 11)
        _timer.stop("6.build_contact_grasp")

        # ---- (7) clamp z ----
        _timer.start("7.clamp_z")
        ctt_grasp[..., 5].clamp_(min=0.0)
        ctt_grasp[..., 8].clamp_(min=0.0)
        _timer.stop("7.clamp_z")

        # ---- (8) discretize gripper ----
        _timer.start("8.gen_discretized_gripper")
        discretized_gripper = gen_discretized_gripper(
            ctt_grasp, 4, 8, finger_width, finger_height, 0.04, append_center=True, timer_enabled=_timer.enabled
        )  # [BK,NUMBER,div*off,PN,3]
        _timer.stop("8.gen_discretized_gripper")
        # discretized_gripper2 = gen_discretized_gripper_old(
        #     ctt_grasp, 4, 8, finger_width, finger_height, 0.04, append_center=True
        # )  # [BK,NUMBER,div*off,PN,3]

        # ---- (9) volume get ----
        _timer.start("9.get_volume_items")
        sdf          = LocalVolume.get_Volume_item(volume, "dist")
        volume_coord = LocalVolume.get_Volume_item(volume, "point")
        _timer.stop("9.get_volume_items")

        # ---- (10) collision ----
        _timer.start("10.collision_detection")
        collision, empty, discretized_gripper_min_dist = cls.ctt_grasp_collision_detection(
            discretized_gripper, sdf, volume_coord, collision_threshold, finger_width
        )
        _timer.stop("10.collision_detection")

        _timer.start("11.pack_returns")
        returns = [ctt_grasp, collision, empty, discretized_gripper_min_dist]
        if return_discretized_gripper:
            returns.append(discretized_gripper)
        if return_offset_params:
            returns.append((angle, offset_comb))
        _timer.stop("11.pack_returns")

        _timer.report(prefix="[CUDA TIMER] ")
        return returns

    @classmethod
    def generate_ctt_grasp_old(cls, ctt_ptns:Tensor, volume:Tensor, approaching_angle_division:int = 5,
                                 MAX_GRIPPER_ROLL = np.pi/6,
                                 offset:Optional[list] = None,
                                 finger_width:float = 0.01, finger_height:float = 0.02,
                                 collision_threshold:float = 0.005,
                                 return_discretized_gripper=False,
                                 return_offset_params = False):
        """
        Args:
            ctt_ptns (Tensor): [BK, NUMBER, 2, 3]
            volumes (Tensor):  [BK, A, A, A, 1]

        Returns:

        """
        # finger_width = 0.01
        # depths = 0.04
        # 生成一个基准夹持器离散点，两竖一横，竖直方向8个，水平16个

        # 根据接触点坐标和接近角度变换：
        # 先根据抓宽，拉长变形，再变化到抓取位置
        # 采样dist
        offset = torch.from_numpy(np.array([0.000, 0.004, 0.008, 0.012, 0.016, 0.020])).to(ctt_ptns.device) if offset is None else torch.from_numpy(np.array(offset)).to(ctt_ptns.device)
        offset_num = offset.numel() ** 2
        device = ctt_ptns.device
        BK, NUMBER = ctt_ptns.shape[:2]

        ctt_ptns = ctt_ptns[..., None, None, :, :] # [BK, NUMBER, 1, 2, 3]
        ctt_ptns = ctt_ptns.tile(1, 1, approaching_angle_division, offset_num, 1, 1) # [BK, NUMBER, division, offset_num, 2, 3]

        ctt_ptns_dir = ctt_ptns[..., 1:2, :] - ctt_ptns[..., 0:1, :] # [BK, NUMBER, division, offset_num, 1, 3]
        ctt_ptns_dir = ctt_ptns_dir / torch.norm(ctt_ptns_dir, dim=-1, keepdim=True) # [BK, NUMBER, division, offset_num, 1, 3]
        ctt_ptns_dir = torch.concatenate([-ctt_ptns_dir, ctt_ptns_dir], dim=-2) # [BK, NUMBER, division, offset_num, 2, 3]
        offset_comb  = torch.stack(torch.meshgrid(offset, offset), dim=-1).reshape(-1, 2) # [offset_num, 2]
        ctt_ptns_offset = ctt_ptns_dir * offset_comb[None, None, None, :, :, None] # [BK, NUMBER, division, offset_num, 2, 3]
        ctt_ptns        += ctt_ptns_offset # [BK, NUMBER, division, offset_num, 2, 3]
        # TODO: check
        angle = torch.linspace(-MAX_GRIPPER_ROLL, MAX_GRIPPER_ROLL, approaching_angle_division, device=device) # [division]
        angle = angle[torch.argsort(torch.abs(angle), descending=False)] + np.pi/2 # [division] arrange the grippers with smaller approach angles in front

        approach_angle = angle[None, None, :, None] # [1, 1, division, 1]
        approach_angle = torch.broadcast_to(approach_angle, (*ctt_ptns.shape[:2], approaching_angle_division, offset_num)) # [BK, NUMBER, division, offset_num]

        ctt_grasp = build_contact_grasp_from_cttpoints(ctt_ptns, approach_angle=approach_angle) # [BK, NUMBER, division, offset_num, 11]
        ctt_grasp = torch.reshape(ctt_grasp, (BK, NUMBER, approaching_angle_division*offset_num, 11)) # [BK, NUMBER, division*offset_num, 11]
        # 添加Z偏置，不能太接近桌面
        ctt_grasp[..., 5][ctt_grasp[..., 5] < 0.000] = 0.000 # [BK, NUMBER, division*offset_num, 11]
        ctt_grasp[..., 8][ctt_grasp[..., 8] < 0.000] = 0.000 # [BK, NUMBER, division*offset_num, 11]

        discretized_gripper = gen_discretized_gripper(ctt_grasp, 4, 8, finger_width, finger_height, 0.04, append_center=True) # [BK, NUMBER, division*offset_num, PN, 3]
        PN = discretized_gripper.shape[-2]
        sdf             = LocalVolume.get_Volume_item(volume, "dist")   # [BK, A, A, A, 1]
        volume_coord    = LocalVolume.get_Volume_item(volume, "point")  # [BK, A, A, A, 3]

        # test_cttgg = torch.tensor([[1.0, 0.00, 0.04, 0.1, 0.1, 0.0, -0.1, 0.1, 0.1, np.pi/2, 0.0]])
        # test_dis   = gen_discretized_gripper(test_cttgg, 4, 8, finger_width, finger_height, 0.04, append_center=True)
        # test_g = convert_cttgg_to_gg(test_cttgg, WIDTH_REDUNDANT = 0.0)
        # test_g_obj = GraspGroup(test_g.cpu().numpy())
        # grippers = visualize_grasp_group_collision(test_g_obj)
        # disgripper_geo = visualize_points_by_sphere(test_dis.reshape(-1, 3), radius=collision_threshold + (finger_width/2)*1.5, return_geometry=True, resolution=10)
        # o3d.visualization.draw_geometries([*grippers, *disgripper_geo])
        # (finger_width/2)*1.5

        collision, empty, discretized_gripper_min_dist = cls.ctt_grasp_collision_detection(
            discretized_gripper, sdf, volume_coord, collision_threshold, finger_width) # [BK, NUMBER, division*offset_num, PN]
        # LocalVolume.visualize_sdf(sdf[0], volume_coord[0])
        ###
        # b = 7
        # ln = 8
        # sdfgeo = LocalVolume.visualize_sdf(sdf[b], volume_coord[b], return_geometry=True)
        # gripper_geo = visualize_points_by_sphere(discretized_gripper[b][(~collision[b]) & (~empty[b])].reshape(-1, 3), radius=finger_width/2, return_geometry=True, resolution=2)
        # o3d.visualization.draw_geometries([*sdfgeo, *gripper_geo])
        ###
        returns = [ctt_grasp, collision, empty, discretized_gripper_min_dist]
        if return_discretized_gripper:
            returns.append(discretized_gripper)
        if return_offset_params:
            returns.append((angle, offset_comb))
        return returns


        geo_valid_mask = (~collision) & (~empty) # [BK, NUMBER, division]

        if return_discretized_gripper:
            _comb = CombinedTensor(shape=(BK, NUMBER, approaching_angle_division), ctt_grasp = ctt_grasp, discretized_gripper=discretized_gripper)

            selected_comb, padding_mask = \
                batch_mask_slice(_comb.reshape((BK*NUMBER, approaching_angle_division)),
                                geo_valid_mask.reshape(BK*NUMBER, approaching_angle_division),
                                1) # [BK*NUMBER, 1], [BK*NUMBER, 1]
            selected_ctt_grasp = selected_comb.get_element("ctt_grasp").reshape(BK, NUMBER, 11) # [BK, NUMBER, 11]
            discretized_gripper = selected_comb.get_element("discretized_gripper").reshape(BK, NUMBER, PN, 3) # [BK, NUMBER, division, 4, 8, 3]
            valid_mask          = ~padding_mask.squeeze(1).reshape(BK, NUMBER) # [BK, NUMBER]

            return selected_ctt_grasp, valid_mask, discretized_gripper
        else:
            selected_ctt_grasp, padding_mask = \
                batch_mask_slice(ctt_grasp.reshape( BK*NUMBER, approaching_angle_division, 11, 1),
                                geo_valid_mask.reshape(BK*NUMBER, approaching_angle_division),
                                1) # [BK*NUMBER, 1, 11], [BK*NUMBER, 1]
            selected_ctt_grasp  = selected_ctt_grasp.squeeze(1).reshape(BK, NUMBER, 11) # [BK, NUMBER, 11]
            valid_mask          = ~padding_mask.squeeze(1).reshape(BK, NUMBER) # [BK, NUMBER]

            return selected_ctt_grasp, valid_mask

    # @classmethod
    # def ctt_points_2_grasp(cls, ctt_ptns:Tensor, pred_sdf:Tensor, volume_points:Tensor, contact_family_result_valid_mask:Tensor,
    #                        Ts_Cn_in_T:Optional[Tensor] = None, convert_to_gg:bool = True):
    #     """_summary_

    #     Args:
    #         ctt_ptns (Tensor): [BK, NUMBER, 2, 3]
    #         pred_sdf (Tensor): [BK, X, Y, Z, 1]
    #         volume_points (Tensor): [BK, X, Y, Z, 3]
    #         contact_family_result_valid_mask (Tensor): [BK, NUMBER]
    #         Ts_Cn_in_T (Optional[Tensor], optional): [B, 4, 4]. Defaults to None.
    #         convert_to_gg (bool, optional): Defaults to True.

    #     Returns:
    #         _type_: _description_
    #     """
    #     BK, NUMBER      = ctt_ptns.shape[:2]
    #     B = Ts_Cn_in_T.shape[0]
    #     K = BK // B
    #     volume = torch.concatenate([pred_sdf, volume_points], dim=-1) # [BK, X, Y, Z, 4]

    #     finger_width            = 0.01
    #     collision_threshold      = 0.00
    #     fingertip_ext_offset    = 0.005

    #     # 修改，对每个候选都计算碰撞，选择family内不碰撞且分数最高的
    #     # 除了接近角度候选，还要增加向外偏移候选，两侧从0, 0.002, 0.004, 0.006 共16种（具体数值可以根据统计调整，选择最有概率的几组）

    #     selected_ctt_grasp, valid_mask, discretized_gripper = cls.gen_ctt_grasp_in_volumes(
    #         ctt_ptns, volume, approaching_angle_division=13, MAX_GRIPPER_ROLL = np.pi/6,
    #         finger_width=finger_width, collision_threshold=collision_threshold, fingertip_ext_offset=fingertip_ext_offset,
    #         return_discretized_gripper=True) # [BK, NUMBER, 11], [BK, NUMBER]

    #     #
    #     # valid_mask[:] = True
    #     #
    #     valid_mask = valid_mask & contact_family_result_valid_mask.reshape(BK, -1)    # [BK, NUMBER]

    #     selected_ctt_grasp = torch.reshape(selected_ctt_grasp, (B, K, NUMBER, 11))
    #     valid_mask = torch.reshape(valid_mask, (B, K, NUMBER))
    #     selected_ctt_grasp = batch_mask_slice(selected_ctt_grasp, valid_mask, 32, return_list=True) # B * []

    #     results = []
    #     for i in range(B):
    #         ctt_g = selected_ctt_grasp[i] # [?, 11]
    #         if Ts_Cn_in_T is not None:
    #             ctt_g  = transform_contact_grasp(ctt_g, torch.inverse(Ts_Cn_in_T[i])) # [?, 11]
    #         if convert_to_gg:
    #             restored_grasp  = convert_cttgg_to_gg(ctt_g, fingertip_ext_offset*2 ) # [?, 17]

    #         results.append(restored_grasp)

    #     return results

class CFGLoss(nn.Module):
    def __init__(self, cfg:dict):
        super(CFGLoss, self).__init__()
        self.config = cfg
        self.cfdloss = CFDLoss(cfg)
        self.gpcloss = GPCLoss(cfg)
        self.csfloss = CSFLoss(cfg)

        self.train_gfp      = False
        self.train_csf      = True

    # def forward(self, pred_sdf:Tensor, tokens_output:Tensor, token_coord:Tensor, token_mask:Tensor,
    #                     tgt_volume:Tensor, tgt_augpcd:Tensor, tgt_local_visible_volume:Tensor):
    def forward(self, output:Run_model_output, target:Run_model_target):
        ### part 1
        loss1, watch1 = self.cfdloss(output["ctt_pairs"], output["raw_mask"], target["gt_ctt_map"], target["gt_mask"])

        ### part 2
        # loss2, watch2 = self.gpcloss(output["pred_sdf"], target["tgt_local_volume"], target["tgt_local_visible_volume"])
        loss2, watch2 = self.gpcloss(output["pred_sdf"], target["tgt_local_volume"])


        ### part 3 采样点沿线sdf值再计算一次损失，只计算tgt sdf < 0.2MAX_WIDTH的点的损失（离表面太远的忽略）
        # MAX_WIDTH = 0.10
        # tgt_line_dist   = target["tgt_line_dist"]
        # pred_sdf        = output["pred_sdf"] # [BK, X, Y, Z, 1]
        # pred_line_dist  = LocalVolume.grid_sample_from_Volume(
        #     LocalVolume.get_Volume_item(target["tgt_local_volume"], "point"),
        #     pred_sdf,
        #     output["ctt_lines_sample"]) # [BK, NUMBER, LSN, CLSN, 1]
        # tocalc_mask = (tgt_line_dist < 0.2 * MAX_WIDTH) & (tgt_line_dist > -0.2 * MAX_WIDTH)# [BK, NUMBER, LSN, CLSN]
        # line_dist_loss = F.mse_loss(pred_line_dist[tocalc_mask], tgt_line_dist[tocalc_mask], reduction="mean") # []

        # loss3, watch3 = self.csfloss(output["tokens_output"], output["token_coord"], output["token_valid_mask"],
        #                         target["tgt_line_score"], target["tgt_ctt_ptn_estimation"])
        # watch = {**watch1, **watch2, **watch3}

        # loss  = tuple(list(loss1) + list(loss2) + list([line_dist_loss * 1e3]))
        loss  = tuple(list(loss1) + list(loss2))
        watch = {**watch1, **watch2}

        # loss  = tuple(list(loss1) + list(loss2))

        return loss, watch

# endregion

# region: Dataset

def cfg_collate_fn(batch):
    """
    Args:
        batch: [B, 2]
            0: (raw_rgb, raw_depth, intr, Ts_Cn_in_T, ctt_maps)
            1: volume_data
    """
    rgb        = [x[0] for x in batch]
    depth       = torch.stack([x[1] for x in batch])
    intr        = torch.stack([x[2] for x in batch])
    Ts_Cn_in_T  = torch.stack([x[3] for x in batch])
    gt_mask     = torch.stack([x[4] for x in batch])
    ctt_map_list = []
    for x in batch:
        # ctt_map
        if x[5] is None:
            ctt_map_list.append(torch.zeros((*x[4].shape, 3), device=x[4].device, dtype=torch.float32))
        else:
            ctt_map_list.append(x[5].to(device=x[4].device, dtype=torch.float32))
    gt_ctt_map  = torch.stack(ctt_map_list) # [B, H, W, 3]
    tgt_aug_pcd         = [x[6] for x in batch]
    actually_visible    = [x[7] for x in batch]
    to_infer            = [x[8] for x in batch]
    T_augment_mat = torch.stack([x[-1] for x in batch])

    depth           = standardize_map_shape(depth,      "BCS", B = depth.shape[0],   C=1) # [1, 1, H, W]
    gt_ctt_map      = standardize_map_shape(gt_ctt_map, "BCS", B = gt_ctt_map.shape[0], S=depth.shape[-2:]) # [1, 3, H, W]
    gt_mask         = standardize_map_shape(gt_mask,    "BCS", B = gt_mask.shape[0],    C=1) # [1, 1, H, W]

    return rgb, depth, intr, Ts_Cn_in_T, gt_mask, gt_ctt_map, tgt_aug_pcd, actually_visible, to_infer, T_augment_mat

# endregion

# region: Launcher

def _run_model(launcher:Union["CFG_Trainer", "CFG_Predictor"], datas: list[torch.Tensor]):
    usr_input_mark = None
    if (has_gt := len(datas) == 10):
        rgb, depth, intr, Ts_Cn_in_T, gt_mask, gt_ctt_map, \
            tgt_aug_pcd, actually_visible, to_infer, T_augment_mat = datas
        raw_rgb:np.ndarray = rgb
        # 填充空洞
        depth           = depth.cuda()
        intr            = intr.cuda()
        Ts_Cn_in_T      = Ts_Cn_in_T.cuda()
        gt_mask         = gt_mask.cuda()
        gt_ctt_map      = gt_ctt_map.cuda()

        tgt_aug_pcd, actually_visible, to_infer, tgt_aug_pcd_length, T_augment_mat = gpc_datas_to_cuda([tgt_aug_pcd, actually_visible, to_infer, T_augment_mat])
        Ts_Cn_in_T = torch.matmul(T_augment_mat, Ts_Cn_in_T.float())
    elif len(datas) == 4:
        rgb, depth, intr, Ts_Cn_in_T = datas
    elif len(datas) == 5:
        rgb, depth, intr, Ts_Cn_in_T, usr_input_mark = datas

    if isinstance(rgb, Tensor):
        assert rgb.dim() == 4, "RGB input should be a 4D tensor [B, H, W, C]"
        raw_rgb = [x.cpu().numpy() for x in rgb] # [B, H, W, 3]
    # 填充空洞
    depth           = depth.cuda()
    intr            = intr.cuda()
    Ts_Cn_in_T      = Ts_Cn_in_T.cuda()

    # max_pcd_num = launcher.model.csf_net.max_pcd_num
    # voxel_size  = launcher.model.csf_net.voxel_size
    # volume_size = launcher.model.csf_net.volume_size
    # print("Prepare data time: ", time.time() - start)
    # tgt_lv_func      = lambda centers_3d: LocalVolume.sample_from_augpcd(
    #     centers_3d, tgt_aug_pcd, max_pcd_num, volume_size, voxel_size, tgt_aug_pcd_length)

    output_dict:Run_model_output = launcher.model(raw_rgb, depth, intr, Ts_Cn_in_T, usr_input_mark)

    # print("Model time: ", time.time() - start)

    ###
    # LocalVolume.visualize_volume(tgt_local_visible_volume[0], tgt_visible_lv.augpcd[0,0])
    # LocalVolume.visualize_volume(input_lv.volume[0,0], input_lv.augpcd[0,0])

    # visualize_contact_family(contact_family_result[contact_family_result_valid_mask])

    # x = visualize_points(input_aug_pcd[0,:,:3], colors=np.array([1.0, 0.0, 0.0]), return_geometry=True)
    # y = visualize_points(tgt_aug_pcd[0,:,:3], colors=np.array([0.0, 1.0, 0.0]), return_geometry=True)
    # o3d.visualization.draw_geometries([*x, *y])

    input_dict:Run_model_inputs = {
        "raw_rgb": raw_rgb,
        "depth": depth,
        "intr": intr,
        "Ts_Cn_in_T": Ts_Cn_in_T
    }

    if has_gt:
        input_dict["gt_mask"] = gt_mask
        input_dict["gt_ctt_map"] = gt_ctt_map
        input_dict["tgt_aug_pcd"] = tgt_aug_pcd
        input_dict["actually_visible"] = actually_visible
        input_dict["to_infer"] = to_infer
        input_dict["tgt_aug_pcd_length"] = tgt_aug_pcd_length

    return output_dict, input_dict

class CFG_LauncherConfig(TypedDict):
    subset_sampling_training_ratio: Optional[float] = None

    device:str      = "cuda"

    batch_size:int  = 8
    num_workers:int = 4
    shuffle_training:bool = True
    persistent_workers:bool = True
    empty_cache:bool = True

    start_epoch:int = 0
    train_flow:dict[int, TrainFlowKW] = {}
    distributed:bool = False

    # saving
    saving_period:int = 10
    dataset_path:dict[str, str] = {}
    augment:dict[str, Any] = {}

    collision_params:dict[Literal["finger_width",
                                  "finger_height",
                                  "collision_threshold",
                                  "fingertip_ext_offset",
                                  "score_threshold",
                                  "approaching_angle_division"], int|float] = {}

class CFG_Trainer(Trainer[CFGNet, CFGLoss, GPCDataset]):
    def __init__(self, model, loss_module:LossManager[CFGLoss], train_dataset:GPCDataset, val_dataset:GPCDataset,
                 config, log_dir:Optional[str] = None):
        super().__init__(model, train_dataset, val_dataset, loss_module, config, log_dir=log_dir)
        self.collate_fn = cfg_collate_fn

        # ablation config
        self.criterion.loss_module.config["sdf_weight_mode"] = self.config["ablation"]["sdf_weight_mode"]

    @property
    def train_gfp(self):
        return self.model.train_gfp

    @property
    def trans_csf(self):
        return self.model.train_csf

    @trans_csf.setter
    def trans_csf(self, value):
        self.model.train_csf = value
        self.criterion.loss_module.train_csf = value

    @train_gfp.setter
    def train_gfp(self, value):
        self.model.train_gfp = value
        self.criterion.loss_module.train_gfp = value

    def epoch_preparation(self, epoch):
        pass
        # print("set sdf_weight_mode:", epoch % 2)
        # self.criterion.loss_module.config["sdf_weight_mode"] = epoch % 2

    def backward(self, loss:Tensor):
        """a hook for backward propagation operation

        Args:
            loss (Tensor)
        """
        loss.backward()

        params_to_clip = []
        for layer in [self.model.csf_net]:
            params_to_clip.extend(layer.parameters())
        torch.nn.utils.clip_grad_norm_(params_to_clip, max_norm=1e-10)

        # for name, param in self.model.csf_net.named_parameters():
        #     if param.grad is not None:
        #         grad_norm = param.grad.data.norm(2).item()
        #         print(f"{name}: grad norm = {grad_norm:.6e}")
        #     else:
        #         print(f"{name}: grad is None")
        # torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.001)
        self.optimizer.step()

    def run_model(self, datas: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> Optional[Tensor]:
        def show_contact_family(b, input_aug_pcd, tgt_local_volume, volume_size):
            B = self.config["batch_size"]
            K = self.model.csf_net.config["volume_per_batch"]
            # pcd = transform_points(pcd, Ts_Cn_in_T[b]) # [N, 3]
            pcd_geo = visualize_points(pcd, colors=np.array([0, 0, 0.0], dtype=np.float32), return_geometry=True)
            tgt_pcd_geo = visualize_points(input_aug_pcd[b,:,:3].reshape(-1, 3), colors=None, return_geometry=True)

            bbox_3d_0 = tgt_local_volume[b, 0,0,0,1:4] # [K, 3]
            bbox_3d_1 = tgt_local_volume[b, -1,-1,-1,1:4]    # [BK, 3]
            bbox_3d_geos = visualize_3dbbox_frame(bbox_3d_0, bbox_3d_1-bbox_3d_0, return_geometry=True)

            geos = visualize_contact_family(contact_family_result.reshape(B, K, *contact_family_result.shape[1:])[b], return_geometry=True)
            o3d.visualization.draw_geometries([*pcd_geo, *tgt_pcd_geo, *bbox_3d_geos, *geos])

        _output_, _input_ = _run_model(self, datas)


        pred_sdf                                = _output_["pred_sdf"]
        token_coord                             = _output_["token_coord"]
        contact_family_result                   = _output_["contact_family_result"]
        volume_points                           = _output_["volume_points"]

        centers_3d = (volume_points[:, 0, 0, 0, :] + volume_points[:, -1, -1, -1, :]) / 2 # [BK, 3]
        centers_3d = torch.reshape(centers_3d, (-1, self.model.csf_net.config["volume_per_batch"], 3)) # [B, K, 3]

        _target_:Run_model_target = {}
        # stage 1 target
        _target_["gt_mask"]    = _input_["gt_mask"]
        _target_["gt_ctt_map"] = _input_["gt_ctt_map"]

        # stage 2 target
        tgt_aug_pcd         = _input_["tgt_aug_pcd"]
        actually_visible    = _input_["actually_visible"]
        to_infer            = _input_["to_infer"]
        to_infer[to_infer.isnan()] = 0.0
        tgt_aug_pcd_length  = _input_["tgt_aug_pcd_length"]

        start = time.time()
        tgt_local_volume, tgt_local_augpcd = self.model.gpc_net.tgt_pcd_to_volume(
            tgt_aug_pcd, actually_visible, to_infer, tgt_aug_pcd_length, centers_3d, return_tgt_local_augpcd=True) # [BK, X, Y, Z, 11], [BK, X, Y, Z, 11], [BK, N, 9]
        _target_["tgt_local_volume"] = tgt_local_volume
        # _target_["tgt_local_visible_volume"] = tgt_local_visible_volume
        # print("RUNMODEL Prepare data time: ", time.time() - start)
        # stage 3 target
        # TODO 计算每个抓取的真值分数与偏移量
        # BK = pred_sdf.shape[0]
        # K  = self.model.csf_net.config["volume_per_batch"]
        # B  = BK // K
        # CLSN = 32
        # LN     = token_coord.shape[1]
        # NUMBER = self.model.csf_net.config["contact_family_num_per_volume"]
        # LSN  = self.model.csf_net.LSN

        # # start_coord = token_coord[..., 0, :]  # [BK, LN, 3]
        # # end_coord   = token_coord[..., -1, :] # [BK, LN, 3]

        # ctt_lines_sample = _output_["ctt_lines_sample"] # [BK, NUMBER, LSN, CLSN, 3]
        # CLSN = ctt_lines_sample.shape[-2]

        # with torch.no_grad():
        #     tgt_sdf     = LocalVolume.get_Volume_item(tgt_local_volume, "dist") # [BK, X, Y, Z, 1]
        #     tgt_line_dist   = LocalVolume.grid_sample_from_Volume(LocalVolume.get_Volume_item(tgt_local_volume, "point"),
        #                                 tgt_sdf,
        #                                 ctt_lines_sample) # [BK, NUMBER, LSN, CLSN, 1]
            # line_coord  = torch.reshape(ctt_lines_sample, (BK, LN, CLSN, 3)) # [BK, LN, CLSN, 3]
            # tgt_line_dist   = torch.reshape(tgt_line_dist, (BK, LN, CLSN, 1))        # [BK, LN, CLSN, 1]

            # tgt_line_score, tgt_ctt_ptn_estimation =\
            #     LocalVolume.calculate_score_for_sampled_lines(
            #         tgt_local_augpcd, tgt_line_dist, line_coord, self.model.csf_net.voxel_size) # -> [BK, LN], [BK, LN, 2, 3]
        #
        # sample = visualize_points_by_sphere(ctt_lines_sample.reshape(-1, 3), radius=0.001, return_geometry=True)
        # tgt_pcd = visualize_points(tgt_local_augpcd[..., :3].reshape(-1, 3), return_geometry=True)
        # tgt_ctt = visualize_points_by_sphere(tgt_ctt_ptn_estimation[tgt_line_score>0].reshape(-1, 3), radius=0.005, colors=np.array([1.0, 0.0, 0.0]), return_geometry=True)
        # crs_ctt = visualize_points_by_sphere(token_coord[tgt_line_score>0].reshape(-1, 3), radius=0.004, colors=np.array([0.0, 1.0, 0.0]), return_geometry=True)
        # o3d.visualization.draw_geometries([*sample, *tgt_pcd, *tgt_ctt, *crs_ctt])

        # _target_["tgt_line_dist"]           = tgt_line_dist
        # _target_["tgt_line_score"]          = tgt_line_score
        # _target_["tgt_ctt_ptn_estimation"]  = tgt_ctt_ptn_estimation

        start = time.time()
        loss = self.criterion(_output_, _target_)
        # print("RUNMODEL Loss time: ", time.time() - start)
        return loss

class CFG_Predictor(Predictor[CFGNet, GPCDataset]):

    def __init__(self, model, config, dataset = None, log_dir=None):
        super().__init__(model, config, dataset, log_dir)
        assert self.dataset is None or isinstance(self.dataset, GPCDataset), "Dataset must be an instance of GPCDataset"
        self.collate_fn = cfg_collate_fn
        self.plot_mode = False

        self._visualize_grasp_in_scene = False


    def run_model(self, datas: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> Optional[Tensor]:
        _timer = _CudaSectionTimer(torch.device("cuda"), enabled=self.config.get("print_timing", False))
        _timer.start("Run model total")
        with torch.no_grad():
            _output_, _input_ = _run_model(self, datas)

        pred_sdf                                = _output_["pred_sdf"]
        token_coord                             = _output_["token_coord"]       # [BK, LN, MAX_STEP_NUM, 3]
        volume_points                           = _output_["volume_points"]
        contact_family_result                   = _output_["contact_family_result"]
        contact_family_result_valid_mask        = _output_["contact_family_result_valid_mask"]
        ctt_lines_sample                        = _output_["ctt_lines_sample"] # [BK, NUMBER, LSN, CLSN, 3]

        Ts_Cn_in_T                              = _input_["Ts_Cn_in_T"]
        # ctt_map = _output_["ctt_map"]
        # _output_["upsampled_mask"]
        # rgb     = _input_["raw_rgb"]
        # CttGraspNet.showContactMap_2d(ctt_map[0]*_output_["upsampled_mask"][0], rgb = rgb[0]/255)

        ### 计算目标值
        device = pred_sdf.device
        BK = pred_sdf.shape[0]
        K  = self.model.csf_net.config["volume_per_batch"]
        B  = BK // K
        CLSN = self.model.config.get("ctt_on_line_sample_num", 64)
        LN     = token_coord.shape[1]
        NUMBER  = self.model.csf_net.config["contact_family_num_per_volume"]
        LSN  = self.model.csf_net.LSN

        # tgt
        # tgt_sdf     = LocalVolume.get_Volume_item(tgt_local_volume, "dist") # [BK, X, Y, Z, 1]
        # line_dist = LocalVolume.grid_sample_from_Volume(LocalVolume.get_Volume_item(tgt_local_volume, "point"),
        #                             tgt_sdf,
        #                             ctt_lines_sample) # [BK, NUMBER, LSN, CLSN, 1]
        # line_coord = torch.reshape(ctt_lines_sample, (BK, LN, CLSN, 3)) # [BK, LN, CLSN, 3]
        # line_dist  = torch.reshape(line_dist, (BK, LN, CLSN, 1))        # [BK, LN, CLSN, 1]
        # line_scores, ctt_ptn_estimation =\
        #     LocalVolume.calculate_score_for_sampled_lines(
        #         tgt_local_augpcd, line_dist, line_coord, self.model.csf_net.voxel_size) # -> [BK, LN], [BK, LN, 2, 3]

        _timer.start("SDF to PCD")
        pred_sdf    = pred_sdf # [BK, X, Y, Z, 1]
        pred_grid   = (volume_points.reshape(*pred_sdf.shape[:-1], 3)) # [BK, X, Y, Z, 3]
        line_dist = LocalVolume.grid_sample_from_Volume(pred_grid,
                                    pred_sdf,
                                    ctt_lines_sample) # [BK, LN, CLSN, 1, 1]
        line_coord = torch.reshape(ctt_lines_sample, (BK, LN, CLSN, 3)) # [BK, LN, CLSN, 3]
        line_dist  = torch.reshape(line_dist, (BK, LN, CLSN, 1))        # [BK, LN, CLSN, 1]
        # line_scores, ctt_ptn_estimation =\
        #     LocalVolume.calculate_score_for_sampled_lines(
        #         tgt_local_augpcd, line_dist, line_coord, self.model.csf_net.voxel_size) # -> [BK, LN], [BK, LN, 2, 3]
        # pred_augpcd, _ = LocalVolume.sdf_to_pcd(pred_sdf, pred_grid, normal_kernel_size=5, sdf_threshold=0.003) # [BK, ?, 3] # 0.0016s
        # pred_augpcd, _, pred_normal_volume = LocalVolume.sdf_to_pcd_old(pred_sdf, pred_grid, normal_kernel_size=5, sdf_threshold=0.003, return_normal=True) # [BK, ?, 3] # 0.0016s
        pred_normal_volume = LocalVolume.sdf_to_normal(pred_sdf, normal_kernel_size=5) # [BK, X, Y, Z, 3]
        _timer.stop("SDF to PCD")

        _timer.start("Calculate line score")
        line_normal = LocalVolume.grid_sample_from_Volume(pred_grid,
                            pred_normal_volume,
                            ctt_lines_sample) # [BK, LN, CLSN, 1, 1]
        line_normal = torch.reshape(line_normal, (BK, LN, CLSN, 3))        # [BK, LN, CLSN, 3]
        # line_scores_old, ctt_ptn_estimation_old =\
        #     LocalVolume.calculate_score_for_sampled_lines(pred_augpcd, line_dist, line_coord, self.model.csf_net.voxel_size) # -> [BK, LN], [BK, LN, 2, 3]
        line_scores, ctt_ptn_estimation =\
            LocalVolume.calculate_score_for_sampled_lines_new(line_dist, line_coord, line_normal) # -> [BK, LN], [BK, LN, 2, 3]
        _timer.stop("Calculate line score")
        # 添加Z偏置，不能太接近桌面
        # ctt_ptn_estimation[..., 2][ctt_ptn_estimation[..., 2] < 0.006] = 0.006 # [BK, LN, 2, 3]

        _timer.start("Generate grasps")
        finger_width                = self.config["collision_params"]["finger_width"]
        finger_height               = self.config["collision_params"]["finger_height"]
        collision_threshold         = self.config["collision_params"]["collision_threshold"]
        fingertip_ext_offset        = self.config["collision_params"]["fingertip_ext_offset"]
        score_threshold             = self.config["collision_params"]["score_threshold"]
        approaching_angle_division  = self.config["collision_params"]["approaching_angle_division"]
        # 修改，对每个候选都计算碰撞，选择family内不碰撞且分数最高的
        # 除了接近角度候选，还要增加向外偏移候选，两侧从0, 0.002, 0.004, 0.006 共16种（具体数值可以根据统计调整，选择最有概率的几组）
        pred_local_volume = torch.concatenate([pred_sdf, volume_points], dim=-1) # [BK, X, Y, Z, 4]
        candi_ctt_grasp, collision, empty, discretized_gripper_dist, discretized_gripper, (angles, offset_comb) =\
            CFGNet.generate_ctt_grasp(
                ctt_ptn_estimation, pred_local_volume,
                approaching_angle_division=approaching_angle_division,
                MAX_GRIPPER_ROLL = self.config["max_approaching_roll"],
                offset = self.config["gripper_offset_candi"],
                finger_width=finger_width, finger_height=finger_height,
                collision_threshold=collision_threshold,
                return_discretized_gripper=True,
                return_offset_params=True,
                timer_enabled=self.config.get("print_timing", False)) # [BK, LN, division*offset_num], [BK, LN, division*offset_num], [BK, LN, division*offset_num], [BK, LN, division*offset_num]
        _timer.stop("Generate grasps")
        #
        # b = 0
        # x = discretized_gripper[b]
        # x = x[((~collision) & (~empty))[b]]
        # x = x.reshape(-1, 3)
        # _grippers = visualize_points_by_sphere(x, radius=0.005, colors=np.array([1.0, 0.0, 0.0]), return_geometry=True)
        # coord_sys = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.05, origin=[0, 0, 0])
        # sdf_geo = LocalVolume.visualize_sdf(pred_sdf[b, ...], volume_points[b, ...], return_geometry=True) # [BK, X, Y, Z, 1] -> [X, Y, Z, 1]
        # o3d.visualization.draw_geometries([*_grippers, coord_sys, *sdf_geo])
        #

        # geo_valid = (~collision) & (~empty) # [BK, LN, division*offset_num]
        # geo_valid = torch.reshape(geo_valid, (BK, NUMBER, LSN, -1)).any(-1) # [BK, NUMBER, LSN]
        # line_scores = torch.reshape(line_scores, (BK, NUMBER, LSN)) # [BK, NUMBER, LSN]
        # candi_ctt_grasp             = torch.reshape(candi_ctt_grasp, (BK, NUMBER, LSN, -1, 11)) # [BK, NUMBER, LSN, division*offset_num, 11]
        # discretized_gripper_dist    = torch.reshape(discretized_gripper_dist, (BK, NUMBER, LSN, -1)) # [BK, NUMBER, LSN, division*offset_num]
        # line_scores[~geo_valid] = 0.0

        # # 选择族内最高分数的抓取
        # best_in_family_ind = torch.argmax(line_scores, dim=-1) # [BK, NUMBER]
        # candi_ctt_grasp          = torch.gather(candi_ctt_grasp, 2, best_in_family_ind[..., None, None, None].repeat(1, 1, 1, candi_ctt_grasp.shape[-2], 11)).squeeze(2) # [BK, NUMBER, division*offset_num, 11]
        # discretized_gripper_dist = torch.gather(discretized_gripper_dist, 2, best_in_family_ind[..., None, None].repeat(1, 1, 1, candi_ctt_grasp.shape[-2])).squeeze(2) # [BK, NUMBER, division*offset_num]
        # candi_ctt_grasp[..., 0] = torch.gather(line_scores, 2, best_in_family_ind[..., None])

        # # 在最高分数的抓取中，选择到周围距离最远的抓取
        # most_safe_ind  = torch.argmax(discretized_gripper_dist, dim=-1) # [BK, NUMBER]
        # selected_ctt_grasp = torch.gather(candi_ctt_grasp, 2, most_safe_ind[..., None, None].repeat(1, 1, 1, 11)).squeeze(2) # [BK, NUMBER, 11]

        # valid_mask = get_attr_contact_grasp(selected_ctt_grasp, "scores") > score_threshold # [BK, NUMBER]
        # valid_mask = valid_mask & contact_family_result_valid_mask.reshape(BK, -1)    # [BK, NUMBER]

        # selected_ctt_grasp = torch.reshape(selected_ctt_grasp, (B, K, NUMBER, 11))
        # valid_mask = torch.reshape(valid_mask, (B, K, NUMBER))
        # selected_ctt_grasp = batch_mask_slice(selected_ctt_grasp, valid_mask, 50, return_list=True) # B * []

        ### 不优选，输出所有不碰撞且分数大于阈值的抓取
        _timer.start("Filter valid grasps")
        geo_valid = (~collision) & (~empty) # [BK, LN, division*offset_num]
        geo_valid = torch.reshape(geo_valid, (BK, NUMBER, LSN, -1)) # [BK, NUMBER, LSN, division*offset_num]
        line_scores = torch.reshape(line_scores, (BK, NUMBER, LSN)) # [BK, NUMBER, LSN]
        line_scores = line_scores.unsqueeze(-1).tile(1, 1, 1, candi_ctt_grasp.shape[-2]) # [BK, NUMBER, LSN, division*offset_num]
        candi_ctt_grasp             = torch.reshape(candi_ctt_grasp, (BK, NUMBER, LSN, -1, 11)) # [BK, NUMBER, LSN, division*offset_num, 11]

        line_scores[~geo_valid] = 0.0
        candi_ctt_grasp[..., 0] = line_scores
        valid_mask          = get_attr_contact_grasp(candi_ctt_grasp, "scores") > score_threshold # [BK, NUMBER, LSN, division*offset_num]
        candi_ctt_grasp     = torch.reshape(candi_ctt_grasp, (B, K, NUMBER, LSN, candi_ctt_grasp.shape[-2], 11)) # [B, K, NUMBER, LSN, division*offset_num, 11]
        valid_mask          = torch.reshape(valid_mask, (B, K, NUMBER, LSN, candi_ctt_grasp.shape[-2])) # [B, K, NUMBER, LSN, division*offset_num]
        selected_ctt_grasp  = batch_mask_slice(candi_ctt_grasp, valid_mask, 50, return_list=True) # B * []
        _timer.stop("Filter valid grasps")
        ###

        _timer.start("Restore grasps")
        results:list[np.ndarray] = []
        for i in range(B):
            ctt_g = selected_ctt_grasp[i] # [?, 11]
            ctt_g = ctt_g[~ctt_g.isnan().any(-1)] # [?, 11] # remove nan
            # if Ts_Cn_in_T is not None:
            #     ctt_g  = transform_contact_grasp(ctt_g, torch.inverse(Ts_Cn_in_T[i])) # [?, 11]
            # restored_grasp  = convert_cttgg_to_gg(ctt_g, WIDTH_REDUNDANT = 0.0) # [?, 17]

            restored_grasp  = convert_cttgg_to_gg(ctt_g, WIDTH_REDUNDANT = 0.0) # [?, 17]
            if Ts_Cn_in_T is not None and self.config["restore_to_Cam"]:
                restored_grasp  = transform_grasp(restored_grasp, torch.inverse(Ts_Cn_in_T[i])) # [?, 17]

            restored_grasp[..., 1] += self.config["WIDTH_ADD"]

            # sort by score
            sorted_indices = torch.argsort(restored_grasp[..., 0], dim=-1, descending=True)
            restored_grasp = restored_grasp[sorted_indices]

            # convert to numpy
            if isinstance(restored_grasp, Tensor):
                restored_grasp = restored_grasp.detach().cpu().numpy()

            # nms
            # start = time.time()
            # restored_grasp_gg = GraspGroup(restored_grasp)
            # restored_grasp_gg = restored_grasp_gg.nms()
            # restored_grasp_1 = restored_grasp_gg.grasp_group_array
            # print("NMS time: ", time.time() - start)

            restored_grasp_2 = grasp_nms_cpp.grasp_nms(restored_grasp)

            # print(restored_grasp_1.shape, restored_grasp_2.shape)
            # if restored_grasp_1.shape != restored_grasp_2.shape:
            #     print("Shape mismatch between grasp_nms and grasp_nms_cpp")
            #     print("restored_grasp_1 shape: ", restored_grasp_1.shape)
            #     print("restored_grasp_2 shape: ", restored_grasp_2.shape)
            # else:
            #     print("Shape match between grasp_nms and grasp_nms_cpp")
            #     if (restored_grasp_1 == restored_grasp_2).all():
            #         print("Grasps are identical between grasp_nms and grasp_nms_cpp")
            #     else:
            #         print("Grasps differ between grasp_nms and grasp_nms_cpp")

            results.append(restored_grasp_2)
        _timer.stop("Restore grasps")
        # results = CFGNetv2.ctt_points_2_grasp(line_scores, ctt_ptn_estimation, tgt_sdf, LocalVolume.get_Volume_item(tgt_local_volume, "point"),
        #                             contact_family_result_valid_mask, Ts_Cn_in_T)

        ### 为什么大量的ctt family找不到交点
        # bk = 0
        # n  = 9
        # ln = 0
        # line_dist_ = torch.reshape(line_dist, (BK, NUMBER, LSN, CLSN)) # [BK, NUMBER, LSN, CLSN]
        # line_coord_ = torch.reshape(line_coord, (BK, NUMBER, LSN, CLSN, 3)) # [BK, NUMBER, LSN, CLSN, 3]
        # local_geos = LocalVolume.visualize_sdf(tgt_sdf[bk], LocalVolume.get_Volume_item(tgt_local_volume, "point")[bk], return_geometry=True)
        # line_geos  = visualize_points_by_sphere(line_coord_[bk, n].reshape(-1, 3), radius=0.002, resolution=3, return_geometry=True)
        # o3d.visualization.draw_geometries([*local_geos, *line_geos])
        ###

        # line_scores = torch.reshape(line_scores, (BK, NUMBER, LSN)) # [BK, NUMBER, LSN]
        # ctt_ptn_estimation = torch.reshape(ctt_ptn_estimation, (BK, NUMBER, LSN, 2, 3)) # [BK, NUMBER, LSN, 2, 3]
        # torch.reshape(token_valid_mask, (BK, NUMBER, LSN,  -1)) # [BK, LN, 1]

        # best_ind = torch.argmax(line_scores, dim=-1) # [BK, NUMBER]
        # best_ctt_ptn_estimation = torch.gather(ctt_ptn_estimation, 2, best_ind[..., None, None, None].repeat(1, 1, 1, 2, 3)).squeeze(2) # [BK, NUMBER, 1, 2, 3]

        # results = CFGNetv2.ctt_points_2_grasp(best_ctt_ptn_estimation, tgt_sdf, LocalVolume.get_Volume_item(tgt_local_volume, "point"),
        #                             contact_family_result_valid_mask, Ts_Cn_in_T)

        ## visualization
        if self._visualize_grasp_in_scene:
            b = 0
            gg = results[b]
            if isinstance(gg, Tensor):
                gg = gg.detach().cpu().numpy()
            gg = GraspGroup(gg)

            grippers = visualize_grasp_group_collision(gg)
            # pcd_map = depth_to_pcd_map(depth, intr, 1)[b].permute(1, 2, 0).detach().cpu().numpy() # [H, W, 3]
            # pcd_geo = visualize_points(pcd_map.reshape(-1, 3), colors=None, return_geometry=True)

            bboxes   = visualize_3dbbox_frame(volume_points[:,0,0,0,:], volume_points[:,-1,-1,-1,:]-volume_points[:,0,0,0,:], return_geometry=True)
            for _bb in bboxes:
                if self.config["restore_to_Cam"]:
                    _bb.transform(torch.inverse(Ts_Cn_in_T[b]).detach().cpu().numpy())
            coord = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1, origin=[0, 0, 0])
            if "tgt_aug_pcd" in _input_:
                scene_pcd         = _input_["tgt_aug_pcd"][b, :, :3]
                # best_ctt_ptn_estimation_ = torch.reshape(best_ctt_ptn_estimation, (-1, 3))
                # best_ctt_ptn_estimation_ = transform_points(best_ctt_ptn_estimation_, torch.inverse(Ts_Cn_in_T[b]))
                # ptn = visualize_points_by_sphere(best_ctt_ptn_estimation_.detach().cpu().numpy(), radius=0.01, return_geometry=True)
                # o3d.io.write_point_cloud("pcd.ply", pcd[0])
                # mesh = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1, origin=[0, 0, 0])
                # for g in grippers:
                #     mesh += g
                # o3d.io.write_triangle_mesh("grippers.ply", mesh)

            else:
                scene_pcd = _output_["input_aug_pcd"][b, :, :3] # [BK, N, 3]

            if self.config["restore_to_Cam"]:
                scene_pcd_in_C   = transform_points(scene_pcd, torch.inverse(Ts_Cn_in_T[b]))
            else:
                scene_pcd_in_C   = scene_pcd
            pcd_geo          = visualize_points(scene_pcd_in_C.detach().cpu().numpy(), colors=None, return_geometry=True)

            # 可视化真值点云
            o3d.visualization.draw_geometries([*grippers, *pcd_geo, *bboxes, coord])

            # 可视化输入的点云
            # visualize_points(_output_["input_aug_pcd"][0, :, :3].detach().cpu().numpy(), colors = _output_["input_aug_pcd"][0, :, 6:9].detach().cpu().numpy())

            # sdf
            sdf_points = o3d.geometry.PointCloud()
            for bk, _sdf in enumerate(pred_sdf):
                _sdf_geo = LocalVolume.visualize_sdf(_sdf, volume_points[bk, ...], return_geometry=True)[0]
                if self.config["restore_to_Cam"]:
                    _sdf_geo.transform(torch.inverse(Ts_Cn_in_T[b]).detach().cpu().numpy())
                sdf_points += _sdf_geo
            o3d.visualization.draw_geometries([*grippers, sdf_points, *bboxes, coord])

        _timer.stop("Run model total")
        _timer.report()

        if not self.plot_mode:
            return results
        else:
            return (results, _output_, _input_)
        # # pred
        # pred_sdf    = pred_sdf
        # pred_line_dist = LocalVolume.grid_sample_from_Volume(LocalVolume.get_Volume_item(tgt_local_volume, "point"),
        #                             pred_sdf,
        #                             ctt_lines_sample) # [BK, NUMBER, LSN, CLSN, 1]
        # pred_line_dist = torch.reshape(pred_line_dist, (BK, LN, CLSN, 1)) # [BK, LN, CLSN, 1]
        # pred_augpcd, _ = LocalVolume.sdf_to_pcd(pred_sdf, LocalVolume.get_Volume_item(tgt_local_volume, "point"), normal_kernel_size=7) # [BK, ?, 3]

        # pred_line_scores, pred_ctt_ptn_estimation =\
        #     LocalVolume.calculate_score_for_sampled_lines(pred_augpcd, pred_line_dist, line_coord, self.model.csf_net.voxel_size) # -> [BK, LN], [BK, LN, 2, 3]

    def save_results(self, idx, results):
        if not self.plot_mode:
            restored_grasp: tuple[torch.Tensor] = results
            for i, grasp in zip(idx, restored_grasp):
                _sd = self.dataset
                dataset_i, sub_i = _sd.get_sub_dataset_idx(int(i))
                assert isinstance(_sd, GPCDataset), "Dataset must be an instance of GPCDataset"
                save_path = _sd.datasets[dataset_i].get_save_path(self.save_result_dir, int(sub_i))

                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                if isinstance(grasp, Tensor):
                    grasp = grasp.detach().cpu().numpy()
                np.save(save_path, grasp)
        else:
            restored_grasp, outputs, inputs = results
            if hasattr(self, "_user_input_grasps"):
                restored_grasp = [np.concatenate([x, self._user_input_grasps], axis=0) for x in restored_grasp]
            self._save_plot_mode(idx=idx, restored_grasp=restored_grasp, outputs=outputs, inputs=inputs)

    def _save_plot_mode(self, idx, restored_grasp, outputs, inputs):
        """
        Extracted visualization logic from save_results(plot_mode=True).

        Args:
            idx: batch indices (list/tensor)
            restored_grasp: per-sample grasp results (Tensor or numpy-like)
            outputs: model outputs dict (your Run_model_output)
            inputs: model inputs dict (your Run_model_inputs)

        Rule:
            If inputs["tgt_aug_pcd"] or inputs["to_infer"] is missing/None, skip the parts that depend on them.
        """
        import os
        import copy
        import numpy as np
        import torch
        from torch import Tensor
        import open3d as o3d
        import cv2
        import matplotlib.pyplot as plt

        def _write_video_from_frames(frame_paths, save_path, fps=10, codec="mp4v"):
            """
            frame_paths: list[str] in display order
            save_path: output video path (.mp4 recommended)
            fps: frames per second (100ms per frame => 10 fps)
            """
            frame_paths = [p for p in frame_paths if os.path.exists(p)]
            if len(frame_paths) == 0:
                raise RuntimeError(f"No frames found for video: {save_path}")

            # read first frame to get size
            first = cv2.imread(frame_paths[0], cv2.IMREAD_COLOR)
            if first is None:
                raise RuntimeError(f"Failed to read first frame: {frame_paths[0]}")
            H, W = first.shape[:2]

            os.makedirs(os.path.dirname(save_path), exist_ok=True)

            fourcc = cv2.VideoWriter_fourcc(*codec)
            vw = cv2.VideoWriter(save_path, fourcc, fps, (W, H), isColor=True)
            if not vw.isOpened():
                raise RuntimeError(f"Failed to open VideoWriter: {save_path}")

            for p in frame_paths:
                img = cv2.imread(p, cv2.IMREAD_COLOR)
                if img is None:
                    continue
                # ensure same size
                if img.shape[0] != H or img.shape[1] != W:
                    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
                vw.write(img)

            vw.release()
            return save_path

        def build_final_video(
            scene_inCam_path_list: list[str],
            scene_with_grasp_inCam_path_list: list[str],
            sdf_scene_inCam_path_list: list[str],
            sdf_scene_with_grasp_inCam_path_list: list[str],
            out_video_path: str,
            fps: int = 10,
            codec: str = "mp4v",
        ):

            def _read_bgr(p):
                img = cv2.imread(p, cv2.IMREAD_COLOR)
                if img is None:
                    raise FileNotFoundError(f"Failed to read frame: {p}")
                return img

            def _ensure_size(img, W, H):
                if img.shape[1] != W or img.shape[0] != H:
                    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
                return img

            def _blend_under(base_bgr: np.ndarray, layer_bgr: np.ndarray, transparency_0_255: float):
                """
                transparency_0_255:
                    0   => layer fully visible (opaque)
                    255 => layer invisible (fully transparent)
                """
                t = float(np.clip(transparency_0_255, 0.0, 255.0)) / 255.0
                a = 1.0 - t
                if a <= 0.0:
                    return base_bgr
                if a >= 1.0:
                    return layer_bgr
                out = (base_bgr.astype(np.float32) * (1.0 - a) +
                    layer_bgr.astype(np.float32) * a)
                return np.clip(out, 0, 255).astype(np.uint8)

            def _transparency_ramp(i, start_i, end_i, t_start, t_end):
                if i <= start_i:
                    return float(t_start)
                if i >= end_i:
                    return float(t_end)
                denom = max(1, (end_i - start_i))
                u = (i - start_i) / denom
                return float(t_start + (t_end - t_start) * u)

            # ---- sanitize ----
            scene_paths = [p for p in scene_inCam_path_list if os.path.exists(p)]
            scene_with_grasp_paths = [p for p in scene_with_grasp_inCam_path_list if os.path.exists(p)]
            sdf_paths = [p for p in sdf_scene_inCam_path_list if os.path.exists(p)]
            sdf_with_grasp_paths = [p for p in sdf_scene_with_grasp_inCam_path_list if os.path.exists(p)]

            if not scene_paths or not sdf_paths:
                raise RuntimeError("Missing essential frame lists.")

            # 对齐长度
            N = min(len(scene_paths),
                    len(scene_with_grasp_paths),
                    len(sdf_paths),
                    len(sdf_with_grasp_paths))

            first = _read_bgr(scene_paths[0])
            H, W = first.shape[:2]

            os.makedirs(os.path.dirname(out_video_path), exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*codec)
            vw = cv2.VideoWriter(out_video_path, fourcc, fps, (W, H), isColor=True)

            if not vw.isOpened():
                raise RuntimeError(f"Failed to open VideoWriter: {out_video_path}")

            # =========================
            # Stage 1
            # =========================
            for i in range(N):
                frame = _ensure_size(_read_bgr(scene_paths[i]), W, H)
                vw.write(frame)

            # =========================
            # Stage 2
            # =========================
            idx60 = int(np.floor(0.60 * (N - 1)))
            idx80 = int(np.floor(0.80 * (N - 1)))
            idx30 = int(np.floor(0.30 * (N - 1)))

            for i in range(N):
                A = _ensure_size(_read_bgr(sdf_paths[i]), W, H)
                B = _ensure_size(_read_bgr(scene_paths[i]), W, H)
                C = _ensure_size(_read_bgr(sdf_paths[i]), W, H)

                if i <= idx60:
                    tB = 0.0
                elif i <= idx80:
                    tB = _transparency_ramp(i, idx60, idx80, 0.0, 255.0)
                else:
                    tB = 255.0

                if i <= idx30:
                    tC = _transparency_ramp(i, 0, idx30, 255.0, 127.0)
                else:
                    tC = 127.0

                out = _blend_under(A, B, tB)
                out = _blend_under(out, C, tC)
                vw.write(out)

            # =========================
            # Stage 3
            # =========================
            idx20 = int(np.floor(0.20 * (N - 1)))
            for i in range(N):
                A = _ensure_size(_read_bgr(sdf_paths[i]), W, H)
                D = _ensure_size(_read_bgr(sdf_with_grasp_paths[i]), W, H)

                if i <= idx20:
                    tD = _transparency_ramp(i, 0, idx20, 255.0, 0.0)
                else:
                    tD = 0.0

                out = _blend_under(A, D, tD)
                vw.write(out)

            # =========================
            # Stage 4 (NEW)
            # =========================
            idx50 = int(np.floor(0.50 * (N - 1)))

            for i in range(N):
                A = _ensure_size(_read_bgr(sdf_with_grasp_paths[i]), W, H)
                B = _ensure_size(_read_bgr(scene_with_grasp_paths[i]), W, H)

                if i <= idx50:
                    # transparency 100 -> 0
                    tB = _transparency_ramp(i, 0, idx50, 255.0, 0.0)
                else:
                    tB = 0.0

                out = _blend_under(A, B, tB)
                vw.write(out)

            vw.release()
            return out_video_path
        
        def _get_opt(d, k, default=None):
            return d[k] if (isinstance(d, dict) and k in d) else default

        def setup_view_ctl(inTable: bool):
            view_ctl = self.Visualizer.get_view_control()
            if inTable:
                view_ctl.set_lookat(np.array([0.0, -0.15, 0.0]))
                view_ctl.set_front( np.array([0.0, 1.0, 1.732]))
                view_ctl.set_up(    np.array([0.0, -1.0, 1.0]))
                view_ctl.set_zoom(0.15)
            else:
                view_ctl.set_lookat(np.array([0.0, 0.0, 0.5]))
                view_ctl.set_front( np.array([0.0, 0.0, -1.0]))
                view_ctl.set_up(    np.array([0.0, -1.0, 1.0]))
                view_ctl.set_zoom(0.15)

        if not hasattr(self, "Visualizer"):
            self.Visualizer = o3d.visualization.Visualizer()
            self.Visualizer.create_window(visible=False, width=1280, height=720)

        _dict = outputs
        _inputs = inputs

        # Optional fields (may be missing or None)
        tgt_aug_pcd    = _get_opt(_inputs, "tgt_aug_pcd", None)
        tgt_visibility = _get_opt(_inputs, "to_infer", None)
        has_tgt_vis = (tgt_aug_pcd is not None) and (tgt_visibility is not None)

        B = len(idx)
        for b, i in enumerate(idx):
            i = int(i)
            if self.dataset is not None:
                ds_i, sub_i = self.dataset.get_sub_dataset_idx(i)
                DATASET = self.dataset.datasets[ds_i]

                if isinstance(DATASET, GPCDataset_Grasp1B):
                    sceneId, subset, annId = DATASET.cfd_dataset.get_data_keys(i)
                elif isinstance(DATASET, _Base_BOP):
                    sceneId, (subset, sceneName, annId) = DATASET.get_data_keys(i)
                else:
                    # keep behavior consistent with your original logic
                    raise NotImplementedError("Dataset not supported in plot_mode")
            else:
                DATASET = None
                sceneId, subset, annId = 0, "unknown_subset", i

            dir_ = os.path.join(
                "visualization",
                self._log_sub_dir,
                f"{str(sceneId).zfill(4)}_{subset}_{str(annId).zfill(4)}"
            )
            os.makedirs(dir_, exist_ok=True)

            # -------------------------
            # Save RGB
            # -------------------------
            raw_rgb_b_np = _inputs["raw_rgb"][b]
            rgb = standardize_map_shape(raw_rgb_b_np, "SC", S_ndim=2, C=3).astype(np.uint8)
            cv2.imwrite(os.path.join(dir_, "rgb.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

            # -------------------------
            # Save Depth
            # -------------------------
            depth_b = _inputs["depth"][b]
            depth = standardize_map_shape(depth_b, "S", S_ndim=2, C=1).cpu().numpy()
            depth[depth > 0.7] = 0.7
            if (depth == 0.0).all() is False:
                nz = depth[depth > 0.0]
                if nz.size > 0:
                    depth[depth == 0.0] = nz.min()

            plt.figure()
            plt.imshow(depth)
            plt.axis("off")
            plt.savefig(
                os.path.join(dir_, "depth.png"),
                bbox_inches="tight",
                pad_inches=0,
                transparent=True
            )
            plt.close()

            # -------------------------
            # Mask + Contact Map
            # -------------------------
            mask_results = _dict["upsampled_mask"][b]
            mask_results = standardize_map_shape(mask_results, "S", S_ndim=2, C=1).detach().cpu().numpy()

            mask_image = np.zeros_like(mask_results, dtype=np.uint8)
            mask_image[mask_results > 0.5] = 255
            cv2.imwrite(os.path.join(dir_, "mask_results.png"), mask_image)

            ctt_map = _dict["ctt_map"][b].cpu().numpy()
            ctt_map_mask = (mask_results[None, ...] > 0.5) * (ctt_map[0, ...] < 200)
            CttGraspNet.showContactMap_2d(
                ctt_map * ctt_map_mask,
                rgb=raw_rgb_b_np / 255,
                save_path=os.path.join(dir_, "contact_map.png"),
            )
            CttGraspNet.showContactMap_2d(
                ctt_map * ctt_map_mask,
                rgb=raw_rgb_b_np / 255,
                save_path=os.path.join(dir_, "contact_map.svg"),
            )

            # -------------------------
            # Load GT meshes (dataset truth)
            # -------------------------
            if DATASET is not None:
                mesh_list, obj_list = DATASET._load_objs(sceneId, load_mesh=True, return_obj_ids=True)
            else:
                mesh_list, obj_list = [], []
            # -------------------------
            # Visible/Invisible mesh split (ONLY if tgt_aug_pcd + to_infer are available)
            # -------------------------
            if has_tgt_vis:
                tgt_aug_pcd_ = tgt_aug_pcd[b, :, :3][tgt_visibility[b] == 1.0]  # [?, 3]

                for mesh, obj_idx in zip(mesh_list, obj_list):
                    mesh_vertices = np.asarray(mesh.vertices)
                    mesh_vertices = torch.tensor(mesh_vertices, device=tgt_aug_pcd_.device, dtype=tgt_aug_pcd_.dtype)

                    _ball_query_idx = ball_query(
                        mesh_vertices.unsqueeze(0),
                        tgt_aug_pcd_.unsqueeze(0),
                        K=1,
                        radius=0.005
                    ).idx
                    is_near = (_ball_query_idx[0, :, 0] != -1).cpu().numpy()

                    vertex_near_array = np.zeros(mesh_vertices.shape[0], dtype=bool)
                    vertex_near_array[is_near] = True

                    triangles = np.asarray(mesh.triangles)
                    visible_triangles = vertex_near_array[triangles].any(axis=1)

                    visible_mesh = o3d.geometry.TriangleMesh()
                    invisible_mesh = o3d.geometry.TriangleMesh()

                    visible_mesh.vertices = mesh.vertices
                    invisible_mesh.vertices = mesh.vertices

                    visible_mesh.triangles = o3d.utility.Vector3iVector(triangles[visible_triangles])
                    invisible_mesh.triangles = o3d.utility.Vector3iVector(triangles[~visible_triangles])

                    visible_mesh.vertex_colors = mesh.vertex_colors
                    invisible_mesh.vertex_colors = mesh.vertex_colors

                    visible_mesh.compute_vertex_normals()
                    invisible_mesh.compute_vertex_normals()

                    o3d.io.write_triangle_mesh(
                        os.path.join(dir_, f"obj{str(obj_idx).zfill(3)}_visible_mesh.stl"),
                        visible_mesh, write_vertex_normals=True
                    )
                    o3d.io.write_triangle_mesh(
                        os.path.join(dir_, f"obj{str(obj_idx).zfill(3)}_invisible_mesh.stl"),
                        invisible_mesh, write_vertex_normals=True
                    )

            # -------------------------
            # Table mesh (uses GT meshes)
            # -------------------------
            if mesh_list:
                _points = np.concatenate([np.array(x.vertices) for x in mesh_list], 0)
            else:
                _points = _dict["volume_points"].reshape(-1, 3).cpu().numpy()
            table_bound = np.zeros(6)
            table_bound[0:2] = _points[:, :2].min(0) - 0.01
            table_bound[3:5] = _points[:, :2].max(0) + 0.01
            plane_centers = (table_bound[:3] + table_bound[3:]) / 2
            plane_size = (table_bound[3:] - table_bound[:3])[:2]
            table = visualize_plane(plane_centers, np.array([0, 0, 1]), plane_size, angle=0.0, return_geometry=True)[0]
            table.compute_vertex_normals()
            o3d.io.write_triangle_mesh(os.path.join(dir_, "table.stl"), table, write_vertex_normals=True)

            # -------------------------
            # Visible-side mesh from depth+mask (does NOT depend on tgt_aug_pcd/to_infer)
            # -------------------------
            visible_side_mesh = depth_to_o3dmesh(
                _inputs["depth"][b].cpu().numpy(),
                _inputs["intr"][b].cpu().numpy(),
                1.0,
                cv2.cvtColor(raw_rgb_b_np.astype(np.uint8), cv2.COLOR_RGB2BGR),
                _dict["upsampled_mask"][b][0].cpu().numpy()
            )
            visible_side_mesh.transform(_inputs["Ts_Cn_in_T"][b].cpu().numpy())
            visible_side_mesh.compute_vertex_normals()
            o3d.io.write_triangle_mesh(os.path.join(dir_, "visible_side.stl"), visible_side_mesh, write_vertex_normals=True)

            # -------------------------
            # Potential contact family + bbox (model outputs)
            # -------------------------
            volume_points = _dict["volume_points"]
            contact_family_result = _dict["contact_family_result"]
            contact_family_result_valid_mask = _dict["contact_family_result_valid_mask"]

            volume_points = volume_points.reshape(B, -1, *volume_points.shape[1:5])[b]
            contact_family_result = contact_family_result.reshape(B, -1, *contact_family_result.shape[1:])[b]
            contact_family_result_valid_mask = contact_family_result_valid_mask.reshape(
                B, -1, *contact_family_result_valid_mask.shape[1:]
            )[b]

            contact_family = contact_family_result[contact_family_result_valid_mask]
            volume_start = volume_points[:, 0, 0, 0]
            volume_end = volume_points[:, -1, -1, -1]

            bbox_frame_geos = visualize_3dbbox_frame(volume_start, volume_end - volume_start, frame_radius=0.001, return_geometry=True)
            bbox_surface_geos = visualize_3dbbox_surface(volume_start, volume_end - volume_start, return_geometry=True)
            bbox_grid_geos = visualize_3dbbox_grid(volume_start, volume_end - volume_start, grid_num=15, grid_size=0.00025, return_geometry=True)
            contact_family_geos = visualize_contact_family(contact_family, return_geometry=True)

            o3d.io.write_triangle_mesh(os.path.join(dir_, "bbox_frame.stl"), merge_mesh(bbox_frame_geos), write_vertex_normals=True)
            o3d.io.write_triangle_mesh(os.path.join(dir_, "bbox_surface.stl"), merge_mesh(bbox_surface_geos), write_vertex_normals=True)
            o3d.io.write_triangle_mesh(os.path.join(dir_, "bbox_grid.stl"), merge_mesh(bbox_grid_geos), write_vertex_normals=True)
            o3d.io.write_triangle_mesh(os.path.join(dir_, "contact_family.stl"), merge_mesh(contact_family_geos), write_vertex_normals=True)

            # per-geo dump (same as your original)
            os.makedirs(os.path.join(dir_, "bbox_frame"), exist_ok=True)
            for _gi, geo in enumerate(bbox_frame_geos):
                o3d.io.write_triangle_mesh(os.path.join(dir_, "bbox_frame", f"bbox_frame_{_gi}.stl"), geo, write_vertex_normals=True)

            os.makedirs(os.path.join(dir_, "bbox_surface"), exist_ok=True)
            for _gi, geo in enumerate(bbox_surface_geos):
                o3d.io.write_triangle_mesh(os.path.join(dir_, "bbox_surface", f"bbox_surface_{_gi}.stl"), geo, write_vertex_normals=True)

            os.makedirs(os.path.join(dir_, "bbox_grid"), exist_ok=True)
            for _gi, geo in enumerate(bbox_grid_geos):
                o3d.io.write_triangle_mesh(os.path.join(dir_, "bbox_grid", f"bbox_grid_{_gi}.stl"), geo, write_vertex_normals=True)

            os.makedirs(os.path.join(dir_, "potential_contact_family"), exist_ok=True)
            for _gi, geo in enumerate(contact_family_geos):
                o3d.io.write_triangle_mesh(os.path.join(dir_, "potential_contact_family", f"potential_contact_family_{_gi}.stl"), geo, write_vertex_normals=True)

            # -------------------------
            # Contact family tokens -> spheres
            # -------------------------
            token_coord = _dict["token_coord"]
            token_coord = token_coord.reshape(B, -1, self.model.csf_net.LSN, 2, 3)[b]

            _ctt_geo_list = []
            for _gi in range(token_coord.shape[0]):
                _ctt = token_coord[_gi]
                _ctt = _ctt[~((_ctt == 0.0).all(-1))]
                if _ctt.numel() > 0:
                    _ctt_geo = visualize_points_by_sphere(_ctt, radius=0.002, return_geometry=True)
                    _ctt_geo_list.extend(_ctt_geo)

            os.makedirs(os.path.join(dir_, "contact_family"), exist_ok=True)
            for _gi, geo in enumerate(_ctt_geo_list):
                o3d.io.write_triangle_mesh(os.path.join(dir_, "contact_family", f"contact_family_{_gi}.stl"), geo, write_vertex_normals=True)

            # -------------------------
            # Camera mesh
            # -------------------------
            cam_mesh = o3d.io.read_triangle_mesh(os.path.join("visualization", "camera.stl"))
            cam_mesh.transform(_inputs["Ts_Cn_in_T"][b].cpu().numpy())
            cam_mesh.compute_vertex_normals()
            o3d.io.write_triangle_mesh(os.path.join(dir_, "camera.stl"), cam_mesh, write_vertex_normals=True)

            # -------------------------
            # Render scene + grasps (Open3D Visualizer)
            # -------------------------
            gg = restored_grasp[b]
            if isinstance(gg, Tensor):
                gg = gg.detach().cpu().numpy()
            gg = transform_grasp(gg, _inputs["Ts_Cn_in_T"][b].cpu().numpy())
            gg = GraspGroup(gg)
            grippers = gg.to_open3d_geometry_list()

            _rgb = standardize_map_shape(raw_rgb_b_np, "SC", S_ndim=2, C=3) / 255
            _depth = standardize_map_shape(_inputs["depth"][b], "S", S_ndim=2, C=1)
            pcd_map = depth_to_pcd_map(_depth, _inputs["intr"][b], 1.0)

            scene_pcd_in_C = pcd_map.reshape(-1, 3)
            scene_rgb = _rgb.reshape(-1, 3)
            scene_pcd_in_C = transform_points(scene_pcd_in_C, _inputs["Ts_Cn_in_T"][b])
            _above = scene_pcd_in_C[:, 2] > -0.005
            scene_pcd_in_C = scene_pcd_in_C[_above]
            scene_rgb = scene_rgb[_above.cpu()]
            pcd_geo = visualize_points(scene_pcd_in_C, colors=scene_rgb, return_geometry=True)

            for appendix, _T in zip(["InTable", "InCam"], [np.eye(4), _inputs["Ts_Cn_in_T"][b].inverse().cpu().numpy()]):
                self.Visualizer.clear_geometries()
                for g in pcd_geo:
                    g2 = copy.deepcopy(g)
                    g2.transform(_T)
                    self.Visualizer.add_geometry(g2)
                setup_view_ctl(inTable=(appendix=="InTable"))
                self.Visualizer.capture_screen_image(os.path.join(dir_, f"scene_{appendix}.png"), do_render=True)
                CAM_PARAM = self.Visualizer.get_view_control().convert_to_pinhole_camera_parameters()


                for g in grippers:
                    g2 = copy.deepcopy(g)
                    g2.transform(_T)
                    self.Visualizer.add_geometry(g2)
                self.Visualizer.get_view_control().convert_from_pinhole_camera_parameters(CAM_PARAM, allow_arbitrary=True)
                self.Visualizer.capture_screen_image(os.path.join(dir_, f"scene_with_grasp_{appendix}.png"), do_render=True)

                # pred sdf rendering (same as yours)
                pred_sdf = _dict["pred_sdf"]
                sdf_points = o3d.geometry.PointCloud()
                for k in range(pred_sdf.shape[0]):
                    sdf_points += (LocalVolume.visualize_sdf(pred_sdf[k], _dict["volume_points"][k], return_geometry=True)[0])

                z_normed = np.array(sdf_points.points)[:, 2]
                if z_normed.size > 0 and (z_normed.max() - z_normed.min()) > 1e-12:
                    z_normed = (z_normed - z_normed.min()) / (z_normed.max() - z_normed.min())
                else:
                    z_normed = np.zeros_like(z_normed)

                colors_rgb = plt.cm.viridis(z_normed)[:, :3]
                sdf_points.colors = o3d.utility.Vector3dVector(colors_rgb)
                _sdf_points_np = np.asarray(sdf_points.points)
                _sdf_points_center = (_sdf_points_np.max(0) + _sdf_points_np.min(0)) / 2
                if appendix == "InCam":
                    scene_inCam_path_list = []
                    scene_with_grasp_inCam_path_list = []
                    sdf_scene_inCam_path_list = []
                    sdf_scene_with_grasp_inCam_path_list = []
                    for i, angle in enumerate(np.linspace(0, 2*np.pi, num = 36, endpoint=False)):
                        _TR = o3d.geometry.get_rotation_matrix_from_axis_angle(np.array([0, 0, 1]) * angle)

                        self.Visualizer.clear_geometries()
                        for g in pcd_geo:
                            g2 = copy.deepcopy(g)
                            g2.rotate(_TR, center=_sdf_points_center)
                            g2.transform(_T)
                            self.Visualizer.add_geometry(g2)
                        # 每帧强制恢复
                        self.Visualizer.get_view_control().convert_from_pinhole_camera_parameters(CAM_PARAM, allow_arbitrary=True)
                        path = os.path.join(dir_, f"scene_{appendix}_{str(i).rjust(2, '0')}.png")
                        self.Visualizer.capture_screen_image(path, do_render=True)
                        scene_inCam_path_list.append(path)

                        for g in grippers:
                            g2 = copy.deepcopy(g)
                            g2.rotate(_TR, center=_sdf_points_center)
                            g2.transform(_T)
                            self.Visualizer.add_geometry(g2)
                        self.Visualizer.get_view_control().convert_from_pinhole_camera_parameters(CAM_PARAM, allow_arbitrary=True)
                        path = os.path.join(dir_, f"scene_with_grasp_{appendix}_{str(i).rjust(2, '0')}.png")
                        self.Visualizer.capture_screen_image(path, do_render=True)
                        scene_with_grasp_inCam_path_list.append(path)

                        _sdf_points = copy.deepcopy(sdf_points)
                        _sdf_points.rotate(_TR, center=_sdf_points_center)
                        _sdf_points.transform(_T)

                        self.Visualizer.clear_geometries()
                        self.Visualizer.add_geometry(_sdf_points)
                        self.Visualizer.get_view_control().convert_from_pinhole_camera_parameters(CAM_PARAM, allow_arbitrary=True)
                        path = os.path.join(dir_, f"sdf_scene_{appendix}_{str(i).rjust(2, '0')}.png")
                        self.Visualizer.capture_screen_image(path, do_render=True)
                        sdf_scene_inCam_path_list.append(path)


                        for g in grippers:
                            g2 = copy.deepcopy(g)
                            g2.rotate(_TR, center=_sdf_points_center)
                            g2.transform(_T)
                            self.Visualizer.add_geometry(g2)
                        self.Visualizer.get_view_control().convert_from_pinhole_camera_parameters(CAM_PARAM, allow_arbitrary=True)
                        path = os.path.join(dir_, f"sdf_scene_with_grasp_{appendix}_{str(i).rjust(2, '0')}.png")
                        self.Visualizer.capture_screen_image(path, do_render=True)
                        sdf_scene_with_grasp_inCam_path_list.append(path)
                    
                    # 100ms per frame => 10 fps
                    fps = 10

                    # Prefer mp4; if your environment can't play mp4v, switch to XVID and .avi
                    scene_video_path                = os.path.join(dir_, f"scene_{appendix}.mp4")
                    scene_with_grasp_video_path     = os.path.join(dir_, f"scene_with_grasp_{appendix}.mp4")
                    sdf_scene_video_path            = os.path.join(dir_, f"sdf_scene_{appendix}.mp4")
                    sdf_scene_with_grasp_video_path = os.path.join(dir_, f"sdf_scene_with_grasp_{appendix}.mp4")

                    _write_video_from_frames(scene_inCam_path_list, scene_video_path, fps=fps, codec="mp4v")
                    _write_video_from_frames(scene_with_grasp_inCam_path_list, scene_with_grasp_video_path, fps=fps, codec="mp4v")
                    _write_video_from_frames(sdf_scene_inCam_path_list, sdf_scene_video_path, fps=fps, codec="mp4v")
                    _write_video_from_frames(sdf_scene_with_grasp_inCam_path_list, sdf_scene_with_grasp_video_path, fps=fps, codec="mp4v")

                    final_video = build_final_video(
                        scene_inCam_path_list=scene_inCam_path_list,
                        scene_with_grasp_inCam_path_list=scene_with_grasp_inCam_path_list,
                        sdf_scene_inCam_path_list=sdf_scene_inCam_path_list,
                        sdf_scene_with_grasp_inCam_path_list = sdf_scene_with_grasp_inCam_path_list,
                        out_video_path=os.path.join(dir_, f"final_{appendix}.mp4"),
                        fps=10,
                        codec="mp4v",
                    )
                    print("Saved:", final_video)
                # GT mesh rendering
                self.Visualizer.clear_geometries()
                for g in mesh_list:
                    g2 = copy.deepcopy(g)
                    g2.transform(_T)
                    self.Visualizer.add_geometry(g2)
                self.Visualizer.get_view_control().convert_from_pinhole_camera_parameters(CAM_PARAM, allow_arbitrary=True)
                self.Visualizer.capture_screen_image(os.path.join(dir_, f"scene_gt_{appendix}.png"), do_render=True)

                for g in grippers:
                    g2 = copy.deepcopy(g)
                    g2.transform(_T)
                    self.Visualizer.add_geometry(g2)
                self.Visualizer.get_view_control().convert_from_pinhole_camera_parameters(CAM_PARAM, allow_arbitrary=True)
                self.Visualizer.capture_screen_image(os.path.join(dir_, f"scene_gt_with_grasp_{appendix}.png"), do_render=True)


# endregion

# 1、处理ycb\lmo 先在每一组的第一帧定义一个桌面坐标系，求T_Cn_in_T，然后求出物体在桌面坐标系下的位姿，
# 之后的每一帧都利用物体在相机下的位姿和桌面坐标系下的位姿求出T_Cn_in_T
# 在求出T_Cn_in_T之后，求出dss作为真值。
# 2、处理测试数据集的输入，所有的tgt都以None传入
# 3、测试数据集的准确率要如何检测？
