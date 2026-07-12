import numpy as np

import os
import open3d as o3d
import time
import cv2
import pickle
from tqdm import tqdm
import copy
from typing import Iterable, Optional, Union, Literal, Generic, TypeVar, TypedDict
from pytorch3d.ops import ball_query
from matplotlib import pyplot as plt
import torch

# import .utils
try:
    from utils import filling_numpy, filling_torch, project_numpy, project_torch, CombinedTensor, depth_to_pcd_map,\
    batch_mask_slice, depth_to_pcd_map, visualize_points
    from contact_grasp import ContactGraspGroup, ContactGrasp, CttGraspNet, get_attr_contact_grasp, get_attr_grasp_group, set_attr_contact_grasp,\
        GRASP_HEIGHT, MAX_GRIPPER_ROLL, GraspGroup,\
        build_contact_grasp_from_cttpoints, dexnet_params_to_matrix, transform_contact_grasp, transform_points, convert_cttgg_to_gg
        
    from typedef import ConfigDict

except ImportError:
    from models.utils import filling_numpy, filling_torch, project_numpy, project_torch, CombinedTensor, depth_to_pcd_map,\
    batch_mask_slice, depth_to_pcd_map, visualize_points
    from models.contact_grasp import ContactGraspGroup, ContactGrasp, CttGraspNet, get_attr_contact_grasp, get_attr_grasp_group, set_attr_contact_grasp,\
        GRASP_HEIGHT, MAX_GRIPPER_ROLL, GraspGroup,\
        build_contact_grasp_from_cttpoints, dexnet_params_to_matrix, transform_contact_grasp, transform_points, convert_cttgg_to_gg
    from models.typedef import ConfigDict

class CollisionDetectionCfg(TypedDict):
    collision_thresh:int
    empty_thresh:int
    depth_base:float
    finger_width:float

strict_collision_detection_cfg:CollisionDetectionCfg = {
    "collision_thresh": 5,
    "empty_thresh": 20,
    "depth_base": 0.02,
    "finger_width": 0.02
}

common_collision_detection_cfg:CollisionDetectionCfg = {
    "collision_thresh": 10,
    "empty_thresh": 10,
    "depth_base": 0.02,
    "finger_width": 0.01
}

def transform_points_to_grasp_coordinate_system(points:torch.Tensor, ctt_grasp_group:torch.Tensor):
    """_summary_

    Args:
        points (torch.Tensor): [..., K, 3]
        ctt_grasp_group (ContactGraspGroup):  [..., 11]

    Returns:
        _type_: _description_
    """
    ctt_points = get_attr_contact_grasp(ctt_grasp_group, 'contact_points') # [..., 2, 3]
    centers    = torch.mean(ctt_points, dim=-2) # [..., 3]
    binormals  = ctt_points[..., 1, :] - ctt_points[..., 0, :] # [..., 3]
    # approach_angles = torch.zeros(ctt_points.shape[:-2], device=ctt_grasp_group.device) + torch.pi/2
    approach_angles = get_attr_contact_grasp(ctt_grasp_group, "approach_angles") # [...]
    Rs         = dexnet_params_to_matrix(binormals, approach_angles) # [[..., 3, 3] Grasp in Table Coordinate System

    Ts = torch.eye(4, device=ctt_grasp_group.device).reshape(([*[1 for _ in range(len(ctt_points.shape) - 2)], 4, 4])).repeat(*ctt_points.shape[:-2], 1, 1) # [..., 4, 4] 
    Ts[..., :3, :3] = Rs
    Ts[..., :3, 3]  = centers # [...,, 4, 4] Grasp in Table Coordinate System
    Ts = Ts.inverse() # [..., 4, 4] Table in Grasp Coordinate System
    points_in_G   = transform_points(points, Ts) # [..., K, 3] in Grasp Coordinate System
    return points_in_G, Ts

def collision_detection_cttgrasp(ctt_grasp_group: torch.Tensor, local_points_in_G:torch.Tensor, 
                        division = 5, MAX_GRIPPER_ROLL = np.pi/6, collision_cfg:CollisionDetectionCfg = strict_collision_detection_cfg):
    """_summary_

    Args:
        contact_grasp (ContactGraspGroup):  [..., 11]
        local_points (torch.Tensor):        points in grasp coordinate system, corresponding to ctt_grasp_group [..., K, 3]
        division (int, optional): _description_. Defaults to 5.
        MAX_GRIPPER_ROLL (_type_, optional): _description_. Defaults to np.pi/6.
        collision_thresh (int, optional): _description_. Defaults to 10.
        empty_thresh (int, optional): _description_. Defaults to 10.
        depth_base (float, optional): _description_. Defaults to 0.02.
        finger_width (float, optional): _description_. Defaults to 0.01.

    Returns:
        collision_mask (torch.Tensor): [..., division] / [...] if division == 1
        empty_mask (torch.Tensor): [..., division] / [...] if division == 1
    """
    
    # TODO: 可视化，检查碰撞计算结果。
    def show(idx:int):
        """_summary_

        Args:
            cttgrasp (torch.Tensor): [11]
            points (torch.Tensor): [K, 3]

        Returns:
            _type_: _description_
        """
        cttgrasp = ctt_grasp_group[idx]
        points = local_points_in_G[idx]
        cm = collision_mask[idx]
        approach_angles = get_attr_contact_grasp(cttgrasp, "approach_angles") # []
        cttgrasp = cttgrasp.unsqueeze(0).tile(division, 1) # [division, 11]
        set_attr_contact_grasp(cttgrasp, "approach_angles", torch.linspace(-MAX_GRIPPER_ROLL, MAX_GRIPPER_ROLL, division, device=cttgrasp.device) + approach_angles)
        grippers = ContactGraspGroup(cttgrasp.cpu().numpy()).to_open3d_geometry_list()
        for g, c in zip(grippers, cm):
            if c:
                g.paint_uniform_color([1, 0, 0])
            else:
                g.paint_uniform_color([0, 1, 0])

        geos = visualize_points(points, return_geometry=True)
        geos.extend(grippers)
        o3d.visualization.draw_geometries(geos)

    # region: preparing. transform grasps and points to grasp coordinate system
    contact_points = get_attr_contact_grasp(ctt_grasp_group, "contact_points") # [..., 2, 3]
    widths = torch.norm(contact_points[..., 1, :] - contact_points[..., 0, :], dim=-1, keepdim=True) # [..., 1]
    depths = get_attr_contact_grasp(ctt_grasp_group, "depths", keepdim=True)  # [..., 1]
    depths[:] = 0.03
    collision_thresh = collision_cfg["collision_thresh"]
    empty_thresh = collision_cfg["empty_thresh"]
    depth_base = collision_cfg["depth_base"]
    finger_width = collision_cfg["finger_width"]
    # endregion

    _r = (depths + depth_base) # [..., 1]
    _R = _r + finger_width
    local_points_r = torch.norm(local_points_in_G[..., (0,2)], dim=-1) # [..., K]
    mask2 = local_points_r < _r # [..., K]
    mask3 = local_points_in_G[..., 1] > - (widths/2 + finger_width)  # y-axis finger width (left boundary) [..., K]
    mask4 = local_points_in_G[..., 1] < - widths/2                   # y-axis left finger [..., K]
    mask5 = local_points_in_G[..., 1] < (widths/2 + finger_width)    # y-axis right boundary [..., K]
    mask6 = local_points_in_G[..., 1] > widths/2                     # y-axis right finger [..., K]
    mask7 = torch.logical_and(local_points_r > _r, local_points_r < _R) # x-axis bottom [..., K]
    if division == 1:
        mask1 = torch.logical_and(torch.abs(local_points_in_G[..., 2]/local_points_in_G[..., 0]) < np.tan(MAX_GRIPPER_ROLL),
                                local_points_in_G[..., 0]<0)# [..., K]
        left_mask   = (mask1 & mask2 & mask3 & mask4)      # 在左手指内 [..., K]
        right_mask  = (mask1 & mask2 & mask5 & mask6)      # 在右手指内
        bottom_mask = (mask1 & mask3 & mask5 & mask7)      # 在底部内
        inner_space  = (mask1 & mask2 &(~mask4) & (~mask6)) # 在闭合区域内
        collision_mask = torch.any((left_mask | right_mask | bottom_mask), axis=-1)     # [...]
        empty_mask     = (torch.sum(inner_space, axis=-1) < empty_thresh)                # [...]
        return collision_mask, empty_mask
    else:
        _angle:torch.Tensor = torch.atan2(local_points_in_G[..., 2], local_points_in_G[..., 0]) # [..., K]
        _angle_thresh = torch.linspace(-MAX_GRIPPER_ROLL, MAX_GRIPPER_ROLL, division+1, device=local_points_in_G.device) # [division+1]
        angle_thresh_lower = _angle_thresh[:-1].reshape(*[1 for _ in range(len(local_points_in_G.shape)-1)], -1)
        angle_thresh_upper = _angle_thresh[1:].reshape(*[1 for _ in range(len(local_points_in_G.shape)-1)], -1)

        mask1 = (_angle.unsqueeze(-1) > angle_thresh_lower) & (_angle.unsqueeze(-1) < angle_thresh_upper) # [..., K, division]

        left_mask   = (mask2 & mask3 & mask4)      # 在左手指内 [..., K]
        right_mask  = (mask2 & mask5 & mask6)      # 在右手指内
        bottom_mask = (mask3 & mask5 & mask7)      # 在底部内
        collision_space:torch.Tensor = left_mask | right_mask | bottom_mask # [..., K]
        inner_space:torch.Tensor     = (mask2 &(~mask4) & (~mask6)) # [..., K] 在闭合区域内
        collision_mask  = torch.sum(mask1 & collision_space.unsqueeze(-1), dim=-2) > collision_thresh/division # [..., division]
        empty_mask      = torch.sum(mask1 & inner_space.unsqueeze(-1), dim=-2)     <= empty_thresh/division # [..., division]

        return collision_mask, empty_mask

def scene_collision_detection_cttgrasp(cttgn:CttGraspNet, ctt_grasp_group_in_T: torch.Tensor, sceneId:int, BatchSize:int,
                                    division = 5, MAX_GRIPPER_ROLL = np.pi/6, collision_cfg:CollisionDetectionCfg = None):
    """
    ctt_grasp_group_in_T: [N, 11] in Camera Coordinate System
    """
    if collision_cfg is None:
        collision_cfg = strict_collision_detection_cfg

    device  = ctt_grasp_group_in_T.device
    dtype   = ctt_grasp_group_in_T.dtype
    N       = ctt_grasp_group_in_T.shape[0]
    
    # scene point cloud in Table Coordinate System
    scene_models_in_T = cttgn.loadSceneModel(sceneId, align=True)
    scene_in_T:torch.Tensor   = torch.concatenate([torch.tensor(np.array(x.points), device=device, dtype=dtype) for x in scene_models_in_T]) # [?, 3]
    scene_in_T = scene_in_T[scene_in_T[:, 2] > 0]           # [SN, 3] exclude points below the table
    # add table points
    xmax, xmin, ymax, ymin = scene_in_T[:, 0].max(), scene_in_T[:, 0].min(), scene_in_T[:, 1].max(), scene_in_T[:, 1].min()
    zmax, zmin = 0, -0.03
    table_points = torch.rand((scene_in_T.shape[0]//2, 3), device=device) * torch.tensor([xmax-xmin, ymax-ymin, zmax-zmin], device=device) + torch.tensor([xmin, ymin, zmin], device=device) # [SN//5, 3]
    scene_in_T = torch.cat([scene_in_T, table_points], dim=0) # [SN+SN//5, 3]
    # ramdomly sample points
    scene_in_T = scene_in_T[torch.randperm(scene_in_T.shape[0])][:1280*720*2] # [1280*720, 3]
    
    ctt_points_in_T = get_attr_contact_grasp(ctt_grasp_group_in_T, "contact_points")
    centers_in_T    = torch.mean(ctt_points_in_T, dim=-2) # [N, 3]
    collision_mask = []
    empty_mask     = []

    # Iterate over the dataset, the ctt_grasp_group_in_T is divided into several batches to reduce memory usage
    for idx in range(0, N, BatchSize):
        end_idx = min(idx+BatchSize, N)
        _ctt_grasp_group_in_T   = ctt_grasp_group_in_T[idx:end_idx] # [BatchSize, 11]
        _centers_in_T           = centers_in_T[idx:end_idx] # [BatchSize, 11]
        visualize_points
        get_attr_contact_grasp
        _, _, nn = ball_query(_centers_in_T[None, :], scene_in_T[None, :],  K = 2048, radius=0.08) # [1, BatchSize, 1024, 3]
        nn_in_G, _Ts = transform_points_to_grasp_coordinate_system(nn.squeeze(0), _ctt_grasp_group_in_T) # [BatchSize, 1024, 3]
        _ctt_grasp_group_in_G = transform_contact_grasp(_ctt_grasp_group_in_T, _Ts) # [BatchSize, 11]
        _collision_mask, _empty_mask = collision_detection_cttgrasp(_ctt_grasp_group_in_G, nn_in_G, division, MAX_GRIPPER_ROLL, collision_cfg)
        _collision_mask[(_ctt_grasp_group_in_T[..., 5] < 0.003) | (_ctt_grasp_group_in_T[..., 8] < 0.003)] = True
        collision_mask.append(_collision_mask) # [BatchSize, division]
        empty_mask.append(_empty_mask)
    collision_mask = torch.cat(collision_mask, dim=0) # [N, division]
    empty_mask     = torch.cat(empty_mask, dim=0)     # [N, division]
    torch.cuda.empty_cache()

    return collision_mask, empty_mask
    

def _cttmap2grasp(  cfg:ConfigDict,
                    denormalized_ctt_map:torch.Tensor, 
                    T_in_Cn:torch.Tensor, 
                    scene_points_maps:torch.Tensor,
                    intrs:torch.Tensor,
                    _indices:Optional[torch.Tensor] = None,
                    _vis = False):
    """
    Args:
        ctt_map (torch.Tensor):             [B, 3, H, W]
        T_in_Cn (torch.Tensor):             [B, 4, 4]
        scene_points_maps (torch.Tensor):   [B, 3, H, W]
        intrs (torch.Tensor):               [B, 3, 3]
    """  
    def estimate_normals_batch(local_points, centers):
        # locals: [B, N, K, 3]
        # centers: [B, N, 3]
        
        # Step 1: 将邻域点平移，使其相对于中心点的坐标
        shifted_neighbors = local_points - centers[:, :, None, :]  # 结果形状为 [B, N, K, 3]
        
        # Step 2: 计算协方差矩阵
        # (shifted_neighbors.transpose(-1, -2) @ shifted_neighbors) 计算每个点的协方差矩阵
        covariance_matrix = torch.einsum('bnki,bnkj->bnij', shifted_neighbors, shifted_neighbors) / shifted_neighbors.shape[2]  # [B, N, 3, 3]
        
        # Step 3: 计算特征值和特征向量
        eigvals, eigvecs = torch.linalg.eigh(covariance_matrix)  # eigvecs: [B, N, 3, 3]
        
        # 最小特征值对应的特征向量是法向量
        normals = eigvecs[:, :, :, 0]  # [B, N, 3]
        
        return normals

    def estimate_antipode_w_normal(ctt_points, nomals, CameraCenter, antipode_3d_direction):
        """
        ctt_points: [..., 3]
        nomals: [..., 3]
        CameraCenter: [..., 3]
        antipode_3d_direction: [..., 3]
        """
        # Normalize vectors
        nomals = nomals / torch.norm(nomals, dim=-1, keepdim=True)
        antipode_3d_direction = antipode_3d_direction / torch.norm(antipode_3d_direction, dim=-1, keepdim=True)

        a2, b2, c2 = antipode_3d_direction[..., 0], antipode_3d_direction[..., 1], antipode_3d_direction[..., 2]
        _P1P2 = CameraCenter - ctt_points
        x, y, z = _P1P2[..., 0], _P1P2[..., 1], _P1P2[..., 2]
        d = np.cos(torch.pi/2 - MAX_GRIPPER_ROLL) 

        ### Calculate delta, A, B
        delta = d * ((a2*z - c2*x)**2 + (b2*z - c2*y)**2 - ((a2*y - b2*x)**2 + (a2*z - c2*x)**2 + (b2*z - c2*y)**2) * d**2).sqrt()
        A = - c2*z + (a2*x + b2*y + c2*z) * d**2
        B = (- c2**2 + (a2**2 + b2**2 + c2**2) * d**2)
        t1 = -(delta + A) / B
        t2 = -( - delta + A) / B

        ### Compute t_max and t_min
        t_max = (0.01 - CameraCenter[..., 2]) / c2 
        t_min = torch.min(torch.stack([t1, t2]), dim=0).values

        ### Compute t_best
        cross_d1_d2 = torch.cross(nomals, antipode_3d_direction, dim=-1)
        parallel_mask = torch.norm(cross_d1_d2, dim=-1) < 1e-6
        P1P2 = ctt_points - CameraCenter
        A, B, C = torch.ones_like(t_min), torch.sum(nomals * antipode_3d_direction, dim=-1), torch.ones_like(t_min)
        D = torch.sum(nomals * P1P2, dim=-1)
        E = torch.sum(antipode_3d_direction * P1P2, dim=-1)

        denominator = A * C - B * B
        t_best = (A * E - B * D) / denominator
        t_best[parallel_mask] = 0
        t_best[denominator < 1e-6] = 0

        ### Handle invalid estimations
        estimation_valid_mask = t_min < t_max 
        t_best = torch.where(t_best < t_min, t_min, t_best)
        t_best = torch.where(t_best > t_max, t_max, t_best)

        return CameraCenter + t_best.unsqueeze(-1) * antipode_3d_direction, estimation_valid_mask

    def estimate_antipode_wo_normal(ctt_points, CameraCenter, antipode_3d_direction):
        """
        ctt_points: [..., 3]
        nomals: [..., 3]
        CameraCenter: [..., 3]
        antipode_3d_direction: [..., 3]
        """
        # Normalize vectors
        antipode_3d_direction = antipode_3d_direction / torch.norm(antipode_3d_direction, dim=-1, keepdim=True)

        a2, b2, c2 = antipode_3d_direction[..., 0], antipode_3d_direction[..., 1], antipode_3d_direction[..., 2]
        t:torch.Tensor = (ctt_points[..., 2] - CameraCenter[..., 2]) / c2 # [...]
        estimation_valid_mask = torch.ones_like(t, dtype=torch.bool)

        return CameraCenter + t.unsqueeze(-1) * antipode_3d_direction, estimation_valid_mask

        _P1P2 = CameraCenter - ctt_points
        x, y, z = _P1P2[..., 0], _P1P2[..., 1], _P1P2[..., 2]
        d = np.cos(torch.pi/2 - MAX_GRIPPER_ROLL) 

        ### Calculate delta, A, B
        delta = d * ((a2*z - c2*x)**2 + (b2*z - c2*y)**2 - ((a2*y - b2*x)**2 + (a2*z - c2*x)**2 + (b2*z - c2*y)**2) * d**2).sqrt()
        A = - c2*z + (a2*x + b2*y + c2*z) * d**2
        B = (- c2**2 + (a2**2 + b2**2 + c2**2) * d**2)
        t1 = -(delta + A) / B
        t2 = -( - delta + A) / B

        ### Compute t_max and t_min
        t_max = (0.01 - CameraCenter[..., 2]) / c2 
        t_min = torch.min(torch.stack([t1, t2]), dim=0).values

        ### Compute t_best
        cross_d1_d2 = torch.cross(nomals, antipode_3d_direction, dim=-1)
        parallel_mask = torch.norm(cross_d1_d2, dim=-1) < 1e-6
        P1P2 = ctt_points - CameraCenter
        A, B, C = torch.ones_like(t_min), torch.sum(nomals * antipode_3d_direction, dim=-1), torch.ones_like(t_min)
        D = torch.sum(nomals * P1P2, dim=-1)
        E = torch.sum(antipode_3d_direction * P1P2, dim=-1)

        denominator = A * C - B * B
        t_best = (A * E - B * D) / denominator
        t_best[parallel_mask] = 0
        t_best[denominator < 1e-6] = 0

        ### Handle invalid estimations
        estimation_valid_mask = t_min < t_max 
        t_best = torch.where(t_best < t_min, t_min, t_best)
        t_best = torch.where(t_best > t_max, t_max, t_best)

        return CameraCenter + t_best.unsqueeze(-1) * antipode_3d_direction, estimation_valid_mask

    def _ICS2CCS(x:torch.Tensor, y:torch.Tensor, intr:torch.Tensor, z:Optional[torch.Tensor]=None):
        """
        x (torch.Tensor):       [..., N]
        y (torch.Tensor):       [..., N]
        intr (torch.Tensor):    [..., 3, 3]
        z (torch.Tensor):       [..., N]
        """
        if z is None:
            z = torch.ones_like(x, dtype=torch.float32)
        x_3d = (x - intr[..., 0, 2].unsqueeze(-1)) * z / intr[..., 0, 0].unsqueeze(-1) # [..., N]
        y_3d = (y - intr[..., 1, 2].unsqueeze(-1)) * z / intr[..., 1, 1].unsqueeze(-1) # [..., N]
        z_3d = z
        return torch.stack([x_3d, y_3d, z_3d], dim=-1) # [..., N, 3]

    def _CCS2TCS(points_CCS, T_in_Cn):
        """
        points_CCS (torch.Tensor): [..., N, 3]
        T_in_Cn (torch.Tensor):    [..., 4, 4]
        """
        # return torch.matmul(points_CCS, T_in_Cn[:3, :3].T) + T_in_Cn[:3, 3]
        # return torch.einsum('...ij,...j->...i', T_in_Cn[..., :3, :3], points_CCS) + T_in_Cn[..., :3, 3]

        # 获取旋转矩阵 R 和平移向量 t
        R:torch.Tensor = T_in_Cn[..., :3, :3]    # 旋转部分，形状为 [..., 3, 3]
        t:torch.Tensor = T_in_Cn[..., :3, 3]     # 平移部分，形状为 [..., 3]
        
        # 进行旋转变换并添加平移
        points_TCS = torch.matmul(points_CCS, R.transpose(-1, -2)) + t.unsqueeze(-2)
        return points_TCS

    score_thresh    = cfg["ctt_conf_thres"]
    nms_thresh      = cfg["nms_thresh"]
    ctt_map = denormalized_ctt_map
    DEVICE          = ctt_map.device
    SAMPLE_NUM      = cfg["2d_grasp_sample_num"]
    T_in_Cn         = T_in_Cn.to(DEVICE)

    # Get width, angle, score
    B, _, H, W = ctt_map.shape
    ctt_map = denormalized_ctt_map
    # widths, angles, scores, valid = ctt_map[:, 0, ...], ctt_map[:, 1, ...], ctt_map[:, 2, ...], ctt_map[:, 3, ...] # [B, H, W] * 4
    # scores[valid < 0.5] = 0
    # scores = scores / scores.max() # [B, H, W]

    widths, angles, scores = ctt_map[:, 0, ...], ctt_map[:, 1, ...], ctt_map[:, 2, ...] # [B, H, W], [B, H, W], [B, 4, H, W]
    
    if _indices is None or _indices.shape[0] != B:
        # init_indices
        y_indices, x_indices = torch.meshgrid(torch.arange(H, dtype=torch.int64), torch.arange(W, dtype=torch.int64)) # [H, W], [H, W]
        y_indices, x_indices = y_indices.to(DEVICE), x_indices.to(DEVICE)
        b_indices = torch.arange(B, dtype=torch.int64).unsqueeze(-1).unsqueeze(-1).repeat(1, H, W).to(DEVICE) # [B, H, W]
        y_indices = y_indices.unsqueeze(0).repeat(B, 1, 1) # [B, H, W]
        x_indices = x_indices.unsqueeze(0).repeat(B, 1, 1) # [B, H, W]
        _indices = torch.stack([b_indices, y_indices, x_indices], dim=-1) # [B, 3, H, W]

    valid_mask:torch.Tensor = (torch.any(scene_points_maps != 0, dim=1)) & (scores > cfg["ctt_conf_thres"]) # [B, H, W]

    if nms_thresh > 0 and nms_thresh < 1 and cfg["nms_mode"] == "nms_rotated" or cfg["nms_mode"] == "nms":
        valid_mask = valid_mask.float()
        if cfg["nms_mode"] == "nms_rotated":
            ### nms for 2d box
            from mmcv.ops import nms_rotated
            for b in range(B):
                valid_indices = torch.nonzero(valid_mask[b], as_tuple=True) # [N, 2]
                if len(valid_indices) == 0:
                    continue
                valid_mask_b = torch.zeros(valid_mask.shape[-2:], dtype=torch.float, device=DEVICE)
                x_start = x_indices[b][valid_indices] # [N]
                y_start = y_indices[b][valid_indices] # [N]
                widths_array = widths[b][valid_indices] # [N]
                angles_array = angles[b][valid_indices]
                scores_array = scores[b][valid_indices]
                x_ctr = x_start + widths_array * torch.cos(angles_array) # [N]
                y_ctr = y_start + widths_array * torch.sin(angles_array) # [N]
                dets = torch.stack([x_ctr, y_ctr, widths_array, torch.ones_like(widths_array, device=DEVICE) * 10, angles_array], dim=-1) # [N, 5]
                _, m_indices = nms_rotated(dets, scores_array, nms_thresh,) # [N]
                # restrict the m_indices to have the same number of elements as m_indices
                valid_mask_b[(valid_indices[0][m_indices], valid_indices[1][m_indices])] = scores_array[m_indices]
                valid_mask[b] = valid_mask_b
            # CameraCenter and points
            _sliced_indices, _ = batch_mask_slice(_indices, valid_mask, SAMPLE_NUM, padding_mode='resample', select_mode='seq') # [B, SAMPLE_NUM, 3]
        elif cfg["nms_mode"] == "nms":
            from torchvision.ops import nms
            for b in range(B):
                valid_indices = torch.nonzero(valid_mask[b], as_tuple=True) # [N, 2]
                if len(valid_indices) == 0:
                    continue
                valid_mask_b = torch.zeros(valid_mask.shape[-2:], dtype=torch.float, device=DEVICE)
                scores_array = scores[b][valid_indices] # [N]
                bbox_sizes = 8 * scores_array + 1
                x_start = x_indices[b][valid_indices] - bbox_sizes  # [N]
                y_start = y_indices[b][valid_indices] - bbox_sizes # [N]
                bboxes = torch.stack([x_start, y_start, x_start + bbox_sizes*2, y_start + bbox_sizes*2], dim=-1).float() # [N, 4]
                m_indices = nms(bboxes, scores_array, nms_thresh)
                valid_mask_b[(valid_indices[0][m_indices], valid_indices[1][m_indices])] = scores_array[m_indices]
                valid_mask[b] = valid_mask_b
            # CameraCenter and points
            _sliced_indices, _ = batch_mask_slice(_indices, valid_mask, SAMPLE_NUM, padding_mode='resample', select_mode='seq') # [B, SAMPLE_NUM, 3]
    else:
        # random sample, improving the efficiency
        _sliced_indices, _ = batch_mask_slice(_indices, valid_mask, SAMPLE_NUM, padding_mode='resample', select_mode='random') # [B, SAMPLE_NUM, 3]

    ###
    # for b in range(B):
    #     img = torch.zeros((H, W), dtype=torch.float32, device=DEVICE)
    #     img[_sliced_indices[b, :, 1], _sliced_indices[b, :, 2]] = 1
    #     plt.subplot(1, 2, 1)
    #     plt.imshow(img.cpu().detach().numpy())
    #     plt.subplot(1, 2, 2)
    #     plt.imshow(valid_mask[b].cpu().detach().numpy())
    #     plt.show()
    ###

    widths = widths[_sliced_indices[..., 0], _sliced_indices[..., 1], _sliced_indices[..., 2]] # [B, SAMPLE_NUM]
    angles = angles[_sliced_indices[..., 0], _sliced_indices[..., 1], _sliced_indices[..., 2]] # [B, SAMPLE_NUM]
    scores = scores[_sliced_indices[..., 0], _sliced_indices[..., 1], _sliced_indices[..., 2]] # [B, SAMPLE_NUM]
    # valid_depths = depth_maps[_sliced_indices[:,0], _sliced_indices[:,1], _sliced_indices[:,2]]         # [B, SAMPLE_NUM]
    x_indices = _sliced_indices[..., 2] # [B, SAMPLE_NUM]
    y_indices = _sliced_indices[..., 1]

    antipode_3d = _ICS2CCS(x_indices + widths * torch.cos(angles), 
                        y_indices + widths * torch.sin(angles), intr=intrs) # [B, SAMPLE_NUM, 3]
    antipode_3d = _CCS2TCS(antipode_3d, T_in_Cn) # [B, SAMPLE_NUM, 3]
    # valid_points = _ICS2CCS(x_indices, y_indices, intrs, valid_depths) # [B, SAMPLE_NUM, 3]
    valid_points = scene_points_maps[_sliced_indices[..., 0], :, _sliced_indices[..., 1], _sliced_indices[..., 2]] # [B, SAMPLE_NUM, 3]
    valid_points = _CCS2TCS(valid_points, T_in_Cn) # [B, SAMPLE_NUM, 3]
    CameraCenter = _CCS2TCS(torch.tensor([[[0.0, 0, 0]]], device=DEVICE).repeat(B, SAMPLE_NUM, 1), T_in_Cn) # [B, SAMPLE_NUM, 3]
    antipode_3d_direction = antipode_3d - CameraCenter    

    scene_points_maps = torch.permute(scene_points_maps, [0, 2, 3, 1]).reshape(B, -1, 3) # [B, H*W, 3]
    scene_points_maps = _CCS2TCS(scene_points_maps, T_in_Cn) # [B, H*W, 3]
    if cfg["estimat_with_normal"]:
        _, _, ctt_locals = ball_query(valid_points, scene_points_maps, K=30, radius=0.01) # [B, SAMPLE_NUM, 30, 3]
        normals = estimate_normals_batch(ctt_locals, valid_points) # [B, SAMPLE_NUM, 3]
        closest_point, estimation_valid_mask = estimate_antipode_w_normal(valid_points, normals, 
                                                            CameraCenter, antipode_3d_direction) # [B, SAMPLE_NUM, 3], [B, SAMPLE_NUM]
    else:
        closest_point, estimation_valid_mask = estimate_antipode_wo_normal(valid_points, CameraCenter, antipode_3d_direction) # [B, SAMPLE_NUM, 3], [B, SAMPLE_NUM]        

    contact_points  = torch.cat([valid_points, closest_point], dim=-1) # [B, SAMPLE_NUM, 6]
    ctt_grasp_group = build_contact_grasp_from_cttpoints(contact_points, scores, np.pi/2) # [B, SAMPLE_NUM, 11] in Table

    if _vis:
        for i in range(B):
            points = scene_points_maps[i]
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(points.cpu().detach().numpy())

            coord_sys = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3)

            ctt_grasp_group_obj = ContactGraspGroup(ctt_grasp_group[i].cpu().detach().numpy()[np.linspace(0, SAMPLE_NUM, 20, endpoint=False, dtype=np.int64)])
            grippers = ctt_grasp_group_obj.to_open3d_geometry_list()

            o3d.visualization.draw_geometries([pcd, coord_sys, *grippers])

    return ctt_grasp_group, estimation_valid_mask, _sliced_indices # [B, SAMPLE_NUM, 11], [B, SAMPLE_NUM], [B, SAMPLE_NUM, 3] ctt_grasp_group is in Table Coord System

def _extract_locals(cfg:ConfigDict, 
                    ctt_grasp_group:torch.Tensor, 
                    scene:torch.Tensor, 
                    ctt_map_features:torch.Tensor,
                    _vis = False):
    """
    
    Args:
        ctt_grasp_group (torch.Tensor): [B, SAMPLE_NUM, 11] in Table
        scene (torch.Tensor): [B, H, W, 3] in Table
        ctt_map_features (torch.Tensor): [B, H, W, ?] width, angle, score
    """
    # def _collision_detection(local_points, division = 5, collision_thresh = 10, empty_thresh = 10):
    #     nonlocal widths, depths, depth_base, finger_width
    #     _r = (depths + depth_base) # [B, SAMPLE_NUM, 1]
    #     _R = _r + finger_width
    #     local_points_r = torch.norm(local_points[..., (0,2)], dim=-1) # [B, SAMPLE_NUM, K]
    #     mask2 = local_points_r < _r # [B, SAMPLE_NUM, K]
    #     mask3 = local_points[..., 1] > - (widths/2 + finger_width)          # y-axis finger width (left boundary) [B, SAMPLE_NUM, K]
    #     mask4 = local_points[..., 1] < - widths/2                           # y-axis left finger [B, SAMPLE_NUM, K]
    #     mask5 = local_points[..., 1] < (widths/2 + finger_width)            # y-axis right boundary [B, SAMPLE_NUM, K]
    #     mask6 = local_points[..., 1] > widths/2                             # y-axis right finger [B, SAMPLE_NUM, K]
    #     mask7 = torch.logical_and(local_points_r > _r, local_points_r < _R) # x-axis bottom [B, SAMPLE_NUM, K]
    #     if division == 1:
    #         mask1 = torch.logical_and(torch.abs(local_points[..., 2]/local_points[..., 0]) < np.tan(MAX_GRIPPER_ROLL),
    #                                 local_points[..., 0]<0)# [B, SAMPLE_NUM, K]
    #         left_mask   = (mask1 & mask2 & mask3 & mask4)      # 在左手指内 [B, SAMPLE_NUM, K]
    #         right_mask  = (mask1 & mask2 & mask5 & mask6)      # 在右手指内
    #         bottom_mask = (mask1 & mask3 & mask5 & mask7)      # 在底部内
    #         inner_space  = (mask1 & mask2 &(~mask4) & (~mask6)) # 在闭合区域内
    #         collision_mask = torch.any((left_mask | right_mask | bottom_mask), axis=-1)     # [B, SAMPLE_NUM]
    #         empty_mask     = (torch.sum(inner_space, axis=-1) < empty_thresh)                # [B, SAMPLE_NUM]
    #         return collision_mask, empty_mask
    #     else:
    #         _angle = local_points[..., 2]/local_points[..., 0]
    #         _angle_thresh = torch.linspace(-np.tan(MAX_GRIPPER_ROLL), np.tan(MAX_GRIPPER_ROLL), division+1, device=local_points.device)
    #         angle_thresh_lower = _angle_thresh[:-1].reshape(1, 1, 1, -1)
    #         angle_thresh_upper = _angle_thresh[1:].reshape(1, 1, 1, -1)

    #         mask1 = torch.logical_and(
    #             (_angle.unsqueeze(-1) > angle_thresh_lower) & (_angle.unsqueeze(-1) < angle_thresh_upper),
    #             local_points[..., 0].unsqueeze(-1) < 0) # [B, SAMPLE_NUM, K, division]

    #         left_mask   = (mask2 & mask3 & mask4)      # 在左手指内 [B, SAMPLE_NUM, K]
    #         right_mask  = (mask2 & mask5 & mask6)      # 在右手指内
    #         bottom_mask = (mask3 & mask5 & mask7)      # 在底部内
    #         collision_space:torch.Tensor = left_mask | right_mask | bottom_mask # [B, SAMPLE_NUM, K]
    #         inner_space:torch.Tensor     = (mask2 &(~mask4) & (~mask6)) # [B, SAMPLE_NUM, K] 在闭合区域内
    #         collision_mask  = torch.sum(mask1 & collision_space.unsqueeze(-1), dim=-2) > collision_thresh/division # [B, SAMPLE_NUM, division]
    #         empty_mask      = torch.sum(mask1 & inner_space.unsqueeze(-1), dim=-2)     < empty_thresh/division # [B, SAMPLE_NUM, division]

    #         return collision_mask, empty_mask

    radius = cfg["ball_query_radius"]
    depth_base = 0.02
    finger_width = 0.01

    # # parse ctt_grasp_group
    B, SAMPLE_NUM = ctt_grasp_group.shape[0:2]
    scores     = get_attr_contact_grasp(ctt_grasp_group, 'scores') # [B, SAMPLE_NUM]
    ctt_points = get_attr_contact_grasp(ctt_grasp_group, 'contact_points') # [B, SAMPLE_NUM, 2, 3]
    # depths     = get_attr_contact_grasp(ctt_grasp_group, 'depths', keepdim=True)    # [B, SAMPLE_NUM, 1]
    # binormals  = ctt_points[..., 1, :] - ctt_points[..., 0, :] # [B, SAMPLE_NUM, 3]
    # widths     = torch.norm(binormals, dim=-1, keepdim=True)  # [B, SAMPLE_NUM, 1]
    centers    = torch.mean(ctt_points, dim=-2) # [B, SAMPLE_NUM, 3]
    # # approach_angles = get_attr_contact_grasp(ctt_grasp_group, 'approach_angles') # [B, SAMPLE_NUM] 
    # approach_angles = torch.zeros((B, SAMPLE_NUM), device=ctt_grasp_group.device) + torch.pi/2
    # Rs         = dexnet_params_to_matrix(binormals, approach_angles) # [B, SAMPLE_NUM, 3, 3] Grasp in Table Coordinate System

    # # process scene and ctt_map_features
    scene   = torch.reshape(scene, (B, -1, 3)) # [B, H*W, 3]
    feature = torch.reshape(ctt_map_features, (B, ctt_map_features.shape[-2]*ctt_map_features.shape[-3], ctt_map_features.shape[-1])) # [B, H*W, ?]

    # # random sort scene
    _sort_idx = torch.randperm(scene.shape[1])
    scene   = scene[:, _sort_idx]   # [B, H*W, 3]
    feature = feature[:, _sort_idx] # [B, H*W, ?]
    dists, idx, local_points =\
            ball_query(centers, scene, K = cfg["ball_query_num"], radius = radius, return_nn=True) # [B, SAMPLE_NUM, K], [B, SAMPLE_NUM, K], [B, SAMPLE_NUM, K, 3]
    feature_queried = feature[torch.arange(B).unsqueeze(-1).unsqueeze(-1), idx] # [B, SAMPLE_NUM, K, ?]

    # Ts = torch.eye(4, device=ctt_grasp_group.device).unsqueeze(0).repeat(B, SAMPLE_NUM, 1, 1) # [B, SAMPLE_NUM, 4, 4] 
    # Ts[:, :, :3, :3] = Rs
    # Ts[:, :, :3, 3]  = centers # [B, SAMPLE_NUM, 4, 4] Grasp in Table Coordinate System
    # Ts = torch.inverse(Ts) # [B, SAMPLE_NUM, 4, 4] Table in Grasp Coordinate System 
    # local_points   = transform_points(local_points, Ts) # [B, SAMPLE_NUM, K, 3] in Grasp Coordinate System
    # ctt_points_inG = transform_points(ctt_points, Ts) # [B, SAMPLE_NUM, 2, 3] in Grasp Coordinate System

    local_points, Ts = transform_points_to_grasp_coordinate_system(local_points, ctt_grasp_group)
    ctt_points_inG = transform_points(ctt_points, Ts) # [B, SAMPLE_NUM, 2, 3] in Grasp Coordinate System
    estimation = torch.concatenate([ctt_points_inG.reshape(B, SAMPLE_NUM, -1), scores.unsqueeze(-1)], dim=-1) # [B, SAMPLE_NUM, 7] in Grasp Coordinate System
    ### collision detection
    # collision_mask, empty_mask = _collision_detection(ctt_grasp_group, division=5, 
    #                                                 collision_thresh = int(cfg["ball_query_num"]/200),
    #                                                 empty_thresh     = int(cfg["ball_query_num"]/200)
    #                                                 ) # [B, SAMPLE_NUM, 5], [B, SAMPLE_NUM, 5] 
    
    collision_mask, empty_mask = collision_detection_cttgrasp(ctt_grasp_group, local_points, division=5, 
                        collision_thresh = int(cfg["ball_query_num"]/200),
                        empty_thresh     = int(cfg["ball_query_num"]/200), 
                        depth_base       = depth_base, 
                        finger_width     = finger_width)

    geo_valid_mask = ~(collision_mask | empty_mask)              # [B, SAMPLE_NUM, 5]
    geo_valid_mask = torch.any(geo_valid_mask, dim=-1)           # [B, SAMPLE_NUM]

    ##
    if _vis:
        for b in range(B):
            for i in np.linspace(0, SAMPLE_NUM, 10, endpoint=False, dtype=np.int64):
                print("collision_mask", collision_mask[b, i], "empty_mask", empty_mask[b, i], "geo_valid_mask", geo_valid_mask[b, i])
                coord_sys = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)
                gripper_geos            = ContactGrasp(ctt_grasp_group[b, i].detach().cpu().numpy()).transform(np.linalg.inv(Ts[b,i].detach().cpu().numpy())).to_open3d_geometry()
                geos = visualize_points(local_points[0,i], return_geos=True)
                o3d.visualization.draw_geometries([*geos, coord_sys, gripper_geos])
    ##
    return local_points, estimation, feature_queried, geo_valid_mask, Ts # [B, SAMPLE_NUM, K, 3], [B, SAMPLE_NUM, 2, 3], [B, SAMPLE_NUM, K, ?], [B, SAMPLE_NUM], [B, SAMPLE_NUM, 4, 4]

def preprocess( cfg:ConfigDict, 
                denormalized_ctt_map:torch.Tensor,
                mask_results:torch.Tensor, 
                Ts_Cn_in_T:torch.Tensor, 
                depths:torch.Tensor,
                intrs:torch.Tensor, 
                ctt_map_feature:Optional[torch.Tensor] = None, 
                depth_scale:Optional[float] = None,
                gt_ctt_graspgroup_maps:Optional[torch.Tensor] = None,
                _vis = False):
    """
    Args:
        ctt_map (torch.Tensor): [B, 3, H, W] width, angle, score
        ctt_map_feature (torch.Tensor): [B, F, H, W] feature map 
        orig_grasp_index_map (torch.Tensor): [B, H, W] origin serial index
        Ts_Cn_in_T (torch.Tensor): [B, 4, 4] camera pose
        depths (torch.Tensor): [B, 1, H, W]
        intrs (torch.Tensor): [B, 3, 3]
        gt_ctt_graspgroup_maps (torch.Tensor): [B, 11, H, W]
        _vis (bool): visualize
    """
    if ctt_map_feature is None:
        _shape = list(denormalized_ctt_map.shape)
        _shape[1] = 0 # [B, 0, H, W]
        ctt_map_feature = torch.zeros(_shape, device=denormalized_ctt_map.device, dtype=torch.float32)
    if depth_scale is None:
        depth_scale = cfg["depth_scale"]
    
    Ts_Cn_in_T  = Ts_Cn_in_T.to(torch.float32) # [B, 4, 4]
    intrs       = intrs.to(torch.float32)
    B = denormalized_ctt_map.shape[0]
    SAMPLE_NUM = cfg["2d_grasp_sample_num"]
    F = ctt_map_feature.shape[1]

    # [B, SAMPLE_NUM, 11] in Table, [B, SAMPLE_NUM], [B, 3, SAMPLE_NUM]
    scene_points_maps_in_Cn = depth_to_pcd_map(depths, intrs, depth_scale) # [B, 3, H, W]
    ctt_grasp_group, estimation_valid_mask, _sliced_indices = _cttmap2grasp(cfg, denormalized_ctt_map, Ts_Cn_in_T, scene_points_maps_in_Cn, intrs, _vis = False) # [B, SAMPLE_NUM, 11], [B, SAMPLE_NUM], [B, SAMPLE_NUM, 3]

    # extract local points
    scene_points_maps_in_Cn = torch.permute(scene_points_maps_in_Cn, [0, 2, 3, 1]) # [B, H, W, 3]
    scene_points_maps = transform_points(scene_points_maps_in_Cn, Ts_Cn_in_T[:,None,None,:,:])         # [B, H, W, 3] in Table Coordinate System
    local_points, estimated_ctt_points_inG, feature_queried, geo_valid_mask, Ts_T_in_G =\
            _extract_locals(cfg, ctt_grasp_group, scene_points_maps, ctt_map_feature.transpose(1, -1), _vis = False) # [B, SAMPLE_NUM, K, 3], [B, SAMPLE_NUM] in Grasp Coordinate System
    Ts_Cn_in_G = torch.matmul(Ts_T_in_G, Ts_Cn_in_T.unsqueeze(1)) # [B, SAMPLE_NUM, 4, 4] Grasp in Camera Coordinate Syste

    # masking and reshapin
    _mask = torch.logical_and(geo_valid_mask, estimation_valid_mask) # [B, SAMPLE_NUM]

    if _mask.sum() > cfg["3d_grasp_sample_num"] * B:
        scores = ctt_grasp_group[geo_valid_mask][..., 0] # [?]
        scores = torch.sort(scores, descending=True)[0]  # [?]
        threshold = scores[cfg["3d_grasp_sample_num"]*B-1]
        _mask[ctt_grasp_group[..., 0] < threshold] = False

    # _sliced_indices = _sliced_indices.permute(0, 2, 1) # [B, SAMPLE_NUM, 3]

    _valid_num  = B * cfg["3d_grasp_sample_num"]
    _C          = B * cfg["2d_grasp_sample_num"]
    combined = CombinedTensor(shape=(1, _C), 
                              local_points      = local_points.reshape(1, _C, *local_points.shape[2:]), 
                              estimated_ctt_points_inG    = estimated_ctt_points_inG.reshape(1, _C, *estimated_ctt_points_inG.shape[2:]),
                              feature_queried   = feature_queried.reshape(1, _C, *feature_queried.shape[2:]),
                              Ts_Cn_in_G        = Ts_Cn_in_G.reshape(1, _C, *Ts_Cn_in_G.shape[2:]),
                              _sliced_indices   = _sliced_indices.reshape(1, _C, *_sliced_indices.shape[2:]))
    _sliced_indices, _ = batch_mask_slice(combined, _mask.reshape(1, _C), 
                     _valid_num, padding_mode="resample")
    
    local_points                = combined.get_element('local_points').reshape((-1, cfg["ball_query_num"], 3)) # [_C, K, 3]
    estimated_ctt_points_inG    = combined.get_element('estimated_ctt_points_inG').reshape((-1, 7)) # [_C, 7]
    feature_queried             = combined.get_element('feature_queried').reshape((-1, cfg["ball_query_num"], F)) # [_C, K, F]
    Ts_Cn_in_G                  = combined.get_element('Ts_Cn_in_G').reshape((-1, 4, 4)) # [_C, 4, 4] in Grasp in Camera Coordinate System
    _sliced_indices             = combined.get_element('_sliced_indices').reshape((-1, 3)) # [_C, 3]

    #
    if _vis:
        if gt_ctt_graspgroup_maps is not None:
            gt_ctt_graspgroup_maps = swin(gt_ctt_graspgroup_maps, 3) # [B, 9, 11, H, W]
            target_grasp = gt_ctt_graspgroup_maps[_sliced_indices[..., 0], :, :, _sliced_indices[..., 1], _sliced_indices[..., 2]] # [_C, 9, 11]
            target_grasp = transform_contact_grasp(target_grasp.float(), Ts_Cn_in_G.unsqueeze(1).tile(1, 9, 1, 1)) # [_C, 9, 11]
        num = estimated_ctt_points_inG.shape[0]
        ctt_grasp = build_contact_grasp_from_cttpoints(estimated_ctt_points_inG[..., :6], estimated_ctt_points_inG[..., 6])
        for i in np.linspace(0, num, 20, endpoint=False, dtype=np.int64):
            coord_sys = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)

            ctt_grasp_geo = ContactGrasp(ctt_grasp[i].detach().cpu().numpy()).to_open3d_geometry()
            pred_ctt_geos1 = o3d.geometry.TriangleMesh.create_sphere(radius=0.005)
            pred_ctt_geos1.paint_uniform_color([1, 0, 0])
            pred_ctt_geos1.translate(estimated_ctt_points_inG[i].detach().cpu().numpy()[:3])
            pred_ctt_geos2 = o3d.geometry.TriangleMesh.create_sphere(radius=0.005)
            pred_ctt_geos2.paint_uniform_color([0, 1, 0])
            pred_ctt_geos2.translate(estimated_ctt_points_inG[i].detach().cpu().numpy()[3:6])

            scene_points        = scene_points_maps_in_Cn[_sliced_indices[..., 0][i]].reshape(-1, 3) # [H*W, 3]
            scene_points        = transform_points(scene_points,  Ts_Cn_in_G[i])
            scene_points_pcd    = o3d.geometry.PointCloud()
            scene_points_pcd.points = o3d.utility.Vector3dVector(scene_points.detach().cpu().numpy())

            geos = [coord_sys, ctt_grasp_geo, pred_ctt_geos1, pred_ctt_geos2, scene_points_pcd]
            if gt_ctt_graspgroup_maps is not None:
                for j in range(9):
                    target_gripper_geos  = ContactGrasp(target_grasp[i][j].detach().cpu().numpy()).to_open3d_geometry()
                    geos.append(target_gripper_geos)
            pcd = visualize_points(local_points[i])
            o3d.visualization.draw_geometries([*geos, *pcd])
    ##
    return local_points, feature_queried, estimated_ctt_points_inG, Ts_Cn_in_G, (_sliced_indices, _mask)

def restore_grasp(cfg:ConfigDict,
                  refined_ctt_points,
                  Ts_Cn_in_G,
                  _indices_info:Optional[tuple[torch.Tensor, torch.Tensor]]) -> dict[int, GraspGroup] | GraspGroup:
    """
    Args:
        refined_ctt_points (torch.Tensor):  [B * 3d_grasp_sample_num, 7] in Grasp Coordinate System
        Ts_Cn_in_G (torch.Tensor):          [B * 3d_grasp_sample_num, 4, 4] Grasp in Camera Coordinate System
        _indices_info (Tuple[torch.Tensor, torch.Tensor]): [B * 3d_grasp_sample_num, 3], [B, SAMPLE_NUM]
    """
    cttpoints = refined_ctt_points[..., :6]
    scores    = refined_ctt_points[..., 6]
    contact_grasp_group = build_contact_grasp_from_cttpoints(cttpoints, scores) # contact_grasp_group in Grasp Coordinate System
    contact_grasp_group = transform_contact_grasp(contact_grasp_group, torch.inverse(Ts_Cn_in_G))
    grasp_group         = convert_cttgg_to_gg(contact_grasp_group) # [B * 3d_grasp_sample_num, 17]

    if _indices_info is None:
        grasp_group_obj = GraspGroup(grasp_group.cpu().detach().numpy())
    else:
        grasp_group_obj = {}
        for i in range(_indices_info[0][:, 0].max().item() + 1):
            _gp = grasp_group[_indices_info[0][:, 0] == i]
            grasp_group_obj[i] = GraspGroup(_gp.cpu().detach().numpy())

    return grasp_group_obj

def swin(tensor, swin_size = 3):
    """
    Args:
        tensor: [B, C, H, W]
    
    Returns:
        tensor: [B, swin_size**2, C, H, W]
    """
    B, C, H, W = tensor.shape
    swin_num = swin_size ** 2
    tensor = torch.tile(tensor, (1, swin_num, 1, 1)) # [B, C*9, H, W]

    kernel = torch.zeros((swin_num, 1, swin_size, swin_size), device=tensor.device, dtype=tensor.dtype) # [9, 1, 3, 3]
    count = 0
    for i in range(swin_size):
        for j in range(swin_size):
            kernel[count, :, i, j] = 1
            count += 1
    kernel = torch.repeat_interleave(kernel, C, dim=0) # [C*9, 1, 3, 3]
    tensor = torch.conv2d(tensor, kernel, padding="same", groups=swin_num*C) # [B, C*9, H, W]
    tensor = torch.reshape(tensor, (B, swin_num, C, H, W)) # [B, 9, C, H, W]
    return tensor

# def visualize_grasp(cfg:ConfigDict,
    #                 refined_ctt_points, 
    #                 gt_ctt_graspgroup_maps, 
    #                 Ts_Cn_in_G, 
    #                 _indices_info, 
    #                 local_points):
    # """
    # Args:
    #     refined_ctt_points (torch.Tensor):                  [B * 3d_grasp_sample_num, 7]    in Grasp in Table  Coordinate System
    #     gt_ctt_graspgroup_maps (torch.Tensor):              [B, 11, H, W]                   in Table Coordinate System
    #     Ts_Cn_in_G (torch.Tensor):                          [B * 3d_grasp_sample_num, 4, 4] in Grasp in Camera Coordinate System
    #     _indices_info (Tuple[torch.Tensor, torch.Tensor]):  [B * 3d_grasp_sample_num, 3], [B, SAMPLE_NUM]  
    #     local_points (torch.Tensor):                        [B * 3d_grasp_sample_num, K, 3] 
    # """
    # if gt_ctt_graspgroup_maps is not None:
    #     target_grasp = gt_ctt_graspgroup_maps[_sliced_indices[..., 0], :, _sliced_indices[..., 1], _sliced_indices[..., 2]] # [_C, 11]
    #     target_grasp = transform_torch_contact_grasp(target_grasp.float(), Ts_Cn_in_G)
    # num = estimated_ctt_points_inG.shape[0]
    # ctt_grasp = build_torch_contact_grasp_from_cttpoints(estimated_ctt_points_inG[..., :6], estimated_ctt_points_inG[..., 6])
    # for i in np.linspace(0, num, 20, endpoint=False, dtype=np.int64):
    #     coord_sys = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)

    #     ctt_grasp_geo = ContactGrasp(ctt_grasp[i].detach().cpu().numpy()).to_open3d_geometry()
    #     pred_ctt_geos1 = o3d.geometry.TriangleMesh.create_sphere(radius=0.005)
    #     pred_ctt_geos1.paint_uniform_color([1, 0, 0])
    #     pred_ctt_geos1.translate(estimated_ctt_points_inG[i].detach().cpu().numpy()[:3])
    #     pred_ctt_geos2 = o3d.geometry.TriangleMesh.create_sphere(radius=0.005)
    #     pred_ctt_geos2.paint_uniform_color([0, 1, 0])
    #     pred_ctt_geos2.translate(estimated_ctt_points_inG[i].detach().cpu().numpy()[3:6])

    #     scene_points        = scene_points_maps_in_Cn[_sliced_indices[..., 0][i]].reshape(-1, 3) # [H*W, 3]
    #     scene_points        = transform_torch(scene_points,  Ts_Cn_in_G[i])
    #     scene_points_pcd    = o3d.geometry.PointCloud()
    #     scene_points_pcd.points = o3d.utility.Vector3dVector(scene_points.detach().cpu().numpy())

    #     geos = [coord_sys, ctt_grasp_geo, pred_ctt_geos1, pred_ctt_geos2, scene_points_pcd]
    #     if gt_ctt_graspgroup_maps is not None:
    #         target_gripper_geos  = ContactGrasp(target_grasp[i].detach().cpu().numpy()).to_open3d_geometry()
    #         geos.append(target_gripper_geos)
    #     o3d_visualize_torch(local_points[i], other_geos=geos)
                                     
# from graspnetAPI.utils.eval_utils import eval_grasp

# eval_grasp()
# def test_cttmap2grasp():
#     from LauncherTemplate import load_yaml
#     cfg = load_yaml(r"cfg\config.yaml")
#     ds = LPCGDataset(r"F:\datasets\GraspNet1billion", split='train', camera='kinect')
#     rgb, depth, intr, Ts_Cn_in_T, gt_ctt_map, gt_ctt_graspgroup, gt_centroid = ds[0]

#     _cttmap2grasp(cfg, )



# def test_preprocess():
    
class _Grasp1B_BaseDataset(torch.utils.data.Dataset):
    def __init__(self, root:str, split:str|list[int], camera:str, augment_args:Optional[dict] = None, **kwargs):
        super(_Grasp1B_BaseDataset, self).__init__()
        if isinstance(split, (list, np.ndarray)):
            sceneIds = split
            split = 'custom'
        assert camera in ['kinect', 'realsense'], "camera must be one of ['kinect', 'realsense']"
        self.root   = root
        self.split  = split
        self.camera = camera
        self.cttgn  = CttGraspNet(root = root, camera = camera, split = split)
        self.cttgn._use_cache = False

        self.augment_args:dict = augment_args

        if split == 'all':
            self.sceneIds = list(range(190))
        elif split == 'train':
            self.sceneIds = list(range(100))
        elif split == 'test':
            self.sceneIds = list(range(100, 190))
        elif split == 'test_seen':
            self.sceneIds = list(range(100, 130))
        elif split == 'test_similar':
            self.sceneIds = list(range(130, 160))
        elif split == 'test_novel':
            self.sceneIds = list(range(160, 190))
        elif split == 'custom':
            self.sceneIds = sceneIds
        else:
            raise ValueError("Invalid split, expect one of ['all', 'train', 'test', 'test_seen', 'test_similar', 'test_novel']")
        
        self._data_idx_list = None

        self.c = 0
        if camera == "kinect":
            self.__c_list_1 = np.concatenate([np.arange(0, 100*256), np.linspace(100*256, 130*256, 15*256, dtype=np.int32, endpoint=False), np.linspace(130*256, 160*256, 9*256, dtype=np.int32, endpoint=False), np.linspace(160*256, 190*256, 5*256, dtype=np.int32, endpoint=False)])
            self.__c_list_2 = np.setdiff1d(np.arange(190*256), self.__c_list_1)
        if camera == "realsense":
            self.__c_list_1 = np.concatenate([np.arange(0, 100*256), np.linspace(100*256, 130*256, 17*256, dtype=np.int32, endpoint=False), np.linspace(130*256, 160*256, 10*256, dtype=np.int32, endpoint=False), np.linspace(160*256, 190*256, 5*256, dtype=np.int32, endpoint=False)])
            self.__c_list_2 = np.setdiff1d(np.arange(190*256), self.__c_list_1)

    def __len__(self):
        if self._data_idx_list is not None:
            return len(self._data_idx_list)

        if self.camera is None:
            return len(self.sceneIds) * 512
        else:
            if not self.c:
                return len(self.sceneIds) * 256
            elif self.c == 1:
                return len(self.__c_list_1)
            elif self.c == 2:
                return len(self.__c_list_2)

    def get_data_keys(self, idx:int):
        if self._data_idx_list is not None:
            sceneId  = self._data_idx_list[idx] // 256
            annId    = self._data_idx_list[idx] % 256
            camera   = self.camera
            return sceneId, camera, annId


        if not self.c:
            sceneId  = self.sceneIds[idx//256]
            annId    = idx % 256
            camera   = self.camera
        elif self.c == 1:
            sceneId  = self.__c_list_1[idx] // 256
            annId    = self.__c_list_1[idx] %  256
            camera   = self.camera
        elif self.c == 2:
            sceneId  = self.__c_list_2[idx] // 256
            annId    = self.__c_list_2[idx] %  256
            camera   = self.camera

        return sceneId, camera, annId
    
    def load_normalized_RGBD(self, sceneId:int, annId:int):
        rgb         = self.cttgn.loadRGB(sceneId,   self.camera, annId)                  # [H, W, 3]
        depth       = self.cttgn.loadDepth(sceneId, self.camera, annId)                  # [H, W]

class LPCGDataset(_Grasp1B_BaseDataset):
    def __init__(self, root:str, split:str|list[int], camera:str, augment_args:Optional[dict] = None):
        if isinstance(split, (list, np.ndarray)):
            sceneIds = split
            split = 'custom'

        self.root = root
        self.split = split
        self.camera = camera
        self.cttgn = CttGraspNet(root = root, camera = camera, split = split)
        self.cttgn._use_cache = False

        self.use_zip = False
        self.preprocess_cttmap = True

        self.augment_args:dict = augment_args

        self.return_source_key = False

        if split == 'all':
            self.sceneIds = list(range(190))
        elif split == 'train':
            self.sceneIds = list(range(100))
        elif split == 'test':
            self.sceneIds = list(range(100, 190))
        elif split == 'test_seen':
            self.sceneIds = list(range(100, 130))
        elif split == 'test_similar':
            self.sceneIds = list(range(130, 160))
        elif split == 'test_novel':
            self.sceneIds = list(range(160, 190))
        elif split == 'custom':
            self.sceneIds = sceneIds
        else:
            raise ValueError("Invalid split, expect one of ['all', 'train', 'test', 'test_seen', 'test_similar', 'test_novel']")

    def __len__(self):
        if self.camera is None:
            return len(self.sceneIds) * 512
        else:
            return len(self.sceneIds) * 256

    def __getitem__(self, idx:int):
        if self.camera is None:
            # convert idx to sceneID and annId
            sceneId  = self.sceneIds[idx//512]
            annId    = idx % 512 // 2
            camera   = idx % 2
            camera   = 'kinect' if camera == 0 else 'realsense'
        else:
            sceneId  = self.sceneIds[idx//256]
            annId    = idx % 256
            camera   = self.camera

        if self.use_zip:
            zip_save_path = os.path.join(self.root, "zip_data", "scene_{}".format(str(sceneId).rjust(4, '0')), camera, "{}.npz".format(str(annId).rjust(4, '0')))
            _zip    = np.load(zip_save_path)
            rgb     = _zip['rgb']
            depth   = _zip['depth']
            intr    = _zip['intr']
            ctt_maps    = _zip['ctt_maps']
            try:
                Ts_Cn_in_T = _zip['Ts_Cn_in_T']
            except:
                Ts_Cn_in_T = _zip['Ts_T_in_Cns']
                np.savez_compressed(zip_save_path, rgb=rgb, depth=depth, intr=intr, Ts_Cn_in_T=Ts_Cn_in_T, ctt_maps=ctt_maps)
        else:
            rgb         = self.cttgn.loadRGB(sceneId,   camera, annId)                    # [H, W, 3]
            depth       = self.cttgn.loadDepth(sceneId, camera, annId)                  # [H, W]
            intr        = self.cttgn.load_intr(sceneId, camera)                         # [3, 3]
            Ts_Cn_in_T = self.cttgn.load_CCS_in_Table(sceneId, camera, annId)          # [4, 4]
            ctt_maps    = self.cttgn.loadContactMap(sceneId,  camera, annId)           # [H, W, 3+11]

        if len(depth.shape) == 2:
            depth = depth[None, ...] # [H, W] -> [1, H, W,]
        elif len(depth.shape) == 3:
            if depth.shape[-1] == 1:
                depth = np.transpose(depth, (2, 0, 1)) # [H, W, 1] -> [1, H, W]

        depth                   = torch.tensor(depth)# [1, H, W]
        intr                    = torch.tensor(intr) # [3, 3]
        Ts_Cn_in_T              = torch.tensor(Ts_Cn_in_T) 
        gt_ctt_map              = torch.tensor(ctt_maps[:,:,:3]).permute(2,0,1)    # [3, H, W]
        gt_ctt_graspgroup       = torch.tensor(ctt_maps[:,:,3:]).permute(2,0,1)    # [11, H, W]
        gt_centroid             = self.cttgn.loadCentroid(sceneId, camera, annId)       # [N, 3]
        gt_centroid             = torch.tensor(gt_centroid) if gt_centroid is not None else None

        depth = depth.float()
        if self.augment_args is not None:
            rgb, depth, intr, Ts_Cn_in_T, gt_ctt_map, gt_ctt_graspgroup, gt_centroid  =\
                self._augment(rgb, depth, intr, Ts_Cn_in_T, gt_ctt_map, gt_ctt_graspgroup, gt_centroid)

        if self.return_source_key:
            return rgb, depth, intr, Ts_Cn_in_T, gt_ctt_map, gt_ctt_graspgroup, gt_centroid, (sceneId, camera, annId)
        else:
            return rgb, depth, intr, Ts_Cn_in_T, gt_ctt_map, gt_ctt_graspgroup, gt_centroid

    def _augment(self, rgb:np.ndarray, depth:torch.Tensor, intr:torch.Tensor, 
                 Ts_Cn_in_T:torch.Tensor, 
                 gt_ctt_map:torch.Tensor, 
                 gt_ctt_graspgroup_map:torch.Tensor, 
                 gt_centroid:torch.Tensor,
                 augment_args = None):
        """
        Args:
            rgb   (np.ndarray):    [H, W, 3] 
            depth (torch.Tensor):  [1, H, W]
            intr  (torch.Tensor):  [3, 3]
            Ts_Cn_in_T (torch.Tensor): [4, 4]
            gt_ctt_map (torch.Tensor): [3, H, W]
            gt_ctt_graspgroup_map (torch.Tensor): [11, H, W]
            gt_centroid (np.ndarray): [N, 3] 
        """
        H, W = depth.shape[-2], depth.shape[-1]
        # 上下翻转，改变y
        augment_args = self.augment_args if augment_args is None else augment_args
        if np.random.rand() < augment_args["flip_rate"]:
            rgb        = cv2.flip(rgb, 0)
            depth      = torch.flip(depth, [-2]) # [1, H, W]
            intr[1, 2] = H - intr[1, 2] - 1
            Ts_Cn_in_T[:, 1] = -Ts_Cn_in_T[:, 1]

            gt_ctt_map             = torch.flip(gt_ctt_map, [-2])
            gt_ctt_graspgroup_map  = torch.flip(gt_ctt_graspgroup_map, [-2])
            gt_ctt_graspgroup_map = transform_contact_grasp(gt_ctt_graspgroup_map.permute(1,2,0), 
                                                                  torch.tensor([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], device=gt_ctt_graspgroup_map.device, dtype=gt_ctt_graspgroup_map.dtype))
            gt_ctt_graspgroup_map = torch.permute(gt_ctt_graspgroup_map, [2, 0, 1]) # [11, H, W]
            if gt_centroid is not None:
                gt_centroid[:, 1] = -gt_centroid[:, 1]
        # 左右翻转，改变x
        if np.random.rand() < augment_args["flip_rate"]:
            rgb        = cv2.flip(rgb, 1)
            depth      = torch.flip(depth, [-1]) # [1, H, W]
            intr[0, 2] = W - intr[0, 2] - 1
            Ts_Cn_in_T[:, 0] = -Ts_Cn_in_T[:, 0]

            gt_ctt_map             = torch.flip(gt_ctt_map, [-1])
            gt_ctt_graspgroup_map  = torch.flip(gt_ctt_graspgroup_map, [-1])
            gt_ctt_graspgroup_map = transform_contact_grasp(gt_ctt_graspgroup_map.permute(1,2,0), 
                                                                  torch.tensor([[-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], device=gt_ctt_graspgroup_map.device, dtype=gt_ctt_graspgroup_map.dtype))
            gt_ctt_graspgroup_map = torch.permute(gt_ctt_graspgroup_map, [2, 0, 1]) # [11, H, W]
            if gt_centroid is not None:
                gt_centroid[:, 0] = -gt_centroid[:, 0]

        # 噪音
        depth_noise = (1-2*torch.rand(depth.shape, dtype=torch.float32)) * depth * augment_args["depth_noise_percentage"] # [1, H, W]
        depth = depth + depth_noise # [1, H, W]
        rgb = np.clip(rgb + (1.0001-2*np.random.random(rgb.shape)) * augment_args["rgb_noise"], 0, 255).astype(np.uint8)

        return rgb, depth, intr, Ts_Cn_in_T, gt_ctt_map, gt_ctt_graspgroup_map, gt_centroid

    def prezip(self, idx:int):
        scale_factor = 0.5
        sceneId  = self.sceneIds[idx//512]
        annId    = idx % 512 // 2
        camera   = idx % 2
        camera   = 'kinect' if camera == 0 else 'realsense'
        zip_save_path = os.path.join(self.root, "zip_data", "scene_{}".format(str(sceneId).rjust(4, '0')), camera, "{}.npz".format(str(annId).rjust(4, '0')))

        start = time.time()
        rgb         = self.cttgn.loadRGB(sceneId, camera, annId)                    # [H, W, 3]
        depth       = self.cttgn.loadDepth(sceneId, camera, annId)                  # [H, W]
        intr        = self.cttgn.load_intr(sceneId, camera)                         # [3, 3]
        Ts_Cn_in_T  = self.cttgn.load_CCS_in_Table(sceneId, camera, annId)          # [4, 4]
        ctt_maps    = self.cttgn.loadContactMap(sceneId, camera, annId)           # [H, W, 3+11]
        # print("load time", time.time()-start)

        start = time.time()
        # rgb         = resize_array(rgb, scale_factor, keep_type=True)
        # depth       = resize_array(depth[:,:,np.newaxis].astype(np.float32), scale_factor, keep_type=True)
        rgb   = cv2.resize(rgb, (int(rgb.shape[1]*scale_factor), int(rgb.shape[0]*scale_factor)), interpolation=cv2.INTER_LINEAR)
        depth = cv2.resize(depth, (int(depth.shape[1]*scale_factor), int(depth.shape[0]*scale_factor)), interpolation=cv2.INTER_NEAREST)
        intr        = intr * scale_factor
        intr[2, 2]  = 1.0

        ctt_maps    = torch.tensor(ctt_maps).cuda() # [H, W, 3+11]
        H, W = ctt_maps.shape[:2]
        ctt_maps    = ctt_maps.permute(2, 0, 1).unsqueeze(0) # [1, 3+11, H, W]
        maxpool_score_idx:torch.Tensor    = torch.nn.MaxPool2d(2, 2, return_indices=True)(ctt_maps[:,2:3,:,:])[1] # 对score进行最大池化 [1, 1, H/2, W/2]
        maxpool_score_idx    = maxpool_score_idx.squeeze(0).repeat(3+11, 1, 1) # [14, H/2, W/2]
        channel_idx = torch.arange(0, 3+11, dtype=torch.int64, device='cuda').unsqueeze(1).unsqueeze(1).repeat(1, H//2, W//2) # [3+11, H/2, W/2]

        ctt_maps    = ctt_maps.reshape(1, 3+11, -1)[0] # [3+11, H*W]
        maxpooled_ctt_maps  = ctt_maps[channel_idx, maxpool_score_idx] # [3+11, H/2, W/2]
        maxpooled_ctt_maps[0] = maxpooled_ctt_maps[0] * scale_factor

        ctt_maps = maxpooled_ctt_maps.permute(1, 2, 0).cpu().numpy()
        # print("resize time", time.time()-start)
        # print("resize time", time.time()-start)
        # ctt_maps    = resize_array(ctt_maps, scale_factor)
        # ctt_maps[:,:,0] = ctt_maps[:,:,0] * scale_factor # 以像素为单位的宽度也要缩放

        # 重新生成！考虑抓取坐标的缩放，每个维度的含义不同不能直接缩放

        start = time.time()
        os.makedirs(os.path.dirname(zip_save_path), exist_ok=True)
        np.savez_compressed(zip_save_path, rgb=rgb, depth=depth, intr=intr, Ts_Cn_in_T=Ts_Cn_in_T, ctt_maps=ctt_maps)
        # print("save time", time.time()-start)

    def test_cttmap_preprocess(self, idx, cfg:ConfigDict):
        rgb, depth, intr, Ts_Cn_in_T, gt_ctt_map, gt_ctt_graspgroup, gt_centroid  = self.__getitem__(idx)
        preprocess(cfg, 
                   gt_ctt_map.unsqueeze(0).cuda(), 
                   Ts_Cn_in_T.unsqueeze(0).cuda(), 
                   depth.unsqueeze(0).cuda(), 
                   intr.unsqueeze(0).cuda(), 
                   ctt_map_feature=None, 
                   _vis = True)

class collate_fn():
    def __init__(self, _bounding_dataset = None) -> None:
        self._bounding_dataset:Optional[LPCGDataset] = _bounding_dataset
    
    def __call__(self, batch):
        if (has_source_key := (self._bounding_dataset is not None and self._bounding_dataset.return_source_key)):
            rgbs, depths, intrs, Ts_Cn_in_T, gt_ctt_maps, gt_ctt_graspgroup_maps, gt_centroids, source_keys      = zip(*batch)
            source_keys: list[tuple[int, str, int]]
        else:
            rgbs, depths, intrs, Ts_Cn_in_T, gt_ctt_maps, gt_ctt_graspgroup_maps, gt_centroids      = zip(*batch)

        depths                          = torch.stack([depth for depth in depths], dim=0) # [B, 1, H, W]
        intrs                           = torch.stack([intr for intr in intrs], dim=0)  # [B, 3, 3]
        Ts_Cn_in_T                      = torch.stack(Ts_Cn_in_T, dim=0)               # [B, 4, 4]
        gt_ctt_maps                     = torch.stack(gt_ctt_maps, dim=0)               # [B, 3, H, W]
        gt_ctt_graspgroup_maps          = torch.stack(gt_ctt_graspgroup_maps, dim=0)    # [B, 11, H, W]
        gt_centroids: list[torch.Tensor]

        if has_source_key:
            return rgbs, depths, intrs, Ts_Cn_in_T, gt_ctt_maps, gt_ctt_graspgroup_maps, gt_centroids, source_keys
        else:
            return rgbs, depths, intrs, Ts_Cn_in_T, gt_ctt_maps, gt_ctt_graspgroup_maps, gt_centroids

def _to_cuda(datas: tuple[list[np.ndarray], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]):
    try:
        rgbs, depths, intrs, Ts_Cn_in_T, gt_ctt_maps, gt_ctt_graspgroup_maps, gt_centroids = datas
        has_source_key = False
    except:
        rgbs, depths, intrs, Ts_Cn_in_T, gt_ctt_maps, gt_ctt_graspgroup_maps, gt_centroids, source_keys = datas
        source_keys: list[tuple[int, str, int]]
        has_source_key = True
    
    depths, intrs, Ts_Cn_in_T, gt_ctt_maps, gt_ctt_graspgroup_maps = depths.cuda(), intrs.cuda(), Ts_Cn_in_T.cuda(), gt_ctt_maps.cuda(), gt_ctt_graspgroup_maps.cuda()
    if gt_centroids[0] is not None:
        gt_centroids = [x.cuda() for x in gt_centroids]

    if has_source_key:
        return rgbs, depths, intrs, Ts_Cn_in_T, gt_ctt_maps, gt_ctt_graspgroup_maps, gt_centroids, source_keys
    else:
        return rgbs, depths, intrs, Ts_Cn_in_T, gt_ctt_maps, gt_ctt_graspgroup_maps, gt_centroids

from multiprocessing import Pool
class PrezipAdapter:
    def __init__(self, root, sceneIds):
        self.ds = LPCGDataset(root, sceneIds, None)
    
    def __call__(self, index):
        self.ds.prezip(index)
        return 1  # 用于进度条更新

def prezip(sceneIds: list[int], root: str):
    adapter = PrezipAdapter(root, sceneIds)
    total = len(adapter.ds)
    
    # 初始化进度条
    with tqdm(total=total, desc="Processing scenes", unit="scene") as pbar:
        with Pool(4) as pool:
            for _ in pool.imap_unordered(adapter, range(total)):
                pbar.update()

if __name__ == "__main__":
    pass
    # from LauncherTemplate import load_yaml
    # prezip(list(range(130)), r"F:\datasets\GraspNet1billion")

    # import shutil
    # shutil.copytree(r"F:\datasets\GraspNet1billion\zip_data", r"C:\GraspNet1billion\zip_data", dirs_exist_ok=True)

    # ds = LPCGDataset(r"F:\datasets\GraspNet1billion", [0], None)
    # for i in tqdm(range(512)):
    #     ds.prezip(i)

    # prezip([0], r"F:\datasets\GraspNet1billion")