import numpy as np
import torch
from torch.utils.data import Dataset

from graspnetAPI import GraspNet, Grasp, GraspGroup
from graspnetAPI.graspnet import _isArrayLike
from graspnetAPI.utils.dexnet.grasping.grasp import ParallelJawPtGrasp3D, GraspableObject3D
from graspnetAPI.utils.dexnet.grasping.meshpy import Sdf3D
from graspnetAPI.utils.dexnet.grasping.contacts import Contact3D
from graspnetAPI.utils.eval_utils import collision_detection,\
    get_scene_name, create_table_points, parse_posevector, load_dexnet_model, compute_point_distance, compute_closest_points, voxel_sample_points, topk_grasps, get_grasp_score, collision_detection, eval_grasp
from graspnetAPI.graspnet_eval import GraspNetEval
from graspnetAPI.utils.utils import plot_gripper_pro_max
from graspnetAPI.utils.xmlhandler import xmlReader
import os
import open3d as o3d
import time
import cv2
import pickle
from tqdm import tqdm
import copy
from scipy.spatial.transform import Rotation as R
from typing import Iterable, Optional, Union, Literal, Generic, TypeVar, overload
from matplotlib import pyplot as plt
from functools import partial
from typing_extensions import deprecated

# import .utils
try:
    from utils import filling_numpy, filling_torch, project_numpy, project_point_cloud, \
        CombinedArrayLike, CombinedTensor, depth_to_pcd_map, _ArrayLike_distinguish, batch_mask_slice,\
        visualize_points_by_sphere, visualize_arrows, estimate_intrinsics, standardize_map_shape, cvt_map_shape, stack_unequal_length, _CudaSectionTimer
except ImportError:
    from models.utils import filling_numpy, filling_torch, project_numpy, project_point_cloud,\
          CombinedArrayLike, CombinedTensor, depth_to_pcd_map, _ArrayLike_distinguish, batch_mask_slice,\
          visualize_points_by_sphere, visualize_arrows, estimate_intrinsics, standardize_map_shape, cvt_map_shape, stack_unequal_length, _CudaSectionTimer

GRASP_HEIGHT = 0.02
MAX_GRIPPER_ROLL = np.pi/6
ArrayLike = TypeVar("ArrayLike", np.ndarray, torch.Tensor)

# region: general operation of contact grasp, compatible with both numpy and torch
def get_attr_contact_grasp( contact_grasp:ArrayLike, 
                            key:Literal["scores", "heights", "depths", "contact_points", "approach_angles", "object_ids"],
                            keepdim:bool = False) -> ArrayLike:
    """get attribute from ArrayLike contact grasp group

    Args:
        contact_grasp (ArrayLike): [..., 11] torch contact grasp group
        key (Literal["scores", "heights", "depths", "contact_points", "approach_angles", "object_ids"]): key
        keepdim (bool, optional): keep dim or not. Defaults to False.
    """

    if key == "scores":
        return contact_grasp[..., 0] if not keepdim else contact_grasp[..., 0:1]
    elif key == "heights":
        return contact_grasp[..., 1] if not keepdim else contact_grasp[..., 1:2]
    elif key == "depths":
        return contact_grasp[..., 2] if not keepdim else contact_grasp[..., 2:3]
    elif key == "contact_points":
        return contact_grasp[..., 3:9].reshape((*contact_grasp.shape[:-1], 2, 3))
    elif key == "approach_angles":
        return contact_grasp[..., 9] if not keepdim else contact_grasp[..., 9:10]
    elif key == "object_ids":
        return contact_grasp[..., 10] if not keepdim else contact_grasp[..., 10:11]
    else:
        raise ValueError("Invalid key, expect one of ['scores', 'heights', 'depths', 'contact_points', 'approach_angles', 'object_ids']")

def get_attr_grasp_group    (grasp_group:ArrayLike, 
                            key:Literal["scores", "widths", "heights", "depths", "rotation_matrices", "translations", "object_ids"],
                            keepdim:bool = False) -> ArrayLike:
    """get attribute from ArrayLike

    Args:
        grasp_group (ArrayLike): [..., 17] ArrayLike grasp group
        key (Literal["scores", "widths", "heights", "depths", "rotation_matrices", "translations", "object_ids"]): key
        keepdim (bool, optional): keep dim or not. Defaults to False.
    """
    if key == "scores":
        return grasp_group[..., 0] if not keepdim else grasp_group[..., 0:1]
    elif key == "widths":
        return grasp_group[..., 1] if not keepdim else grasp_group[..., 1:2]
    elif key == "heights":
        return grasp_group[..., 2] if not keepdim else grasp_group[..., 2:3]
    elif key == "depths":
        return grasp_group[..., 3] if not keepdim else grasp_group[..., 3:4]
    elif key == "rotation_matrices":
        return grasp_group[..., 4:13].reshape((*grasp_group.shape[:-1], 3, 3))
    elif key == "translations":
        return grasp_group[..., 13:16] if not keepdim else grasp_group[..., 13:16]
    elif key == "object_ids":
        return grasp_group[..., 16] if not keepdim else grasp_group[..., 16:17]
    else:
        raise ValueError("Invalid key, expect one of ['scores', 'widths', 'heights', 'depths', 'rotation_matrices', 'translations', 'object_ids']")

def _modify_type_for_set_attr(grasp, value):
    if isinstance(grasp, torch.Tensor):
        if isinstance(value, np.ndarray):
            value = torch.from_numpy(value).to(grasp.device)
        elif isinstance(value, torch.Tensor):
            pass
        else:
            value = torch.tensor(value, device=grasp.device)
    elif isinstance(grasp, np.ndarray):
        if isinstance(value, np.ndarray):
            pass
        elif isinstance(value, torch.Tensor):
            value = value.cpu().detach().numpy()
        else:
            value = np.array(value)
    else:
        raise ValueError("Invalid type, expect one of [torch.Tensor, np.ndarray]")

    return value

def set_attr_contact_grasp(contact_grasp:ArrayLike,
                                    key:Literal["scores", "heights", "depths", "contact_points", "approach_angles", "object_ids"],
                                    value:ArrayLike):
    """set attribute to ArrayLike contact grasp group

    Args:
        contact_grasp (ArrayLike): [..., 11] ArrayLike contact grasp group
        key (Literal["scores", "heights", "depths", "contact_points", "approach_angles", "object_ids"]): key
        value (ArrayLike): value
    """
    _shape = contact_grasp.shape[:-1]
    assert value.shape[:len(_shape)] == _shape, f"Value shape {value.shape[:len(_shape)]} should be the same as grasp group shape {_shape}"

    value = _modify_type_for_set_attr(contact_grasp, value)

    if key == "scores":
        contact_grasp[..., 0] = value.reshape(_shape)
    elif key == "heights":
        contact_grasp[..., 1] = value.reshape(_shape)
    elif key == "depths":
        contact_grasp[..., 2] = value.reshape(_shape)
    elif key == "contact_points":
        contact_grasp[..., 3:9] = value.reshape((*value.shape[:-2], 6))
    elif key == "approach_angles":
        contact_grasp[..., 9] = value.reshape(_shape)
    elif key == "object_ids":
        contact_grasp[..., 10] = value.reshape(_shape)
    else:
        raise ValueError("Invalid key, expect one of ['scores', 'heights', 'depths', 'contact_points', 'approach_angles', 'object_ids']")

def set_attr_grasp_group(grasp_group:ArrayLike,
                                    key:Literal["scores", "widths", "heights", "depths", "rotation_matrices", "translations", "object_ids"],
                                    value:ArrayLike):
    """set attribute to ArrayLike grasp group

    Args:
        grasp_group (ArrayLike): [..., 17] ArrayLike grasp group
        key (Literal["scores", "widths", "heights", "depths", "rotation_matrices", "translations", "object_ids"]): key
        value (ArrayLike): value
    """
    _shape = grasp_group.shape[:-1]
    assert value.shape[:len(_shape)] == _shape, f"Value shape {value.shape[:len(_shape)]} should be the same as grasp group shape {_shape}"

    value = _modify_type_for_set_attr(grasp_group, value)

    if key == "scores":
        grasp_group[..., 0] = value.reshape(_shape)
    elif key == "widths":
        grasp_group[..., 1] = value.reshape(_shape)
    elif key == "heights":
        grasp_group[..., 2] = value.reshape(_shape)
    elif key == "depths":
        grasp_group[..., 3] = value.reshape(_shape)
    elif key == "rotation_matrices":
        grasp_group[..., 4:13] = value.reshape(_shape, 9)
    elif key == "translations":
        grasp_group[..., 13:16] = value.reshape(_shape, 3)
    elif key == "object_ids":
        grasp_group[..., 16] = value.reshape(_shape)
    else:
        raise ValueError("Invalid key, expect one of ['scores', 'widths', 'heights', 'depths', 'rotation_matrices', 'translations', 'object_ids']")

def build_contact_grasp(scores:ArrayLike,
                        heights:ArrayLike,
                        depths:ArrayLike,
                        contact_points:ArrayLike,
                        approach_angles:ArrayLike,
                        object_ids:ArrayLike) -> ArrayLike:
    """build a tensor of contact grasp group

    Args:
        scores (ArrayLike):             [...] grasp scores
        heights (ArrayLike):            [...] grasp heights
        depths (ArrayLike):             [...] grasp depths
        contact_points (ArrayLike):     [..., 2, 3] or [..., 6]. contact points
        approach_angles (ArrayLike):    [...] approach angles
        object_ids (ArrayLike):         [...] object ids
    """
    _module = torch if _ArrayLike_distinguish(contact_points) == "torch" else np
    return _module.concatenate([scores[..., None], 
                                heights[..., None], 
                                depths[..., None], 
                                contact_points.reshape((*contact_points.shape[:len(scores.shape)], 6)), 
                                approach_angles[..., None], 
                                object_ids[..., None]], -1)

def build_grasp_group(  scores:ArrayLike,
                        widths:ArrayLike,
                        heights:ArrayLike,
                        depths:ArrayLike,
                        rotation_matrices:ArrayLike,
                        translations:ArrayLike,
                        object_ids:ArrayLike) -> ArrayLike:
                            """build a tensor of grasp group

                            Args:
                                scores (ArrayLike):             [...] grasp scores
                                widths (ArrayLike):             [...] grasp widths
                                heights (ArrayLike):            [...] grasp heights
                                depths (ArrayLike):             [...] grasp depths
                                rotation_matrices (ArrayLike):  [..., 3, 3] rotation matrices
                                translations (ArrayLike):       [..., 3] translations
                                object_ids (ArrayLike):         [...] object ids
                            """
                            _module = torch if _ArrayLike_distinguish(scores) == "torch" else np
                            return _module.concatenate([
                                scores[..., None],
                                widths[..., None],
                                heights[..., None],
                                depths[..., None],
                                rotation_matrices.reshape((*scores.shape, 9)),
                                translations.reshape((*scores.shape, 3)),
                                object_ids[..., None]
                            ], -1)

def build_contact_grasp_from_cttpoints(contact_points:ArrayLike, scores:ArrayLike = None, approach_angle = 0.0, depth = 0.04) -> ArrayLike:
    _module = torch if _ArrayLike_distinguish(contact_points) == "torch" else np
    
    if contact_points.shape[-1] == 3:
        SHAPE = contact_points.shape[:-2]
    elif contact_points.shape[-1] == 6:
        SHAPE = contact_points.shape[:-1]
    
    if scores is None:
        if _module == torch:
            scores          = _module.ones(SHAPE, dtype=contact_points.dtype, device=contact_points.device)
        else:
            scores          = _module.ones(SHAPE, dtype=contact_points.dtype)

    heights         = _module.ones_like(scores) * GRASP_HEIGHT
    grasp_depths    = _module.ones_like(scores) * depth
    if approach_angle is None:
        approach_angles = _module.zeros_like(scores)
    elif isinstance(approach_angle, (int, float)):
        approach_angles = _module.ones_like(scores) * approach_angle
    elif isinstance(approach_angle, type(contact_points)):
        approach_angles = approach_angle
    
    object_ids      = _module.zeros_like(scores)
    return build_contact_grasp(scores, heights, grasp_depths, contact_points, approach_angles, object_ids)

def convert_gg_to_cttgg(arraylike_grasp_group:ArrayLike, _WIDTH_REDUNDANT = None) -> ArrayLike:
    """
    Args:
        arraylike_grasp_group (ArrayLike): [..., 17] arraylike grasp group or numpy grasp group
    """
    _WIDTH_REDUNDANT = ContactGrasp._WIDTH_REDUNDANT if _WIDTH_REDUNDANT is None else _WIDTH_REDUNDANT
    _module = torch if _ArrayLike_distinguish(arraylike_grasp_group) == "torch" else np

    _shape  = arraylike_grasp_group.shape[:-1]
    scores  = get_attr_grasp_group(arraylike_grasp_group, "scores") # [...]
    widths  = get_attr_grasp_group(arraylike_grasp_group, "widths") - ContactGrasp._WIDTH_REDUNDANT # [...]
    heights = get_attr_grasp_group(arraylike_grasp_group, "heights") # [...]
    depths  = get_attr_grasp_group(arraylike_grasp_group, "depths")  # [...]
    object_ids      = get_attr_grasp_group(arraylike_grasp_group, "object_ids") # [...]
    Rs      = get_attr_grasp_group(arraylike_grasp_group, "rotation_matrices")  # [..., 3, 3]
    translations    = get_attr_grasp_group(arraylike_grasp_group, "translations") # [..., 3]

    # 计算 binormals 和 angles
    binormals, angles = matrix_to_dexnet_params(Rs) # [..., 3], [..., -1]
    x_axis = Rs[..., :, 0]  # [..., 3]

    contact_points = _module.zeros((*_shape, 2, 3), dtype=arraylike_grasp_group.dtype)  # [..., 2, 3]
    if _module == torch:
        contact_points = contact_points.to(arraylike_grasp_group.device) # [..., 2, 3]
    contact_center = translations + x_axis * depths[..., None] # [..., 3]

    # 计算接触点
    contact_points[:, 0] = contact_center - widths[..., None] / 2 * binormals # [..., 3]
    contact_points[:, 1] = contact_center + widths[..., None] / 2 * binormals # [..., 3]

    return build_contact_grasp_from_cttpoints(contact_points, scores, angles) # [..., 11]

def convert_cttgg_to_gg(ctt_grasp_group:ArrayLike, WIDTH_REDUNDANT = None) -> ArrayLike:
    """
    Convert grasp parameters to grasp group array.

    Args:
        ctt_grasp_group (ArrayLike): ArrayLike of shape [..., 11]
    
    Returns:
        ArrayLike:    grasp_group of shape [..., 17] where:
                      - grasp_group[..., 0]: scores
                      - grasp_group[..., 1]: widths
                      - grasp_group[..., 2]: heights
                      - grasp_group[..., 3]: depths
                      - grasp_group[..., 4:13]: Rs (rotation matrices flattened)
                      - grasp_group[..., 13:16]: translations
                      - grasp_group[..., 16]: object_ids
    """
    _module = torch if _ArrayLike_distinguish(ctt_grasp_group) == "torch" else np
    if _module == torch:
        _norm_func = partial(torch.norm, dim=-1)
    else:
        _norm_func = partial(np.linalg.norm, axis=-1)

    # Extract data fields
    scores          = get_attr_contact_grasp(ctt_grasp_group, "scores")
    contact_points  = get_attr_contact_grasp(ctt_grasp_group, "contact_points")
    heights         = get_attr_contact_grasp(ctt_grasp_group, "heights")
    depths          = get_attr_contact_grasp(ctt_grasp_group, "depths")
    approach_angles = get_attr_contact_grasp(ctt_grasp_group, "approach_angles")
    object_ids      = get_attr_contact_grasp(ctt_grasp_group, "object_ids")

    # Compute width based on the distance between contact points
    WIDTH_REDUNDANT = ContactGrasp._WIDTH_REDUNDANT if WIDTH_REDUNDANT is None else WIDTH_REDUNDANT
    width = _norm_func(contact_points[..., 0, :] - contact_points[..., 1, :]) + WIDTH_REDUNDANT

    # Compute y_axis (binormals) based on the difference between contact points
    y_axis = contact_points[..., 1, :] - contact_points[..., 0, :]  # [..., 3]

    # Get rotation matrices Rs using y_axis and approach_angles
    Rs = dexnet_params_to_matrix(y_axis, approach_angles)         # [..., 3, 3]

    # Extract x_axis from Rs (first column of rotation matrices)
    x_axis = Rs[..., :, 0]  # [..., 3]

    # Compute contact center as the mean of the contact points
    contact_center = _module.mean(contact_points, -2)  # [..., 3]

    # Compute translations by adjusting contact center with x_axis and depth
    translations = contact_center - x_axis * depths[..., None]  # [..., 3]

    # Reshape Rs into flat [..., 9] format
    Rs_flat = Rs.reshape(*Rs.shape[:-2], 9)  # [..., 9]

    # Concatenate all values to form the final grasp group array
    grasp_group = _module.concatenate([
        scores[..., None],     # [..., 1]
        width[..., None],      # [..., 1]
        heights[..., None],    # [..., 1]
        depths[..., None],     # [..., 1]
        Rs_flat,               # [..., 9]
        translations,          # [..., 3]
        object_ids[..., None]  # [..., 1]
    ], -1)  # Final shape [..., 17]

    return grasp_group

def _expand_dims_for_transforming(points:ArrayLike, T:ArrayLike) -> ArrayLike:
    """ 
    Args:
        points (ArrayLike):    [..., 3] or [..., ?, 3] ArrayLike points
        T (ArrayLike):         [..., 4, 4] or [4,4] transformation matrix
    Return:
        points (ArrayLike):    [..., ?, 3] ArrayLike points
        T (ArrayLike):         [..., 4, 4] transformation matrix
    """
    _module = torch if _ArrayLike_distinguish(points) == "torch" else np

    assert points.shape[-1] == 3, "The last dimension of points should be 3."
    if len(T.shape) == 2:
        assert T.shape[-1] == 4 and T.shape[-2] == 4, "The shape of T should be [..., 4, 4] or [4, 4]."
        shared_shape = points.shape[:-2]
        T = _module.reshape(T, (*[1 for _ in range(len(shared_shape))], 4, 4)) # [..., 4, 4] or [..., ?, 4, 4]
    else:
        for i in range(len(T.shape)-2):
            assert T.shape[i] == points.shape[i] or T.shape[i] == 1 or points.shape[i] == 1, "The shape of T dose not match the shape of points at dim {}.".format(i)
        shared_shape = T.shape[:-2]
        if points.ndim - len(shared_shape) == 1:
            points = points[..., None, :] # [..., 1, 3]
        elif points.ndim - len(shared_shape) == 2:
            pass
        else:
            raise ValueError("The shape of points should be [..., 3] or [..., ?, 3].")
    return points, T

def transform_points(points:ArrayLike, T:ArrayLike, mode:Literal["T", "R", "t"] = "T") -> ArrayLike:
    """ left multiply the transformation matrix T to the points
    Args:
        points (ArrayLike):    [..., 3] or [..., ?, 3] ArrayLike points
        T (ArrayLike):         [..., 4, 4] or [4,4] transformation matrix
    """
    _module = torch if _ArrayLike_distinguish(points) == "torch" else np

    _points_orig_shape = points.shape  
    points, T = _expand_dims_for_transforming(points, T) # [..., ?, 3]， [..., 4, 4]
    
    if mode == "T":
        points = _module.matmul(points, _module.swapaxes(T[..., :3, :3], -1, -2)) + T[..., :3, 3][..., None, :] # [..., 1, 3]
    elif mode == "R":
        points = _module.matmul(points, _module.swapaxes(T[..., :3, :3], -1, -2))
    elif mode == "t":
        points = points + T[..., :3, 3][..., None, :]
    else:
        raise ValueError("Invalid mode, expect one of ['T', 'R', 't']")
    
    if _points_orig_shape != points.shape:
        return points[..., 0, :]
    else:
        return points

def transform_grasp(grasp_group:ArrayLike, T:ArrayLike) -> ArrayLike:
    """ left multiply the transformation matrix T to the grasp group
    Args:
        grasp_group (ArrayLike):    [..., 17] ArrayLike grasp group
        T (ArrayLike):               [..., 4, 4] or [4,4] transformation matrix
    """
    _module = torch if _ArrayLike_distinguish(grasp_group) == "torch" else np

    rot = get_attr_grasp_group(grasp_group, "rotation_matrices")  # [..., 3, 3]
    translations = get_attr_grasp_group(grasp_group, "translations")  # [..., 3]
    _, T = _expand_dims_for_transforming(rot, T)

    if _module == torch:
        _T  = _module.eye(4, dtype=T.dtype, device=T.device) # [4, 4]
        _T  = _module.reshape(_T, (*[1 for _ in range(len(grasp_group.shape)-1)], 4, 4)) # [..., 4, 4]
        _T  = _module.broadcast_to(_T, (*grasp_group.shape[:-1], 4, 4)).clone() # [..., 4, 4]
    else:
        _T  = _module.eye(4, dtype=T.dtype) # [4, 4]
        _T  = _module.reshape(_T, (*[1 for _ in range(len(grasp_group.shape)-1)], 4, 4)) # [..., 4, 4]
        _T  = _module.broadcast_to(_T, (*grasp_group.shape[:-1], 4, 4)).copy() # [..., 4, 4]
    T   = _module.broadcast_to(T, (*grasp_group.shape[:-1], 4, 4)) # [..., 4, 4]
    _T[..., :3, :3] = rot
    _T[..., :3, 3]  = translations

    _T = _module.matmul(T, _T)  # [..., 4, 4]

    rot             = _T[..., :3, :3]  # [..., 3, 3]
    translations    = _T[..., :3, 3]  # [..., 3]

    return build_grasp_group(    get_attr_grasp_group(grasp_group, "scores"),
                               get_attr_grasp_group(grasp_group, "widths"),
                               get_attr_grasp_group(grasp_group, "heights"),
                               get_attr_grasp_group(grasp_group, "depths"),
                               rot,
                               translations,
                               get_attr_grasp_group(grasp_group, "object_ids"))

def transform_contact_grasp(contact_grasp:ArrayLike, T:ArrayLike) -> ArrayLike:
    """ left multiply the transformation matrix T to the contact grasp group
    Args:
        contact_grasp (ArrayLike):    [..., 11] ArrayLike contact grasp group
        T (ArrayLike):                [..., 4, 4] or [4,4] transformation matrix
    """
    _module = torch if _ArrayLike_distinguish(contact_grasp) == "torch" else np

    approach_angles = get_attr_contact_grasp(contact_grasp, "approach_angles")
    contact_points  = get_attr_contact_grasp(contact_grasp, "contact_points")  # [..., 2, 3]

    contact_points, T = _expand_dims_for_transforming(contact_points, T)
    
    rotation_matrix = T[..., :3, :3]
    # assert rotation_matrix must in right handed coordinate system
    if _module == torch:
        assert torch.det(rotation_matrix) > 0, "Rotation matrix must be in right handed coordinate system."
    else:
        assert np.linalg.det(rotation_matrix) > 0, "Rotation matrix must be in right handed coordinate system."
    
    _, approach_angles = rot_dexnet_params(contact_points[..., 1, :] - contact_points[..., 0, :], 
                                           approach_angles, rotation_matrix)

    # 
    # 
    # 
    contact_points = transform_points(contact_points, T) # [..., 2, 3]

    return build_contact_grasp( get_attr_contact_grasp(contact_grasp, "scores"), 
                                get_attr_contact_grasp(contact_grasp, "heights"), 
                                get_attr_contact_grasp(contact_grasp, "depths"), 
                                contact_points, 
                                approach_angles, 
                                get_attr_contact_grasp(contact_grasp, "object_ids"))

def _norm_factory(module):
    def func(input, p: Optional[Union[float, str]] = None, dim=None, keepdim=False, out=None, dtype=None):
        if module == torch:
            return torch.norm(input, p=p, dim=dim, keepdim=keepdim, out=out, dtype=dtype)
        else:
            return np.linalg.norm(input, ord=p, axis=dim, keepdims=keepdim)
    return func

def dexnet_params_to_matrix_old(binormals: ArrayLike, angles: ArrayLike):
    """
    **Input:**
    
    - binormals: torch tensor of shape [..., 3], where each row is a binormal vector.
    - angles:    torch tensor of shape [...], containing the rotation angles in radians.
    
    **Output:**
    
    - A torch tensor of shape [..., 3, 3], where each element is a 3x3 rotation matrix.
    """
    _module = torch if _ArrayLike_distinguish(binormals) == "torch" else np
    if _module == torch:
        _ones_like  = partial(torch.ones_like,  device=binormals.device)
        _zeros_like = partial(torch.zeros_like, device=binormals.device)
        _stack      = torch.stack
        _x_100      = torch.tensor([1.0, 0.0, 0.0], device=binormals.device)
        _cross      = partial(torch.cross, dim=-1)
    else:
        _ones_like  = np.ones_like
        _zeros_like = np.zeros_like
        _stack      = np.stack
        _x_100      = np.array([1.0, 0.0, 0.0])
        _cross      = np.cross
    _norm = _norm_factory(_module)

    # Normalize the binormals (axis_y)
    norm_binormals = _norm(binormals, dim=-1, keepdim=True)
    axis_y = binormals / norm_binormals

    # Construct axis_x perpendicular to binormal
    axis_x = _stack([axis_y[..., 1], -axis_y[..., 0], _zeros_like(axis_y[..., 0])], -1) # [..., 3]

    # Handle cases where axis_x is zero and replace with [1, 0, 0]
    zero_mask = _norm(axis_x, dim=-1) == 0 
    axis_x[zero_mask] = _x_100

    # Normalize axis_x
    axis_x = axis_x / _norm(axis_x, dim=-1, keepdim=True) # Normalize x-axis

    # Compute axis_z as cross product of axis_x and axis_y
    axis_z = _cross(axis_x, axis_y)

    # Stack axis_x, axis_y, and axis_z to form the rotation matrix R (initial orthogonal basis)
    R = _stack([axis_x, axis_y, axis_z], -1)  # Shape [..., 3, 3]
    
    # Apply the rotation around the binormal (y-axis) by the given angle
    cos_t = _module.cos(angles) # Shape [...]
    sin_t = _module.sin(angles) # Shape [...]

    # Create the rotation matrix for each binormal about the y-axis
    rotation_about_y = _stack([
        _stack([cos_t,                 _zeros_like(cos_t),     sin_t],              -1),
        _stack([_zeros_like(cos_t),    _ones_like(cos_t),      _zeros_like(cos_t)], -1),
        _stack([-sin_t,                _zeros_like(cos_t),     cos_t],              -1)
    ], -2)  # Shape [..., 3, 3]

    # Final rotation matrix by applying R @ rotation_about_y
    final_rotation_matrices = _module.matmul(R, rotation_about_y) # Shape [..., 3, 3]

    return final_rotation_matrices


@overload
def dexnet_params_to_matrix(binormals: torch.Tensor, angles: torch.Tensor) -> torch.Tensor: ...
@overload
def dexnet_params_to_matrix(binormals: np.ndarray, angles: np.ndarray) -> np.ndarray: ...

def dexnet_params_to_matrix(binormals: ArrayLike, angles: ArrayLike):
    """
    Input:
        binormals: [..., 3]  (torch.Tensor or np.ndarray)
        angles:    [...]     (torch.Tensor or np.ndarray)
    Output:
        [..., 3, 3] rotation matrices (same type as input)

    Notes:
        - This function keeps the *original behavior* (including NaN behavior) to match your legacy implementation.
        - Torch path uses a faster formulation that avoids explicitly constructing RotY and matmul:
              final_x = cos*x - sin*z
              final_y = y
              final_z = sin*x + cos*z
          which is mathematically identical to R @ RotY.
        - Numpy path keeps the original construction (still avoids extra allocs where possible).
    """
    kind = _ArrayLike_distinguish(binormals)
    _module = torch if kind == "torch" else np
    _norm = _norm_factory(_module)

    if _module is torch:
        assert isinstance(binormals, torch.Tensor) and isinstance(angles, torch.Tensor)

        device = binormals.device
        dtype = binormals.dtype

        # ---- axis_y = normalize(binormals) (keep legacy NaN behavior) ----
        norm_binormals = _norm(binormals, dim=-1, keepdim=True)
        axis_y = binormals / norm_binormals  # may produce NaN when norm==0 (legacy behavior)

        # ---- axis_x = [y1, -y0, 0] ----
        axis_x = torch.stack(
            (axis_y[..., 1], -axis_y[..., 0], torch.zeros_like(axis_y[..., 0], device=device)),
            dim=-1
        )

        # ---- legacy zero handling (note: NaN won't trigger ==0, matching old behavior) ----
        zero_mask = _norm(axis_x, dim=-1) == 0
        if zero_mask.any():
            axis_x = axis_x.clone()
            axis_x[zero_mask] = torch.tensor([1.0, 0.0, 0.0], device=device, dtype=axis_x.dtype)

        # ---- normalize axis_x (legacy NaN behavior) ----
        axis_x = axis_x / _norm(axis_x, dim=-1, keepdim=True)

        # ---- axis_z ----
        axis_z = torch.cross(axis_x, axis_y, dim=-1)

        # ---- apply rotation about y WITHOUT building RotY and matmul (exactly equivalent) ----
        cos_t = torch.cos(angles).to(dtype).unsqueeze(-1)  # [...,1]
        sin_t = torch.sin(angles).to(dtype).unsqueeze(-1)  # [...,1]

        # R = [axis_x, axis_y, axis_z] as columns
        # final = R @ RotY
        new_x = cos_t * axis_x - sin_t * axis_z
        new_y = axis_y
        new_z = sin_t * axis_x + cos_t * axis_z

        return torch.stack((new_x, new_y, new_z), dim=-1)

    else:
        assert isinstance(binormals, np.ndarray) and isinstance(angles, np.ndarray)

        zeros_like = np.zeros_like
        ones_like = np.ones_like
        stack = np.stack
        cross = np.cross

        # ---- axis_y ----
        norm_binormals = _norm(binormals, dim=-1, keepdim=True)
        axis_y = binormals / norm_binormals  # legacy NaN behavior

        # ---- axis_x ----
        axis_x = stack([axis_y[..., 1], -axis_y[..., 0], zeros_like(axis_y[..., 0])], axis=-1)

        zero_mask = _norm(axis_x, dim=-1) == 0
        if np.any(zero_mask):
            axis_x = axis_x.copy()
            axis_x[zero_mask] = np.array([1.0, 0.0, 0.0], dtype=axis_x.dtype)

        axis_x = axis_x / _norm(axis_x, dim=-1, keepdim=True)

        axis_z = cross(axis_x, axis_y)

        # ---- apply RotY (numpy path也用列组合，避免构造 RotY + matmul) ----
        cos_t = np.cos(angles)[..., None]
        sin_t = np.sin(angles)[..., None]

        new_x = cos_t * axis_x - sin_t * axis_z
        new_y = axis_y
        new_z = sin_t * axis_x + cos_t * axis_z

        return stack([new_x, new_y, new_z], axis=-1)
def matrix_to_dexnet_params(matrices: ArrayLike):
    """
    **Input:**
    
    - matrices: torch tensor or numpy array of shape [..., 3, 3], where each matrix is a 3x3 rotation matrix.
    
    **Output:**
    
    - binormals: ArrayLike tensor of shape [..., 3], where each row is the binormal vector.
    - angles: ArrayLike tensor of shape [...], where each element is the angle in radians.
    """
    _module = torch if _ArrayLike_distinguish(matrices) == "torch" else np
    if _module == torch:
        _stack = torch.stack
        _zeros_like = partial(torch.zeros_like, device=matrices.device)
        _cross = partial(torch.cross, dim=-1)
        _einsum = torch.einsum
        _pi = torch.pi
        _clamp = torch.clamp
        _acos = torch.acos
        _copy = torch.clone
    else:
        _stack = np.stack
        _zeros_like = np.zeros_like
        _cross = np.cross
        _einsum = np.einsum
        _pi = np.pi
        _clamp = np.clip
        _acos = np.arccos
        _copy = np.copy
    _norm = _norm_factory(_module)

    # Extract x-axis (approach) and y-axis (binormal) from the rotation matrix
    approachs = matrices[..., :, 0]  # Shape [..., 3], x-axis
    binormals = matrices[..., :, 1]  # Shape [..., 3], y-axis
    
    # Calculate the projection of the binormal vector onto the xy-plane
    axis_y = _copy(binormals)  # Binormal is the y-axis of the new local coordinate frame
    axis_x = _stack([axis_y[..., 1], -axis_y[..., 0], _zeros_like(axis_y[..., 0])], -1)  # [..., 3]
    axis_x /= _norm(axis_x, dim=-1, keepdim=True)  # Normalize x-axis
    axis_y /= _norm(axis_y, dim=-1, keepdim=True)  # Normalize y-axis
    axis_z = _cross(axis_x, axis_y)  # Calculate z-axis as the cross product of x and y [..., 3]

    # Form a new rotation matrix from axis_x, axis_y, and axis_z
    R = _stack([axis_x, axis_y, axis_z], -1)  # [..., 3, 3]
    
    # Transform the original approach vector into the new local coordinate frame
    approachs = _einsum('...ji,...j->...i', R, approachs)  # [..., 3]
    
    # Calculate the rotation angle around the binormal
    cos_t = approachs[..., 0]  # x-component of the approach vector in the new local frame
    sin_t = -approachs[..., 2]  # Negative z-component

    # Compute the angle using arccos and adjust for the correct quadrant
    angles = _acos(_clamp(cos_t, -1.0, 1.0))  # Clamp values for numerical stability
    # judge the sign of sin_t to determine the correct angle
    sin_t_negative_mask = sin_t < 0  # Mask where sin_t is negative

    # Adjust angles for cases where sin_t < 0 to ensure the correct quadrant
    angles[sin_t_negative_mask] = 2 * _pi - angles[sin_t_negative_mask]
    
    return binormals, angles

def rot_dexnet_params(binormal: ArrayLike, angle: ArrayLike, R: ArrayLike):
    '''
    **Input:**
    
    - binormal: torch tensor or numpy array of shape [..., 3].
    
    - angle: torch tensor or numpy array of shape [...].

    - R: torch tensor or numpy array of shape [3, 3] or [..., 3, 3].
    
    **Output:**
    
    - ArrayLike tensor of shape [..., 3] of the new binormal vector.
    - ArrayLike tensor of shape [...] of the new angle.
    '''
    _module = torch if _ArrayLike_distinguish(binormal) == "torch" else np
    if _module == torch:
        _stack = torch.stack
        _cross = partial(torch.cross, dim=-1)
        _matmul = torch.matmul
        _zeros_like = partial(torch.zeros_like, device=binormal.device)
        _pi = torch.pi
        _x_100      = torch.tensor([1.0, 0.0, 0.0], device=binormal.device, dtype=binormal.dtype)
    else:
        _stack = np.stack
        _cross = np.cross
        _matmul = np.matmul
        _zeros_like = np.zeros_like
        _pi = np.pi
        _x_100      = np.array([1.0, 0.0, 0.0], dtype=binormal.dtype)
    _norm = _norm_factory(_module)

    # Normalize the binormals (axis_y)
    axis_y = binormal / _norm(binormal, dim=-1, keepdim=True)

    # Construct axis_x perpendicular to binormal in the xy-plane
    axis_x = _stack([axis_y[..., 1], -axis_y[..., 0], _zeros_like(axis_y[..., 0])], -1)  # [..., 3]
    zero_mask = _norm(axis_x, dim=-1) == 0
    axis_x[zero_mask] = _x_100

    # Normalize axis_x
    axis_x = axis_x / _norm(axis_x, dim=-1, keepdim=True)

    # Compute axis_z as cross product of axis_x and axis_y
    axis_z = _cross(axis_x, axis_y)

    # Stack axis_x, axis_y, and axis_z to form the local rotation matrix (R_local)
    R_local = _stack([axis_x, axis_y, axis_z], -1)  # Shape [..., 3, 3]

    # If R is a single rotation matrix, expand its dimensions to match the batch size
    if R.ndim == 2 and len(binormal.shape[:-1]) > 0:
        # R [3, 3] -> [..., 3, 3]
        R = R.reshape(*[1 for _ in binormal.shape[:-1]], 3, 3)
        R = _module.broadcast_to(R, binormal.shape[:-1] + (3, 3))  # Expand R to match the batch size 

    # Apply the rotation matrix to the local frame (R_local)
    rot_R_local = _matmul(R, R_local)  # Shape [..., 3, 3]

    # Decompose the new matrix into binormals and angles using a compatible version of matrix_to_dexnet_params
    new_binormal, local_angle = matrix_to_dexnet_params(rot_R_local)

    # Calculate the new angle
    new_angle = (local_angle + angle) % (2 * _pi)

    return new_binormal, new_angle

def visualize_grasp_group_collision(gg:GraspGroup):
    from graspnetAPI.utils.utils import create_mesh_box
    def plot_gripper_pro_max(center, R, width, depth, score=1, color=None):
        '''
        Author: chenxi-wang
        
        **Input:**

        - center: numpy array of (3,), target point as gripper center

        - R: numpy array of (3,3), rotation matrix of gripper

        - width: float, gripper width

        - score: float, grasp quality score

        **Output:**

        - open3d.geometry.TriangleMesh
        '''
        x, y, z = center
        height = 0.02
        depth_base = 0.02
        finger_width = 0.01
        tail_length = 0.04
        
        if color is not None:
            color_r, color_g, color_b = color
        else:
            color_r = score # red for high score
            color_g = 0
            color_b = 1 - score # blue for low score
        
        left = create_mesh_box(depth+depth_base+finger_width, finger_width, height)
        right = create_mesh_box(depth+depth_base+finger_width, finger_width, height)
        bottom = create_mesh_box(finger_width, width, height)
        tail = create_mesh_box(tail_length, finger_width, height)

        left_points = np.array(left.vertices)
        left_triangles = np.array(left.triangles)
        left_points[:,0] -= depth_base + finger_width
        left_points[:,1] -= width/2 + finger_width
        left_points[:,2] -= height/2

        right_points = np.array(right.vertices)
        right_triangles = np.array(right.triangles) + 8
        right_points[:,0] -= depth_base + finger_width
        right_points[:,1] += width/2
        right_points[:,2] -= height/2

        bottom_points = np.array(bottom.vertices)
        bottom_triangles = np.array(bottom.triangles) + 16
        bottom_points[:,0] -= finger_width + depth_base
        bottom_points[:,1] -= width/2
        bottom_points[:,2] -= height/2

        tail_points = np.array(tail.vertices)
        tail_triangles = np.array(tail.triangles) + 24
        tail_points[:,0] -= tail_length + finger_width + depth_base
        tail_points[:,1] -= finger_width / 2
        tail_points[:,2] -= height/2

        vertices = np.concatenate([left_points, right_points, bottom_points, tail_points], axis=0)
        vertices = np.dot(R, vertices.T).T + center
        triangles = np.concatenate([left_triangles, right_triangles, bottom_triangles, tail_triangles], axis=0)
        colors = np.array([ [color_r,color_g,color_b] for _ in range(len(vertices))])

        gripper = o3d.geometry.TriangleMesh()
        gripper.vertices = o3d.utility.Vector3dVector(vertices)
        gripper.triangles = o3d.utility.Vector3iVector(triangles)
        gripper.vertex_colors = o3d.utility.Vector3dVector(colors)
        return gripper
    geometry = []
    for i in range(len(gg.grasp_group_array)):
        g = Grasp(gg.grasp_group_array[i])
        geometry.append(plot_gripper_pro_max(g.translation, g.rotation_matrix, g.width, g.depth, g.score))
    return geometry


# endregion

# region: operation of grasp group for numpy and torch, respectively
@deprecated("recommend to use `dexnet_params_to_matrix` instead.")
def batch_dexnet_params_to_matrix(binormals, angles):
    """
    **Input:**
    
    - binormals: numpy array of shape [..., 3] where each entry is a binormal vector.
    - angles: numpy array of shape [...] containing the rotation angles in radians.
    
    **Output:**
    
    - A numpy array of shape [..., 3, 3] where each element is a 3x3 rotation matrix.
    """
    # Ensure binormals have shape [..., 3]
    binormals   = np.asarray(binormals)
    angles      = np.asarray(angles)
    
    # Normalize the binormals (axis_y)
    norm_binormals = np.linalg.norm(binormals, axis=-1, keepdims=True)
    axis_y = binormals / norm_binormals
    
    # Construct axis_x perpendicular to binormal
    axis_x = np.stack([axis_y[..., 1], -axis_y[..., 0], np.zeros_like(axis_y[..., 0])], axis=-1)
    
    # Handle cases where axis_x is zero and replace with [1, 0, 0]
    zero_mask = np.linalg.norm(axis_x, axis=-1) == 0
    axis_x[zero_mask] = np.array([1, 0, 0])
    
    # Normalize axis_x
    axis_x = axis_x / np.linalg.norm(axis_x, axis=-1, keepdims=True)  # Normalize axis_x [..., 3]
    
    # Compute axis_z as cross product of axis_x and axis_y
    axis_z = np.cross(axis_x, axis_y)
    
    # Stack axis_x, axis_y, and axis_z to form the rotation matrix R (initial orthogonal basis)
    R = np.stack([axis_x, axis_y, axis_z], axis=-1)  # Shape [..., 3, 3]
    
    # Apply the rotation around the binormal (y-axis) by the given angle
    cos_t = np.cos(angles)[..., np.newaxis]
    sin_t = np.sin(angles)[..., np.newaxis]
    
    # Create the rotation matrix for each binormal about the y-axis
    rotation_about_y = np.array([
        [cos_t, np.zeros_like(cos_t), sin_t],
        [np.zeros_like(cos_t), np.ones_like(cos_t), np.zeros_like(cos_t)],
        [-sin_t, np.zeros_like(cos_t), cos_t]
    ])  # Shape [3, 3, ...]
    
    # Transpose rotation_about_y to be [..., 3, 3] for broadcasting
    rotation_about_y = np.moveaxis(rotation_about_y, -1, 0)  # Shape [..., 3, 3]
    
    # Final rotation matrix by applying R @ rotation_about_y
    final_rotation_matrices = np.einsum('...ij,...jk->...ik', R, rotation_about_y)
    
    return final_rotation_matrices

@deprecated("recommend to use `matrix_to_dexnet_params` instead.")
def batch_matrix_to_dexnet_params(matrices):
    """
    **Input:**
    
    - matrices: numpy array of shape [..., 3, 3], where each matrix is a 3x3 rotation matrix.
    
    **Output:**
    
    - binormals: numpy array of shape [..., 3], where each row is the binormal vector.
    - angles: numpy array of shape [...], where each element is the angle in radians.
    """
    # Ensure matrices have shape [..., 3, 3]
    matrices = np.asarray(matrices)
    
    # Extract the binormal vectors (second column of the rotation matrices)
    binormals = matrices[..., 1, :]  # Shape [..., 3] binormal vectors
    
    axis_y = binormals  # Binormal is the y-axis in the new frame
    
    # Construct axis_x perpendicular to axis_y in the xy-plane
    axis_x = np.stack([axis_y[..., 1], -axis_y[..., 0], np.zeros_like(axis_y[..., 0])], axis=-1)  # Shape [..., 3]
    
    # Handle cases where axis_x is zero and replace with [1, 0, 0]
    zero_mask = np.linalg.norm(axis_x, axis=-1) == 0
    axis_x[zero_mask] = np.array([1, 0, 0])
    
    # Normalize axis_x
    axis_x = axis_x / np.linalg.norm(axis_x, axis=-1, keepdims=True)  # Normalize axis_x [..., 3]
    
    # Normalize axis_y
    axis_y = axis_y / np.linalg.norm(axis_y, axis=-1, keepdims=True)  # Normalize axis_y [..., 3]
    
    # Compute axis_z as the cross product of axis_x and axis_y
    axis_z = np.cross(axis_x, axis_y)  # Shape [..., 3]
    
    # Stack axis_x, axis_y, and axis_z to form the rotation matrix R [..., 3, 3]
    R = np.stack([axis_x, axis_y, axis_z], axis=-1)  # Shape [..., 3, 3]
    
    # Extract the approach vectors (first column of the matrices)
    approachs = matrices[..., 0, :]  # Shape [..., 3] approach vectors
    
    # Apply the rotation matrix R to the approach vector to get the local approach vector
    approachs_local = np.einsum('...ij,...j->...i', R, approachs)  # Shape [..., 3]
    
    # Calculate the rotation angle around the binormal axis
    cos_t = approachs_local[..., 0]  # x-component of approach vector in local frame
    sin_t = -approachs_local[..., 2]  # z-component of approach vector (negative)
    
    # Compute the angle from the cosine and sine values
    angles = np.arccos(np.clip(cos_t, -1.0, 1.0))  # Clip to ensure numerical stability
    
    # Adjust angles where sin_t < 0 (to ensure the correct quadrant)
    sin_t_negative_mask = sin_t < 0
    angles[sin_t_negative_mask] = 2 * np.pi - angles[sin_t_negative_mask]
    
    return binormals, angles

@deprecated("recommend to use `rot_dexnet_params` instead.")
def batch_rot_dexnet_params(binormal: np.ndarray, angle: np.ndarray, R: np.ndarray):
    '''
    **Input:**
    
    - binormal: numpy array of shape [..., 3], where each entry is a binormal vector.
    
    - angle: numpy array of shape [...], containing the rotation angles in radians.
    
    - R: numpy array of shape [..., 3, 3], where each matrix is a 3x3 rotation matrix.
    
    **Output:**
    
    - A numpy array of shape [..., 3, 3] representing the rotated rotation matrix.
    '''
    # Ensure the inputs are numpy arrays
    binormal = np.asarray(binormal)
    angle = np.asarray(angle)
    R = np.asarray(R)
    
    # Normalize the binormal (axis_y) in the new frame
    axis_y = binormal / np.linalg.norm(binormal, axis=-1, keepdims=True)  # Shape [..., 3]
    
    # Construct axis_x perpendicular to binormal in the xy-plane
    axis_x = np.stack([axis_y[..., 1], -axis_y[..., 0], np.zeros_like(axis_y[..., 0])], axis=-1)  # Shape [..., 3]
    
    # Handle cases where axis_x is zero and replace with [1, 0, 0]
    zero_mask = np.linalg.norm(axis_x, axis=-1) == 0
    axis_x[zero_mask] = np.array([1, 0, 0])
    
    # Normalize axis_x
    axis_x = axis_x / np.linalg.norm(axis_x, axis=-1, keepdims=True)  # Shape [..., 3]
    
    # Compute axis_z as the cross product of axis_x and axis_y
    axis_z = np.cross(axis_x, axis_y)  # Shape [..., 3]
    
    # Stack axis_x, axis_y, and axis_z to form the rotation matrix R_local [..., 3, 3]
    R_local = np.stack([axis_x, axis_y, axis_z], axis=-1)  # Shape [..., 3, 3]
    
    # Repeat R to match the batch size and apply the rotation
    R_repeated = np.broadcast_to(R, (*binormal.shape[:-1], 3, 3))  # Shape [..., 3, 3]
    
    # Apply the rotation matrix R to the local frame using einsum
    rot_R_local = np.einsum('...ij,...jk->...ik', R_repeated, R_local)  # Shape [..., 3, 3]
    
    # Get the new binormal and the local angles
    new_binormal, local_angle = matrix_to_dexnet_params(rot_R_local)
    
    # Return the updated binormal and angle, adjusting the angle by the input angle
    return new_binormal, (local_angle + angle) % (2 * np.pi)

@deprecated("recommend to use `batch_matrix_to_dexnet_params` instead.")
def batch_dexnet_params_to_matrix_torch(binormals: torch.Tensor, angles: torch.Tensor):
    """
    **Input:**
    
    - binormals: torch tensor of shape [..., 3], where each row is a binormal vector.
    - angles: torch tensor of shape [...], containing the rotation angles in radians.
    
    **Output:**
    
    - A torch tensor of shape [..., 3, 3], where each element is a 3x3 rotation matrix.
    """
    device = binormals.device

    # Normalize the binormals (axis_y)
    norm_binormals = torch.norm(binormals, dim=-1, keepdim=True)
    axis_y = binormals / norm_binormals

    # Construct axis_x perpendicular to binormal
    axis_x = torch.stack([axis_y[..., 1], -axis_y[..., 0], torch.zeros_like(axis_y[..., 0])], dim=-1) # [..., 3]

    # Handle cases where axis_x is zero and replace with [1, 0, 0]
    zero_mask = torch.norm(axis_x, dim=-1) == 0 
    axis_x[zero_mask] = torch.tensor([1.0, 0.0, 0.0], device=device)

    # Normalize axis_x
    axis_x = axis_x / torch.norm(axis_x, dim=-1, keepdim=True) # Normalize x-axis

    # Compute axis_z as cross product of axis_x and axis_y
    axis_z = torch.cross(axis_x, axis_y, dim=-1)

    # Stack axis_x, axis_y, and axis_z to form the rotation matrix R (initial orthogonal basis)
    R = torch.stack([axis_x, axis_y, axis_z], dim=-1)  # Shape [..., 3, 3]

    # Apply the rotation around the binormal (y-axis) by the given angle
    cos_t = torch.cos(angles)
    sin_t = torch.sin(angles)

    # Create the rotation matrix for each binormal about the y-axis
    rotation_about_y = torch.stack([
        torch.stack([cos_t,                                     torch.zeros_like(cos_t, device=device), sin_t], dim=-1),
        torch.stack([torch.zeros_like(cos_t, device=device),    torch.ones_like(cos_t, device=device),  torch.zeros_like(cos_t, device=device)], dim=-1),
        torch.stack([-sin_t,                                    torch.zeros_like(cos_t),                cos_t], dim=-1)
    ], dim=-2)  # Shape [..., 3, 3]

    # Final rotation matrix by applying R @ rotation_about_y
    final_rotation_matrices = torch.matmul(R, rotation_about_y)

    return final_rotation_matrices

@deprecated("recommend to use `matrix_to_dexnet_params` instead.")
def batch_matrix_to_dexnet_params_torch(matrices):
    """
    **Input:**
    
    - matrices: torch tensor of shape [..., 3, 3], where each matrix is a 3x3 rotation matrix.
    
    **Output:**
    
    - binormals: torch tensor of shape [..., 3], where each row is the binormal vector.
    - angles: torch tensor of shape [...], where each element is the angle in radians.
    """
    # 提取旋转矩阵的 x 轴 (approach) 和 y 轴 (binormal)
    approachs = matrices[..., :, 0]  # Shape [..., 3], x轴
    binormals = matrices[..., :, 1]  # Shape [..., 3], y轴
    
    # 计算垂直于 y 轴在 xy 平面的投影向量
    axis_y = binormals  # Binormal 是新的局部坐标系的 y 轴
    axis_x = torch.stack([axis_y[..., 1], -axis_y[..., 0], torch.zeros_like(axis_y[..., 0])], dim=-1)  # [..., 3] 在 xy 平面的向量
    axis_x = axis_x / torch.norm(axis_x, dim=-1, keepdim=True)  # 归一化 x 轴
    axis_y = axis_y / torch.norm(axis_y, dim=-1, keepdim=True)  # 归一化 y 轴
    axis_z = torch.cross(axis_x, axis_y, dim=-1)  # 计算 z 轴为 x 轴和 y 轴的叉乘 [..., 3]

    # 组合 x 轴, y 轴 和 z 轴形成新的旋转矩阵 R
    R = torch.stack([axis_x, axis_y, axis_z], dim=-1)  # [..., 3, 3]
    
    # 将原始的 approach 向量转换到新的局部坐标系
    approachs = torch.einsum('...ji,...j->...i', R, approachs)  # [..., 3]
    
    # 计算绕 binormal 的旋转角度
    cos_t = approachs[..., 0]  # 在新的局部坐标系中 approach 向量的 x 分量
    sin_t = -approachs[..., 2]  # z 分量的负值

    # 计算旋转角度
    angles = torch.acos(torch.clamp(cos_t, -1.0, 1.0))  # 使用 torch.clamp 限制值范围以保证数值稳定性
    sin_t_negative_mask = sin_t < 0  # sin_t < 0 的掩码

    # 调整 sin_t < 0 时的角度，确保正确的象限
    angles[sin_t_negative_mask] = 2 * torch.pi - angles[sin_t_negative_mask]
    
    return binormals, angles

@deprecated("recommend to use `rot_dexnet_params` instead.")
def batch_rot_dexnet_params_torch(binormal: torch.Tensor, angle: torch.Tensor, R: torch.Tensor):
    '''
    **Input:**
    
    - binormal: torch tensor of shape [..., 3].
    
    - angle: torch tensor of shape [...].

    - R: torch tensor of shape [3, 3] or [..., 3, 3].
    
    **Output:**
    
    - torch tensor of shape [..., 3] of the new binormal vector.
    - torch tensor of shape [...] of the new angle.
    '''
    # Ensure the input tensors are on the same device
    device = binormal.device

    # Normalize the binormals (axis_y)
    axis_y = binormal / torch.norm(binormal, dim=-1, keepdim=True)

    # Construct axis_x perpendicular to binormal in the xy-plane
    axis_x = torch.stack([axis_y[..., 1], -axis_y[..., 0], torch.zeros_like(axis_y[..., 0], device=device)], dim=-1) # [..., 3]
    axis_x = axis_x / torch.norm(axis_x, dim=-1, keepdim=True)

    # Compute axis_z as cross product of axis_x and axis_y
    axis_z = torch.cross(axis_x, axis_y, dim=-1)

    # Stack axis_x, axis_y, and axis_z to form the local rotation matrix (R_local)
    R_local = torch.stack([axis_x, axis_y, axis_z], dim=-1)  # Shape [..., 3, 3]

    # If R is a single rotation matrix, expand its dimensions to match the batch size
    if R.dim() == 2 and len(binormal.shape[:-1]) > 0:
        R = R.reshape(*[1 for _ in len(binormal.shape[:-1])], 3, 3)
        R = R.expand(binormal.shape[:-1] + (1, 1))  # Expand R to match the batch size

    # Apply the rotation matrix to the local frame (R_local)
    rot_R_local = torch.matmul(R, R_local)  # Shape [..., 3, 3]

    # Decompose the new matrix into binormals and angles using a torch-based version of matrix_to_dexnet_params
    new_binormal, local_angle = batch_matrix_to_dexnet_params_torch(rot_R_local)

    # Calculate the new angle
    new_angle = (local_angle + angle) % (2 * torch.pi)

    return new_binormal, new_angle
# endregion

# region: operation of close fingers in numpy
def toggle_score_fric_coefs(value:np.ndarray):
    toggled = np.zeros_like(value)
    toggled[value>=0] = 1.1 - value
    toggled[value<0]  = -1
    return toggled

def close_finger(dexgrasp:ParallelJawPtGrasp3D, dexmodel:GraspableObject3D, approach_dist=0.5):
    from graspnetAPI.utils.dexnet.grasping.grasp import Grasp
    # compute num samples to use based on sdf resolution

    # get grasp endpoints in sdf frame
    g1_world, g2_world = dexgrasp.endpoints
    g1_world = g1_world - dexgrasp.axis * 0.2
    g2_world = g2_world + dexgrasp.axis * 0.2
    approach_dist = np.linalg.norm(g1_world - g2_world) / 2

    # check for contact along approach
    Sdf3D.transform_pt_obj_to_grid
    approach_dist_grid = dexmodel.sdf.transform_pt_obj_to_grid(approach_dist)
    num_approach_samples = int(Grasp.samples_per_grid * approach_dist_grid / 2)  # at least 1 sample per grid
    num_approach_samples = num_approach_samples // 4
    approach_loa1 = ParallelJawPtGrasp3D.create_line_of_action(g1_world, dexgrasp.axis, approach_dist, dexmodel,
                                                                num_approach_samples, min_width=0)
    approach_loa2 = ParallelJawPtGrasp3D.create_line_of_action(g2_world, -dexgrasp.axis, approach_dist, dexmodel,
                                                                num_approach_samples, min_width=0)
    # c1_found, c1 = ParallelJawPtGrasp3D.find_contact(approach_loa1, dexmodel, strict=False)
    c1_found, c1 = find_contact(approach_loa1, dexmodel, strict=True)
    c2_found, c2 = find_contact(approach_loa2, dexmodel, strict=True)

    contacts_found = c1_found and c2_found
    return contacts_found, [c1, c2]

    approach_collision = c1_found or c2_found
    if approach_collision:
        return False, None

def batch_close_fingers(endpoints:np.ndarray, axis:np.ndarray, dexmodel:GraspableObject3D):
    """
    endpoints: np.ndarray of shape [2, B, 3]
    axis: np.ndarray of shape [B, 3]
    dexmodel: GraspableObject3D
    """
    from graspnetAPI.utils.dexnet.grasping.grasp import Grasp
    from scipy.signal import argrelextrema
    sdf_:Sdf3D = dexmodel.sdf

    def create_lines(start, axis, length, num_samples, convert_grid=True):
        if isinstance(length, float):
            length = np.ones(start.shape[0]) * length
        t = np.linspace(0, 1, num=num_samples, endpoint=True).reshape(1, num_samples, 1) # [1, num_samples, 1]
        t = np.tile(t, [start.shape[0], 1, 3])*((length)[:, np.newaxis, np.newaxis]) # [B, num_samples, 3]
        steps = axis[:, np.newaxis, :] * t # [B, num_samples, 3]

        lines_of_action = start[:, np.newaxis, :] + steps # [B, num_samples, 3]
        if convert_grid:
            lines_of_action = transform_pt_obj_to_grid(lines_of_action)
        return lines_of_action
    
    def transform_pt_obj_to_grid(pt_obj):
        """
        pt_obj: np.ndarray of shape [..., 3]
        """
        return np.einsum("ij,...j->...i", sdf_.T_world_grid_.matrix[:3,:3], pt_obj) + sdf_.T_world_grid_.translation

    def transform_pt_grid_to_obj(pt_grid):
        """
        pt_grid: np.ndarray of shape [..., 3]
        """
        return np.einsum("ij,...j->...i", sdf_.T_grid_world_.matrix[:3,:3], pt_grid) + sdf_.T_grid_world_.translation

    def first_extrema_less(sdf_val:np.ndarray):
        B = sdf_val.shape[0]
        rlt = np.zeros(B, dtype=np.int32)
        diff = np.diff(sdf_val, axis=1) # [B, num_samples]
        minima_mask = np.hstack((np.zeros((B,1), np.bool_), (diff[:, :-1] < 0) & (diff[:, 1:] > 0), (np.zeros((B,1), np.bool_)))) # [B, num_samples]
        minima_mask = np.logical_and(minima_mask, sdf_val < sdf_.surface_thresh_) # [B, num_samples] exclude the points that are too far from the surface
        has_extrema = np.any(minima_mask, axis=1)
        rlt[has_extrema]                 = (np.argmax(minima_mask, axis=-1))[has_extrema] 
        rlt[np.logical_not(has_extrema)] = (np.argmin(sdf_val, axis=-1))[np.logical_not(has_extrema)]
        return rlt

    def get_closest(ind, approach_loa:np.ndarray, sdf_val:np.ndarray):
        closest = approach_loa[np.arange(approach_loa.shape[0]), ind] # [B, 3]
        closest_val = sdf_val[np.arange(sdf_val.shape[0]), ind] # [B]
        return closest, closest_val

    def find_closest(start, axis, direction, approach_closing, num_approach_samples):
        direction = 1 if direction else -1
        approach_loa = create_lines(start, direction * axis, approach_closing, num_approach_samples) # [B, num_samples, 3]
        sdf_val = batch_signed_distance(sdf_, approach_loa) # [B, num_samples]
        first_extrama = first_extrema_less(np.abs(sdf_val))
        closest = approach_loa[np.arange(approach_loa.shape[0]), first_extrama] # [B, 3]
        closest_val = sdf_val[np.arange(sdf_val.shape[0]), first_extrama] # [B]

        return (first_extrama, closest, closest_val)

    ###
    # 第一轮按粗的间隔（间隔=surface_thresh*0.8）找，如果能找到两个不重合的点，跳出。
    # 如果失败，则根据找到的点，以间隔=surface_thresh*0.2，范围为前后一个offset来找。
    #   如果找到两个不重合的点，跳出。
    #   如果失败，则返回失败。
    ###
    step = sdf_.surface_thresh_ * 1.0
    g1_world = endpoints[0] - axis * step * 2# [B, 3]
    g2_world = endpoints[1] + axis * step * 2# [B, 3]
    g_dist = np.linalg.norm(g1_world - g2_world, axis=-1) # [B]
    num_approach_samples = int(np.mean(g_dist) / step) + 1
    num_approach_samples = max(num_approach_samples, 10)  # always at least 10 samples

    # ITER 1
    closing_loa = create_lines(g1_world, axis, g_dist, num_approach_samples) # [B, num_samples, 3]
    sdf_val = batch_signed_distance(sdf_, closing_loa) # [B, num_samples]
    num_samples = sdf_val.shape[1]
    first_extrama_1 = first_extrema_less(np.abs(sdf_val))                               # [B]
    first_extrama_2 = num_samples - first_extrema_less(np.abs(sdf_val)[:, ::-1]) - 1    # [B]
    closest_1, closest_val_1 = get_closest(first_extrama_1, closing_loa, sdf_val)
    closest_2, closest_val_2 = get_closest(first_extrama_2, closing_loa, sdf_val)
    result1 = (first_extrama_1, closest_1, closest_val_1)
    result2 = (first_extrama_2, closest_2, closest_val_2)

    found = np.ones_like(g_dist, np.bool_) # [B]
    closest_point_1 = transform_pt_grid_to_obj(result1[1]) # [B, 3]
    closest_point_2 = transform_pt_grid_to_obj(result2[1]) # [B, 3]

    ok_indices = first_extrama_1 < first_extrama_2 # [B]
    if np.all(ok_indices):
        pass
    else:
        # ITER 2
        not_ok_indices = np.where(~ok_indices)[0]
        notok_closest_point_1 = closest_point_1[not_ok_indices]
        notok_closest_point_2 = closest_point_2[not_ok_indices]
        notok_axis = axis[not_ok_indices]
        division = 2
        substep = (step/division)
        result1 = find_closest(notok_closest_point_1 - notok_axis * substep*division, notok_axis, True,  substep*division*2, division*2+1)
        result2 = find_closest(notok_closest_point_2 + notok_axis * substep*division, notok_axis, False, substep*division*2, division*2+1)

        found[not_ok_indices] = np.linalg.norm(result1[1] - result2[1], axis=-1) > 0.2 # [B]
        closest_point_1[not_ok_indices] = transform_pt_grid_to_obj(result1[1])
        closest_point_2[not_ok_indices] = transform_pt_grid_to_obj(result2[1])

    return found, [closest_point_1, closest_point_2] # [B, 3]

def batch_signed_distance(sdf_:Sdf3D, coords:np.ndarray):
    """Returns the signed distance at the given coordinates, interpolating
    if necessary.

    Parameters
    ----------
    coords : :obj:`numpy.ndarray` of int
        [..., 3]
        coordinates in the grid.

    Returns
    -------
    values
        [...]
        The signed distance at the given coords (interpolated).

    Raises
    ------
    IndexError
        If the coords vector does not have three entries.
    """
    sd = np.zeros(coords.shape[:-1]) # [...]

    out_of_bounds = (np.array(coords < 0).any(axis=-1) |  
                np.array(coords >= sdf_.dims_).any(axis=-1)) # [...]
    ### calculate SD for the points that are out of bounds
    surface = sdf_.surface_for_signed_val
    for i in range(max(0, len(coords.shape) - 1)):
        surface = np.expand_dims(surface, axis=-2).repeat(coords.shape[i], axis=-2)
    # [N, ..., 3]
    closest_surface_coord = sdf_.surface_for_signed_val[np.argmin(np.linalg.norm(surface - coords, axis=-1), axis=0)] # [..., 3]
    # obj_closest_surface_coord = np.einsum("ij,...j->...i", sdf_.T_grid_world_.matrix[:3,:3], closest_surface_coord) +\
    #                             sdf_.T_grid_world_.translation
    # obj_coord = np.einsum("ij,...j->...i", sdf_.T_grid_world_.matrix[:3,:3], coords) + sdf_.T_grid_world_.translation
    sd[out_of_bounds] = (np.linalg.norm(
                            np.einsum("ij,...j->...i", sdf_.T_grid_world_.matrix[:3,:3], closest_surface_coord - coords), axis=-1) + \
                        sdf_.data[closest_surface_coord[..., 0], closest_surface_coord[..., 1], closest_surface_coord[..., 2]])[out_of_bounds]

    ### calculate SD for the points that are not out of bounds
    # snap to grid dims
    coords_buf_ = np.zeros_like(coords)
    coords_buf_[..., 0] = np.clip(coords[..., 0], 0, sdf_.dims_[0] - 1)
    coords_buf_[..., 1] = np.clip(coords[..., 1], 0, sdf_.dims_[1] - 1)
    coords_buf_[..., 2] = np.clip(coords[..., 2], 0, sdf_.dims_[2] - 1)

    points_buf_ = np.zeros((*coords.shape[:-1], Sdf3D.num_interpolants, 3), np.int64) # [..., 8, 3]
    min_coords = np.floor(coords_buf_) # [..., 3]
    max_coords = min_coords + 1  # assumed to be on grid # [..., 3]
    min_coords = np.expand_dims(min_coords, axis=-2).repeat(4, axis=-2) # [..., 4, 3]
    max_coords = np.expand_dims(max_coords, axis=-2).repeat(4, axis=-2) # [..., 4, 3]

    points_buf_[..., Sdf3D.min_coords_x, 0] = min_coords[..., 0]
    points_buf_[..., Sdf3D.max_coords_x, 0] = max_coords[..., 0]
    points_buf_[..., Sdf3D.min_coords_y, 1] = min_coords[..., 1]
    points_buf_[..., Sdf3D.max_coords_y, 1] = max_coords[..., 1]
    points_buf_[..., Sdf3D.min_coords_z, 2] = min_coords[..., 2]
    points_buf_[..., Sdf3D.max_coords_z, 2] = max_coords[..., 2]

    _out_of_bounds = (np.array(points_buf_ < 0).any(axis=-1) |  
                        np.array(points_buf_ >= sdf_.dims_).any(axis=-1)) # [...]
    points_buf_[_out_of_bounds] = 0
    values = sdf_.data_[points_buf_[..., 0], points_buf_[..., 1], points_buf_[..., 2]] # [..., 8]
    values[_out_of_bounds] = 0
    coords_buf_ = np.expand_dims(coords_buf_, axis=-2).repeat(8, axis=-2) # [..., 8, 3]
    weights = np.prod(-np.abs(points_buf_ - coords_buf_) + 1, axis=-1) # [..., 8]
    sd[~out_of_bounds] = np.sum(values * weights, axis=-1)[~out_of_bounds] # [...]

    return sd

def find_contact(line_of_action, obj:GraspableObject3D, strict=False):
    """
    Find the point at which a point traveling along a given line of action hits a surface.

    Parameters
    ----------
    line_of_action : :obj:`list` of 3x1 :obj:`numpy.ndarray`
        the points visited as the fingers close (grid coords)
    obj : :obj:`GraspableObject3D`
        to check contacts on
    vis : bool
        whether or not to display the contact check (for debugging)

    Returns
    -------
    contact_found : bool
        whether or not the point contacts the object surface
    contact : :obj:`Contact3D`
        found along line of action (None if contact not found)
    """
    import matplotlib.pyplot as plt
    contact_found = False
    pt_zc = None
    pt_zc_world = None
    contact = None
    num_pts = len(line_of_action)
    sdf_here = 0
    sdf_before = 0
    pt_grid = None
    pt_before = None

    sdf_:Sdf3D = obj.sdf
    sdf_vals = batch_signed_distance(sdf_, np.array(line_of_action))
    
    i = np.argmin(np.abs(sdf_vals))
    if np.abs(sdf_vals[i]) > sdf_.surface_thresh_:
        return False, None
    else:
        contact_found = True

    # quadratic approximation to find actual zero crossing
    pt_before_before    = line_of_action[i-2]
    pt_before           = line_of_action[i-1]
    sdf_before_before   = sdf_vals[i - 2]
    sdf_before          = sdf_vals[i - 1]
    pt_grid             = line_of_action[i]
    pt_zc = line_of_action[i]
    # if i == 0:
    #     pt_after = line_of_action[i + 1]
    #     sdf_after = sdf_vals[i + 1]
    #     pt_after_after = line_of_action[i + 2]
    #     sdf_after_after = sdf_vals[i + 2]
    #     pt_zc = Sdf3D.find_zero_crossing_quadratic(pt_grid, sdf_here, pt_after, sdf_after, pt_after_after,
    #                                                 sdf_after_after)
    #     # contact not yet found if next sdf value is smaller
    #     if pt_zc is None or np.abs(sdf_after) < np.abs(sdf_here):
    #         contact_found = False
    # elif i == len(line_of_action) - 1:
    #     pt_zc = Sdf3D.find_zero_crossing_quadratic(pt_before_before, sdf_before_before, pt_before,
    #                                                 sdf_before, pt_grid, sdf_here)
    #     if pt_zc is None:
    #         contact_found = False
    # else:
    #     pt_after = line_of_action[i + 1]
    #     sdf_after = obj.sdf[pt_after]
    #     pt_zc = Sdf3D.find_zero_crossing_quadratic(pt_before, sdf_before, pt_grid, sdf_here, pt_after,
    #                                                 sdf_after)
    #     # contact not yet found if next sdf value is smaller
    #     if pt_zc is None or np.abs(sdf_after) < np.abs(sdf_here):
    #         contact_found = False
    if contact_found:
        pt_zc_world = obj.sdf.transform_pt_grid_to_obj(pt_zc)
        in_direction_grid = line_of_action[-1] - line_of_action[0]
        in_direction_grid = in_direction_grid / np.linalg.norm(in_direction_grid)
        in_direction = obj.sdf.transform_pt_grid_to_obj(in_direction_grid, direction=True)
        contact = Contact3D(obj, pt_zc_world, in_direction=in_direction)
        if contact.normal is None:
            contact_found = False
    return contact_found, contact

def collision_detection_for_rawscene(graspgroup_list:list[GraspGroup]|GraspGroup, scene_points, outlier=0.05, empty_thresh=10):
    '''
    **Input:**
    
    - graspgroup_list: [(k1, 17), (k2, 17), ..., (kn, 17)] in camera coordinate, each graspgroup must share the same grasp center
    
    - scene_points: (Ns, 3) in camera coordinate
    
    - outlier: float, used to compute workspace mask
    
    - empty_thresh: int, 'num_inner_points < empty_thresh' means empty grasp

    - return_dexgrasps: bool, return grasps in dex-net format while True
    
    **Output:**
    
    - collsion_mask_list: [(k1,), (k2,), ..., (kn,)]

    - empty_mask_list: [(k1,), (k2,), ..., (kn,)]
    '''
    if isinstance(graspgroup_list, GraspGroup):
        graspgroup_list = [graspgroup_list]
    assert all([isinstance(graspgroup, GraspGroup) for graspgroup in graspgroup_list]), 'graspgroup_list must be a list of GraspGroup'

    height = 0.02
    depth_base = 0.02
    finger_width = 0.01
    neighbor_diameter = 0.08
    collision_mask_list = list()
    empty_mask_list = list()
    graspgroup_num = len(graspgroup_list)

    for i in range(graspgroup_num):
        if len(graspgroup_list[i]) == 0:
            collision_mask_list.append(list())
            empty_mask_list.append(list())
            continue

        ## parse grasp parameters
        grasps = graspgroup_list[i]
        grasp_points = grasps.translations
        grasp_poses = grasps.rotation_matrices
        grasp_depths = grasps.depths
        grasp_widths = grasps.widths
        
        ## crop scene, remove outlier
        xmin, xmax = np.min(grasp_points[:, 0], axis=0) - neighbor_diameter, np.max(grasp_points[:, 0], axis=0) + neighbor_diameter
        ymin, ymax = np.min(grasp_points[:, 1], axis=0) - neighbor_diameter, np.max(grasp_points[:, 1], axis=0) + neighbor_diameter
        zmin, zmax = np.min(grasp_points[:, 2], axis=0) - neighbor_diameter, np.max(grasp_points[:, 2], axis=0) + neighbor_diameter
        xlim = ((scene_points[:,0] > xmin-outlier) & (scene_points[:,0] < xmax+outlier))
        ylim = ((scene_points[:,1] > ymin-outlier) & (scene_points[:,1] < ymax+outlier))
        zlim = ((scene_points[:,2] > zmin-outlier) & (scene_points[:,2] < zmax+outlier))
        workspace = scene_points[xlim & ylim & zlim] # [N, 3]
        
        # transform scene to gripper frame
        target = (workspace[np.newaxis,:,:] - grasp_points[:,np.newaxis,:]) # [M, N, 3]
        target = np.matmul(target, grasp_poses)

        # compute collision mask
        mask1 = ((target[:,:,2]>-height/2) & (target[:,:,2]<height/2))
        mask2 = ((target[:,:,0]>-depth_base) & (target[:,:,0]<grasp_depths[:,np.newaxis]))
        mask3 = (target[:,:,1]>-(grasp_widths[:,np.newaxis]/2+finger_width))
        mask4 = (target[:,:,1]<-grasp_widths[:,np.newaxis]/2)
        mask5 = (target[:,:,1]<(grasp_widths[:,np.newaxis]/2+finger_width))
        mask6 = (target[:,:,1]>grasp_widths[:,np.newaxis]/2)
        mask7 = ((target[:,:,0]>-(depth_base+finger_width)) & (target[:,:,0]<-depth_base))
        
        left_mask   = (mask1 & mask2 & mask3 & mask4)     # 在左手指内
        right_mask  = (mask1 & mask2 & mask5 & mask6)    # 在右手指内
        bottom_mask = (mask1 & mask3 & mask5 & mask7)   # 在底部内
        inner_mask  = (mask1 & mask2 &(~mask4) & (~mask6)) # 在闭合立方体内
        collision_mask = np.any((left_mask | right_mask | bottom_mask), axis=-1)
        empty_mask = (np.sum(inner_mask, axis=-1) < empty_thresh)
        collision_mask = (collision_mask | empty_mask)
        collision_mask_list.append(collision_mask)
        empty_mask_list.append(empty_mask)
    
    return collision_mask_list, empty_mask_list

# endregion

class ContactGrasp():
    GRASP_ARRAY_LEN = 11 # score(1), height(1), depth(1), contact_points(6), approach_angle(1), object_id(1)
    _WIDTH_REDUNDANT = 0.00

    def __init__(self, *args):
        '''
        **Input:**

        - args can be a numpy array or tuple of the score(1), height(1), depth(1), contact_points(6), approach_angle(1), object_id(1).

        - the format of numpy array is [score, height, depth, contact_points, approach_angle, object_id] - the length of the numpy array is ContactGrasp.GRASP_ARRAY_LEN.

        - the length of the numpy array is ContactGrasp.GRASP_ARRAY_LEN.
        '''
        if len(args) == 0:
            self.grasp_array = np.array([0, 0.02, 0.02, 0, 0.01, 0, 0, -0.01 , 0, 0, -1], dtype = np.float64)
        elif len(args) == 1:
            if type(args[0]) == np.ndarray:
                assert args[0].shape == (ContactGrasp.GRASP_ARRAY_LEN,)
                self.grasp_array = copy.deepcopy(args[0])
            else:
                raise TypeError('if only one arg is given, it must be np.ndarray.')
        elif len(args) == 7:
            score, height, depth, contact_points, approach_angle, object_id = args
            self.grasp_array = np.concatenate([np.array((score, height, depth)), contact_points.reshape(-1), approach_angle, object_id])
        else:
            raise ValueError('only 1 or 7 arguments are accepted')

    @property
    def score(self):
        '''
        **Output:**

        - float of the score.
        '''
        return self.grasp_array[0]
    
    @score.setter
    def score(self, score:float):
        '''
        **Input:**

        - score: float of the score.
        '''
        self.grasp_array[0] = score

    @property
    def height(self):
        '''
        **Output:**

        - float of the height.
        '''
        return self.grasp_array[1]
    
    @height.setter
    def height(self, height:float):
        '''
        **Input:**

        - height: float of the height.
        '''
        self.grasp_array[1] = height

    @property
    def depth(self):
        '''
        **Output:**

        - float of the depth.
        '''
        return self.grasp_array[2]
    
    @depth.setter
    def depth(self, depth:float):
        '''
        **Input:**

        - depth: float of the depth.
        '''
        self.grasp_array[2] = depth

    @property
    def contact_points(self):
        '''
        **Output:**

        - numpy array of shape (2, 3) of the contact points.
        '''
        return self.grasp_array[3:9].reshape((2, 3))
    
    @contact_points.setter
    def contact_points(self, contact_points:np.ndarray):
        '''
        **Input:**

        - contact_points: numpy array of shape (2, 3) of the contact points.
        '''
        self.grasp_array[3:9] = contact_points.reshape(-1)

    @property
    def approach_angle(self):
        '''
        **Output:**

        - float of the approach angle.
        '''
        return self.grasp_array[9]
    
    @approach_angle.setter
    def approach_angle(self, approach_angle:float):
        '''
        **Input:**

        - approach_angle: float of the approach angle.
        '''
        self.grasp_array[9] = approach_angle

    @property
    def object_id(self):
        '''
        **Output:**

        - int of the object id.
        '''
        return self.grasp_array[10]
    
    @object_id.setter
    def object_id(self, object_id:int):
        '''
        **Input:**

        - object_id: int of the object id.
        '''
        self.grasp_array[10] = object_id
    
    def transform(self, T):
        '''
        **Input:**

        - T: np.array of shape (4, 4)
        
        **Output:**

        - ContactGraspGroup instance after transformation, the original ContactGraspGroup will also be changed.
        '''
        _grasp_array = transform_contact_grasp(self.grasp_array, T)
        self.grasp_array = _grasp_array
        return self
    
    def to_grasp(self):
        grasp = Grasp()

        score = self.score
        width = np.linalg.norm(self.contact_points[0] - self.contact_points[1]) + ContactGrasp._WIDTH_REDUNDANT # (6)
        height = self.height
        depth  = self.depth

        y_axis = self.contact_points[1] - self.contact_points[0] # (3)
        R = dexnet_params_to_matrix(y_axis, self.approach_angle) # (3, 3)
        x_axis = R[:,0]
        # z_axis = np.cross(self.approach_angle, y_axis) # (-1, 3)
        # x_axis = np.cross(y_axis, z_axis) # (-1, 3)
        # R = np.stack([x_axis, y_axis, z_axis], axis = 1) # (-1, 3, 3)

        contact_center = np.mean(self.contact_points, axis = 0) # (3)
        translations = contact_center - x_axis * depth

        object_ids = self.object_id

        grasp_array = np.array([score, width, height, depth, *list(R.reshape(-1)), *list(translations), object_ids]) # (ContactGrasp.GRASP_ARRAY_LEN)
        grasp.grasp_array = grasp_array

        return grasp

    def to_open3d_geometry(self, color=None, contact_point_only=False):
        '''
        **Input:**

        - color: optional, tuple of shape (3) denotes (r, g, b), e.g., (1,0,0) for red

        **Ouput:**

        - list of open3d.geometry.Geometry of the gripper.
        '''
        # create 2 spheres at the contact points with open3d
        contact_points = self.contact_points
        # ctt_0 = o3d.geometry.TriangleMesh.create_sphere(radius=0.001).translate(contact_points[0]).paint_uniform_color([1,0,0])
        # ctt_1 = o3d.geometry.TriangleMesh.create_sphere(radius=0.001).translate(contact_points[1]).paint_uniform_color([0,1,0])
        ctt_0 = o3d.geometry.TriangleMesh.create_box(width=0.002, height=0.002, depth=0.002).translate(contact_points[0] - np.array([0.001, 0.001, 0.001])).paint_uniform_color([1,0,0])
        ctt_1 = o3d.geometry.TriangleMesh.create_box(width=0.002, height=0.002, depth=0.002).translate(contact_points[1] - np.array([0.001, 0.001, 0.001])).paint_uniform_color([0,1,0])

        # grasp = self.to_grasp()
        grasp = convert_cttgg_to_gg(self.grasp_array)

        mesh = o3d.geometry.TriangleMesh()
        if not contact_point_only:
            mesh += plot_gripper_pro_max(get_attr_grasp_group(grasp, "translations"), 
                                         get_attr_grasp_group(grasp, "rotation_matrices"), 
                                         get_attr_grasp_group(grasp, "widths"), 
                                         get_attr_grasp_group(grasp, "depths"), 
                                         score = get_attr_grasp_group(grasp, "scores"), 
                                         color = color)

        mesh += ctt_0
        mesh += ctt_1

        return mesh

class ContactGrasp2D():
    """
    接触点投影、分数
    """
    pass

class ContactGraspGroupWithIndices():
    def __init__(self, grasp_group:"ContactGraspGroup", indices:np.ndarray):
        '''
        **Input:**

        - grasp_group: ContactGraspGroup instance.

        - indices: numpy array of shape (N, 4) of the indices. 
        '''
        assert len(grasp_group) == indices.shape[0], 'grasp_group and indices must have the same length.'
        self.grasp_group = grasp_group
        self.indices = indices

    def __len__(self):
        return len(self.grasp_group)
    
    def __getitem__(self, index):
        '''
        **Input:**

        - index: int, slice, list or np.ndarray.

        **Output:**

        - if index is int, return ContactGrasp instance.

        - if index is slice, np.ndarray or list, return ContactGraspGroup instance.
        '''
        if type(index) == int:
            return self.grasp_group[index], self.indices[index]
        elif type(index) == slice:
            return ContactGraspGroupWithIndices(self.grasp_group[index], self.indices[index])
        elif type(index) == np.ndarray:
            return ContactGraspGroupWithIndices(self.grasp_group[index], self.indices[index])
        elif isinstance(index, (list, tuple)):
            return ContactGraspGroupWithIndices(self.grasp_group[index], self.indices[index])
        else:
            raise TypeError('unknown type "{}" for calling __getitem__ for ContactGraspGroupWithIndices'.format(type(index)))

    def save(self, directory:str, name:str):
        '''
        **Input:**

        - filename: str of the file name.
        '''
        os.makedirs(directory, exist_ok=True)
        ctt_grasp_group_file_path = os.path.join(directory, name + '_labels.npy')
        indices_file_path = os.path.join(directory, name + '_labels_indices.npy')
        self.grasp_group.save_npy(ctt_grasp_group_file_path)
        np.save(indices_file_path, self.indices)

    @classmethod
    def load(self, directory:str, name:str):
        '''
        **Input:**

        - filename: str of the file name.
        '''
        ctt_grasp_group_file_path = os.path.join(directory, name + '_labels.npy')
        indices_file_path = os.path.join(directory, name + '_labels_indices.npy')
        grasp_group = ContactGraspGroup(ctt_grasp_group_file_path)
        indices = np.load(indices_file_path)
        return ContactGraspGroupWithIndices(grasp_group, indices)

class ContactGraspGroup():

    GRASP_ARRAY_LEN = 11 # score(1), height(1), depth(1), contact_points(6), approach_angle(1), object_id(1)
    def __init__(self, 
                 grasp_group_array:Optional[np.ndarray|str|int] = None):
        '''
        **Input:**

        - args can be (1) nothing (2) numpy array of grasp group array (3) str of the npy file.
        '''
        if grasp_group_array is None:
            _grasp_group_array = np.zeros((0, self.GRASP_ARRAY_LEN), dtype=np.float64)
        elif isinstance(grasp_group_array, int):
            _grasp_group_array = np.zeros((grasp_group_array, self.GRASP_ARRAY_LEN), dtype=np.float64)
        elif isinstance(grasp_group_array, np.ndarray):
            _grasp_group_array = grasp_group_array
        elif isinstance(grasp_group_array, str):
            _grasp_group_array = np.load(grasp_group_array)
        else:
            raise ValueError('args must be nothing, numpy array or string.')
        self._grasp_group_array:np.ndarray  = _grasp_group_array

    def __len__(self):
        '''
        **Output:**

        - int of the length.
        '''
        return len(self._grasp_group_array)

    def __repr__(self):
        repr = '----------\nContactGrasp Group, Number={}:\n'.format(self.__len__())
        return repr
        if self.__len__() <= 6:
            for grasp_array in self._grasp_group_array:
                repr += ContactGrasp(grasp_array).__repr__() + '\n'
        else:
            for i in range(3):
                repr += ContactGrasp(self._grasp_group_array[i]).__repr__() + '\n'
            repr += '......\n'
            for i in range(3):
                repr += ContactGrasp(self._grasp_group_array[-(3-i)]).__repr__() + '\n'
        return repr + '----------'

    # def __iter__(self):
    #     return [ContactGrasp(grasp_array) for grasp_array in self._grasp_group_array]

    def __getitem__(self, index):
        '''
        **Input:**

        - index: int, slice, list or np.ndarray.

        **Output:**

        - if index is int, return ContactGrasp instance.

        - if index is slice, np.ndarray or list, return ContactGraspGroup instance.
        '''
        if type(index) == int or issubclass(type(index), np.integer):
            return ContactGrasp(self._grasp_group_array[index])
        elif type(index) == slice:
            graspgroup = ContactGraspGroup()
            graspgroup._grasp_group_array = copy.deepcopy(self._grasp_group_array[index])
            return graspgroup
        elif type(index) == np.ndarray:
            return ContactGraspGroup(self._grasp_group_array[index])
        elif type(index) == list:
            return ContactGraspGroup(self._grasp_group_array[index])
        else:
            raise TypeError('unknown type "{}" for calling __getitem__ for ContactGraspGroup'.format(type(index)))

    def __setitem__(self, index, value):
        '''
        **Input:**

        - index: int, slice, list or np.ndarray.

        - value: ContactGrasp instance or ContactGraspGroup instance.
        '''
        if isinstance(value, ContactGrasp):
            self._grasp_group_array[index] = value.grasp_array
        elif isinstance(value, ContactGraspGroup):
            self._grasp_group_array[index] = value.grasp_group_array
        else:
            raise TypeError('value must be ContactGrasp or ContactGraspGroup.')

    @property 
    def grasp_group_array(self):
        '''
        **Output:**

        - numpy array of shape (-1, 11) of the grasp group array.
        '''
        return self._grasp_group_array
    
    @grasp_group_array.setter
    def grasp_group_array(self, grasp_group_array:np.ndarray):
        '''
        **Input:**

        - grasp_group_array: numpy array of shape (-1, 11) of the grasp group array.
        '''
        assert grasp_group_array.shape[1] == self.GRASP_ARRAY_LEN
        self._grasp_group_array = grasp_group_array

    @property
    def scores(self):
        '''
        **Output:**

        - numpy array of shape (-1, ) of the scores.
        '''
        return self._grasp_group_array[:,0]
    
    @scores.setter
    def scores(self, scores:np.ndarray):
        '''
        **Input:**

        - scores: numpy array of shape (-1, ) of the scores.
        '''
        assert scores.size == len(self)
        self._grasp_group_array[:,0] = copy.deepcopy(scores)

    @property
    def heights(self):
        '''
        **Output:**

        - numpy array of shape (-1, ) of the heights.
        '''
        return self._grasp_group_array[:,1]

    @heights.setter
    def heights(self, heights:np.ndarray):
        '''
        **Input:**

        - heights: numpy array of shape (-1, ) of the heights.
        '''
        assert heights.size == len(self)
        self._grasp_group_array[:,1] = copy.deepcopy(heights)

    @property
    def depths(self):
        '''
        **Output:**

        - numpy array of shape (-1, ) of the depths.
        '''
        return self._grasp_group_array[:,2]

    @depths.setter
    def depths(self, depths:np.ndarray):
        '''
        **Input:**

        - depths: numpy array of shape (-1, ) of the depths.
        '''
        assert depths.size == len(self)
        self._grasp_group_array[:,2] = copy.deepcopy(depths)

    @property
    def contact_points(self):
        '''
        **Output:**

        - numpy array of shape (-1, 2, 3) of the contact points.
        '''
        return self._grasp_group_array[:,3:9].reshape((-1, 2, 3))
    
    @contact_points.setter
    def contact_points(self, contact_points:np.ndarray):
        '''
        **Input:**

        - widths: numpy array of shape (-1, ) of the widths.
        '''
        assert contact_points.shape[0] == len(self), 'The number of contact points should be the same as the number of grasps.'
        self._grasp_group_array[:,3:9] = copy.deepcopy(contact_points.reshape((-1, 6)))

    @property
    def approach_angles(self):
        '''
        **Output:**

        - numpy array of shape (-1, ) of the rotation matrices.
        '''
        return self._grasp_group_array[:,9]
    
    @approach_angles.setter
    def approach_angles(self, approach_angles:np.ndarray):
        '''
        **Input:**

        - rotation_matrices: numpy array of shape (-1, ) of the rotation_matrices.
        '''
        assert approach_angles.size == len(self)
        self._grasp_group_array[:,9] = copy.deepcopy(approach_angles)

    @property
    def object_ids(self):
        '''
        **Output:**

        - numpy array of shape (-1, ) of the object ids.
        '''
        return self._grasp_group_array[:,10]

    @object_ids.setter
    def object_ids(self, object_ids:np.ndarray):
        '''
        **Input:**

        - object_ids: numpy array of shape (-1, ) of the object_ids.
        '''
        assert object_ids.size == len(self)
        self._grasp_group_array[:,10] = copy.deepcopy(object_ids)

    def get_widths(self):
        return np.linalg.norm(self.contact_points[:,0] - self.contact_points[:,1], axis = 1) # (-1, )

    def transform(self, T):
        '''
        **Input:**

        - T: np.array of shape (4, 4)
        
        **Output:**

        - ContactGraspGroup instance after transformation, the original ContactGraspGroup will also be changed.
        '''
        _grasp_group_array = transform_contact_grasp(self._grasp_group_array, T)
        self._grasp_group_array = _grasp_group_array
        return self

    def add(self, element:Union[ContactGrasp, "ContactGraspGroup"]):
        '''
        **Input:**

        - element: ContactGrasp instance or ContactGraspGroup instance.
        '''
        if isinstance(element, ContactGrasp):
            self._grasp_group_array = np.concatenate((self._grasp_group_array, element.grasp_array.reshape((-1, self.GRASP_ARRAY_LEN))))
        elif isinstance(element, ContactGraspGroup):
            self._grasp_group_array = np.concatenate((self._grasp_group_array, element._grasp_group_array))
        else:
            raise TypeError('Unknown type:{}'.format(element))
        return self

    def remove(self, index):
        '''
        **Input:**

        - index: list of the index of grasp
        '''
        self._grasp_group_array = np.delete(self._grasp_group_array, index, axis = 0)
        return self

    def to_open3d_geometry_list(self, contact_point_only=False):
        '''
        **Output:**

        - list of open3d.geometry.Geometry of the grippers.
        '''
        geometry = []
        for i in range(len(self._grasp_group_array)):
            g = ContactGrasp(self._grasp_group_array[i])
            geometry.append(g.to_open3d_geometry(contact_point_only=contact_point_only))
        return geometry
    
    def sort_by_score(self, reverse = False):
        '''
        **Input:**

        - reverse: bool of order, if False, from high to low, if True, from low to high.

        **Output:**

        - no output but sort the grasp group.
        '''
        score = self.scores
        index = np.argsort(score)
        if not reverse:
            index = index[::-1]
        self._grasp_group_array = self._grasp_group_array[index]
        return self

    def random_sample(self, numGrasp = 20):
        '''
        **Input:**

        - numGrasp: int of the number of sampled grasps.

        **Output:**

        - ContactGraspGroup instance of sample grasps.
        '''
        if numGrasp == -1:
            return self
        if numGrasp > self.__len__():
            raise ValueError('Number of sampled grasp should be no more than the total number of grasps in the group')
        shuffled_grasp_group_array = copy.deepcopy(self._grasp_group_array)
        np.random.shuffle(shuffled_grasp_group_array)
        shuffled_grasp_group = ContactGraspGroup()
        shuffled_grasp_group._grasp_group_array = copy.deepcopy(shuffled_grasp_group_array[:numGrasp])
        return shuffled_grasp_group

    def to_rect_grasp_group(self, poses, camera_intr):
        '''
        **Input:**

        - camera: string of type of camera, 'realsense' or 'kinect'.

        **Output:**
        
        - RectGraspGroup instance or None.
        '''
        raise NotImplementedError
        pass # TODO

    def to_grasp_group(self):
        grasp_group = GraspGroup()

        score = self.scores
        width = np.linalg.norm(self.contact_points[:,0] - self.contact_points[:,1], axis = 1) + ContactGrasp._WIDTH_REDUNDANT # (-1, )
        height = self.heights
        depth  = self.depths

        y_axis = self.contact_points[:,1] - self.contact_points[:,0] # (-1, 3)
        Rs = dexnet_params_to_matrix(y_axis, self.approach_angles) # (-1, 3, 3)
        x_axis = Rs[:, :, 0] # (-1, 3)

        contact_center = np.mean(self.contact_points, axis = 1) # (-1, 3)
        translations = contact_center - x_axis * depth[..., np.newaxis]

        object_ids = self.object_ids    

        grasp_group_array = np.concatenate([score[..., np.newaxis], 
                                      width[..., np.newaxis], 
                                      height[..., np.newaxis], 
                                      depth[..., np.newaxis], 
                                      Rs.reshape(-1, 9), 
                                      translations, 
                                      object_ids[..., np.newaxis]], axis = 1) # (-1, 17)
        grasp_group.grasp_group_array = grasp_group_array

        return grasp_group

    @classmethod
    def from_grasp_group(cls, grasp_group:GraspGroup, dexmodel:Optional[GraspableObject3D] = None):
        if dexmodel is not None:
            B = 16
            # dexgrasp.endpoints
            # dexgrasp.axis
            grasp_group_sorted = np.argsort(grasp_group.widths)
            inv_grasp_group_sorted = np.argsort(grasp_group_sorted)
            grasp_group = grasp_group[grasp_group_sorted]
            contacts_grasp_group = np.zeros((len(grasp_group), cls.GRASP_ARRAY_LEN)) # [N, score(1) + height(1) + depth(1) + ctt_points(6) + approch(3) + object(1)]

            for grasp_id in tqdm([x for x in range(len(grasp_group)) if x % B == 0], desc="from_grasp_group, B={}".format(B)):
                ### calculate in batch
                _end_id = min(grasp_id + B, len(grasp_group))
                scores       = copy.deepcopy(grasp_group.scores[grasp_id:_end_id]) # [B]
                heights      = copy.deepcopy(grasp_group.heights[grasp_id:_end_id]) # [B]
                depths       = copy.deepcopy(grasp_group.depths[grasp_id:_end_id]) # [B]
                grasp_points = copy.deepcopy(grasp_group.translations[grasp_id:_end_id]) # [B, 3]
                Rs           = copy.deepcopy(grasp_group.rotation_matrices[grasp_id:_end_id]) # [B, 3, 3]
                widths       = copy.deepcopy(grasp_group.widths[grasp_id:_end_id]) # [B]

                centers = np.zeros((_end_id - grasp_id, 3, 1)) # [B, 3, 1]
                centers[:, 0, 0] = depths
                centers = np.matmul(Rs, centers).reshape([_end_id - grasp_id, 3]) # [B, 3]
                centers += grasp_points # [B, 3]
                binormals, approach_angles = matrix_to_dexnet_params(Rs) # [B, 3], [B]
                widths = np.expand_dims(widths, axis = 1) # [B, 1]
                endpoints = np.stack([centers - widths/2 * binormals, centers + widths/2 * binormals], axis = 0) # [2, B, 3]

                ### find contacts
                found, contacts = batch_close_fingers(endpoints, binormals, dexmodel=dexmodel)

                contacts_grasp_group_ = contacts_grasp_group[grasp_id:_end_id]
                contacts_grasp_group_[found, 0] = scores[found]
                contacts_grasp_group_[found, 1] = heights[found]
                contacts_grasp_group_[found, 2] = depths[found]
                contacts_grasp_group_[found, 3:9] = np.concatenate([contacts[0], contacts[1]], axis = 1)[found] # [B, 6]
                contacts_grasp_group_[found, 9] = approach_angles[found]
                contacts_grasp_group_[found, 10] = copy.deepcopy(grasp_group.object_ids[grasp_id:_end_id])[found]

            contacts_grasp_group = contacts_grasp_group[inv_grasp_group_sorted]

            ctt_gg = cls(contacts_grasp_group)
            # if ind is not None:
            #     ctt_gg.ind = ind
        else:
            # do not find contact points
            scores  = grasp_group.scores
            widths  = grasp_group.widths - ContactGrasp._WIDTH_REDUNDANT
            heights = grasp_group.heights
            depths  = grasp_group.depths
            object_ids = grasp_group.object_ids
            Rs = grasp_group.rotation_matrices
            translations = grasp_group.translations

            binormals, angles = matrix_to_dexnet_params(Rs) # (-1, 3), (-1)
            x_axis = Rs[:, :, 0] 
            contact_points = np.zeros((len(grasp_group), 2, 3)) # (-1, 2, 3)
            contact_center = translations + x_axis * depths[..., np.newaxis]
            contact_points[:, 0] = contact_center - widths[..., np.newaxis] / 2 * binormals
            contact_points[:, 1] = contact_center + widths[..., np.newaxis] / 2 * binormals 

            ctt_grasp_group_array = np.concatenate([scores[..., np.newaxis], 
                                        heights[..., np.newaxis], 
                                        depths[..., np.newaxis], 
                                        contact_points.reshape(-1, 6), 
                                        angles[..., np.newaxis], 
                                        object_ids[..., np.newaxis]], axis = 1) # (-1, 11)
            ctt_gg = ContactGraspGroup(ctt_grasp_group_array)
        return ctt_gg

    @classmethod
    def from_npy(cls, npy_file_path):
        '''
        **Input:**

        - npy_file_path: string of the file path.

        **Output:**

        - ContactGraspGroup instance.
        '''
        grasp_group_array = np.load(npy_file_path)
        ctt_gg = cls(grasp_group_array)
        return ctt_gg

    def save_npy(self, npy_file_path):
        '''
        **Input:**

        - npy_file_path: string of the file path.
        '''
        np.save(npy_file_path, self._grasp_group_array)

# class ContactMap(CombinedArrayLike[np.ndarray, "ContactMap", Literal["info_map", "orig_grasp_index_map"]]):
#     def __init__(self, info_map:np.ndarray, orig_grasp_index_map:np.ndarray, shape = None):
#         super().__init__(info_map = info_map, orig_grasp_index_map = orig_grasp_index_map, shape = shape)

#     def save(self, path:str, half_precision:bool = False):
#         info_map = self.get_element("info_map") if not half_precision else self.get_element("info_map").astype(np.float16)
#         np.savez_compressed(path, info_map=info_map, orig_grasp_index_map=self.get_element("orig_grasp_index_map"), shape = np.array(self.shape))

#     @classmethod
#     def load(cls, path):
#         npz = np.load(path)
#         return ContactMap(npz["info_map"], npz["orig_grasp_index_map"], shape = npz["shape"])

class CttGraspNet(GraspNet):
    ctt_grasp_group_dir = "ctt_grasp_label"
    ctt_grasp_group_atlas_dir = "ctt_grasp_label_atlas"
    scene_ctt_grasp_label_atlas_dir = "scene_ctt_grasp_label_atlas"
    ctt_map_dir = "ctt_map_dir"
    normal_map_dir = "normal_map"
    ctt_grasp_in_scene_dir = "ctt_grasp_in_scene"

    def __init__(self, root, camera='kinect', split='train'):
        if isinstance(split, (list, tuple)):
            sceneIds = split
            split = "custom"
        else:
            sceneIds = []
        super(CttGraspNet, self).__init__(root, camera=camera, split=split, sceneIds=sceneIds)

        self.intrs          = {}
        self.camera_poses   = {}
        self.table_in_CCS   = {}
        self._use_cache = False
        self.__cache_contact_obj_grasp_groups = {}
        self.__cache_contact_obj_grasp_groups_f = {}
        self.__cache_collision_mask = {}

    def _update_cache(self, cache_name:Literal["contact_obj_grasp_groups", "collision_mask", "contact_obj_grasp_groups_f"], dict_:dict):
        if not self._use_cache:
            return
        try:
            cache:dict = self.__getattribute__("_" + CttGraspNet.__name__ + '__cache_' + cache_name)
        except:
            raise ValueError("Unknown cache name: {}".format(cache_name))
        return cache.update(dict_)

    def _get_cache(self, cache_name:Literal["contact_obj_grasp_groups", "collision_mask", "contact_obj_grasp_groups_f"], key):
        if not self._use_cache:
            return None
        try:
            cache:dict = self.__getattribute__("_" + CttGraspNet.__name__ + '__cache_' + cache_name)
        except:
            raise ValueError("Unknown cache name: {}".format(cache_name))
        return cache.get(key, None)

    def clear_cache(self):
        for attr_name in dir(self):
            if attr_name.startswith("_" + CttGraspNet.__name__ + '__cache_'):
                cache = self.__getattribute__(attr_name)
                cache.clear()

    def loadSceneModelAnnotation(self, sceneId:int, camera:str = 'kinect', annId:int = 0):
        """_summary_

        Args:
            sceneId (int): 
            camera (str, optional): _description_. Defaults to 'kinect'.
            annId (int, optional): _description_. Defaults to 0.

        Returns:
            object_id_list, pose_list: list of object id and pose list.
        """
        scene_reader = xmlReader(os.path.join(self.root, 'scenes', 'scene_%04d' % sceneId, camera, 'annotations', '%04d.xml'% annId))
        posevectors = scene_reader.getposevectorlist()
        obj_id_list = []
        pose_list = []
        for posevector in posevectors:
            obj_idx, pose = parse_posevector(posevector)
            obj_id_list.append(obj_idx)
            pose_list.append(pose)

        return obj_id_list, pose_list

    def loadSceneModel(self, sceneId, camera = 'kinect', annId = 0, align = False, load_mesh = False, simplify_ratio:Optional[int] = None, return_obj_infos_list = False):
        '''
        **Input:**

        - sceneId: int of the scene index.
        
        - camera: string of type of camera, 'realsense' or 'kinect'

        - annId: int of the annotation index.

        - align: bool of whether align to the table frame.

        **Output:**

        - open3d.geometry.PointCloud list of the scene models.
        '''
        if align:
            camera_poses = np.load(os.path.join(self.root, 'scenes', 'scene_%04d' % sceneId, camera, 'camera_poses.npy'))
            camera_pose = camera_poses[annId]
            align_mat = np.load(os.path.join(self.root, 'scenes', 'scene_%04d' % sceneId, camera, 'cam0_wrt_table.npy'))
            camera_pose = np.matmul(align_mat,camera_pose)
        obj_id_list, mat_list = self.loadSceneModelAnnotation(sceneId, camera, annId)
        model_list = []
        pose_list = []

        for obj_idx, pose in zip(obj_id_list, mat_list):
            if simplify_ratio is None:
                plyfile = os.path.join(self.root, 'models', '%03d'%obj_idx, 'nontextured.ply')
            else:
                simplify_ratio = int(simplify_ratio)
                plyfile = os.path.join(self.root, 'models', '%03d'%obj_idx, 'nontextured_simplified_%d.ply'%simplify_ratio)
                if not os.path.exists(plyfile):
                    _raw_plyfile = os.path.join(self.root, 'models', '%03d'%obj_idx, 'nontextured.ply')
                    _mesh = o3d.io.read_triangle_mesh(_raw_plyfile)
                    _mesh.compute_vertex_normals()  # 可选：简化后重新计算法线
                    _mesh_simplified = _mesh.simplify_quadric_decimation(len(_mesh.triangles) // simplify_ratio)
                    _mesh_simplified.compute_vertex_normals()  # 可选：简化后重新计算法线
                    o3d.io.write_triangle_mesh(plyfile, _mesh_simplified)
            if load_mesh:
                model = o3d.io.read_triangle_mesh(plyfile)
            else:
                model = o3d.io.read_point_cloud(plyfile)
            # points = np.array(model.points)
            if align:
                pose = np.dot(camera_pose, pose)
            model.transform(pose)
            # points = transform_points(points, pose)
            # model.points = o3d.utility.Vector3dVector(points)
            model_list.append(model)
            pose_list.append(pose)
        if return_obj_infos_list:
            return model_list, (obj_id_list, pose_list)
        else:
            return model_list

    def loadObjGraspGroup(self, objIds:int|Iterable[int], fric_coef_thresh=0.4, return_ind = False):
        from graspnetAPI.utils.utils import get_obj_pose_list, generate_views, get_model_grasps, transform_points
        from graspnetAPI.utils.rotation import batch_viewpoint_params_to_matrix

        objIds = objIds if isinstance(objIds, Iterable) else [objIds]

        grasp_labels = self.loadGraspLabels(objIds = objIds)
        
        num_views, num_angles, num_depths = 300, 12, 4
        template_views = generate_views(num_views)
        template_views = template_views[np.newaxis, :, np.newaxis, np.newaxis, :]
        template_views = np.tile(template_views, [1, 1, num_angles, num_depths, 1])

        obj_grasp_groups:dict[int, GraspGroup] = {}
        ind_dict = {}

        for obj_idx in objIds:
            sampled_points, offsets, fric_coefs = grasp_labels[obj_idx]
            point_inds = np.arange(sampled_points.shape[0])

            num_points = len(point_inds)
            target_points = sampled_points[:, np.newaxis, np.newaxis, np.newaxis, :]
            target_points = np.tile(target_points, [1, num_views, num_angles, num_depths, 1])
            views = np.tile(template_views, [num_points, 1, 1, 1, 1])
            angles = offsets[:, :, :, :, 0]
            depths = offsets[:, :, :, :, 1]
            widths = offsets[:, :, :, :, 2]

            mask1 = ((fric_coefs <= fric_coef_thresh) & (fric_coefs > 0))
            if return_ind:
                ind = np.array(np.where(mask1)) # [4, N]

            target_points = target_points[mask1]
            views = views[mask1]
            angles = angles[mask1]
            depths = depths[mask1]
            widths = widths[mask1]
            fric_coefs = fric_coefs[mask1]

            Rs = batch_viewpoint_params_to_matrix(-views, angles)

            num_grasp = widths.shape[0]
            scores = toggle_score_fric_coefs(fric_coefs).reshape(-1,1)
            widths = widths.reshape(-1,1)
            heights = GRASP_HEIGHT * np.ones((num_grasp,1))
            depths = depths.reshape(-1,1)
            rotations = Rs.reshape((-1,9))
            object_ids = obj_idx * np.ones((num_grasp,1), dtype=np.int32)

            obj_grasp_array = np.hstack([scores, widths, heights, depths, rotations, target_points, object_ids]).astype(np.float32)

            grasp_group = GraspGroup()
            grasp_group.grasp_group_array = np.concatenate((grasp_group.grasp_group_array, obj_grasp_array))
            obj_grasp_groups[obj_idx]   = grasp_group

            if return_ind:
                ind_dict[obj_idx]           = ind.T

        if return_ind:
            return obj_grasp_groups, ind_dict
        else:
            return obj_grasp_groups

    def loadObjContactGraspGroupWithIndices(self, obj_Indices:int|Iterable[int], fric_coef_thresh=0.4, verbose=False):
        obj_Indices = [obj_Indices] if isinstance(obj_Indices, int) else obj_Indices
        contact_obj_grasp_groups:dict[int, ContactGraspGroupWithIndices] = {}
        obj_Indices_iter = tqdm(obj_Indices, desc="loading ObjContactGraspGroup With Indices of collision") if verbose else obj_Indices

        for obj_idx in obj_Indices_iter:
            if (cgg_wi_f_masked := self._get_cache("contact_obj_grasp_groups_f", "%d_%f" % (obj_idx, fric_coef_thresh))) is None:
                if (cgg_wi := self._get_cache("contact_obj_grasp_groups", obj_idx)) is not None:
                    contact_obj_grasp_groups[obj_idx] = cgg_wi
                else:
                    dir_ = os.path.join(self.root, self.ctt_grasp_group_dir)
                    try:
                        cgg_wi = ContactGraspGroupWithIndices.load(dir_, str(obj_idx).rjust(3, '0'))
                    except FileNotFoundError:
                        cgg_wi = calcContactGraspgroup(self, obj_idx, save_directory=dir_)
                    self._update_cache("contact_obj_grasp_groups", {obj_idx: cgg_wi})

                fric_coefs = 1.1 - cgg_wi.grasp_group.scores
                mask1 = ((fric_coefs <= fric_coef_thresh) & (fric_coefs > 0))
                cgg_wi_f_masked = cgg_wi[mask1]
                self._update_cache("contact_obj_grasp_groups_f", {"%d_%f" % (obj_idx, fric_coef_thresh): cgg_wi_f_masked})

            contact_obj_grasp_groups[obj_idx] = cgg_wi_f_masked

        return contact_obj_grasp_groups 

    def loadObjDexModels(self, obj_idx):
        model_dir       = os.path.join(self.root, 'models')
        dex_cache_path  = os.path.join(self.root, 'dex_models',
                                        '%03d.pkl' % obj_idx)
        if os.path.exists(dex_cache_path):
            with open(dex_cache_path, 'rb') as f:
                dexmodel = pickle.load(f)
        else:
            dexmodel = load_dexnet_model(
                os.path.join(model_dir, '%03d' % obj_idx, 'textured'))
            os.makedirs(os.path.dirname(dex_cache_path), exist_ok=True)
            with open(dex_cache_path, 'wb') as f:
                pickle.dump(dexmodel, f)

        return dexmodel

    def loadCollisionLabels(self, sceneIds):
        def _get_key(sceneId):
            return 'scene_'+str(sceneId).zfill(4)
        collision_labels = {}
        sceneIds = sceneIds if _isArrayLike(sceneIds) else [sceneIds]
        for sceneId in sceneIds:
            if (_result := self._get_cache("collision_mask", sceneId)) is not None:
                pass
            else:
                _result = super(CttGraspNet, self).loadCollisionLabels(sceneId)
                self._update_cache("collision_mask", {sceneId: _result})
            collision_labels.update(_result)
        return collision_labels

    def _get_obj_pose_list(self, sceneId, camera='kinect', annId=0, obj_id_only = False):
        from graspnetAPI.utils.utils import get_obj_pose_list
        obj_list, pose_list = self.loadSceneModelAnnotation(sceneId, camera, annId)

        if obj_id_only:
            return obj_list
        else:
            camera_pose  = self.load_camera_pose(sceneId, camera, annId)
            return camera_pose, obj_list, pose_list

    # def transform_obj_grasps(self, obj_contact_grasp_group_array:dict[str, ArrayLike], sceneId, camera='kinect', annId=0, align = False) -> dict[str, ArrayLike]:
    #     camera_pose, obj_list, pose_list = self._get_obj_pose_list(sceneId, camera, annId)
        
    #     for (obj_idx, trans) in zip(obj_list, pose_list):
    #         _grasp_group = obj_contact_grasp_group_array[str(obj_idx)]
    #         T:np.ndarray = np.matmul(np.linalg.inv(camera_pose), trans)
    #         CSS_in_T = self.load_CCS_in_Table(sceneId, camera, annId)
    #         if isinstance(_grasp_group, np.ndarray):
    #             T = T.astype(_grasp_group.dtype)
    #             CSS_in_T = CSS_in_T.astype(_grasp_group.dtype)
    #         elif isinstance(_grasp_group, torch.Tensor):
    #             T = torch.from_numpy(T).to(_grasp_group.device).to(_grasp_group.dtype)
    #             CSS_in_T = torch.from_numpy(CSS_in_T).to(_grasp_group.device).to(_grasp_group.dtype)
    #         obj_contact_grasp_group_array[str(obj_idx)] = transform_contact_grasp(_grasp_group, T)
    #         if align:
    #             obj_contact_grasp_group_array[str(obj_idx)] = transform_contact_grasp(obj_contact_grasp_group_array[str(obj_idx)], CSS_in_T)
    #     return obj_contact_grasp_group_array

    def get_obj_to_scene_transform(self, sceneId, camera='kinect', annId=0, align = False) -> dict[str, np.ndarray]:
        camera_pose, obj_list, pose_list = self._get_obj_pose_list(sceneId, camera, annId)
        T_dict = {}

        for (obj_idx, trans) in zip(obj_list, pose_list):
            T:np.ndarray = np.matmul(np.linalg.inv(camera_pose), trans)
            if align:
                CSS_in_T = self.load_CCS_in_Table(sceneId, camera, annId)
                T = np.matmul(CSS_in_T, T)
            T_dict[obj_idx] = T
        return T_dict

    def loadContactGrasp(self, sceneId, camera='kinect', annId=0, fric_coef_thresh=0.4, return_numpy = False, align = False):
        obj_list = self._get_obj_pose_list(sceneId, camera, annId, obj_id_only=True)
        
        cache_path = os.path.join(self.root, self.ctt_grasp_in_scene_dir, "scene_%04d" % sceneId + "_%f" % fric_coef_thresh + ".npz")
        if os.path.exists(cache_path):
            # start = time.time()
            try:
                obj_contact_grasp_group_array:dict[str, np.ndarray] = dict(np.load(cache_path))
            except:
                time.sleep(0.01)
                obj_contact_grasp_group_array:dict[str, np.ndarray] = dict(np.load(cache_path))
                print("error")
            # print("load cache time:", time.time() - start)
        else:
            obj_contact_grasp_group_with_indices    = self.loadObjContactGraspGroupWithIndices(obj_list, fric_coef_thresh=fric_coef_thresh, verbose=False)
            collision_labels                        = self.loadCollisionLabels(sceneId)['scene_'+str(sceneId).zfill(4)] # ndarray [N, P, 300, 12, 4]

            for i, obj_idx in enumerate(obj_list):
                collision = collision_labels[i] # [P, 300, 12, 4]
                # collision = collision.reshape(-1)

                indices = obj_contact_grasp_group_with_indices[obj_idx].indices
                mask = ~collision[tuple(indices.T)] # [N]

                obj_contact_grasp_group_with_indices[obj_idx] = obj_contact_grasp_group_with_indices[obj_idx][mask]
            obj_contact_grasp_group:dict[int, ContactGraspGroup] = {obj_idx: obj_contact_grasp_group_with_indices[obj_idx].grasp_group for obj_idx in obj_list}
            obj_contact_grasp_group_array:dict[str, np.ndarray]  = {str(obj_idx): obj_contact_grasp_group[obj_idx].grasp_group_array for obj_idx in obj_list}
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            np.savez(cache_path, **obj_contact_grasp_group_array)

        TS_dict = self.get_obj_to_scene_transform(sceneId, camera, annId, align = align)
        obj_contact_grasp_group_array = {str(obj_idx): transform_contact_grasp(obj_contact_grasp_group_array[str(obj_idx)], TS_dict[obj_idx]) for obj_idx in obj_list}

        grasp_group_array = np.concatenate([obj_contact_grasp_group_array[str(x)] for x in obj_list])
        if not return_numpy: # TODO 复用，抽取坐标变换功能
            return ContactGraspGroup(grasp_group_array)
        else:
            return grasp_group_array

    def loadContactMap(self, sceneId, camera = 'kinect', annId = 0):
        path = os.path.join(self.root, self.ctt_map_dir, 'scene_%04d' % sceneId, camera, '%04d.npz' % annId)
        return list(np.load(path).values())[0]

    def loadNormalMap(self, sceneId, camera = 'kinect', annId = 0):
        path = os.path.join(self.root, self.normal_map_dir, 'scene_%04d' % sceneId, camera, '%04d.npz' % annId)
        return list(np.load(path).values())[0]

    def loadCentroid(self, sceneId, camera = 'kinect', annId = 0):
        # return # [N, 3] in CCS
        return None

    def showSceneGrasp(self, sceneId, camera='kinect', annId=0, format:Literal['6d', 'rect', 'ctt']='6d', numGrasp=20, show_object=True, coef_fric_thresh=0.1):
        if format == '6d' or format == 'rect':
            return super().showSceneGrasp(sceneId, camera, annId, format, numGrasp, show_object, coef_fric_thresh)
        elif format == 'ctt':
            geometries = []
            sceneGrasp = self.loadContactGrasp(sceneId = sceneId, camera = camera, annId=annId, fric_coef_thresh = coef_fric_thresh)
            sceneGrasp = sceneGrasp.random_sample(numGrasp = numGrasp)
            scenePCD   = self.loadScenePointCloud(sceneId = sceneId, camera = camera, annId = annId, align = False)
            geometries.append(scenePCD)
            geometries += sceneGrasp.to_open3d_geometry_list()
            if show_object:
                objectPCD = self.loadSceneModel(sceneId = sceneId, camera = camera, annId = annId, align = False)
                geometries += objectPCD
            o3d.visualization.draw_geometries(geometries)
            return self.showContactMap(sceneId, camera, annId, mode='3d')
        else:
            raise ValueError("Unknown format: {}".format(format))

    @classmethod
    def showContactMap_2d(cls, denormalized_cttmap:ArrayLike, sample_num = 200, xy_mode = False, rgb = None, save_path = None):
        """
        Args:
            cttmap (np.ndarray): [H, W, 3]
        """
        def plot_arrows():
            for i in np.linspace(0, np.sum(valid), sample_num, dtype = np.int32, endpoint=False):
                y = np.where(valid)[0][i]
                x = np.where(valid)[1][i]
                _width = width[y, x]
                _angle = angle[y, x]
                plt.arrow(x, y, _width*np.cos(_angle), _width*np.sin(_angle), head_width=5, head_length=5, fc='r', ec='r')

        denormalized_cttmap = standardize_map_shape(denormalized_cttmap, "SC", C=3, S_ndim=2)
        if xy_mode:
            denormalized_cttmap = ctt_map_xy_to_widthangle(denormalized_cttmap)
        if isinstance(denormalized_cttmap, torch.Tensor):
            denormalized_cttmap = denormalized_cttmap.detach().cpu().numpy()
        width = denormalized_cttmap[..., 0]
        angle = denormalized_cttmap[..., 1]
        score = denormalized_cttmap[..., 2]
        valid = score > 0
        if save_path is None:   

            plt.subplot(2,2,1)
            plot_arrows()
            plt.imshow(width)

            plt.subplot(2,2,2)
            plot_arrows()
            plt.imshow(angle)

            plt.subplot(2,2,3)
            plot_arrows()
            plt.imshow(score)

            if rgb is not None:
                plt.subplot(2,2,4)
                plot_arrows()
                plt.imshow(rgb)
            plt.show()
        else:
            plot_arrows()
            if rgb is not None:
                plt.imshow(rgb)
            plt.axis('off')
            plt.savefig(save_path, 
                        dpi=600, 
                        bbox_inches='tight',  # 去掉图像周围的空白
                        pad_inches=0,         # 去掉图像内边距
                        transparent=True)      # 可选，如果你想要透明背景depth.detach().cpu().numpy())
            plt.close()


    @classmethod
    def showContactMap_3d(cls, denormalized_cttmap:ArrayLike, pcd_map, sample_num = 50, objectPCD = None):
        """
        Args:
            denormalized_cttmap (np.ndarray): [H, W, 3]
            pcd_map (np.ndarray): [H, W, 3]
        """
        raise NotImplementedError
        if isinstance(denormalized_cttmap, torch.Tensor):
            denormalized_cttmap = denormalized_cttmap.detach().cpu().numpy()
        if isinstance(pcd_map, torch.Tensor):
            pcd_map = pcd_map.detach().cpu().numpy()
        width = denormalized_cttmap[..., 0]
        angle = denormalized_cttmap[..., 1]
        score = denormalized_cttmap[..., 2]
        valid = score > 0

        sample_num = 50
        contact_family = cttmap_2_contact_family(denormalized_cttmap, pcd_map, sample_num) # [sample_num, 9]
        visualize_contact_family(contact_family, return_geometry=True)


        graspgroup_map = denormalized_cttmap[..., 3:] # [H, W, 11]
        graspgroup_map = graspgroup_map[valid] # [N, 11]
        graspgroup_map = graspgroup_map[np.linspace(0, len(graspgroup_map), sample_num, dtype = np.int32, endpoint=False)] # [sample_num, 11]
        graspgroup = ContactGraspGroup(graspgroup_map)
        objs = graspgroup.to_open3d_geometry_list()
        scene = self.loadScenePointCloud(sceneId, camera, annId)
        coord_sys = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)

        geometries = [coord_sys, scene, *objs]

        if show_object:
            objectPCD = self.loadSceneModel(sceneId = sceneId, camera = camera, annId = annId, align = False)
            geometries += objectPCD

        o3d.visualization.draw_geometries(geometries)

    def showContactMap(self, sceneId, camera, annId, mode = '2d', show_object = True):
        """
        Args:
            depth (np.ndarray): [H, W, 1]
            cttmap (np.ndarray): [H, W, 3]
        """
        cttmap = self.loadContactMap(sceneId=sceneId, camera=camera, annId=annId) # [H, W, 14]
        width = cttmap[..., 0]
        angle = cttmap[..., 1]
        score = cttmap[..., 2]
        valid = score > 0

        sample_num = 200
        if mode == '2d' or mode == 'all':
            plt.subplot(2,2,1)
            for i in np.linspace(0, np.sum(valid), sample_num, dtype = np.int32, endpoint=False):
                y = np.where(valid)[0][i]
                x = np.where(valid)[1][i]
                _width = width[y, x]
                _angle = angle[y, x]
                plt.arrow(x, y, _width*np.cos(_angle), _width*np.sin(_angle), head_width=5, head_length=5, fc='r', ec='r')
                # ax, ay = antipode_proj[y, x]
                # plt.scatter(ax, ay, c='r')
            plt.imshow(width)

            plt.subplot(2,2,2)
            for i in np.linspace(0, np.sum(valid), sample_num, dtype = np.int32, endpoint=False):
                y = np.where(valid)[0][i]
                x = np.where(valid)[1][i]
                _width = width[y, x]
                _angle = angle[y, x]
                plt.arrow(x, y, _width*np.cos(_angle), _width*np.sin(_angle), head_width=5, head_length=5, fc='r', ec='r')
            plt.imshow(angle)

            plt.subplot(2,2,3)
            for i in np.linspace(0, np.sum(valid), sample_num, dtype = np.int32, endpoint=False):
                y = np.where(valid)[0][i]
                x = np.where(valid)[1][i]
                _width = width[y, x]
                _angle = angle[y, x]
                plt.arrow(x, y, _width*np.cos(_angle), _width*np.sin(_angle), head_width=5, head_length=5, fc='r', ec='r')
            plt.imshow(score)

            plt.show()
        if mode == '3d' or mode == 'all':
            sample_num = 50
            graspgroup_map = cttmap[..., 3:] # [H, W, 11]
            graspgroup_map = graspgroup_map[valid] # [N, 11]
            graspgroup_map = graspgroup_map[np.linspace(0, len(graspgroup_map), sample_num, dtype = np.int32, endpoint=False)] # [sample_num, 11]
            graspgroup = ContactGraspGroup(graspgroup_map)
            objs = graspgroup.to_open3d_geometry_list()
            scene = self.loadScenePointCloud(sceneId, camera, annId)
            coord_sys = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)

            geometries = [coord_sys, scene, *objs]

            if show_object:
                objectPCD = self.loadSceneModel(sceneId = sceneId, camera = camera, annId = annId, align = False)
                geometries += objectPCD

            o3d.visualization.draw_geometries(geometries)

    def showObjContactGrasp(self, objIds=[], numGrasp=10, th=0.5, maxWidth=0.08, saveFolder='save_fig', show=False, with_graspgroup=False):
        for _id in objIds:
            ctt_graspgroup  = self.loadObjContactGraspGroupWithIndices(_id, fric_coef_thresh=2.0)[_id].grasp_group
            grasp_group     = self.loadObjGraspGroup(_id, fric_coef_thresh=2.0)[_id] if with_graspgroup else [None for _ in range(len(ctt_graspgroup))]

            th_mask = np.where(ctt_graspgroup.scores > th)[0]
            th_mask = np.random.choice(th_mask, numGrasp, replace=False)
            ctt_graspgroup = ctt_graspgroup[th_mask]
            grasp_group    = grasp_group[th_mask] if with_graspgroup else [None for _ in range(numGrasp)]

            mesh = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)

            for ctt_grasp, grasp in zip(ctt_graspgroup, grasp_group):
                ctt_grasp:ContactGrasp
                if ctt_grasp.score == 0:
                    pass
                else:
                    mesh += ctt_grasp.to_open3d_geometry()
                if grasp is not None:
                    mesh += plot_gripper_pro_max(
                        grasp.translation, 
                        grasp.rotation_matrix, 
                        grasp.width, 
                        grasp.depth, 
                        score = grasp.score)

            pcd = self.loadObjModels(_id)[0]
            o3d.visualization.draw_geometries([pcd, mesh])

    def _showObjContactGrasp(self, objId, ctt_graspgroup:ContactGraspGroup, grasp_group:Optional[GraspGroup]=None, random_indices:Optional[np.ndarray|int]=None):
        def NoneGenerator():
            while True:
                yield None
        
        pcd = self.loadObjModels(objId)[0]
        mesh = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)
        if random_indices is not None:
            if isinstance(random_indices, int):
                random_indices = np.linspace(0, len(ctt_graspgroup), random_indices, endpoint=False, dtype=np.int32)
            ctt_graspgroup_iter = map(ctt_graspgroup.__getitem__, random_indices.tolist()) if ctt_graspgroup is not None else NoneGenerator()
            grasp_group_iter    = map(grasp_group.__getitem__, random_indices.tolist()) if grasp_group is not None else NoneGenerator()
        else:
            ctt_graspgroup_iter = ctt_graspgroup if ctt_graspgroup is not None else NoneGenerator()
            grasp_group_iter    = grasp_group if grasp_group is not None else NoneGenerator()
    

        for ctt_grasp, grasp in zip(ctt_graspgroup_iter, grasp_group_iter):
            if ctt_grasp is None and grasp is None:
                break
            if ctt_grasp is not None:
                ctt_grasp:ContactGrasp
                if ctt_grasp.score == 0:
                    pass
                else:
                    mesh += ctt_grasp.to_open3d_geometry()
            if grasp is not None:
                mesh += plot_gripper_pro_max(
                    grasp.translation, 
                    grasp.rotation_matrix, 
                    grasp.width, 
                    grasp.depth, 
                    score = grasp.score)

        o3d.visualization.draw_geometries([pcd, mesh])

    def get_scene_models_all(self, sceneId, annId):
        """return models in model coordinate."""
        model_dir = os.path.join(self.root, 'models')
        obj_list, pose_list = self.loadSceneModelAnnotation(sceneId, self.camera, annId)
        model_list = []
        dexmodel_list = []
        for obj_idx in obj_list:
            model = o3d.io.read_point_cloud(
                os.path.join(model_dir, '%03d' % obj_idx, 'nontextured.ply'))
            points = np.array(model.points)
            model_list.append(points)

            dex_cache_path = os.path.join(self.root, 'dex_models',
                                          '%03d.pkl' % obj_idx)
            if os.path.exists(dex_cache_path):
                with open(dex_cache_path, 'rb') as f:
                    dexmodel = pickle.load(f)
            else:
                dexmodel = load_dexnet_model(
                    os.path.join(model_dir, '%03d' % obj_idx, 'textured'))
            dexmodel_list.append(dexmodel)

        return model_list, dexmodel_list, obj_list, pose_list

    def gen_ctt_pair(self):
        # TO GENERATE
        self.pairs2dPath = []
        self.pairs3dPath = []

        # show 检查是否正确

        self.loadGraspLabels()
        self.loadGrasp

        # 获取物体坐标系内的抓取坐标
        # 结合物体高精度点云，

        # for sceneId in self.sceneIds:
        #     for camera in ['kinect', 'realsense']:
        #         for annId in range(256):
        #             graspgroup = self.loadGrasp(sceneId = sceneId, annId = annId, format = '6d', camera = 'kinect', fric_coef_thresh = 1.0)
        #             # 6d grasp to 2d pairs


        # 计算接触点，还要考虑接触点处在梯度较大位置时，估计其法向量
        pass

    def load_CCS_in_Table(self, sceneId:int, camera:str='kinect', annId=0):
        try:
            C0_in_Table = self.table_in_CCS[sceneId]
        except KeyError:
            table_file  = os.path.join(self.root,'scenes','scene_%04d' %(sceneId,), camera, 'cam0_wrt_table.npy')
            C0_in_Table = np.load(table_file)
            self.table_in_CCS[sceneId] = C0_in_Table
        if annId == 0:
            return C0_in_Table
        else:
            CninC0 = self.load_camera_pose(sceneId, camera, annId)
            return np.matmul(C0_in_Table, CninC0) # Cn in Table

    def load_camera_pose(self, sceneId, camera:str='kinect', annId=0):
        """
        return Cn in C0
        """
        try:
            camera_pose = self.camera_poses[sceneId][camera][annId]
        except KeyError:
            self.camera_poses.setdefault(sceneId, {})[camera] = np.load(os.path.join(self.root,'scenes','scene_%04d' %(sceneId,), camera, 'camera_poses.npy'))
            # if sceneId not in self.camera_poses:
            #     self.camera_poses[sceneId] = {}
            #     camera_poses = np.load(os.path.join(self.root,'scenes','scene_%04d' %(sceneId,), camera, 'camera_poses.npy'))
            #     self.camera_poses[sceneId][camera] = camera_poses
            camera_pose = self.camera_poses[sceneId][camera][annId]
        return camera_pose
    
    def load_pairs2d(self, sceneId, camera:str='kinect', annId=0):
        return np.load(os.path.join(self.root,'scenes','scene_%04d' %(sceneId,), camera, 'pairs2d_%04d.npy' %(annId,))) #[6, H, W]
    
    def load_pairs3d(self, sceneId, camera:str='kinect', annId=0):
        return np.load(os.path.join(self.root,'scenes','scene_%04d' %(sceneId,), camera, 'pairs3d_%04d.npy' %(annId,))) #[N, 6]
    
    def load_intr(self, sceneId, camera):
        """
        Parameters
        ----------
        sceneId : int
            scene index.
        camera : str
            camera type, 'realsense' or 'kinect'.

        Returns
        -------
        intrinsics : np.ndarray
            camera intrinsics in shape [3, 3].
        """
        try:
            return self.intrs[sceneId][camera]
        except KeyError:
            intrinsics = np.load(os.path.join(self.root, 'scenes', 'scene_%04d' % sceneId, camera, 'camK.npy'))
            if sceneId not in self.intrs:
                self.intrs[sceneId] = {}
            self.intrs[sceneId][camera] = intrinsics
            return intrinsics
    
    def showSceneContactGrasp(self, sceneId, camera = 'kinect', annId = 0, numGrasp = 20, show_object = True, coef_fric_thresh = 0.1, contact_point_only = False):
        '''
        **Input:**

        - sceneId: int of the scene index.

        - camera: string of the camera type, 'realsense' or 'kinect'.

        - annId: int of the annotation index.

        - format: int of the annotation type, 'rect' or '6d'.

        - numGrasp: int of the displayed grasp number, grasps will be randomly sampled.

        - coef_fric_thresh: float of the friction coefficient of grasps.
        '''
        geometries = []
        sceneGrasp:ContactGraspGroup = self.loadContactGrasp(sceneId = sceneId, annId = annId, camera = camera, fric_coef_thresh = coef_fric_thresh)
        scenePCD = self.loadScenePointCloud(sceneId = sceneId, camera = camera, annId = annId, align = False)
        geometries.append(scenePCD)
        ### 此时的接触点是与depthmap是对齐的
        cttpcd = o3d.geometry.PointCloud()
        cttpcd.points = o3d.utility.Vector3dVector(sceneGrasp.contact_points.reshape(-1, 3))
        cttpcd.paint_uniform_color([1, 0, 0])
        geometries.append(cttpcd)
        o3d.visualization.draw_geometries(geometries)
        ###
        sceneGrasp = sceneGrasp.random_sample(numGrasp = numGrasp)
        geometries += sceneGrasp.to_open3d_geometry_list(contact_point_only)
        if show_object:
            objectPCD = self.loadSceneModel(sceneId = sceneId, camera = camera, annId = annId, align = False)
            geometries += objectPCD
        o3d.visualization.draw_geometries(geometries)

# region: calcContactGraspgroup
def calcContactGraspgroup(cttgn:CttGraspNet, obj_idx, save_directory:Optional[str]=None, vis = False):
    grasp_group, ind = cttgn.loadObjGraspGroup(obj_idx, fric_coef_thresh=2.0, return_ind=True)
    dexmodel = cttgn.loadObjDexModels(obj_idx)
    ctt_graspgroup = ContactGraspGroup.from_grasp_group(grasp_group[obj_idx], dexmodel)
    _indices = ind[obj_idx]
    cgg_wi = ContactGraspGroupWithIndices(ctt_graspgroup, _indices)
    if save_directory is not None:
        os.makedirs(os.path.dirname(save_directory), exist_ok=True)
        cgg_wi.save(save_directory, str(obj_idx).rjust(3, '0'))

    print("obj_idx:", obj_idx, " total grasp number: ", len(ctt_graspgroup), " invaild num: ", np.sum(ctt_graspgroup.scores<0.1), 
            " ratio:", np.sum(ctt_graspgroup.scores<0.1)/len(ctt_graspgroup))
    if vis:
        cttgn.showObjContactGrasp(obj_idx, ctt_graspgroup[ctt_graspgroup.scores<0.1], grasp_group[obj_idx][ctt_graspgroup.scores<0.1])

    return ContactGraspGroupWithIndices(ctt_graspgroup, _indices)

def gen_discretized_gripper_old(cttgrasp:torch.Tensor, finger_sample_num:int, base_sample_num:int, 
                            finger_width:float,
                            finger_height:float, 
                            finger_length:float, append_center = False):
    """
    Args:
        cttgrasp (torch.Tensor): [..., 11]
        finger_sample_num (int): _description_
        base_sample_num (int): _description_
        finger_width (float): _description_
        finger_length (float): _description_

    Returns:
        discretized (torch.Tensor): [..., PN, 3]
    
    """
    device = cttgrasp.device
    # gen raw_discretized
    left_ctt_ptn    = torch.tensor([0, -1, 0], dtype=torch.float32, device=device)  # [3]
    right_ctt_ptn   = torch.tensor([0, 1, 0], dtype=torch.float32, device=device)   # [3]
    left_base_ptn   = torch.tensor([-1, -1, 0], dtype=torch.float32, device=device)  # [3]
    right_base_ptn  = torch.tensor([-1, 1, 0], dtype=torch.float32, device=device)   # [3]
    _points1 = torch.linspace(0, 1, finger_sample_num, device=device).unsqueeze(-1) * (left_base_ptn -  left_ctt_ptn)[None, :]  + left_ctt_ptn[None, :]   # [finger_sample_num, 3]
    _points2 = torch.linspace(0, 1, base_sample_num, device=device).unsqueeze(-1)   * (right_base_ptn - left_base_ptn)[None, :] + left_base_ptn[None, :]  # [finger_sample_num, 3]
    _points3 = torch.linspace(0, 1, finger_sample_num, device=device).unsqueeze(-1) * (right_ctt_ptn - right_base_ptn)[None, :] + right_base_ptn[None, :] # [finger_sample_num, 3]
    raw_discretized = torch.cat([_points1[:-1], _points2[:-1], _points3], dim=0) # [2*finger_sample_num + base_sample_num -2 , 3] = [PN, 3]
    # 
    HW_ratio = int(np.ceil(finger_height / finger_width).astype(np.int32))
    h_interim = finger_height / HW_ratio
    h_coord   = torch.linspace(0, 1, HW_ratio, device=device) * h_interim # [HW_ratio]
    h_coord_center = torch.mean(h_coord)
    h_coord   -= h_coord_center
    h_coord   = h_coord.unsqueeze(0) # [1, HW_ratio]
    raw_discretized = raw_discretized.unsqueeze(-2).tile(1, HW_ratio, 1) # [PN, HW_ratio, 3]
    raw_discretized[..., 2] = h_coord
    raw_discretized = torch.reshape(raw_discretized, (-1, 3)) # [PN*HW_ratio, 3]
    
    if append_center:
        raw_discretized = torch.cat([raw_discretized, torch.zeros(1, 3, device=device)], dim=0)

    SHAPE = cttgrasp.shape[:-1] # [...]
    for i in range(len(SHAPE)):
        raw_discretized = raw_discretized.unsqueeze(0)
    # raw_discretized [..., PN, 3]

    
    contact_points = get_attr_contact_grasp(cttgrasp, 'contact_points') # [..., 2, 3]
    approach_angle  = get_attr_contact_grasp(cttgrasp, "approach_angles") # [...]
    depth          = get_attr_contact_grasp(cttgrasp, "depths", keepdim=True) # [..., 1]
    width = torch.norm(contact_points[..., 1, :] - contact_points[..., 0, :], dim=-1, keepdim=True) # [..., 1]
    center = (contact_points[..., 1, :] + contact_points[..., 0, :]) / 2 # [..., 3]
    rotation_matrices = dexnet_params_to_matrix(contact_points[..., 1, :] - contact_points[..., 0, :], approach_angle) # [..., 3, 3]
    
    Ts = torch.zeros((*SHAPE, 4, 4), device=device) # [..., 4, 4]
    Ts[..., 0:3, 0:3]   = rotation_matrices
    Ts[..., 0:3, 3]     = center
    Ts[..., 3, 3]       = 1
    
    raw_discretized = torch.tile(raw_discretized, (*SHAPE, 1, 1)) # [..., PN, 3]
    raw_discretized[..., 0] *= (depth[..., :] + 0.02) 
    raw_discretized[..., 0] -= finger_width/2
    raw_discretized[..., 1] *= (width[..., :] / 2 + finger_width/2)
    discretized = transform_points(raw_discretized, Ts) # [..., PN, 3]
    return discretized

def gen_discretized_gripper(
    cttgrasp: torch.Tensor,
    finger_sample_num: int,
    base_sample_num: int,
    finger_width: float,
    finger_height: float,
    finger_length: float,
    append_center: bool = False,
    timer_enabled: bool = False,
):
    """
    Args:
        cttgrasp (torch.Tensor): [..., 11]
    Returns:
        discretized (torch.Tensor): [..., PN, 3]
    """
    device = cttgrasp.device

    _timer = _CudaSectionTimer(device=device, enabled=timer_enabled)
    _timer.start("0.meta")
    SHAPE = cttgrasp.shape[:-1]
    nd = len(SHAPE)
    _timer.stop("0.meta")

    # -------------------------
    # A) 生成 raw_discretized 基元（本地坐标）——保持不改
    # -------------------------
    _timer.start("1.make_constants")
    left_ctt_ptn   = torch.tensor([0, -1, 0], dtype=torch.float32, device=device)
    right_ctt_ptn  = torch.tensor([0,  1, 0], dtype=torch.float32, device=device)
    left_base_ptn  = torch.tensor([-1, -1, 0], dtype=torch.float32, device=device)
    right_base_ptn = torch.tensor([-1,  1, 0], dtype=torch.float32, device=device)
    _timer.stop("1.make_constants")

    _timer.start("2.linspace_points")
    t_f = torch.linspace(0, 1, finger_sample_num, device=device).unsqueeze(-1)
    t_b = torch.linspace(0, 1, base_sample_num,   device=device).unsqueeze(-1)

    _points1 = t_f * (left_base_ptn -  left_ctt_ptn)[None, :]  + left_ctt_ptn[None, :]
    _points2 = t_b * (right_base_ptn - left_base_ptn)[None, :] + left_base_ptn[None, :]
    _points3 = t_f * (right_ctt_ptn - right_base_ptn)[None, :] + right_base_ptn[None, :]
    raw_discretized = torch.cat([_points1[:-1], _points2[:-1], _points3], dim=0)  # [PN0,3]
    _timer.stop("2.linspace_points")

    # -------------------------
    # B) 高度挤出 ——保持不改
    # -------------------------
    _timer.start("3.height_extrude")
    HW_ratio = int(np.ceil(finger_height / finger_width).astype(np.int32))
    h_interim = finger_height / HW_ratio
    h_coord = torch.linspace(0, 1, HW_ratio, device=device) * h_interim
    h_coord_center = torch.mean(h_coord)
    h_coord = (h_coord - h_coord_center).unsqueeze(0)  # [1,H]

    raw_discretized = raw_discretized.unsqueeze(-2).tile(1, HW_ratio, 1)  # [PN0,H,3]
    raw_discretized[..., 2] = h_coord
    raw_discretized = raw_discretized.reshape(-1, 3)  # [PN,3]
    if append_center:
        raw_discretized = torch.cat([raw_discretized, torch.zeros(1, 3, device=device)], dim=0)
    _timer.stop("3.height_extrude")

    # -------------------------
    # C) broadcast unsqueeze ——这里可以保留（但我们后面不再 tile 大张量）
    # -------------------------
    _timer.start("4.broadcast_shape_unsqueeze")
    for _ in range(len(SHAPE)):
        raw_discretized = raw_discretized.unsqueeze(0)  # -> [1,1,...,PN,3]
    _timer.stop("4.broadcast_shape_unsqueeze")

    # -------------------------
    # D) attrs + rot
    # -------------------------
    _timer.start("5.get_attrs")
    contact_points = get_attr_contact_grasp(cttgrasp, "contact_points")       # [...,2,3]
    approach_angle = get_attr_contact_grasp(cttgrasp, "approach_angles")      # [...]
    depth          = get_attr_contact_grasp(cttgrasp, "depths", keepdim=True) # [...,1]
    _timer.stop("5.get_attrs")

    _timer.start("6.compute_width_center_rot")
    v = contact_points[..., 1, :] - contact_points[..., 0, :]                 # [...,3]
    width  = torch.norm(v, dim=-1, keepdim=True)                              # [...,1]
    center = (contact_points[..., 1, :] + contact_points[..., 0, :]) / 2      # [...,3]
    rotation_matrices = dexnet_params_to_matrix(v, approach_angle)            # [...,3,3]
    _timer.stop("6.compute_width_center_rot")

    # =========================
    # E) 从这里开始优化：不再 build_Ts / 不再 scale_offset_raw / 不再 transform_points
    # =========================

    _timer.start("7.build_Ts")
    # 原来这里构造 Ts（4x4）很耗 & 没必要，这里保留计时点但不做
    _timer.stop("7.build_Ts")

    _timer.start("8.expand_raw_discretized_view")
    # 不再 expand 成 [...,PN,3] 后 in-place 写（expand 不能安全 in-place）
    # 我们改成：把 raw 的 xyz 拆开，然后广播出 x/y/z 标量场
    # raw_discretized 当前形状：[1,1,...,PN,3]
    base_xyz = raw_discretized  # view
    PN = base_xyz.shape[-2]
    _timer.stop("8.expand_raw_discretized_view")

    _timer.start("9.fused_scale_offset")
    # base_x/base_y/base_z: [1,1,...,PN]
    base_x = base_xyz[..., 0]  # [...,PN]
    base_y = base_xyz[..., 1]
    base_z = base_xyz[..., 2]

    # 标量系数：[...,1] -> [...,1]，后面会自动 broadcast 到 [...,PN]
    sx = depth + 0.02                                  # [...,1]
    sy = width * 0.5 + (finger_width * 0.5)            # [...,1]
    ox = - (finger_width * 0.5)                        # scalar

    # x,y,z: [...,PN]
    x = base_x * sx + ox
    y = base_y * sy
    z = base_z  # 已经是高度挤出

    _timer.stop("9.fused_scale_offset")

    _timer.start("10.fused_transform_points")
    # world = x*r0 + y*r1 + z*r2 + center
    # rotation_matrices: [...,3,3]
    r0 = rotation_matrices[..., :, 0]  # [...,3]
    r1 = rotation_matrices[..., :, 1]
    r2 = rotation_matrices[..., :, 2]

    # 生成输出：[...,PN,3]
    discretized = (
        x.unsqueeze(-1) * r0.unsqueeze(-2) +
        y.unsqueeze(-1) * r1.unsqueeze(-2) +
        z.unsqueeze(-1) * r2.unsqueeze(-2) +
        center.unsqueeze(-2)
    )
    _timer.stop("10.fused_transform_points")

    _timer.report(prefix="[CUDA TIMER] gen_discretized_gripper: ")
    return discretized

# endregion

# region: generate contact map
class _ContactMapDataset(Dataset):
    def __init__(self, sceneIds, cttgn:CttGraspNet):
        self.sceneIds = sceneIds
        self.cttgn = cttgn

    def get_data_keys(self, index:int):
        sceneId = self.sceneIds[index // 512]
        camera = 'kinect' if index % 2 == 0 else 'realsense'
        annId = index // 2 % 256

        return (sceneId, camera, annId)

    def __getitem__(self, index):
        sceneId, camera, annId = self.get_data_keys(index)

        sceneGrasp = torch.tensor(self.cttgn.loadContactGrasp(sceneId, camera, annId, fric_coef_thresh=2.0, return_numpy=True)) # [length, 14]
        intr       = torch.tensor(self.cttgn.load_intr(sceneId, camera))
        depth_map  = torch.tensor(self.cttgn.loadDepth(sceneId, camera, annId),dtype=torch.float32)
        depth_map = depth_map * 0.001  # [B, H, W]

        return sceneGrasp, intr, depth_map, torch.tensor(camera == "kinect", dtype=torch.int64)

    def __len__(self):
        return len(self.sceneIds) * 512

def _ContactMapDataset_collate_fn(batch):
    datas = batch
    sceneGrasp, intr, depth_map, camera = zip(*datas)
    sceneGrasp, padding_mask = stack_unequal_length(sceneGrasp, "max") # [B, length, 14]
    sceneGrasp[padding_mask] = 1e6
    intr = torch.stack(intr, dim=0)
    depth_map = torch.stack(depth_map, dim=0)
    camera    = torch.stack(camera) # [B]
    return sceneGrasp, intr, depth_map, camera

def _calc_ctt_map_batch(sceneGrasp:torch.Tensor, intr:torch.Tensor, depth_map:torch.Tensor, camera:torch.Tensor, super_proj_ratio = 8, with_grasp_map = False):
    """

    Args:
        sceneGrasp (torch.Tensor): [B, length, 14]
        intr (torch.Tensor): [B, 3, 3]
        depth_map (torch.Tensor): [B, H, W]
        with_grasp_map (bool, optional): _description_. Defaults to False.

    Returns:
        _type_: _description_
    """
    sceneGrasp = sceneGrasp.to(torch.float32) # [B, length, 14]
    intr       = intr.to(torch.float32) # [B, 3, 3]
    contact_points = get_attr_contact_grasp(sceneGrasp, 'contact_points') # [B, length, 2, 3]
    contact_points = contact_points.permute(0, 2, 1, 3)  # [B, 2, length, 3]
    scores = get_attr_contact_grasp(sceneGrasp, 'scores') # [B, length]
    B, H, W = depth_map.shape

    for i in range(B):
        if camera[i].item() == 0:
            depth_map[i] = filling_torch(depth_map[i].unsqueeze(0).unsqueeze(0), kernel_size=35, min_count=200).squeeze() # [H, W]
            depth_map[i] += 0.010
        else:
            depth_map[i] = filling_torch(depth_map[i].unsqueeze(0).unsqueeze(0), kernel_size=15, min_count=40).squeeze() # [H, W]
            depth_map[i] += 0.002

    ### Project the points
    length = contact_points.shape[2]
    _intr = intr * super_proj_ratio
    _intr[..., 2, 2] = 1
    # calc points in ICS
    proj_pos, in_field = project_point_cloud(_intr, (super_proj_ratio*H, super_proj_ratio*W), contact_points.reshape((B, -1, 3)))  # [B, 2*length, 3], [B, 2*length]
    # proj_pos = torch.reshape(proj_pos, (B, -1, 3))  # [B, 2*length, 3]
    # in_field = torch.reshape(in_field, (B, -1,))    # [B, 2*length]
    u = proj_pos[:, :, 0].long()    # [B, 2*length]
    v = proj_pos[:, :, 1].long()    # [B, 2*length]
    z = proj_pos[:, :, 2]           # [B, 2*length]
    _orig_index = torch.arange(u.shape[1], device='cuda')[None, :].tile(B, 1) # [B, 2*length] 
    B_ind = torch.arange(B, device='cuda').unsqueeze(1).tile(1, u.shape[1]) # [B, 2*length]
    to_proj = torch.stack([z, _orig_index, torch.cat((scores, scores), dim=-1)], dim=-1) # [B, 2*length, C]
    C =  to_proj.shape[-1]

    # assign to proj_map
    proj_info_map = torch.zeros((B, super_proj_ratio*H, super_proj_ratio*W, C), device='cuda') # [B, H, W, C]
    proj_info_map[B_ind[in_field], v[in_field], u[in_field]] = to_proj[in_field] # [B, H, W, C] 不投影界外的

    # filter those below the depth map
    _depth_map = torch.nn.functional.interpolate(depth_map[:, None, :, :], scale_factor=super_proj_ratio, mode='bilinear', align_corners=False).squeeze(1) # [B, H * super_ratio, W * super_ratio]
    _valid = torch.logical_and(proj_info_map[..., 0] > 0, proj_info_map[..., 0] < _depth_map) # [B, H * super_ratio, W * super_ratio]
    _invalid         = ~_valid
    proj_info_map[_invalid] = 0 # 排除在深度图下方的点

    # maxpooling
    _maxpool_score, maxpool_score_idx    = torch.nn.MaxPool2d(super_proj_ratio, super_proj_ratio, return_indices=True)(proj_info_map[..., -1][:, None, ...]) # 对score进行最大池化 [B, 1, H, W]
    B_ind = torch.arange(0, B, device='cuda').unsqueeze(1).unsqueeze(1).repeat(1, H, W) # [B, H, W]
    valid = _valid.reshape(B, -1)[B_ind, maxpool_score_idx.squeeze(1)] # [B, H, W]
    maxpool_score_idx   = maxpool_score_idx.repeat(1, C, 1, 1) # [B, C, H, W]
    channel_idx         = torch.arange(0, C, dtype=torch.int64, device='cuda').unsqueeze(1).unsqueeze(1).unsqueeze(0).repeat(B, 1, H, W) # [B, C, H, W]
    B_ind               = torch.arange(0, B, dtype=torch.int64, device='cuda').unsqueeze(1).unsqueeze(1).unsqueeze(1).repeat(1, C, H, W) # [B, C, H, W]
    maxpooled_ctt_maps  = proj_info_map.reshape(B, -1, C)[B_ind, maxpool_score_idx, channel_idx] # [B, C, H, W]
    proj_orig_index     = maxpooled_ctt_maps.permute(0, 2, 3, 1)[..., 1].to(torch.int32) # [B, H, W]

    # find Antipode
    antipode_index          = torch.zeros_like(proj_orig_index, dtype= torch.int32) # [B, H, W] 每个像素上的对趾点的原有index
    origin_grasp_index_map  = torch.zeros_like(proj_orig_index, dtype= torch.int32) # [B, H, W] 每个像素上抓取点本身的index
    ctt1 = torch.logical_and(proj_orig_index <  length,    proj_orig_index >= 0)
    ctt2 = torch.logical_and(proj_orig_index >= length,    proj_orig_index < 2*length)
    antipode_index[ctt1] = origin_grasp_index_map[ctt1] = proj_orig_index[ctt1] + length # [H, W]
    antipode_index[ctt2] = origin_grasp_index_map[ctt2] = proj_orig_index[ctt2] - length
    origin_grasp_index_map[ctt1] -= length

    # width
    meshgrid        = torch.stack(torch.meshgrid(torch.arange(W, device='cuda'), torch.arange(H, device='cuda')), dim=-1).transpose(0,1)  # [H, W, 2]
    meshgrid        = meshgrid[None, ...] # [1, H, W, 2]
    B_ind           = torch.arange(0, B, device='cuda').unsqueeze(1).unsqueeze(1).repeat(1, H, W) # [B, H, W]
    antipode_proj   = proj_pos[B_ind, antipode_index][..., :2] / super_proj_ratio # [B, H, W, 2]
    width           = torch.norm(meshgrid - antipode_proj, dim = -1, keepdim=True) # [B, H, W, 1]
    angle_vec       = torch.stack([antipode_proj[..., 0] - meshgrid[..., 0], antipode_proj[..., 1] - meshgrid[..., 1]], dim = -1) # [B, H, W, (x,y)]
    angle           = torch.arctan2(angle_vec[..., 1], angle_vec[..., 0])[..., None] # [B, H, W, 1]

    # ctt_grasp
    ctt_grasp_map = sceneGrasp[B_ind, origin_grasp_index_map] # [H, W, 11]
    if with_grasp_map:
        ctt_map = torch.cat([width, angle, ctt_grasp_map[..., 0:1], ctt_grasp_map], dim = -1) # [H, W, 14]
    else:
        ctt_map = torch.cat([width, angle, ctt_grasp_map[..., 0:1]], dim = -1) # [H, W, 3]
    # CttGraspNet.showContactMap_2d(ctt_map)
    ctt_map[~valid] = 0

    return ctt_map

from LauncherTemplate.Predictor import ModelFreePredictor
class calcContactMap_torch(ModelFreePredictor[_ContactMapDataset]):
    def __init__(self, dataset=None, batch_size=1, num_loading_workers=0, num_saving_workers=0):
        super().__init__(dataset, batch_size, num_loading_workers, num_saving_workers)
        self.collate_fn = _ContactMapDataset_collate_fn

    def run_model(self, datas):
        datas = [x.cuda() if isinstance(x, torch.Tensor) else x for x in datas]
        ctt_map = _calc_ctt_map_batch(*datas)
        return ctt_map
    
    def save_results(self, idx, ctt_map:torch.Tensor):
        for i, _map in zip(idx, ctt_map):
            sceneId, camera, annId = self.dataset.get_data_keys(i)
            path = os.path.join(self.dataset.cttgn.root, self.dataset.cttgn.ctt_map_dir, 'scene_%04d' % sceneId, camera, '%04d.npz' % annId)
            dir_ = os.path.dirname(path)
            os.makedirs(dir_, exist_ok=True)
            np.savez_compressed(path, ctt_map=_map.cpu().numpy().astype(np.float16))

# def calcContactMap_torch(cttgn:CttGraspNet, sceneIds:list[int], save = True, vis = False, load_worker = 0, save_worker = 0):
#     from torch.utils.data import Dataset, DataLoader
#     import torch.multiprocessing as mp
#     ### Initialize
#     batch_size = 4
    
#     dataset = _ContactMapDataset(sceneIds, cttgn)
#     dataloader = DataLoader(dataset, batch_size=batch_size, num_workers=load_worker, collate_fn=_ContactMapDataset_collate_fn)

#     if save and save_worker > 0:
#         # 启动多个进程保存预测结果
#         mp.set_start_method('spawn', force=True)  # 适用于 Windows & Linux
#         queue = mp.Queue()
#         workers = []
#         for worker_id in range(save_worker):
#             p = mp.Process(target=_save_processor, args=(queue, ))
#             p.start()
#             workers.append(p)

#     for datas, indices in tqdm(dataloader):
#         if batch_size == 1:
#             datas = [x.cuda().squeeze(0) for x in datas]
#             ctt_map = _calc_ctt_map(*datas)
#         else:
#             datas = [x.cuda() for x in datas]
#             ctt_map = _calc_ctt_map_batch(*datas)

#         if save:
#             sceneId, camera, annId = indices[0].item(), indices[1][0], indices[2].item()
#             path = os.path.join(cttgn.root, cttgn.ctt_map_dir + "2", 'scene_%04d' % sceneId, camera, '%04d.npz' % annId)
#             if save_worker > 0:
#                 queue.put((path, ctt_map))
#             else:
#                 _save_ctt_map(path, ctt_map)

# endregion

# region: utils for ctt_map

def widthangle_to_xy(width:ArrayLike, angle:ArrayLike):
    _module = torch if _ArrayLike_distinguish(width) == "torch" else np

    x = width * _module.cos(angle)
    y = width * _module.sin(angle)

    return x, y

def xy_to_widthangle(x:ArrayLike, y:ArrayLike):
    _module = torch if _ArrayLike_distinguish(x) == "torch" else np

    width = _module.sqrt(x**2 + y**2)
    angle = _module.arctan2(y, x)
    return width, angle

def ctt_map_widthangle_to_xy(ctt_map:torch.Tensor):
    ctt_map, orig_shape  = standardize_map_shape(ctt_map, "BSC", C=3, S_ndim=2, return_orig_shape=True) # [B, 3, H, W]
    width, angle = ctt_map[..., 0], ctt_map[..., 1]
    x, y = widthangle_to_xy(width, angle)
    new_ctt_map = ctt_map.clone()
    new_ctt_map[..., 0], new_ctt_map[..., 1] = x, y
    new_ctt_map = cvt_map_shape(new_ctt_map, "BSC", orig_shape)
    return new_ctt_map

def ctt_map_xy_to_widthangle(ctt_map:torch.Tensor):
    ctt_map, orig_shape  = standardize_map_shape(ctt_map, "BSC", C=3, S_ndim=2, return_orig_shape=True) # [B, 3, H, W]
    x, y = ctt_map[..., 0], ctt_map[..., 1]
    width, angle = xy_to_widthangle(x, y)
    new_ctt_map = ctt_map.clone()
    new_ctt_map[..., 0], new_ctt_map[..., 1] = width, angle
    new_ctt_map = cvt_map_shape(new_ctt_map, "BSC", orig_shape)
    return new_ctt_map

def normalize_ctt_map_xy(ctt_map:torch.Tensor):
    """
    ctt_map: [B, 3, H, W]
    """
    ctt_map, orig_shape  = standardize_map_shape(ctt_map, C=3, S_ndim=2, return_orig_shape=True) # [B, 3, H, W]
    H, W = ctt_map.shape[-2:]
    ctt_map[:, 0,...]       = ctt_map[:, 0,...] / W
    ctt_map[:, 1,...]       = ctt_map[:, 1,...] / W
    ctt_map = cvt_map_shape(ctt_map, "BCS", orig_shape)
    return ctt_map

def denormalize_ctt_map_xy(ctt_map:torch.Tensor):
    """
    ctt_map: [B, 3, H, W]
    """
    ctt_map, orig_shape  = standardize_map_shape(ctt_map, C=3, S_ndim=2, return_orig_shape=True) # [B, 3, H, W]
    H, W = ctt_map.shape[-2:]
    ctt_map[:, 0,...]       = ctt_map[:, 0,...] * W
    ctt_map[:, 1,...]       = ctt_map[:, 1,...] * W
    ctt_map = cvt_map_shape(ctt_map, "BCS", orig_shape)
    return ctt_map

def normalize_ctt_map_widthangle(ctt_map):
    """
    ctt_map: [B, 3, H, W]
    """
    H, W = ctt_map.shape[-2:]
    if len(ctt_map.shape) == 3:
        ctt_map[0,...]       = ctt_map[0,...] / W # normalize
        ctt_map[1,...]       = (ctt_map[1,...] + torch.pi) / (torch.pi*2) # normalize 0~1
        return ctt_map
    elif len(ctt_map.shape) == 4:
        ctt_map[:, 0,...]       = ctt_map[:, 0,...] / W
        ctt_map[:, 1,...]       = (ctt_map[:, 1,...] + torch.pi) / (torch.pi*2)
        return ctt_map

def denormalize_ctt_map_widthangle(ctt_map):
    """
    ctt_map: [B, 3, H, W]
    """
    H, W = ctt_map.shape[-2:]
    if len(ctt_map.shape) == 3:
        ctt_map[0,...]       = ctt_map[0,...] / W # denormalize
        ctt_map[1,...]       = ctt_map[1,...] * (torch.pi*2) - torch.pi # denormalize
        return ctt_map
    elif len(ctt_map.shape) == 4:
        ctt_map[:, 0,...]       = ctt_map[:, 0,...] / W
        ctt_map[:, 1,...]       = ctt_map[:, 1,...] * (torch.pi*2) - torch.pi
        return ctt_map
    
def half_downsample_ctt_map_widthangle(ctt_maps:torch.Tensor):
    """
    ctt_map: [B, 3, H, W]
    """
    
    # ctt_maps is expected to be [..., 14, H, W]
    B, C, H, W = ctt_maps.shape

    # Max pooling on the score channel (index 2)
    score_channel = ctt_maps[..., 2:3, :, :]
    maxpool = torch.nn.MaxPool2d(kernel_size=2, stride=2, return_indices=True)
    maxpool_score, maxpool_score_idx = maxpool(score_channel)  # [..., 1, H/2, W/2]
    maxpool_score_idx = maxpool_score_idx.repeat(1, C, 1, 1)  # Expand to match all channels [..., 14, H/2, W/2]
    
    # Flatten ctt_maps to gather max pooled values
    ctt_maps_flat = ctt_maps.view(B, C, -1)  # [..., 14, H*W]
    maxpooled_ctt_maps = torch.gather(ctt_maps_flat, 2, maxpool_score_idx.view(B, C, -1))
    maxpooled_ctt_maps = maxpooled_ctt_maps.view(B, C, H//2, W//2)  # Reshape back to [..., 14, H/2, W/2]
    
    # Scale first channel (X-coordinates)
    maxpooled_ctt_maps[:, 0] *= 0.5

    return maxpooled_ctt_maps  

_default_segments = (0.0, 0.3, 0.7, 1.0)

def raw_score_map_2_cls_score_map(raw_score_map:torch.Tensor, segments:Optional[list] = None):
    """
    Args:
        raw_score_map (torch.Tensor): [..., H, W]

    Returns:
        cls_score_map (torch.Tensor): [..., H, W]
    """
    segments = _default_segments if segments is None else segments
    
    cls_score_map = torch.zeros_like(raw_score_map, dtype=torch.long) # [..., H, W]
    for i in range(len(segments)-1):
        seg = segments[i]
        cls_score_map[raw_score_map > seg] = i + 1

    return cls_score_map

def cls_score_map_2_raw_score_map(cls_score_map:torch.Tensor, segments:Optional[list] = None):
    """
    Args:
        cls_score_map (torch.Tensor): [..., H, W]

    Returns:
        raw_score_map (torch.Tensor): [..., H, W]
    """
    segments = _default_segments if segments is None else segments
    
    raw_score_map = torch.zeros_like(cls_score_map, dtype=torch.float32) # [..., H, W]
    for i in range(len(segments)-1):
        raw_score_map[cls_score_map == i + 1] = (segments[i] + segments[i+1]) / 2

    return raw_score_map

def get_cls_score_cost_matrix():
    """
    Returns:
        cls_score_cost_matrix (torch.Tensor): [4, 4]
    """
    N = len(_default_segments)
    mids = [_default_segments[0]]
    for i in range(N - 1):
        mids.append((_default_segments[i] + _default_segments[i+1]) / 2)
    cls_score_cost_matrix = np.zeros((N, N), dtype=np.float32) # [N, N]
    for i in range(N):
        for j in range(N):
            cls_score_cost_matrix[i, j] = (mids[i] - mids[j])**2
    cls_score_cost_matrix *= 10
    cls_score_cost_matrix += 1
    return cls_score_cost_matrix
# endregion

# region: utils for grasp family
def cttmap_2_contact_family(denormalized_cttmap:torch.Tensor, pcd_map:torch.Tensor, SAMPLE_NUM:int|Literal["max", "min"], intr:torch.Tensor = None, score_map:Optional[torch.Tensor]=None):
    """
    Args:
        denormalized_cttmap (torch.Tensor): [B, 3, H, W] or [B, H, W, 3] or [3, H, W] or [H, W, 3]
        pcd_map (torch.Tensor): [B, 3, H, W] or [B, H, W, 3] or [3, H, W] or [H, W, 3]
        SAMPLE_NUM (int): sample number 
        intr (torch.Tensor): [B, 3, 3]
        score_map (torch.Tensor): [B, H, W]

    Returns:
        contact_family (torch.Tensor): [B, N, (x1,y1,z1, x2_1, y2_1, z2_1, x2_2, y2_2, z2_2)] or [N, (x1,y1,z1, x2_1, y2_1, z2_1, x2_2, y2_2, z2_2)]
    """
    has_B = denormalized_cttmap.ndim == 4
    denormalized_cttmap = standardize_map_shape(denormalized_cttmap, "BCS", C=3, S_ndim=2) # [B, 3, H, W]
    pcd_map             = standardize_map_shape(pcd_map,             "BCS", C=3, S_ndim=2) # [B, 3, H, W]

    ctt_map         = denormalized_cttmap
    DEVICE          = ctt_map.device

    # Get width, angle, score
    B, _, H, W = ctt_map.shape

    y_indices, x_indices = torch.meshgrid(torch.arange(H, dtype=torch.int64), torch.arange(W, dtype=torch.int64)) # [H, W], [H, W]
    y_indices = y_indices[None, None, ...].to(DEVICE).repeat(B, 1, 1, 1) # [B, 1, H, W]
    x_indices = x_indices[None, None, ...].to(DEVICE).repeat(B, 1, 1, 1) # [B, 1, H, W]
    widths = ctt_map[:, 0:1, ...] # [B, 1, H, W]
    angles = ctt_map[:, 1:2, ...] # [B, 1, H, W]
    x_offset = widths * torch.cos(angles) # [B, 1, H, W]
    y_offset = widths * torch.sin(angles) # [B, 1, H, W]
    end_point_in_I = torch.cat([x_offset, y_offset], dim=1) + torch.cat([x_indices, y_indices], dim=1) # [B, 2, H, W]

    hybrid_map = torch.cat([ctt_map, end_point_in_I, pcd_map], dim=1) # [B, 3+2+3, H, W]
    hybrid_map = torch.permute(hybrid_map, (0, 2, 3, 1)) # [B, H, W, 3+2+3,]

    if score_map is not None:
        scores = score_map
        scores = standardize_map_shape(scores, "BS", C=1, S_ndim=2) # [B, H, W]
    else:
        scores  = ctt_map[:, 2, ...] # [B, H, W]
    if isinstance(SAMPLE_NUM, str):
        if SAMPLE_NUM == "max":
            SAMPLE_NUM = torch.max(torch.sum(scores > 0, dim=[-1, -2])).item() # []
        elif SAMPLE_NUM == "min":
            SAMPLE_NUM = torch.min(torch.sum(scores > 0, dim=[-1, -2])).item() # []
        else:
            raise ValueError("SAMPLE_NUM should be 'max' or 'min' or int")
    # exclude outlier width
    scores[widths[:, 0]/W > 0.2] = 0
    scores[widths[:, 0]/W < 0.01] = 0
    scores[pcd_map[:, 2, ...] == 0.0] = 0

    ctts, padding_mask = batch_mask_slice(hybrid_map, scores, SAMPLE_NUM, padding_mode='zeros', select_mode='seq') # [B, SAMPLE_NUM, 8], [B, SAMPLE_NUM]
    end_point_in_I = ctts[..., 3:5] # [B, SAMPLE_NUM, 2]

    if intr is None:
        intr = estimate_intrinsics(pcd_map) # [B, 3, 3]
    x_3d = (end_point_in_I[..., 0] - intr[..., 0, 2].unsqueeze(-1)) * 1 / intr[..., 0, 0].unsqueeze(-1) # [B, SAMPLE_NUM]
    y_3d = (end_point_in_I[..., 1] - intr[..., 1, 2].unsqueeze(-1)) * 1 / intr[..., 1, 1].unsqueeze(-1) # [B, SAMPLE_NUM]
    z_3d = torch.ones_like(x_3d, device=DEVICE) # [B, SAMPLE_NUM]
    end_2_in_C = torch.stack([x_3d, y_3d, z_3d], dim=-1) # [B, SAMPLE_NUM, 3]
    end_1_in_C = torch.zeros_like(end_2_in_C, device=DEVICE) # [B, SAMPLE_NUM, 3]
    start_point_in_C = ctts[..., 5:8] # [B, SAMPLE_NUM, 3]

    contact_family = torch.cat([start_point_in_C, end_1_in_C, end_2_in_C], dim=-1) # [B, SAMPLE_NUM, 9]

    if not has_B:
        contact_family = contact_family[0]
        padding_mask = padding_mask[0]

    return contact_family, ~padding_mask

def visualize_contact_family(contact_family:torch.Tensor, return_geometry:bool=False):
    """
    Args:
        contact_family (torch.Tensor): [..., 9]
    """
    import open3d as o3d
    contact_family = torch.reshape(contact_family, (-1, 9)) # [?, 9]
    arrows = visualize_arrows(contact_family[:, 3:6], contact_family[:, 6:9]-contact_family[:, 3:6], radius=0.00125, return_geometry=True)
    starts = visualize_points_by_sphere(contact_family[:, :3], radius=0.005, colors=np.array([1.0, 0.0, 0.0]), resolution=10, merge=False, return_geometry=True)

    geos = []
    for a, s in zip(arrows, starts):
        geos.append(a+s)

    if return_geometry:
        return geos
    else:
        o3d.visualization.draw_geometries(geos)

def transform_contact_family(cttcontact_family:torch.Tensor, T:torch.Tensor):
    start_ptn = transform_points(cttcontact_family[..., 0:3], T) # [B, SAMPLE_NUM, 3]
    end1_ptn  = transform_points(cttcontact_family[..., 3:6], T) # [B, SAMPLE_NUM, 3]
    end2_ptn  = transform_points(cttcontact_family[..., 6:9], T) # [B, SAMPLE_NUM, 3]
    return torch.cat([start_ptn, end1_ptn, end2_ptn], dim=-1) # [B, SAMPLE_NUM, 9]

def calc_contact_family_width(contact_family:torch.Tensor) -> torch.Tensor:
    """
    Args:
        contact_family (torch.Tensor): [..., 9]

    Returns:
        torch.Tensor: [...]
    """
    contact_family_start_z  = contact_family[..., 2] # [BK, NUMBER, 1]
    contact_family_end_line = contact_family[..., 6:9] - contact_family[..., 3:6] # [BK, NUMBER, 3]
    t = (contact_family_start_z - contact_family[..., 5] ) / contact_family_end_line[..., 2] 
    inter = contact_family[..., 3:6] + t[..., None] * contact_family_end_line # [BK, NUMBER, 3]
    inter_dist = torch.norm(inter - contact_family[..., :3], dim=-1) # [BK, NUMBER, line_sample_num]

    return inter_dist

# endregion

# region: calc normal from pcd_map
from pytorch3d.ops import estimate_pointcloud_normals
from torch.nn import functional as F
class _NormalDataset(Dataset):
    def __init__(self, sceneIds, cttgn:CttGraspNet):
        self.sceneIds = sceneIds
        self.cttgn = cttgn

    def __getitem__(self, index):
        sceneId = self.sceneIds[index // 512]
        camera = 'kinect' if index % 2 == 0 else 'realsense'
        annId = index // 2 % 256

        intr       = torch.tensor(self.cttgn.load_intr(sceneId, camera))
        depth_map  = torch.tensor(self.cttgn.loadDepth(sceneId, camera, annId),dtype=torch.float32)
        return (intr, depth_map), (sceneId, camera, annId)

    def __len__(self):
        return len(self.sceneIds) * 512

def _calcNormalMap_torch(depth:torch.Tensor, intr:torch.Tensor, ratio:int):
    """_summary_

    Args:
        depth (torch.Tensor): [B, H, W]
        intr (torch.Tensor): [B, 3, 3]
        ratio (int): _description_

    Returns:
        normal: torch.Tensor: [B, H, W, 3]
    """
    kernel_size = 3
    stride      = 1
    assert kernel_size == 3
    pcd   = depth_to_pcd_map(depth[..., None], intr)            # [B, H, W, 3]
    pcd = pcd[:, ::ratio, ::ratio, :]                           # [B, H//ratio, W//ratio, 3]
    pcd   = pcd.permute(0, 3, 1, 2) # [B, 3, H//ratio, W//ratio] = [B, C, HD, WD]
    B, _, HD, WD = pcd.shape
    unfolded = F.unfold(pcd, kernel_size=kernel_size, padding=1) # [B, C*kernel_size*kernel_size, HD*W]
    B, C_, windows_num = unfolded.shape
    
    unfolded = unfolded.view(B, -1, kernel_size*kernel_size, HD, WD) # [B, C, kernel_size**2, HD, WD]

    neighbor_idx = torch.tensor([0, 1, 2, 5, 8, 7, 6, 3], device=depth.device)
    unfolded = unfolded[:, :, neighbor_idx, :, :] # [B, 3, 8, HD, WD]
    vector = unfolded - pcd.unsqueeze(2) # [B, 3, 8, HD, WD]
    vector_shift = torch.roll(vector, shifts=1, dims=2) # [B, 3, 8, HD, WD]
    normal_map = torch.cross(vector, vector_shift, dim=1) # [B, 3, 8, HD, WD]
    normal_map = normal_map.mean(dim=2) # [B, 3, HD, WD]
    normal_map = normal_map / torch.norm(normal_map, dim=1, keepdim=True) # [B, 3, HD, WD]

    backward = (pcd * normal_map).sum(dim=1) > 0
    normal_map = normal_map.permute(0, 2, 3, 1) # [B, HD, WD, 3]
    normal_map[backward] *= -1

    if ratio > 1:
        normal_map = torch.repeat_interleave(normal_map, ratio, dim=1) # [B, H, WD, 3]
        normal_map = torch.repeat_interleave(normal_map, ratio, dim=2) # [B, H, W, 3]

    return normal_map

def calcNormalMap_torch(cttgn:CttGraspNet, sceneIds:list[int], save = True, vis = False, batch_size=4, num_worker = 0, down_sample = True):
    def _visualize_normals(points, normals):
        if isinstance(points, torch.Tensor):
            points = points.cpu().numpy()
        if isinstance(normals, torch.Tensor):
            normals = normals.cpu().numpy()

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.normals = o3d.utility.Vector3dVector(normals)
        o3d.io.write_point_cloud("pointcloud.ply", pcd)
        
    from torch.utils.data import Dataset, DataLoader
    if down_sample:
        ratio = 2
    else:
        ratio = 1
    
    dataset = _NormalDataset(sceneIds, cttgn)
    dataloader = DataLoader(dataset, batch_size=batch_size, num_workers=num_worker, pin_memory=True)
    for datas, indices in tqdm(dataloader):
        datas = [x.cuda(non_blocking=True) for x in datas]
        intr, depth = datas # [B, 3, 3], [B, H, W]
        B, H, W = depth.shape[:3]
        normals = _calcNormalMap_torch(depth, intr, ratio)
        # _visualize_normals(pcd[0].reshape((-1, 3)), normals[0].reshape((-1, 3)))

        if save:
            normals = normals.cpu().numpy().astype(np.float16)
            for i in range(B):
                sceneId, camera, annId = int(indices[0][i]), str(indices[1][i]), int(indices[2][i])
                dir_ = os.path.join(cttgn.root, cttgn.normal_map_dir, 'scene_%04d' % sceneId, camera)
                os.makedirs(dir_, exist_ok=True)
                np.savez_compressed(os.path.join(dir_, '%04d.npz' % annId), normals=normals[i])
# endregion

if __name__ == "__main__":
    cttgn = CttGraspNet(r"G:\datasets\GraspNet1billion", split="all")
    # calcNormalMap_torch(cttgn, list(range(5, 190)), batch_size = 16, num_worker=4)
    # calcContactMap_torch(cttgn, list(range(0, 1)), save = True, load_worker=0, save_worker=0)

    dataset = _ContactMapDataset(list(range(158, 190)), cttgn)
    pd = calcContactMap_torch(dataset, batch_size=2, num_loading_workers=1, num_saving_workers=1)
    pd.if_save_result = True
    pd.predict_all()
