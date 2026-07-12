import torch
import numpy as np
import time
from typing import TypedDict
import ruamel.yaml
import os
import cv2
from scipy.spatial import cKDTree
import os
import open3d as o3d
import matplotlib.pyplot as plt
import trimesh
from scipy.interpolate import griddata
import tqdm
import torch
import torch.nn.functional as F
from torch import Tensor
from pytorch3d.ops import estimate_pointcloud_normals
from typing import Generic, TypeVar, Union, List, Tuple, Optional, Literal, Iterable
from typing_extensions import deprecated
ARRAYLIKE = TypeVar('ARRAYLIKE', torch.Tensor, np.ndarray)

CALE    = TypeVar('CALE', bound=Union[np.ndarray, torch.Tensor, "CombinedArrayLike"])
CAL     = TypeVar('CAL', bound='CombinedArrayLike')
KWLITERAL = TypeVar('KWLITERAL')
TensorLike = TypeVar("TensorLike", torch.Tensor, "CombinedTensor")

class CombinedArrayLike(Generic[CALE, CAL, KWLITERAL]):
    def __init__(self, *, shape:tuple[int] = None, **kwargs):
        self.__shared_shape:tuple[int] = shape if shape is not None else CombinedArrayLike._get_shared_shape(kwargs)
        self.__arraylikes:dict[str, CALE] = {}
        for k, v in kwargs.items():
            assert isinstance(v, (np.ndarray, torch.Tensor, CombinedArrayLike)), \
                f"{k} should be a numpy.ndarray, torch.Tensor or CombinedArrayLike"
            assert isinstance(k, str)
            assert self._check_shape(v), "the shape of the arraylike should be the same as the shared shape"
            self.__arraylikes[k] = v
        self.__shape_array = torch.zeros(self.__shared_shape, dtype=torch.bool, device=self.device)

    @property
    def shared_type(self):
        if len(self.__arraylikes) == 0:
            return None
        _type = type(self.get_element(list(self.get_keys())[0]))
        if all([isinstance(x, _type) for x in self.__arraylikes.values()]):
            return _type
        else:
            return None

    @property
    def _arraylikes(self):
        return self.__arraylikes

    @property
    def shape(self):
        return self.__shared_shape
    
    @property
    def dtype(self):
        if len(self.__arraylikes) == 0:
            return None
        _dtype = self.get_element(list(self.get_keys())[0]).dtype
        if all([x.dtype == _dtype for x in self.__arraylikes.values()]):
            return _dtype
        else:
            return None

    @property
    def device(self):
        if self.shared_type is None:
            return None
        return self.get_element(list(self.get_keys())[0]).device

    @property
    def num_arraylike(self):
        return len(self.__arraylikes)

    def _check_shape(self, array_like:CALE):
        shared_shape_length = len(self.__shared_shape)
        return all([CombinedArrayLike._get_shape(array_like)[:shared_shape_length][x] == self.__shared_shape[x] for x in range(len(self.__shared_shape))])

    @staticmethod
    def _get_shape(array_like:CALE):
        if isinstance(array_like, list):
            return (len(array_like), )
        else:
            return array_like.shape

    @staticmethod
    def _get_shared_shape(array_likes:dict[str, CALE]): #, defined_shape = None):
        assert len(array_likes) > 0, "array_likes should not be empty"
        shapes:list[tuple[int]] = [CombinedArrayLike._get_shape(v) for v in array_likes.values()]
        max_count = min([len(x) for x in shapes])
        count = 0
        while (count < max_count and all([x[count] == shapes[0][count] for x in shapes])):
            count += 1
        rlt = list(shapes[0][:count])
        # _c = 0
        # if defined_shape is not None:
        #     for s in defined_shape:
        #         if s == rlt[_c]:
        #             _c += 1
        #     rlt = rlt[:_c]
        return tuple(rlt)

    def update_element(self, name:str, array_like:CALE):
        self._check_shape(array_like)
        self.__arraylikes[name] = array_like

    def pop_element(self, name:str):
        return self.__arraylikes.pop(name)

    def clear_all_elements(self):
        self.__arraylikes.clear()

    def get_element(self, *name:KWLITERAL) -> CALE:
        if len(name) == 1:
            return self.__arraylikes[name[0]]
        else:
            return [self.__arraylikes[n] for n in name]

    def get_keys(self):
        return self.__arraylikes.keys()

    def __getitem__(self, slice_) -> CAL:
        arraylikes = {}
        for k, v in self.__arraylikes.items():
            arraylikes[k] = v[slice_]
        new_shape = self.__shape_array[slice_].shape
        return self.__class__(shape = new_shape, **arraylikes)
    
    def __setitem__(self, slice_, source:CAL):
        assert isinstance(source, CombinedArrayLike), "value should be a numpy.ndarray, torch.Tensor or CombinedArrayLike"
        keys = self.get_keys()
        assert set(keys) == set(source.get_keys()), "keys should be the same"
        for k, v in self.__arraylikes.items():
            self.__arraylikes[k][slice_] = source.get_element(k)

    def gen_full(self, size, fill_value=0.0):
        shared_shape_length = len(self.shape)
        new_arraylikes = {}
        for k, v in self.__arraylikes.items():
            if isinstance(v, np.ndarray):
                new_arraylikes[k] = np.full((*size, *v.shape[shared_shape_length:]), fill_value, dtype=v.dtype)
            elif isinstance(v, torch.Tensor):
                new_arraylikes[k] = torch.full((*size, *v.shape[shared_shape_length:]), fill_value, dtype=v.dtype, device=v.device)
            elif isinstance(v, CombinedArrayLike):
                new_arraylikes[k] = v.gen_full(size)
        return self.__class__(shape = size, **new_arraylikes)

    def tile(self, reps):
        shared_shape_length = len(self.shape)
        new_arraylikes = {}
        for k, v in self.__arraylikes.items():
            _reps = reps + (1,) * (len(v.shape) - len(reps))
            if isinstance(v, np.ndarray):
                new_arraylikes[k] = np.tile(v, _reps)
            elif isinstance(v, torch.Tensor):
                new_arraylikes[k] = v.tile(_reps)
            elif isinstance(v, CombinedArrayLike):
                new_arraylikes[k] = v.tile(_reps)
        return self.__class__(shape = tuple([self.shape[x] * reps[x] for x in range(shared_shape_length)]), **new_arraylikes)

    def take(self, indices, dim):
        shared_shape_length = len(self.shape)
        new_arraylikes = {}
        for k, v in self.__arraylikes.items():
            if isinstance(v, np.ndarray):
                new_arraylikes[k] = np.take(v, indices, axis=dim)
            elif isinstance(v, torch.Tensor):
                new_arraylikes[k] = torch.index_select(v, dim, indices)
            elif isinstance(v, CombinedArrayLike):
                new_arraylikes[k] = v.take(indices, dim)
        shape = [self.shape[x] for x in range(shared_shape_length)]
        shape[dim] = len(indices)
        return self.__class__(shape = tuple(shape), **new_arraylikes)

    def reshape(self, shape):
        shared_shape_length = len(self.shape)
        new_arraylikes:dict[str, CALE] = {}
        for k, v in self.__arraylikes.items():
            if isinstance(v, np.ndarray):
                new_arraylikes[k] = v.reshape((*shape, *v.shape[shared_shape_length:]))
            elif isinstance(v, torch.Tensor):
                new_arraylikes[k] = v.reshape((*shape, *v.shape[shared_shape_length:]))
            elif isinstance(v, CombinedArrayLike):
                new_arraylikes[k] = v.reshape(shape)
        shape = new_arraylikes[k].shape[:2]
        return self.__class__(shape = shape, **new_arraylikes)

    @classmethod
    def concatenate(cls, combineds:list[CAL], dim:int=0) -> CAL:
        if all([isinstance(c, np.ndarray) for c in combineds]):
            return np.concatenate(combineds, axis=dim)
        elif all([isinstance(c, torch.Tensor) for c in combineds]):
            return torch.cat(combineds, dim=dim)

        assert len(combineds) > 1, "combineds should have at least 2 elements"
        # check keys
        keys = combineds[0].get_keys()
        for c in combineds[1:]:
            assert set(keys) == set(c.get_keys()), "keys should be the same"
        # concat
        arraylikes = {}
        for k in keys:
            _arraylike_list = [c.get_element(k) for c in combineds]
            if   all(isinstance(x, np.ndarray)   for x in _arraylike_list):
                arraylikes[k] = np.concatenate(_arraylike_list, axis=dim)
            elif all(isinstance(x, torch.Tensor) for x in _arraylike_list):
                arraylikes[k] = torch.cat(_arraylike_list, dim=dim)
            elif all(isinstance(x, CombinedArrayLike) for x in _arraylike_list):
                arraylikes[k] = _arraylike_list[0].__class__.concatenate(_arraylike_list, dim)
            else:
                raise TypeError("all elements corrisponding to the key '%s' should be numpy.ndarray, torch.Tensor or CombinedArrayLike" % k)
        
        shared_shape = CombinedArrayLike._get_shared_shape(arraylikes)
        if len(shared_shape) > len(combineds[0].shape):
            _shared_shape = list(combineds[0].shape)
            _shared_shape[dim] = shared_shape[dim]
            shared_shape = tuple(_shared_shape)
        return cls(shape = shared_shape, **arraylikes)
    
    @classmethod
    def stack(cls, combineds:list[CAL], dim:int=0) -> CAL:
        if all([isinstance(c, np.ndarray) for c in combineds]):
            return np.stack(combineds, axis=dim)
        elif all([isinstance(c, torch.Tensor) for c in combineds]):
            return torch.stack(combineds, dim=dim)

        assert len(combineds) > 0, "combineds should have at least 1 elements"
        # check keys
        keys = combineds[0].get_keys()
        for c in combineds[1:]:
            assert set(keys) == set(c.get_keys()), "keys should be the same"
        # stack
        arraylikes = {}
        for k in keys:
            _arraylike_list = [c.get_element(k) for c in combineds]
            if   all(isinstance(x, np.ndarray)   for x in _arraylike_list):
                arraylikes[k] = np.stack(_arraylike_list, axis=dim)
            elif all(isinstance(x, torch.Tensor) for x in _arraylike_list):
                arraylikes[k] = torch.stack(_arraylike_list, dim=dim)
            elif all(isinstance(x, CombinedArrayLike) for x in _arraylike_list):
                arraylikes[k] = _arraylike_list[0].__class__.stack(_arraylike_list, dim)
            else:
                raise TypeError("all elements corrisponding to the key '%s' should be numpy.ndarray, torch.Tensor or CombinedArrayLike" % k)
        
        shared_shape = CombinedArrayLike._get_shared_shape(arraylikes)
        # if len(shared_shape) > len(combineds[0].shape) + 1:
        #     _shared_shape = list(combineds[0].shape)
        #     _shared_shape[dim] = shared_shape[dim]
        #     shared_shape = tuple(_shared_shape)
        return cls(shape = shared_shape, **arraylikes)
        
CombinedTensor_TYPE = TypeVar('CombinedTensor_TYPE', bound="CombinedTensor")
class CombinedTensor(CombinedArrayLike[torch.Tensor, CombinedTensor_TYPE, KWLITERAL], Generic[CombinedTensor_TYPE, KWLITERAL]):
    @property
    def device(self):
        if self.shared_type is None:
            return None
        return self.get_element(list(self.get_keys())[0]).device
    
    def to(self, *args, **kwargs):
        new_arraylikes = {}
        for k, v in self._arraylikes.items():
            new_arraylikes[k] = v.to(*args, **kwargs)
        return self.__class__(shape = self.shape, **new_arraylikes)

# region: torch function

def _ArrayLike_distinguish(array_like):
    if isinstance(array_like, torch.Tensor):
        return "torch"
    elif isinstance(array_like, np.ndarray):
        return "numpy"
    else:
        raise TypeError("The type of tensors should be torch.Tensor or np.ndarray.")

def resample(tensor:torch.Tensor, dim:int, sample_num:int, min_sample_num:int=0):
    success = True
    if tensor.shape[dim] > sample_num:
        indices = torch.randperm(tensor.shape[dim])[:sample_num].to(tensor.device)
        tensor = tensor.index_select(dim, indices) # [..., sample_num, ...]
    elif tensor.shape[dim] < sample_num:
        if tensor.shape[dim] < min_sample_num:
            success = False
        indices = torch.randint(tensor.shape[dim], (sample_num - tensor.shape[dim],))
        tensor = torch.cat((tensor, tensor.index_select(dim, indices)), dim=dim)
    return tensor, success

def torch_dilate(tensor:torch.Tensor, kernel_size:int=3, kernel_shape:Literal["square", "circle", "cross"]="square"):
    """
    tensor: [B, C, H, W]
    kernel_size: int
    kernel_shape: str
    """
    assert kernel_size % 2 == 1, "kernel_size should be odd"
    assert kernel_shape in ["square", "circle", "cross"], "kernel_shape should be square, circle or cross"
    if kernel_shape == "square":
        kernel = torch.ones(1, 1, kernel_size, kernel_size).to(tensor.device)
    elif kernel_shape == "circle":
        xx, yy = torch.meshgrid(torch.arange(kernel_size), torch.arange(kernel_size))
        kernel = ((xx - kernel_size//2)**2 + (yy - kernel_size//2)**2 <= (kernel_size//2)**2).float().unsqueeze(0).unsqueeze(0).to(tensor.device)
    elif kernel_shape == "cross":
        kernel = torch.zeros(1, 1, kernel_size, kernel_size).to(tensor.device)
        kernel[:, :, kernel_size//2, :] = 1
        kernel[:, :, :, kernel_size//2] = 1
    dilated = torch.nn.functional.conv2d(tensor.float(), kernel, padding="same")
    return dilated > 0.5
        
def torch_depth_filling(img:torch.Tensor, kernel_size=7):
    """
    img: [B, C, H, W]
    """
    invalid = img == 0
    valid = ~invalid
    count_kernel = torch.ones(1, 1, kernel_size, kernel_size).to(img.device)
    counting = torch.nn.functional.conv2d(valid.float(), count_kernel, padding="same")
    value    = torch.nn.functional.conv2d(img.float(),   count_kernel, padding="same")
    invalid[counting == 0] = 0
    filled = img.clone()
    filled[invalid] = (value / counting)[invalid]

    return filled

def merge_mesh(meshes:list[trimesh.Trimesh]):
    mesh = o3d.geometry.TriangleMesh()
    for m in meshes:
        mesh += m
    return mesh

def visualize_points(   points:ARRAYLIKE, 
                        normals:Optional[ARRAYLIKE]=None, 
                        colors:Optional[ARRAYLIKE]=None, 
                        normal_length=0.1,
                        return_geometry=False):
    """
    显示点云及其法向量，法向量用线表示。
    
    参数:
    - points (numpy.ndarray): 点云数据，形状为 [N, 3]。
    - normals (numpy.ndarray, optional): 点云的法向量，形状为 [N, 3]。如果未提供，将自动计算法向量。
    - colors (numpy.ndarray, optional): 点云的颜色，形状为 [N, 3]，范围为 [0, 1]。默认使用白色。
    - normal_length (float): 法向量的长度，默认为 0.1。
    """
    if isinstance(points, torch.Tensor):
        points = points.cpu().detach().numpy()
    if normals is not None and isinstance(normals, torch.Tensor):
        normals = normals.cpu().detach().numpy()
    if colors is not None and isinstance(colors, torch.Tensor):
        colors = colors.cpu().detach().numpy()

    geos = []

    # 转换为 Open3D 点云对象
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    # 设置点云颜色
    if colors is not None:
        if colors.shape == (3,):
            colors = np.tile(colors, (points.shape[0], 1))
        pcd.colors = o3d.utility.Vector3dVector(colors)
    geos.append(pcd)
    
    # 创建法向量线段
    if normals is not None:
        lines = []
        for i in range(len(points)):
            lines.append([i, i + len(points)])  # 每个点与法向量端点连接

        # 法向量端点位置
        normals_points = points + normals * normal_length

        # 创建线段几何体
        lines_geometry = o3d.geometry.LineSet()
        lines_geometry.points = o3d.utility.Vector3dVector(np.vstack([points, normals_points]))
        lines_geometry.lines = o3d.utility.Vector2iVector(lines)
        lines_geometry.colors = o3d.utility.Vector3dVector(0.5*np.ones((len(lines), 3)))  # 法向量线条为白色

        geos.append(lines_geometry)


    # 可视化点云和法向量
    if return_geometry:
        return geos
    
    o3d.visualization.draw_geometries(geos,
                                      window_name="Point Cloud with Normals",
                                      width=800, height=600)

def visualize_points_by_sphere(points: Union[np.ndarray, torch.Tensor], 
                               radius: Union[np.ndarray, torch.Tensor, float] = 0.01,
                               colors: Optional[Union[np.ndarray, torch.Tensor]] = None, 
                               resolution: int = 3,
                               merge: bool = True,
                               return_geometry=False):
    """在给定的点上放置球体，并可视化它们.

    Args:
        points (ARRAYLIKE): [N, 3] 形状的点，表示球心位置
        radius (ARRAYLIKE | float, optional): [N] 形状的数组或单个 float，表示球体半径. Defaults to 0.01.
        colors (Optional[ARRAYLIKE], optional): [N, 3] 形状的数组，表示球体颜色（RGB归一化）. Defaults to None (白色).
        return_geometry (bool, optional): 是否返回 Open3D 几何对象. Defaults to False.
    """
    if isinstance(points, torch.Tensor):
        points = points.cpu().detach().numpy()
    if isinstance(radius, torch.Tensor):
        radius = radius.cpu().detach().numpy()
    elif isinstance(radius, (float, int)):
        radius = np.full((points.shape[0],), radius)
    
    N = points.shape[0]  # 点的个数
    if colors is None:
        colors = np.ones((N, 3))  # 默认为白色
    elif isinstance(colors, torch.Tensor):
        colors = colors.cpu().detach().numpy()
    elif isinstance(colors, (list, tuple)):
        colors = np.array(colors)
    
    assert isinstance(points, np.ndarray), "points should be a numpy.ndarray or torch.Tensor"
    assert isinstance(radius, np.ndarray), "radius should be a numpy.ndarray or torch.Tensor"
    assert isinstance(colors, np.ndarray), "colors should be a numpy.ndarray or torch.Tensor"

    if colors.ndim == 1:
        assert colors.shape == (3,), "colors should be a single color or have the same shape as points"
        colors = np.tile(colors, (points.shape[0], 1))

    points = np.asarray(points)  # 确保是 numpy 数组
    N = points.shape[0]  # 点的个数


    if colors is None:
        colors = np.ones((N, 3))  # 默认为白色
    else:
        colors = np.asarray(colors)
        if colors.shape[0] != N:
            raise ValueError(f"colors 形状 {colors.shape} 与 points 形状 {points.shape} 不匹配!")

    geometries = []
    
    spheres = []
    for i in range(N):
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius[i], resolution=resolution)  # 创建球体，减小面数
        sphere.translate(points[i])  # 移动到指定点
        sphere.paint_uniform_color(colors[i])  # 设定颜色
        sphere.compute_vertex_normals()  # 计算法向量，提高渲染质量
        spheres.append(sphere)
    if merge:
        spheres = merge_mesh(spheres)
        geometries.append(spheres)
    else:
        geometries = spheres

    if return_geometry:
        return geometries

    # 可视化
    o3d.visualization.draw_geometries(geometries)
    
def visualize_arrows(start_points:ARRAYLIKE, offsets:ARRAYLIKE, radius = 0.00125, head_scaler = 1.0,
                     resolution = 20, 
                     arrow_type:Literal["cone_head", "double_cone_head", "sphere_head", "double_sphere_head", "line", "line_with_round_end"] = "cone_head",
                     return_geometry=False):
    """
    生成 N 个箭头，箭头从 `start_points` 指定的起点出发，长度和方向由 `offsets` 指定。
    
    参数：
        start_points (ndarray): 形状为 (N, 3) 的起点坐标。
        offsets (ndarray): 形状为 (N, 3) 的偏移量（箭头的方向和长度）。
    
    返回：
        arrows (list): 一个包含 N 个箭头（open3d.geometry.LineSet）的列表。
    """
    from scipy.spatial.transform import Rotation as R
    assert arrow_type in ["cone_head", "double_cone_head", "sphere_head", "double_sphere_head", "line", "line_with_round_end"]
    if isinstance(start_points, torch.Tensor):
        start_points = start_points.cpu().detach().numpy()
    if isinstance(offsets, torch.Tensor):
        offsets = offsets.cpu().detach().numpy()

    if start_points.ndim == 1:
        start_points = start_points.reshape(1, -1)
    if offsets.ndim == 1:
        offsets = offsets.reshape(1, -1)

    assert start_points.shape == offsets.shape, "start_points 和 offsets 的形状必须相同"
    

    N = start_points.shape[0]
    arrows = []
    
    for i in range(N):
        start = start_points[i]
        offset = offsets[i]
        length = np.linalg.norm(offset)  # 计算偏移量的长度
        if np.abs(length) < 1e-9:
            continue  # 偏移量为 0，不生成箭头
        radius = min(radius, length/2 - 1e-6)  # 箭头的长度不超过偏移量的长度
        
        cylinder_radius = radius
        cone_radius     = radius*2 * head_scaler

        if arrow_type == "cone_head":
            cone_height = cone_radius * 2
            arrow = o3d.geometry.TriangleMesh.create_arrow(
                cylinder_radius = cylinder_radius,  # 设置箭头的半径
                cone_radius     = cone_radius,   # 设置箭头的长度（将被偏移量的大小所决定）
                cylinder_height = max(length - cone_height, 0.001),  # 设置箭头的长度
                cone_height     = cone_height,   # 设置箭头的长度
                resolution      = resolution # 设置箭头的分辨率
            )
        elif arrow_type == "double_cone_head":
            cone_height = cone_radius * 2
            arrow = o3d.geometry.TriangleMesh.create_arrow(
                cylinder_radius = cylinder_radius,  # 设置箭头的半径
                cone_radius     = cone_radius,   # 设置箭头的长度（将被偏移量的大小所决定）
                cylinder_height = max(length - 2 * cone_height, 0.001),  # 设置箭头的长度
                cone_height     = cone_height,   # 设置箭头的长度
                resolution      = resolution # 设置箭头的分辨率
            ) 
            start_cone = o3d.geometry.TriangleMesh.create_cone(
                radius          = cone_radius,
                height          = cone_height,
                resolution      = resolution
            )
            start_cone.rotate(R.from_euler('xyz', [0, 0, np.pi]).as_matrix(), center=(0, 0, 0))
            arrow = arrow + start_cone
            arrow.translate(np.array([[0.0, 0.0, cone_height]]).T)
        elif arrow_type == "sphere_head" or arrow_type == "double_sphere_head":
            arrow = o3d.geometry.TriangleMesh.create_cylinder(
                radius          = cylinder_radius,
                height          = length,
                resolution      = resolution
            )
            arrow.translate(np.array([[0.0, 0.0, length/2]]).T)  # 平移到中间位置
            endpoints = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, length]])
            if "double" not in arrow_type:
                endpoints = endpoints[1:2] # [1, 3]

            spheres = visualize_points_by_sphere(
                endpoints, 
                cone_radius, 
                resolution=resolution, 
                return_geometry=True)
            arrow = arrow + spheres[0]
        elif arrow_type == "line" or arrow_type == "line_with_round_end":
            arrow = o3d.geometry.TriangleMesh.create_cylinder(
                radius          = cylinder_radius,
                height          = length,
                resolution      = resolution
            )
            arrow.translate(np.array([[0.0, 0.0, length/2]]).T)  # 平移到中间位置
            if arrow_type == "line_with_round_end":
                endpoints = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, length]])
                spheres = visualize_points_by_sphere(
                    endpoints, 
                    cylinder_radius, 
                    resolution=resolution, 
                    return_geometry=True)
                arrow = arrow + spheres[0]

        # 将箭头平移到指定的起点位置
        direction = offset / np.linalg.norm(offset)  # 归一化偏移量，得到箭头的单位方向
        arrow.translate(start)
        rotation = R.align_vectors([direction], [[0, 0, 1]])[0]
        rotation_matrix = rotation.as_matrix()
        arrow.rotate(rotation_matrix, center=start)
        arrow.compute_vertex_normals() 
        arrows.append(arrow)
    
    if return_geometry:
        return arrows
    else:
        o3d.visualization.draw_geometries(arrows,
                                          window_name="Arrows",
                                          width=800, height=600)

def visualize_plane(plane_centers:ARRAYLIKE, plane_normals:ARRAYLIKE, 
                    plane_size:ARRAYLIKE|Tuple[float, float],
                    angle:ARRAYLIKE|float=np.pi/2,
                    center_uv:ARRAYLIKE|Tuple[float, float] = None,
                    colors:Optional[ARRAYLIKE]=None, return_geometry=False):
    """_summary_

    Args:
        plane_centers (ARRAYLIKE): [N, 3], the center of the plane
        plane_normals (ARRAYLIKE): [N, 3], the normal of the plane
        plane_size (ARRAYLIKE | Tuple[float, float]): [N, 2] or [2], the size of the plane 
        angle (ARRAYLIKE | float, optional): [N] or float, the planer rotation angle of the plane. Defaults to np.pi/2.
        center_uv (ARRAYLIKE | Tuple[float, float], optional): [N, 2] or [2], the center of the plane in uv coordinate. Defaults to None.
        colors (Optional[ARRAYLIKE], optional): [N, 3], the color of the plane. Defaults to None.
        return_geometry (bool, optional): whether return the geometry. Defaults to False.
    """
    def vectors_to_rotation_matrices(vectors: np.ndarray, angles:np.ndarray) -> np.ndarray:
        """
        计算将 z 轴单位向量 [0,0,1] 旋转到每个目标向量的旋转矩阵。
        
        参数：
            vectors: (N, 3) ndarray，每一行是一个目标方向向量（不一定是单位向量）

        返回：
            rotations: (N, 3, 3) ndarray，每一个是旋转矩阵
        """
        # 单位化目标向量
        v2 = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)  # (N,3)
        
        # 初始向量 z 轴
        v1 = np.array([0, 0, 1], dtype=np.float32)
        v1 = np.broadcast_to(v1, v2.shape)

        # 叉乘轴
        v = np.cross(v1, v2)  # (N,3)
        s = np.linalg.norm(v, axis=1, keepdims=True)  # (N,1)
        c = np.einsum('ij,ij->i', v1, v2).reshape(-1, 1)  # dot product -> (N,1)

        # 防止除以0
        s_safe = np.where(s == 0, 1e-8, s)

        # 构造反对称矩阵 K
        K = np.zeros((vectors.shape[0], 3, 3))
        K[:, 0, 1] = -v[:, 2]
        K[:, 0, 2] = v[:, 1]
        K[:, 1, 0] = v[:, 2]
        K[:, 1, 2] = -v[:, 0]
        K[:, 2, 0] = -v[:, 1]
        K[:, 2, 1] = v[:, 0]

        # I + K + K^2 * ((1 - c) / s^2)
        I = np.eye(3)[None, :, :]  # (1,3,3)
        K_squared = np.matmul(K, K)
        coeff = (1 - c) / (s_safe ** 2)
        R = I + K + K_squared * coeff[:, None]

        # in plane rotation
        cos_a = np.cos(angles)  # (N,)
        sin_a = np.sin(angles)

        rot_mats = np.zeros((len(angles), 3, 3), dtype=np.float32)

        # 填写旋转矩阵内容
        rot_mats[:, 0, 0] = cos_a
        rot_mats[:, 0, 1] = -sin_a
        rot_mats[:, 1, 0] = sin_a
        rot_mats[:, 1, 1] = cos_a
        rot_mats[:, 2, 2] = 1.0

        # 两个矩阵相乘
        rot_mats = np.matmul(rot_mats, R)
        return rot_mats
    
    if isinstance(plane_centers, torch.Tensor):
        plane_centers = plane_centers.cpu().detach().numpy()
    if isinstance(plane_normals, torch.Tensor):
        plane_normals = plane_normals.cpu().detach().numpy()
    if isinstance(plane_size, torch.Tensor):
        plane_size = plane_size.cpu().detach().numpy()
    elif isinstance(plane_size, (tuple, list)):
        plane_size = np.array(plane_size)
    if isinstance(angle, torch.Tensor):
        angle = angle.cpu().detach().numpy()
    if isinstance(center_uv, torch.Tensor):
        center_uv = center_uv.cpu().detach().numpy()
    elif isinstance(center_uv, (tuple, list)):
        center_uv = np.array(center_uv)
    elif center_uv is None:
        center_uv = np.array([0.5, 0.5])
    if isinstance(colors, torch.Tensor):
        colors = colors.cpu().detach().numpy()
    elif isinstance(colors, (tuple, list)):
        colors = np.array(colors)
    elif colors is None:
        colors = np.ones((plane_centers.shape[0], 3))
    
    assert isinstance(plane_centers, np.ndarray), "plane_centers should be a numpy.ndarray or torch.Tensor"
    assert isinstance(plane_normals, np.ndarray), "plane_normals should be a numpy.ndarray or torch.Tensor"
    assert isinstance(plane_size, np.ndarray), "plane_size should be a numpy.ndarray or torch.Tensor"
    assert isinstance(center_uv, np.ndarray) or center_uv is None, "center_uv should be a numpy.ndarray or torch.Tensor"
    assert isinstance(colors, np.ndarray) or colors is None, "colors should be a numpy.ndarray or torch.Tensor"

    if plane_centers.ndim == 1:
        plane_centers = plane_centers[None, :]
    if plane_normals.ndim == 1:
        plane_normals = plane_normals[None, :]
    if plane_size.ndim == 1:
        plane_size = np.tile(plane_size[None, :], (plane_centers.shape[0], 1)) # [N, 2]
    if center_uv is not None and center_uv.ndim == 1:
        center_uv = np.tile(center_uv[None, :], (plane_centers.shape[0], 1))
    if colors is not None and colors.ndim == 1:
        colors = np.tile(colors[None, :], (plane_centers.shape[0], 1))
    if isinstance(angle, (float, int)):
        angle = np.full((plane_centers.shape[0],), angle, dtype=np.float32)

    assert plane_centers.ndim == 2 and plane_centers.shape[1] == 3, "plane_centers should have shape [N, 3]"
    assert plane_normals.ndim == 2 and plane_normals.shape[1] == 3, "plane_normals should have shape [N, 3]"
    assert plane_size.ndim == 2 and plane_size.shape[1] == 2, "plane_size should have shape [N, 2]"
    assert angle.ndim == 1 and angle.shape[0] == plane_centers.shape[0], "angle should have shape [N]"
    assert center_uv.ndim == 2 and center_uv.shape[1] == 2, "center_uv should have shape [N, 2]"
    assert colors.ndim == 2 and colors.shape[1] == 3, "colors should have shape [N, 3]"

    plane_rot_mat = vectors_to_rotation_matrices(plane_normals, angle) # [N, 3, 3]

    planes = o3d.geometry.TriangleMesh()
    for i in range(plane_centers.shape[0]):
        plane_center = plane_centers[i]
        plane_size_i = plane_size[i]
        height = np.max(plane_size_i) * 0.001
        center_uv_i = center_uv[i]
        color_i = colors[i]

        plane = o3d.geometry.TriangleMesh.create_box(plane_size_i[0], plane_size_i[1], height)
        plane.translate(np.array([-plane_size_i[0]*center_uv_i[0], -plane_size_i[1]*center_uv_i[1], -height/2]))
        plane.rotate(plane_rot_mat[i], center=(0, 0, 0))
        plane.translate(plane_center)
        plane.paint_uniform_color(color_i)

        planes += plane

    if return_geometry:
        return [planes]
    else:
        return o3d.visualization.draw_geometries([planes], window_name="Planes")


def visualize_3dbbox_frame(start_points: Union[np.ndarray, torch.Tensor], 
                      offsets: Union[np.ndarray, torch.Tensor], 
                      frame_radius: float = 0.00,
                      resolution:int = 20,
                      return_geometry=False):
    """可视化 3D 轴对齐边界框（AABB），仅绘制线框，不绘制面。

    Args:
        start_points (ARRAYLIKE): [N, 3] 起始点，每个 bbox 的最小角点
        offsets (ARRAYLIKE): [N, 3] bbox 的宽度、高度、深度
        return_geometry (bool, optional): 是否返回 Open3D 几何对象. Defaults to False.
    """
    if isinstance(start_points, torch.Tensor):
        start_points = start_points.cpu().detach().numpy()
    if isinstance(offsets, torch.Tensor):
        offsets = offsets.cpu().detach().numpy()

    geometries = []
    
    for i in range(start_points.shape[0]):
        sp = start_points[i]
        ofs = offsets[i]

        # 计算 8 个顶点坐标
        bbox_vertices = np.array([
            sp,                                # 0: (x, y, z)
            sp + [ofs[0], 0, 0],               # 1: (x+w, y, z)
            sp + [ofs[0], ofs[1], 0],          # 2: (x+w, y+h, z)
            sp + [0, ofs[1], 0],               # 3: (x, y+h, z)
            sp + [0, 0, ofs[2]],               # 4: (x, y, z+d)
            sp + [ofs[0], 0, ofs[2]],          # 5: (x+w, y, z+d)
            sp + [ofs[0], ofs[1], ofs[2]],     # 6: (x+w, y+h, z+d)
            sp + [0, ofs[1], ofs[2]],          # 7: (x, y+h, z+d)
        ]) # [8, 3]

        # 定义边界框的 12 条边 (索引对应顶点)
        bbox_edges = np.array([
            [0, 1], [1, 2], [2, 3], [3, 0],  # 底面
            [4, 5], [5, 6], [6, 7], [7, 4],  # 顶面
            [0, 4], [1, 5], [2, 6], [3, 7],  # 竖向边
        ]) # [12, 2]

        if frame_radius == 0.0:
            # 创建 LineSet
            line_set = o3d.geometry.LineSet()
            line_set.points = o3d.utility.Vector3dVector(bbox_vertices)
            line_set.lines = o3d.utility.Vector2iVector(bbox_edges)
            line_set.colors = o3d.utility.Vector3dVector([[1, 0, 0]] * len(bbox_edges))  # 设为红色
        else:
            # 创建圆柱体表示边框
            line_points = bbox_vertices[bbox_edges] # [12, 2, 3]
            start = line_points[:, 0, :] # [12, 3]
            end   = line_points[:, 1, :] # [12, 3]
            direction = end - start
            line_list = visualize_arrows(start, direction, radius=frame_radius, arrow_type="line_with_round_end", resolution=resolution, return_geometry=True)
            line_set = o3d.geometry.TriangleMesh()
            for line in line_list:
                line_set += line

        geometries.append(line_set)

    if return_geometry:
        return geometries

    # 可视化
    o3d.visualization.draw_geometries(geometries)

def visualize_3dbbox_surface(start_points: Union[np.ndarray, torch.Tensor], 
                      offsets: Union[np.ndarray, torch.Tensor], 
                      return_geometry=False):
    """可视化 3D 轴对齐边界框（AABB），仅绘制面。

    Args:
        start_points (ARRAYLIKE): [N, 3] 起始点，每个 bbox 的最小角点
        offsets (ARRAYLIKE): [N, 3] bbox 的宽度、高度、深度
        return_geometry (bool, optional): 是否返回 Open3D 几何对象. Defaults to False.
    """
    if isinstance(start_points, torch.Tensor):
        start_points = start_points.cpu().detach().numpy()
    if isinstance(offsets, torch.Tensor):
        offsets = offsets.cpu().detach().numpy()

    width   = offsets[:, 0]
    height  = offsets[:, 1]
    depth   = offsets[:, 2]

    boxes = []
    for w, h, d, sp in zip(width, height, depth, start_points):
        sp = np.array(sp)
        box = o3d.geometry.TriangleMesh.create_box(width=w, height=h, depth=d).translate(sp).paint_uniform_color([1, 1, 1])
        box.compute_vertex_normals()
        boxes.append(box)

    if return_geometry:
        return boxes
    
    o3d.visualization.draw_geometries(boxes, window_name="3D Bounding Boxes")

def visualize_3dbbox_grid(start_points: Union[np.ndarray, torch.Tensor], 
                      offsets: Union[np.ndarray, torch.Tensor], 
                      grid_num: int = 5,
                      grid_size: float = 0.01,
                      return_geometry=False):
    """可视化 3D 轴对齐边界框（AABB），仅绘制面。

    Args:
        start_points (ARRAYLIKE): [N, 3] 起始点，每个 bbox 的最小角点
        offsets (ARRAYLIKE): [N, 3] bbox 的宽度、高度、深度
        return_geometry (bool, optional): 是否返回 Open3D 几何对象. Defaults to False.
    """


    if isinstance(start_points, torch.Tensor):
        start_points = start_points.cpu().detach().numpy()
    if isinstance(offsets, torch.Tensor):
        offsets = offsets.cpu().detach().numpy()

    grid_list = []
    for i in range(start_points.shape[0]):
        x_list = np.linspace(start_points[i][0], start_points[i][0] + offsets[i][0], grid_num+1)
        y_list = np.linspace(start_points[i][1], start_points[i][1] + offsets[i][1], grid_num+1)
        z_list = np.linspace(start_points[i][2], start_points[i][2] + offsets[i][2], grid_num+1)
        xy_grid = np.array(np.meshgrid(x_list, y_list)).T.reshape(-1, 2) # [N, 2]
        xz_grid = np.array(np.meshgrid(x_list, z_list)).T.reshape(-1, 2) # [N, 2]
        yz_grid = np.array(np.meshgrid(y_list, z_list)).T.reshape(-1, 2) # [N, 2]

        girders = []
        for xy in xy_grid:
            x, y = xy[0], xy[1]
            z = start_points[i][2]
            z_length = offsets[i][2]
            point = np.array([x, y, z]) - np.array([grid_size/2, grid_size/2, 0])
            box = o3d.geometry.TriangleMesh.create_box(width=grid_size, height=grid_size, depth=z_length).translate(point).paint_uniform_color([1, 1, 1])
            box.compute_vertex_normals()
            girders.append(box)
        for xz in xz_grid:
            x, z = xz[0], xz[1]
            y = start_points[i][1]
            y_length = offsets[i][1]
            point = np.array([x, y, z]) - np.array([grid_size/2, 0, grid_size/2])
            box = o3d.geometry.TriangleMesh.create_box(width=grid_size, height=y_length, depth=grid_size).translate(point).paint_uniform_color([1, 1, 1])
            box.compute_vertex_normals()
            girders.append(box)
        for yz in yz_grid:
            y, z = yz[0], yz[1]
            x = start_points[i][0]
            x_length = offsets[i][0]
            point = np.array([x, y, z]) - np.array([0, grid_size/2, grid_size/2])
            box = o3d.geometry.TriangleMesh.create_box(width=x_length, height=grid_size, depth=grid_size).translate(point).paint_uniform_color([1, 1, 1])
            box.compute_vertex_normals()
            girders.append(box)
        girders = merge_mesh(girders)
        grid_list.append(girders)

    if return_geometry:
        return grid_list
    
    o3d.visualization.draw_geometries(grid_list, window_name="3D Bounding Boxes")

def score_to_color(scores:ARRAYLIKE, cmap="viridis"):
    from matplotlib import cm
    """Maps scores to RGB colors using the specified colormap.

    Args:
        scores (array-like): Input scores, can be a NumPy array or a PyTorch tensor of any shape.
        cmap (str, optional): Colormap name. Defaults to "viridis".

    Returns:
        array-like: RGB colors with shape [..., 3].
    """
    # Convert to NumPy if input is a PyTorch tensor
    if (istensor := isinstance(scores, torch.Tensor)):
        device = scores.device
        scores = scores.detach().cpu().numpy()
    
    # Normalize scores to [0, 1]
    scores_min, scores_max = scores.min(), scores.max()
    if scores_max > scores_min:
        scores = (scores - scores_min) / (scores_max - scores_min)
    else:
        scores = np.zeros_like(scores)  # Avoid division by zero, map all to lowest color
    
    # Get colormap function
    cmap_func = cm.get_cmap(cmap)
    
    # Apply colormap and remove alpha channel
    colors = cmap_func(scores)[..., :3]  # Keep only RGB channels
    
    if istensor:
        colors = torch.from_numpy(colors).to(device)

    return colors


# endregion

def filling_numpy(img: np.ndarray, kernel_size=7, min_count = 1, to_fill:Optional[np.ndarray]=None, ref_map:Optional[np.ndarray]=None):
    """
    img: [..., H, W]
    """
    from scipy.ndimage import convolve
    # 创建卷积核
    assert len(img.shape) >= 2, "img should have at least 2 dimensions"

    count_kernel = np.ones((*[1 for x in range(len(img.shape) - 2)], kernel_size, kernel_size))

    # 识别有效和无效区域
    if to_fill is None:
        to_fill = img == 0
    elif isinstance(to_fill, np.ndarray):
        to_fill = to_fill.astype(np.bool_)
    else:
        raise TypeError("invalid should be a float, int or a numpy array")
    if ref_map is None:
        ref_map = ~to_fill
    assert to_fill.shape[-2:] == ref_map.shape[-2:], "invalid and valid should have the same shape"
    assert img.shape[-2:]         == ref_map.shape[-2:], "img and valid should have the same shape"
    if len(to_fill.shape) != len(img.shape): 
        to_fill = np.reshape(to_fill, (*[1 for x in range(len(img.shape) - len(to_fill.shape))], *to_fill.shape))
        to_fill = np.tile(to_fill, (*img.shape[:-2], 1, 1))
    if len(ref_map.shape) != len(img.shape):
        ref_map = np.reshape(ref_map, (*[1 for x in range(len(img.shape) - len(ref_map.shape))], *ref_map.shape))
        ref_map = np.tile(ref_map, (*img.shape[:-2], 1, 1))

    img_copy = img.copy()
    img_copy[~ref_map] = 0

    # 对有效区域进行卷积计数
    counting = convolve(ref_map.astype(float), count_kernel, mode='constant', cval=0.0)
    # 对原图像进行卷积
    value = convolve(img_copy.astype(float), count_kernel, mode='constant', cval=0.0)

    # 更新无效区域
    eroded = counting < min_count
    to_fill = np.logical_and(to_fill, ~eroded)
    filled = img.copy()
    filled[to_fill] = (value / counting)[to_fill]

    return filled

def filling_torch(img: torch.Tensor, kernel_size=7, min_count=1, to_fill: Optional[torch.Tensor] = None, ref_map: Optional[torch.Tensor] = None):
    """
    Fills missing values in `img` by averaging nearby valid values using a kernel.
    
    Parameters:
        img (torch.Tensor): Input image tensor with shape [B, C, H, W]
        kernel_size (int): Size of the kernel used for filling.
        min_count (int): Minimum count of valid neighbors to consider for filling.
        to_fill (Optional[torch.Tensor]): Boolean tensor where True indicates locations to fill. Defaults to `img == 0`. [B, C, H, W]
        ref_map (Optional[torch.Tensor]): Boolean tensor indicating valid locations. Defaults to `~to_fill`. [B, C, H, W]

    Returns:
        torch.Tensor: Filled image tensor.
    """
    # TODO 确定 img的shape
    from torch.nn import functional as F
    assert img.ndim >= 2, "img should have at least 2 dimensions"
    
    device = img.device
    dims = img.shape[-2:]

    # Identify invalid areas to fill and valid areas
    if to_fill is None:
        to_fill = img == 0
    elif not isinstance(to_fill, torch.Tensor):
        raise TypeError("to_fill should be a torch.Tensor")
    to_fill = to_fill.bool().to(device)

    if ref_map is None:
        ref_map = ~to_fill
    ref_map = ref_map.bool().to(device)

    # Ensure dimensions match
    assert to_fill.shape[-2:] == ref_map.shape[-2:], "to_fill and ref_map should have the same spatial shape"
    assert img.shape[-2:] == ref_map.shape[-2:], "img and ref_map should have the same spatial shape"
    if to_fill.shape[1] == 1:
        to_fill = to_fill.repeat(1, img.shape[1], 1, 1)
    if ref_map.shape[1] == 1:
        ref_map = ref_map.repeat(1, img.shape[1], 1, 1)
    
    # Copy img and mask out invalid areas
    img_copy = img.clone()
    img_copy[~ref_map] = 0

    # Create convolution kernel
    count_kernel = torch.ones((ref_map.shape[1], ref_map.shape[1], kernel_size, kernel_size), device=device)
    # Count valid pixels in the neighborhood
    counting = F.conv2d(ref_map.float(), count_kernel, padding=kernel_size // 2)    # [B, C, H, W]

    # Convolve the image
    value = F.conv2d(img_copy.float(), count_kernel, padding=kernel_size // 2)      # [B, C, H, W]

    # Update invalid areas based on `min_count`
    eroded = counting < min_count
    to_fill = to_fill & ~eroded

    # Calculate filled values
    filled = img.clone()
    filled[to_fill] = (value / (counting + 1e-6))[to_fill]  # Add small epsilon to avoid division by zero

    return filled

def filling_torch_variable_kernel(
    img: torch.Tensor,
    kernel_sizes: torch.Tensor,
    min_count=1,
    to_fill: Optional[torch.Tensor] = None,
    ref_map: Optional[torch.Tensor] = None
):
    """
    Fills missing values in `img` by averaging nearby valid values using per-batch kernels.

    Parameters:
        img (torch.Tensor): Input image tensor with shape [B, C, H, W] 
        kernel_sizes (torch.Tensor): 1D tensor of kernel sizes per batch element, shape [B]
        min_count (int): Minimum count of valid neighbors to consider for filling.
        to_fill (Optional[torch.Tensor]): Boolean tensor where True indicates locations to fill. Defaults to `img == 0`. [B, C, H, W]
        ref_map (Optional[torch.Tensor]): Boolean tensor indicating valid locations. Defaults to `~to_fill`. [B, C, H, W]

    Returns:
        torch.Tensor: Filled image tensor.
    """
    assert img.ndim == 4, "img must be 4D (B, C, H, W)"
    B, C, H, W = img.shape
    device = img.device
    kernel_sizes = kernel_sizes.to(device)
    max_k = kernel_sizes.max().item()
    assert max_k % 2 == 1, "All kernel sizes must be odd"

    # Prepare to_fill and ref_map
    if to_fill is None:
        to_fill = img == 0
    to_fill = to_fill.bool().to(device)

    if ref_map is None:
        ref_map = ~to_fill
    ref_map = ref_map.bool().to(device)

    # Clone input and mask invalid
    img_copy = img.clone()
    img_copy[~ref_map] = 0.0

    # --- Build kernels [B*C, 1, max_k, max_k] ---
    count_kernel = torch.zeros((B * C, 1, max_k, max_k), device=device)
    for b in range(B):
        k = kernel_sizes[b].item()
        pad = (max_k - k) // 2
        count_kernel[b*C:(b+1)*C, 0, pad:pad+k, pad:pad+k] = 1.0

    # Reshape input to [1, B*C, H, W] for grouped conv
    img_reshaped = img_copy.view(1, B * C, H, W)
    ref_reshaped = ref_map.float().view(1, B * C, H, W)

    # Perform grouped conv (each group processes one sample-channel pair)
    counting = F.conv2d(ref_reshaped, count_kernel, padding=max_k // 2, groups=B * C)
    value = F.conv2d(img_reshaped.float(), count_kernel, padding=max_k // 2, groups=B * C)

    counting = counting.view(B, C, H, W)
    value = value.view(B, C, H, W)

    # Erosion mask
    eroded = counting < min_count
    to_fill = to_fill & ~eroded

    # Fill values
    filled = img.clone()
    filled[to_fill] = (value / (counting + 1e-6))[to_fill]

    return filled


def project_numpy(camera_intrinsic, image_size:tuple[int, int], point_cloud):
    """project point cloud to image plane

    Args:
        camera_intrinsic(np.ndarray):       shape (3, 3)
        image_size      (tuple[int, int]):  represent the height and width of the image
        point_cloud     (np.ndarray):       shape (..., 3)

    Returns:
        bool_mask       (np.ndarray):       shape (...,), bool mask for the points that are projected to the image plane
        projection      (np.ndarray):       shape (..., 2), the projected points
    """
    H, W = image_size
    # 相机内参矩阵
    fx, fy = camera_intrinsic[0, 0], camera_intrinsic[1, 1]
    cx, cy = camera_intrinsic[0, 2], camera_intrinsic[1, 2]

    # 获取点的坐标
    x = point_cloud[..., 0]
    y = point_cloud[..., 1]
    z = point_cloud[..., 2]

    # 投影到图像平面
    u = fx * x / z + cx
    v = fy * y / z + cy

    # 生成布尔掩码
    bool_mask:np.ndarray = (
        (u >= 0) & (u < W) &
        (v >= 0) & (v < H) &
        (z > 0)
    )

    projection = np.stack((u, v), axis=-1)

    return bool_mask, projection

def project_torch(camera_intrinsic: torch.Tensor, image_size: tuple[int, int], point_cloud: torch.Tensor):
    """
    Project point cloud to image plane.

    Args:
        camera_intrinsic (torch.Tensor): shape (3, 3)
        image_size (Tuple[int, int]): Tuple representing the height and width of the image
        point_cloud (torch.Tensor): shape (..., 3)

    Returns:
        bool_mask (torch.Tensor): shape (...,), bool mask for the points that are projected to the image plane
        projection (torch.Tensor): shape (..., 3), the projected points
    """
    H, W = image_size
    device = point_cloud.device

    # Camera intrinsic parameters
    fx, fy = camera_intrinsic[0, 0].to(device), camera_intrinsic[1, 1].to(device)
    cx, cy = camera_intrinsic[0, 2].to(device), camera_intrinsic[1, 2].to(device)

    # Extract point coordinates
    x = point_cloud[..., 0]
    y = point_cloud[..., 1]
    z = point_cloud[..., 2]

    # Project to image plane
    u = fx * x / z + cx
    v = fy * y / z + cy

    # Generate boolean mask for points within the image bounds and in front of the camera
    bool_mask = (u >= 0) & (u < W) & (v >= 0) & (v < H) & (z > 0)

    # Stack u and v coordinates to create projection
    projection = torch.stack((u, v, z), dim=-1)

    return bool_mask, projection

def project_point_cloud(camera_intrinsic:ARRAYLIKE, image_size: tuple[int, int], point_cloud:ARRAYLIKE):
    """_summary_

    Args:
        camera_intrinsic (ARRAYLIKE): [..., 3, 3]
        image_size (tuple[int, int]): image_size
        point_cloud (ARRAYLIKE): [..., N, 3]

    Returns:
        _type_: _description_
    """
    _module = torch if _ArrayLike_distinguish(camera_intrinsic) == "torch" else np

    assert camera_intrinsic.shape[-2:] == (3, 3), "camera_intrinsic should have shape [..., 3, 3]"
    assert point_cloud.shape[-1] == 3, "point_cloud should have shape [..., N, 3]"
    assert camera_intrinsic.shape[:-2] == point_cloud.shape[:-2], "camera_intrinsic and point_cloud should have the same shape"

    H, W = image_size

    # Camera intrinsic parameters
    fx, fy = camera_intrinsic[..., 0, 0], camera_intrinsic[..., 1, 1]# [...]
    cx, cy = camera_intrinsic[..., 0, 2], camera_intrinsic[..., 1, 2]

    # Extract point coordinates
    x = point_cloud[..., 0] # [..., N]
    y = point_cloud[..., 1] # [..., N]
    z = point_cloud[..., 2] # [..., N]

    # Project to image plane
    u = fx[..., None] * x / z + cx[..., None] # [..., N]
    v = fy[..., None] * y / z + cy[..., None] # [..., N]

    # Generate boolean mask for points within the image bounds and in front of the camera
    bool_mask = (u >= 0) & (u < W) & (v >= 0) & (v < H) & (z > 0) # [..., N]

    # Stack u and v coordinates to create projection
    projection = _module.stack((u, v, z), -1) # [..., N, 3]

    return projection, bool_mask

SHAPE_TYPE = Literal["BCS", "BSC", "BS", "SC", "CS", "S"]


def standardize_map_shape(input_map:ARRAYLIKE, output_shape_type:SHAPE_TYPE = "BCS", S:Optional[tuple[int]] = None, 
                          B:Optional[int] = None, C:Optional[int] = None, S_ndim:int = None, return_orig_shape=False):
    """normalize the shape of the map to [B, C, H, W]   

    Args:
        input_map (ARRAYLIKE): [B, C, H, W], [B, H, W, C], [H, W, C], [C, H, W], [B, H, W](C=1 only), [H, W](C=1 only)
        S (tuple[int]): the shape of the map. For example, (H, W) is the `S` of [B, H, W, 1]
        output_shape_type (SHAPE_TYPE, optional): the output shape type. Defaults to "BCS".
        B (int): 

    Returns:
        map (ARRAYLIKE): [B, C, H, W]
        orig_shape (str): the original shape of the map
    """
    M = len(input_map.shape)

    # search B
    if B is not None:
        if input_map.shape[0] == B:
            B_idx = 0
        else:
            if B == 1:
                B_idx = -1
            else:
                raise ValueError("cannot recognize the batch dimension, the input map(shape{}) has no batch dimension with size {}".format(input_map.shape, B))
    else:
        B_idx = None

    # search C
    if C is not None:
        C_matched:list[int] = []
        for matched_i in range(M):
            if input_map.shape[matched_i] == C and (matched_i == 0 or matched_i == 1 or matched_i == M-1):
                if matched_i != B_idx:
                    C_matched.append(matched_i)

        if len(C_matched) > 1:
            C_idx = C_matched
        elif len(C_matched) == 1:
            C_idx = C_matched[0]
        else:
            if C == 1:
                C_idx = -1
            else:
                raise ValueError("cannot recognize the channel dimension, the input map(shape{}) has no dimension with the channel size {}".format(input_map.shape, C))
    else:
        C_idx = None
    
    # search S
    if S is not None:
        S_ndim = len(S)
        S_matched:list[int] = []
        for matched_i in range(M - S_ndim + 1):
            if input_map.shape[matched_i:matched_i+S_ndim] == S:
                S_matched.append(matched_i)

        if len(S_matched) > 1:
            raise ValueError("cannot recognize the map shape, the input map(shape{}) has multiple dimensions with the same shape {}".format(input_map.shape, S))
        elif len(S_matched) == 1:
            S_idx = S_matched[0]
        else:
            raise ValueError("cannot recognize the map shape, the input map(shape{}) has no dimension with the shape {}".format(input_map.shape, S))
    else:
        S_idx = None

    # exclude overlaps
    if isinstance(C_idx, list):
        if not isinstance(S_idx, int):
            if B_idx == 0:
                C_idx = [x for x in C_idx if x != 0]
                if len(C_idx) > 1:
                    raise ValueError("cannot recognize the map shape, the input map(shape{}) has multiple dimensions with the same shape {}".format(input_map.shape, S))
                elif len(C_idx) == 1:
                    C_idx = C_idx[0]
                else:
                    raise ValueError("cannot recognize the map shape, the input map(shape{}) has no dimension with the shape {}".format(input_map.shape, S))
            else:
                raise ("cannot recognize the shape")
        else:
            if S_idx is not None:
                C_idx = [x for x in C_idx if x >= S_idx+S_ndim or x<S_idx]
            if B_idx == 0:
                C_idx = [x for x in C_idx if x != 0]
            if 0 in C_idx and 1 in C_idx and len(C_idx) == 2:
                B_idx = 0
                C_idx = [1]
            if len(C_idx) > 1:
                raise ValueError("cannot recognize the map shape, the input map(shape{}) has multiple dimensions with the same shape {}".format(input_map.shape, S))
            elif len(C_idx) == 1:
                C_idx = C_idx[0]
            else:
                raise ValueError("cannot recognize the map shape, the input map(shape{}) has no dimension with the shape {}".format(input_map.shape, S))

    if S_idx is not None:
        if M - S_ndim == 2:     # BSC, BCS            
            assert B_idx != -1, "cannot recognize the batch dimension, the input map(shape{}) has no batch dimension, but B={} is given".format(input_map.shape, B)
            assert C_idx != -1, "cannot recognize the channel dimension, the input map(shape{}) has no channel dimension, but C={} is given".format(input_map.shape, C)
            B_idx = 0
            orig_shape = "BSC" if S_idx == 1 else "BCS"
        elif M - S_ndim == 1:   # BS, CS, SC
            if S_idx == 0:
                orig_shape = "SC"
            else:
                if B_idx == -1:
                    orig_shape = "CS"
                elif B_idx is None:
                    assert C_idx is not None, "cannot recognize the shape, batch and channel dimensions are not given"
                    if C_idx == -1:
                        orig_shape = "BS"
                    else:
                        orig_shape = "CS"
                else:
                    assert (C_idx is None) or (C_idx==-1), "cannot recognize the shape, dimensions conflict, "
                    orig_shape = "BS"
        elif M - S_ndim == 0:   # S
            assert B_idx == -1 or B_idx is None, "cannot recognize the batch dimension, the input map(shape{}) has no batch dimension, but B={} is given".format(input_map.shape, B)
            assert C_idx == -1 or C_idx is None, "cannot recognize the channel dimension, the input map(shape{}) has no channel dimension, but C={} is given".format(input_map.shape, C)
            orig_shape = "S"
        else:
            raise ValueError("invalid input map shape:{}".format(input_map.shape))
    else:
        if S_ndim is not None:
            if M - S_ndim == 2:
                if B_idx == -1:
                    raise ValueError("cannot recognize the batch dimension, the input map(shape{}) has no batch dimension, but B={} is given".format(input_map.shape, B))
                else:
                    assert C_idx > 0, "cannot recognize the channel dimension, the input map(shape{}) has no channel dimension, but C={} is given".format(input_map.shape, C)
                    orig_shape = "BCS" if C_idx == 1 else "BSC"
            elif M - S_ndim == 1:
                if B_idx == -1:
                    assert C_idx >= 0, "cannot recognize the channel dimension, the input map(shape{}) has no channel dimension, but C={} is given".format(input_map.shape, C)
                    orig_shape = "CS" if C_idx == 0 else "SC"
                elif B_idx is None:
                    assert C_idx is not None, "cannot recognize the shape, batch and channel dimensions are not given"
                    if C_idx == -1:
                        orig_shape = "BS"
                    else:
                        orig_shape = "CS" if C_idx == 0 else "SC"
                else:
                    assert (C_idx is None) or (C_idx==-1), "cannot recognize the shape, dimensions conflict, "
                    orig_shape = "BS"
            elif M - S_ndim == 0:
                assert B_idx == -1 or B_idx is None, "cannot recognize the batch dimension, the input map(shape{}) has no batch dimension, but B={} is given".format(input_map.shape, B)
                assert C_idx == -1 or C_idx is None, "cannot recognize the channel dimension, the input map(shape{}) has no channel dimension, but C={} is given".format(input_map.shape, C)
                orig_shape = "S"
            else:
                raise ValueError("invalid input map shape:{}".format(input_map.shape))
        else:
            assert B_idx is not None, "cannot recognize the shape, batch and channel dimensions are not given"
            assert C_idx is not None, "cannot recognize the shape, batch and channel dimensions are not given"
            if B_idx == -1:
                if C_idx == -1:
                    orig_shape = "S"
                else:
                    orig_shape = "CS" if C_idx == 0 else "SC"
            else:
                if C_idx == -1:
                    orig_shape = "BS"
                else:
                    orig_shape = "BCS" if C_idx == 1 else "BSC"

    standardized = cvt_map_shape(input_map, orig_shape, output_shape_type)

    if return_orig_shape:
        return standardized, orig_shape
    else:
        return standardized

def cvt_map_shape(input_map:ARRAYLIKE, input_shape_type:SHAPE_TYPE, output_shape_type:SHAPE_TYPE):   
    _module = torch if _ArrayLike_distinguish(input_map) == "torch" else np
    if _module == torch:
        _expand_dims = torch.unsqueeze
        _reshape = torch.reshape
        _transpose = torch.permute
        _squeeze = torch.squeeze
    else:
        _expand_dims = np.expand_dims
        _reshape = np.reshape
        _transpose = np.transpose
        _squeeze = np.squeeze
    input_shape = input_map.shape
    assert input_shape_type in ["BCS", "BSC", "BS", "SC", "CS", "S"], "Invalid input_shape_type: {}".format(input_shape_type)
    assert output_shape_type in ["BCS", "BSC", "BS", "SC", "CS", "S"], "Invalid output_shape_type: {}".format(output_shape_type)
    target_str = "from {} to {}".format(input_shape_type, output_shape_type)
    if input_shape_type == output_shape_type:
        return input_map

    # convert input shape to "BCS"
    if input_shape_type == "BCS":
        mid_map = input_map
    elif input_shape_type == "BSC":
        S_dims = range(1, len(input_shape) - 1)
        mid_map = _transpose(input_map, (0, -1, *S_dims))  # [B, C, *S]
    elif input_shape_type == "BS":
        mid_map = _expand_dims(input_map, 1)
    elif input_shape_type == "SC":
        S_dims  = range(0, len(input_shape) - 1)
        mid_map = _expand_dims(input_map, 0) # [B, *S, C]
        mid_map = _transpose(mid_map, (0, -1, *range(1, len(mid_map.shape) - 1)))  # [B, C, *S]
    elif input_shape_type == "CS":
        mid_map = _expand_dims(input_map, 0) # [B, C, *S]
    elif input_shape_type == "S":
        mid_map = _expand_dims(input_map, 0)
        mid_map = _expand_dims(mid_map, 0)   # [B, C, *S]

    # convert "BCS" to target shape
    B = mid_map.shape[0]
    C = mid_map.shape[1]
    S_dims = range(2, len(mid_map.shape))
    if output_shape_type == "BCS":
        return mid_map
    elif output_shape_type == "BSC" or output_shape_type == "SC":
        output = _transpose(mid_map, (0, *S_dims, 1))  # [B, *S, C]
        if output_shape_type == "SC":
            assert B == 1, "B should be 1 for converting {}".format(target_str)
            output = _squeeze(output, 0)
        return output
    elif output_shape_type == "BS":
        assert C == 1, "C should be 1 for converting {}".format(target_str)
        return _squeeze(mid_map, 1)
    elif output_shape_type == "CS":
        assert B == 1, "B should be 1 for converting {}".format(target_str)
        return _squeeze(mid_map, 0)
    elif output_shape_type == "S":
        assert B == 1 and C == 1, "B and C should be 1 for converting {}".format(target_str)
        output = _squeeze(mid_map, 0)
        return _squeeze(output, 0)

def estimate_intrinsics(pcd_map:torch.Tensor, smaple_num = 100):
    """estimate camera intrinsics from a point cloud map.

    Args:
        pcd_map (torch.Tensor): [B, 3, H, W] or [B, H, W, 3] or [3, H, W] or [H, W, 3]

    Returns:
        intr (torch.Tensor): [B, 3, 3] or [3, 3]
    """
    if pcd_map.ndim == 4:
        pcd_map = standardize_map_shape(pcd_map, "BSC", B=pcd_map.shape[0], C=3) # [B, H, W, 3]
        has_B = True
    elif pcd_map.ndim == 3:
        pcd_map = standardize_map_shape(pcd_map, "BSC", B=1, C=3) # [1, H, W, 3]
        has_B = False
    else:
        raise ValueError("Invalid pcd_map shape: {}".format(pcd_map.shape))

    B, H, W, _ = pcd_map.shape
    
    # Create pixel coordinate grids
    u_map, v_map = torch.meshgrid(torch.arange(W), torch.arange(H), indexing="xy") # [H, W], [H, W]
    u_map = u_map.to(pcd_map.device).to(pcd_map.dtype) # [H, W]
    v_map = v_map.to(pcd_map.device).to(pcd_map.dtype) # [H, W]
    
    # Flatten arrays for linear regression
    comb_map = torch.concatenate([u_map[None,:,:,None].tile(B,1,1,1), 
                                  v_map[None,:,:,None].tile(B,1,1,1),
                                  pcd_map], dim=-1)  # [B, H, W, 5]
    valid_mask = pcd_map[..., 2] > 0 # [B, H, W]

    comb_sampled, _ = batch_mask_slice(comb_map, valid_mask, number=smaple_num, select_mode="random", padding_mode="resample") # [B, smaple_num, 5]
    
    # Filter valid depth points (Z > 0)
    u, v, X, Y, Z = torch.split(comb_sampled, dim=-1, split_size_or_sections=1) # [B, smaple_num, 1]
    
    # Solve for fx, cx using least squares: u = (X / Z) * fx + cx
    A_x = torch.concatenate([X / Z, torch.ones_like(X)], dim=-1)  # Shape [B, smaple_num, 2]
    fx_cx = torch.linalg.lstsq(A_x, u).solution  # Least squares solution [B, 2]
    fx = fx_cx[..., 0, :] # [B, 1]
    cx = fx_cx[..., 1, :] # [B, 1]

    # Solve for fy, cy using least squares: v = (Y / Z) * fy + cy
    A_y = torch.concatenate([Y / Z, torch.ones_like(Y)], dim=-1)  # Shape [B, smaple_num, 2]
    fy_cy = torch.linalg.lstsq(A_y, v).solution  # Least squares solution [B, 2]
    fy = fy_cy[..., 0, :] # [B, 1]
    cy = fy_cy[..., 1, :] # [B, 1]

    # Intrinsics matrix
    K = torch.stack([torch.concatenate([fx,                   torch.zeros_like(fx),   cx],                  dim=-1),
                     torch.concatenate([torch.zeros_like(fx), fy,                     cy],                  dim=-1),
                     torch.concatenate([torch.zeros_like(fx), torch.zeros_like(fx),   torch.ones_like(fx)], dim=-1)], dim=-2)  # [B, 3, 3]
    
    if not has_B:
        K = K.squeeze(0) # [3, 3]

    return K

def point_cloud_to_depth_map(point_cloud: Tensor, camera_pos:Tensor, intr: Tensor, maps_size:tuple[int, int], 
                             depth_scale:float=1.0,
                             super_proj_ratio:int = 4,
                             max_pooling_rate:int = 1,
                             features:Optional[Tensor]=None
                             ):
    """_summary_

    Args:
        point_cloud (torch): [B, N, 3] point cloud in WCS
        camera_pos (torch): [B, 4, 4]  camera pose in WCS
        intr (torch): [B, 3, 3]
        maps_size (tuple[int, int], optional): _description_. Defaults to (480, 640).
        super_proj_ratio (int, optional): _description_. Defaults to 4.
        max_pooling_rate (int, optional): _description_. Defaults to 1.
        features (torch, optional): [B, N, D]. Defaults to None.
    """
    assert point_cloud.ndim == 3 and point_cloud.shape[-1] == 3, "point_cloud should have shape [B, N, 3]"
    assert camera_pos.ndim == 3 and camera_pos.shape[-2:] == (4, 4), "camera_pos should have shape [B, 4, 4]"
    assert intr.ndim == 3 and intr.shape[-2:] == (3, 3), "intrinsic should have shape [B, 3, 3]"
    assert len(maps_size) == 2, "maps_size should be a tuple of 2 integers"
    assert isinstance(super_proj_ratio, int) and (super_proj_ratio == -1 or super_proj_ratio > 0), "super_proj_ratio should be a positive integer or -1"

    if features is not None:
        assert features.ndim == 3 and (features.shape[0] == point_cloud.shape[0]) and (features.shape[1] == point_cloud.shape[1]), "features should have shape [B, N, D] and the same shape as point_cloud"
    #     raise NotImplementedError("features is not supported yet")

    # 变换到相机坐标系 PinW CinW -> PinC
    WinC = torch.inverse(camera_pos) # [B, 4, 4]
    point_cloud = torch.bmm(point_cloud, WinC[:, :3, :3].transpose(1, 2)) + WinC[:, None, :3, 3] # [B, N, 3]

    B = point_cloud.shape[0]
    H, W = maps_size

    ### Project the points
    length = point_cloud.shape[2]
    _intr = intr * super_proj_ratio
    _intr[..., 2, 2] = 1
    # calc points in ICS
    proj_pos, in_field = project_point_cloud(_intr, (super_proj_ratio*H, super_proj_ratio*W), point_cloud.reshape((B, -1, 3)))  # [B, N, 3], [B, N]
    u = torch.round(proj_pos[:, :, 0]).long()    # [B, N]
    v = torch.round(proj_pos[:, :, 1]).long()    # [B, N]
    in_field = in_field & (u >= 0) & (u < super_proj_ratio*W) & (v >= 0) & (v < super_proj_ratio*H) # [B, N]
    z = proj_pos[:, :, 2]           # [B, N]
    # _orig_index     = torch.arange(u.shape[1], device='cuda')[None, :].tile(B, 1) # [B, N] 
    B_ind           = torch.arange(B, device='cuda').unsqueeze(1).tile(1, u.shape[1]) # [B, N]
    to_proj         = z[..., None] * depth_scale # [B, N, 1]
    C =  to_proj.shape[-1]

    # assign to proj_map
    proj_info_map   = torch.zeros((B, super_proj_ratio*H, super_proj_ratio*W, C), device='cuda') # [B, H, W, C]
    proj_info_map[B_ind[in_field], v[in_field], u[in_field]] = to_proj[in_field] # [B, H, W, C] 不投影界外的
    if features is not None:
        D = features.shape[-1]
        features_map    = torch.zeros((B, super_proj_ratio*H, super_proj_ratio*W, D), device='cuda', dtype=features.dtype) # [B, H, W, D]
        features_map[B_ind[in_field], v[in_field], u[in_field]] = features[in_field] # [B, H, W, D]
    # filter those below the depth map

    # maxpooling
    proj_info_map[proj_info_map==0.0] = float('inf')
    _maxpool_score, maxpool_score_idx    = torch.nn.MaxPool2d(super_proj_ratio*max_pooling_rate, super_proj_ratio*max_pooling_rate, return_indices=True)(-proj_info_map[..., 0][:, None, ...]) # 对-z进行最大池化 [B, 1, H, W]
    B_ind = torch.arange(0, B, device='cuda').unsqueeze(1).unsqueeze(1).repeat(1, H//max_pooling_rate, W//max_pooling_rate) # [B, H, W]
    maxpool_score_idx   = maxpool_score_idx.repeat(1, C, 1, 1) # [B, C, H, W]
    channel_idx         = torch.arange(0, C, dtype=torch.int64, device='cuda').unsqueeze(1).unsqueeze(1).unsqueeze(0).repeat(B, 1, H//max_pooling_rate, W//max_pooling_rate) # [B, C, H, W]
    B_ind               = torch.arange(0, B, dtype=torch.int64, device='cuda').unsqueeze(1).unsqueeze(1).unsqueeze(1).repeat(1, C, H//max_pooling_rate, W//max_pooling_rate) # [B, C, H, W]
    depth               = proj_info_map.reshape(B, -1, C)[B_ind, maxpool_score_idx, channel_idx] # [B, C, H, W]
    if features is not None:
        f_maxpool_score_idx     = maxpool_score_idx.repeat(1, D, 1, 1) # [B, C, H, W]
        f_channel_idx           = torch.arange(0, D, dtype=torch.int64, device='cuda').unsqueeze(1).unsqueeze(1).unsqueeze(0).repeat(B, 1, H//max_pooling_rate, W//max_pooling_rate) # [B, C, H, W]
        f_B_ind                 = torch.arange(0, B, dtype=torch.int64, device='cuda').unsqueeze(1).unsqueeze(1).unsqueeze(1).repeat(1, D, H//max_pooling_rate, W//max_pooling_rate) # [B, C, H, W]
        features_map = features_map.reshape(B, -1, features.shape[-1])[f_B_ind, f_maxpool_score_idx, f_channel_idx] # [B, D, H, W]

    new_intr = intr / max_pooling_rate
    new_intr[..., 2, 2] = 1

    if features is not None:
        return depth[:, 0, ...], new_intr, features_map
    else:
        return depth[:, 0, ...], new_intr # [B, H, W]

def depth_to_pcd_map(depth: ARRAYLIKE, intr: ARRAYLIKE, depth_scale=0.001):
    """
    Convert a depth map to a point cloud map using the intrinsic matrix.
    
    Parameters:
        depth (ARRAYLIKE): Depth map with shape [B,1,H,W], [B,H,W,1], [B,H,W], [1,H,W], [H,W,1].
        intrinsic (ARRAYLIKE): Camera intrinsic matrix with shape [B, 3, 3] or [3, 3].
        depth_scale (float): Scaling factor for depth values (default 0.001).

    Returns:
        ARRAYLIKE: Point cloud map with shape corresponding to input depth.
    """
    _module = torch if _ArrayLike_distinguish(depth) == "torch" else np
    if _module == torch:
        _expand_dims = torch.unsqueeze
        _stack = torch.stack
        _cross = torch.cross
        _meshgrid = torch.meshgrid
        _zeros_like = torch.zeros_like
        _norm = torch.norm
        _pi = torch.pi
        _reshape = torch.reshape
        _transpose = torch.permute
        _squeeze = torch.squeeze
    else:
        _expand_dims = np.expand_dims
        _stack = np.stack
        _cross = np.cross
        _meshgrid = np.meshgrid
        _zeros_like = np.zeros_like
        _norm = np.linalg.norm
        _pi = np.pi
        _reshape = np.reshape
        _transpose = np.transpose
        _squeeze = np.squeeze

    # if intrinsic.ndim == 2:
    #     assert intrinsic.shape == (3, 3), "intrinsic should have shape [3, 3]"
    #     B = 1
    #     intrinsic = _expand_dims(intrinsic, 0)  # [1, 3, 3]
    # elif intrinsic.ndim == 3:
    #     assert intrinsic.shape[1:] == (3, 3), "intrinsic should have shape [B, 3, 3]"
    #     B = intrinsic.shape[0]
    # else:
    #     raise ValueError("intrinsic should have shape [B, 3, 3] or [3, 3]")
    
    # if depth.ndim == 2:
    #     depth = _expand_dims(depth, 0)  # [B, H, W]
    #     orig_shape = "HW"
    # elif depth.ndim == 3:
    #     if B != 1:
    #         assert depth.shape[0] == B, "Batch size of depth and intrinsic should match"
    #         orig_shape = "BHW"  # [B, H, W]
    #     else:
    #         if depth.shape[0] == 1:
    #             orig_shape = "1HW"  # [1, H, W]
    #         elif depth.shape[-1] == 1:
    #             orig_shape = "HW1"
    #             depth = _transpose(depth, (2, 0, 1))  # [1, H, W]
    #         else:
    #             raise ValueError("Invalid shape for depth: {}".format(depth.shape))
    # elif depth.ndim == 4:
    #     assert depth.shape[0] == B, "Batch size of depth and intrinsic should match"
    #     if depth.shape[1] == 1:
    #         orig_shape = "B1HW"
    #         depth = _squeeze(depth, 1)  # [B, H, W]
    #     elif depth.shape[-1] == 1:
    #         orig_shape = "BHW1"
    #         depth = _squeeze(depth, -1)  # [B, H, W]
    #     else:
    #         raise ValueError("Invalid shape for depth: {}".format(depth.shape))
    # else:
    #     raise ValueError("Invalid shape for depth: {}".format(depth.shape))
    
    intr, intr_origin_shape = standardize_map_shape(intr, "BS", C=1, S=(3,3), return_orig_shape=True) # [B, 3, 3]
    B = intr.shape[0]
    depth, depth_orig_shape = standardize_map_shape(depth, "BS", C=1, B=B, S_ndim=2, return_orig_shape=True) # [B, H, W]

    # Scale depth values
    B, H, W = depth.shape
    if _module == torch:
        depth = depth.to(torch.float32)
        depth = depth * depth_scale
        u, v = torch.meshgrid(torch.arange(W), torch.arange(H)) # [H, W]
        u = u.T.to(torch.float32).to(depth.device)  # Column indices (u) for all pixels  # [H, W]
        v = v.T.to(torch.float32).to(depth.device)  # Row indices (v) for all pixels  
    else:
        depth = depth.astype(np.float32)
        depth = depth * depth_scale
        u, v = np.meshgrid(np.arange(W), np.arange(H))
        u = u.astype(np.float32)  # Column indices (u) for all pixels  # [H, W]
        v = v.astype(np.float32)  # Row indices (v) for all pixels

    # Normalize pixel coordinates
    u = _expand_dims(u, 0) - intr[:, 0, 2].reshape(B, 1, 1)  # u - c_x    [B, H, W]
    v = _expand_dims(v, 0) - intr[:, 1, 2].reshape(B, 1, 1)  # v - c_y

    # Camera intrinsics (fx, fy)
    fx = intr[:, 0, 0].reshape(B, 1, 1)  # f_x
    fy = intr[:, 1, 1].reshape(B, 1, 1)  # f_y

    # Calculate 3D coordinates (X, Y, Z)
    X = (u * depth) / fx  # X = (u - c_x) * Z / f_x
    Y = (v * depth) / fy  # Y = (v - c_y) * Z / f_y
    Z = depth  # Z is the depth value
    
    # Stack the coordinates to form the point cloud
    pcd_map = _stack((X, Y, Z), axis=-1)  # Shape [B, H, W, 3]
    
    # Adjust shape based on the original depth shape
    if depth_orig_shape == "S" or depth_orig_shape == "SC":
        pcd_map = cvt_map_shape(pcd_map, "BSC", "SC")
    elif depth_orig_shape == "CS":
        pcd_map = cvt_map_shape(pcd_map, "BSC", "CS")
    elif depth_orig_shape == "BS":
        pcd_map = cvt_map_shape(pcd_map, "BSC", "BSC")
    elif depth_orig_shape == "BSC":
        pcd_map = cvt_map_shape(pcd_map, "BSC", "BSC")
    elif depth_orig_shape == "BCS":
        pcd_map = cvt_map_shape(pcd_map, "BSC", "BCS")

    return pcd_map

def pcd_map_to_depth(pcd_map:ARRAYLIKE, intr:ARRAYLIKE, depth_scale: float = 0.001) -> ARRAYLIKE:
    """
    将点云转换为深度图。
    
    参数：
        pcd_map (torch.Tensor): 点云，形状为 [B, 3, H, W]
        intrinsic (torch.Tensor): 相机内参矩阵，形状为 [3, 3]
    
    返回：
        depth (torch.Tensor): 深度图，形状为 [B, 1, H, W, 1]
    """
    assert len(depth.shape) == 4, "depth should have 4 dimensions"
    assert depth.shape[1] == 1, "depth should have 1 channel"
    if isinstance(depth, torch.Tensor):
        # 获取相机内参
        fx, fy = intr[0, 0], intr[1, 1]
        cx, cy = intr[0, 2], intr[1, 2]

        # 计算深度图
        x, y, z = pcd_map[:, 0, ...], pcd_map[:, 1, ...], pcd_map[:, 2, ...] 
        x = x * fx / z + cx # [B, H, W]
        y = y * fy / z + cy # [B, H, W]

        # 生成深度图
        depth = z / depth_scale # [B, H, W]
        depth = depth.unsqueeze(1)  # [B, 1, H, W]

        return depth
    elif isinstance(depth, np.ndarray):
        # 获取相机内参
        fx, fy = intr[0, 0], intr[1, 1]
        cx, cy = intr[0, 2], intr[1, 2]

        # 计算深度图
        x, y, z = pcd_map[:, 0, ...], pcd_map[:, 1, ...], pcd_map[:, 2, ...] 
        x = x * fx / z + cx # [B, H, W]
        y = y * fy / z + cy # [B, H, W]

        # 生成深度图
        depth = z / depth_scale
        depth = np.expand_dims(depth, 1)
        return depth
    else:
        raise TypeError("depth should be a tensor or a numpy array")

def depth_to_normal_map(depth: torch.Tensor, intr: torch.Tensor, depth_scale:float=0.001, pool_ratio:int = 1, return_pcd_map:bool = False) -> torch.Tensor:
    """_summary_

    Args:
        depth (torch.Tensor): [B, H, W]
        intr (torch.Tensor): [B, 3, 3]
        ratio (int): _description_

    Returns:
        normal: torch.Tensor: [B, H, W, 3]
    """
    assert isinstance(pool_ratio, int) and pool_ratio >= 1, "ratio should be a positive integer"

    intr, intr_origin_shape = standardize_map_shape(intr, "BS", C=1, S=(3,3), return_orig_shape=True) # [B, 3, 3]
    B = intr.shape[0]
    depth, depth_orig_shape = standardize_map_shape(depth, "BCS", C=1, B=B, S_ndim=2, return_orig_shape=True) # [B, 1, H, W]

    kernel_size = 3
    stride      = 1
    assert kernel_size == 3
    pcd_map   = depth_to_pcd_map(depth, intr, depth_scale)            # [B, 3, H, W]
    assert pcd_map.shape[2] % pool_ratio == 0 and pcd_map.shape[3] % pool_ratio == 0, "the size of the point cloud map should be divisible by ratio"

    pcd_map = pcd_map[:, :, ::pool_ratio, ::pool_ratio]                           # [B, 3, H//ratio, W//ratio]
    B, _, HD, WD = pcd_map.shape
    unfolded = F.unfold(pcd_map, kernel_size=kernel_size, padding=1) # [B, C*kernel_size*kernel_size, HD*WD]
    unfolded = unfolded.view(B, -1, kernel_size*kernel_size, HD, WD) # [B, C, kernel_size**2, HD, WD]

    neighbor_idx = torch.tensor([0, 1, 2, 5, 8, 7, 6, 3], device=depth.device)
    unfolded = unfolded[:, :, neighbor_idx, :, :] # [B, 3, 8, HD, WD]
    vector = unfolded - pcd_map.unsqueeze(2) # [B, 3, 8, HD, WD]
    vector_shift = torch.roll(vector, shifts=1, dims=2) # [B, 3, 8, HD, WD]
    normal_map = torch.cross(vector, vector_shift, dim=1) # [B, 3, 8, HD, WD]
    normal_map = normal_map.mean(dim=2) # [B, 3, HD, WD]
    normal_map = normal_map / torch.norm(normal_map, dim=1, keepdim=True) # [B, 3, HD, WD]

    backward = (pcd_map * normal_map).sum(dim=1, keepdim=True) > 0
    normal_map[backward.tile(1, 3, 1, 1)] *= -1
    
    if pool_ratio > 1:
        normal_map = F.interpolate(normal_map, scale_factor=pool_ratio, mode="bilinear", align_corners=False) # [B, 3, H, W]

    normal_map = cvt_map_shape(normal_map, "BCS", depth_orig_shape) 
    pcd_map    = cvt_map_shape(pcd_map, "BCS", depth_orig_shape) 

    if return_pcd_map:
        return normal_map, pcd_map
    else:
        return normal_map

def depth_to_o3dmesh(depth:np.ndarray, intr:np.ndarray, depth_scale:float, rgb:Optional[np.ndarray] = None, mask:Optional[np.ndarray] = None) -> o3d.geometry.TriangleMesh:
    intr, _ = standardize_map_shape(intr, "BS", C=1, S=(3,3), return_orig_shape=True) # [B, 3, 3]
    depth, depth_orig_shape = standardize_map_shape(depth, "BS",  C=1, S_ndim=2, return_orig_shape=True) # [B, H, W]
    rgb, _      = standardize_map_shape(rgb,   "BSC", C=3, S_ndim=2, return_orig_shape=True) # [B, H, W, 3]
    mask, _     = standardize_map_shape(mask,  "BS",  C=1, S_ndim=2, return_orig_shape=True) # [B, H, W]
    
    B, H, W  = depth.shape[:3]

    
    mesh_list = []

    for b in range(depth.shape[0]):
        depth_grad_x = cv2.Sobel(depth[b], cv2.CV_64F, 1, 0, ksize=5)
        depth_grad_y = cv2.Sobel(depth[b], cv2.CV_64F, 0, 1, ksize=5)
        depth_grad = np.sqrt(depth_grad_x**2 + depth_grad_y**2)
        outlier = depth_grad > 500
        depth[b][outlier] = 0

        pcd_map = depth_to_pcd_map(depth[b], intr[b], depth_scale) # [H, W, 3]
        if mask is not None:
            pcd_map[mask[b] == 0] = 0
        pcd_array = pcd_map.reshape(-1, 3) # [H*W, 3]

        zeors_ind = np.where(pcd_array[:, 2] == 0)[0] # [H*W]

        triangles = np.array([0,W,1,1,W,W+1])
        triangles = np.tile(triangles[None, None, :], [H, W, 1]) # [H, W, 6]
        triangles = np.reshape(triangles, [-1, 6])
        triangles += np.tile(np.arange(H*W)[:, None], [1, 6])  # [H*W, 6]
        triangles = np.reshape(triangles, [H, W, 2, 3]) # [H*W*2, 3]
        triangles = triangles[:H-1, :W-1] # [H-1, W-1, 2, 3]
        triangles = np.reshape(triangles, [-1, 3]) # [H*W*2, 3]
        invalid = np.isin(triangles, zeors_ind).any(axis=-1) # [H-1, W-1, 2]
        triangles = triangles[~invalid] # [H*W*2, 3]

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pcd_array)
        pcd.colors = o3d.utility.Vector3dVector(rgb[b].reshape(-1, 3)/255)

        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = pcd.points
        mesh.triangles = o3d.utility.Vector3iVector(triangles)
        mesh.vertex_colors = pcd.colors
        mesh_list.append(mesh)
    
    if "B" not in depth_orig_shape:
        mesh_list = mesh_list[0]

    return mesh_list

def farthest_point_sampling(points, num_samples, ):
    """
    Perform farthest point sampling on a set of points.
    
    Args:
        points (numpy.ndarray): Input point cloud of shape (N, D), where N is the number of points and D is the dimensionality.
        num_samples (int): Number of points to sample.
        
    Returns:
        numpy.ndarray: Sampled points of shape (num_samples, D).
    """
    N, D = points.shape
    sampled_points = np.zeros((num_samples, D))
    sampled_indices = np.zeros(num_samples, dtype=int)

    # Randomly select the first point
    farthest_index = np.random.randint(0, N)
    sampled_points[0] = points[farthest_index]
    sampled_indices[0] = farthest_index

    # Initialize distances to the first point
    distances = np.linalg.norm(points - sampled_points[0], axis=1)

    for i in tqdm.tqdm(range(1, num_samples)):
        # Select the farthest point from the current set of sampled points
        farthest_index = np.argmax(distances)
        sampled_points[i] = points[farthest_index]
        sampled_indices[i] = farthest_index

        # Update distances to the nearest sampled point
        new_distances = np.linalg.norm(points - points[farthest_index], axis=1)
        distances = np.minimum(distances, new_distances)

    return sampled_points, sampled_indices

def weighted_farthest_point_sampling(points:np.ndarray, weights:np.ndarray, num_samples:int, epsilon:float = 0.1):
    """
    Perform weighted farthest point sampling on a set of points.
    
    Args:
        points (numpy.ndarray): Input point cloud of shape (N, D), where N is the number of points and D is the dimensionality.
        weights (numpy.ndarray): Weights for each point, shape (N,).
        num_samples (int): Number of points to sample.
        epsilon (float): Small value to prevent division by zero.
        
    Returns:
        numpy.ndarray: Sampled points of shape (num_samples, D).
    """
    def calc_weight_ratio(weights, w):
        return np.power((weights + 1), epsilon) * np.power((w + 1), epsilon)
    def calc_distance(wpoints, up):
        raw_distances = np.linalg.norm(wpoints[:, :D] - up[:D], axis=1)
        weight_distance_ratio = calc_weight_ratio(wpoints[:, -1], up[-1]) 
        distances = raw_distances * weight_distance_ratio
        return distances

    N, D = points.shape

    wpoints = np.concatenate([points, weights[:, None]], axis=1)
    sampled = np.zeros((num_samples, D + 1))
    sampled_indices = np.zeros(num_samples, dtype=int)

    # select the point with the maximum weight as the first point
    farthest_index = np.argmax(wpoints[:,-1])
    sampled[0] = wpoints[farthest_index]
    sampled_indices[0] = farthest_index

    # Initialize distances to the first point
    distances = calc_distance(wpoints, sampled[0])

    for i in tqdm.tqdm(range(1, num_samples)):
        # Select the farthest point from the current set of sampled points
        farthest_index      = np.argmax(distances)
        sampled[i]          = wpoints[farthest_index]
        sampled_indices[i]  = farthest_index

        # Update distances to the nearest sampled point
        new_distances = calc_distance(wpoints, wpoints[farthest_index])
        distances = np.minimum(distances, new_distances)

    return sampled[:, :D], sampled[:, -1], sampled_indices

def bitize_boolean_mask(mask:torch.Tensor, dtype=torch.int64, dim = -1) -> torch.Tensor:
    """_summary_

    Args:
        mask (torch.Tensor): [..., bit_num, ...]
        dtype (_type_): 
        dim (int, optional): . Defaults to -1.
    """
    assert dtype == torch.int32 or dtype == torch.int64, "dtype should be torch.int32 or torch.int64"
    max_bit_num = 32 if dtype == torch.int32 else 64
    bit_num = mask.shape[-1]
    assert bit_num <= max_bit_num, "The number of bits should be less than or equal to {}".format(max_bit_num)
    mask = mask.to(dtype)

    bit_mutiplier = torch.arange(0, bit_num, 1, device=mask.device, dtype=dtype) # [bit_num]
    bit_mutiplier = torch.pow(2, bit_mutiplier) # [bit_num]

    if dim < 0:
        dim = mask.ndim + dim

    for _ in range(0, dim):
        bit_mutiplier = bit_mutiplier.unsqueeze(0)
    for _ in range(dim+1, mask.ndim):
        bit_mutiplier = bit_mutiplier.unsqueeze(-1) # [..., bit_num, ...]
    
    mask = mask * bit_mutiplier
    mask = mask.sum(dim=dim) # [..., ...]

    return mask

def unbitize_boolean_mask(bit_mask:torch.Tensor, bit_num:int) -> torch.Tensor:
    """_summary_

    Args:
        bit_mask (torch.Tensor): [...]
        bit_num (int): _description_

    Returns:
        torch.Tensor: _description_
    """
    device      = bit_mask.device
    bit_diag    = bitize_boolean_mask(torch.eye(bit_num, device=device)) # [bit_num]
    for _ in range(bit_mask.ndim):
        bit_diag = bit_diag.unsqueeze(0) # [..., bit_num]
    
    bit_mask = bit_mask[..., None].bitwise_and(bit_diag) # [..., bit_num]
    bit_mask = bit_mask.bool() 

    return bit_mask


def batch_mask_slice_max_seq_zero(tensor:TensorLike, mask:torch.Tensor, number:int|Literal["max", "min"] = "max"):
    # 最简单的情况的版本，为了提升效率，必须确保
    # 检查形状
    assert isinstance(tensor, torch.Tensor), "The type of tensor should be torch.Tensor."
    assert isinstance(mask, torch.Tensor), "The type of mask should be torch.Tensor."
    assert tensor.shape[0] == mask.shape[0], "The batch size of tensor and mask should match."
    mask_shape = mask.shape[1:]
    assert tuple(tensor.shape[1:1+len(mask_shape)]) == tuple(mask_shape), "The shape of tensor and mask should match."

    B = tensor.shape[0]
    batch_number     = torch.sum(mask, dim=(tuple(np.arange(1, 1+len(mask_shape), dtype=np.int64).tolist()))).int() # [B]
    if number == "max":
        number = torch.max(batch_number).int().item() # scalar
    else:
        pass # 不检查，用户必须自己保证number大于最大值

    results = torch.zeros((B, number, *tensor.shape[1+len(mask_shape):]), device=tensor.device, dtype=tensor.dtype)
    valid_mask = generate_length_mask(batch_number, number) # [B, max_number]
    results[valid_mask] = tensor[mask]

    return results, valid_mask

def batch_mask_slice(tensor:TensorLike, mask:torch.Tensor, number:int|Literal["max", "min"], 
                             select_mode:Literal['random', 'seq'] = 'seq', 
                             padding_mode:Literal["resample", "zeros"] = "zeros", 
                             feature_rear:bool = True, return_list = False) -> tuple[TensorLike, torch.Tensor]:
    """ batch_mask_slice 20250107 batch operation for mask slicing. The speed is 10 times faster than the previous version.
    Args:
        tensor (TensorLike): [B, *maskshape, ...], when channel_front is True, the shape should be [B, ..., *maskshape]
        mask   (torch.Tensor): [B, *maskshape]
        number (int): Seperately slicing the tensor with the corresponding mask may result in different number of elements, making `stack` not usable.\
            when `number` > 0, this parameter specifies the number of elements to be sliced from the tensor.\
            when `number` == -1, slicing operation will be performed separately for each element in the batch and a `list[Tensor]` will be returned.
        select_mode (str): 'random' or 'seq'. When the number of elements in the sliced tensor is greater than `number`, this parameter specifies the method to select the elements.
        padding_mode (str): 'resample' or 'zeros'. When the number of elements in the sliced tensor is less than `number`, this parameter specifies the method to pad the tensor.
        feature_rear (bool): Whether the feature channels is behind the mask shape.
    
    Returns:
        results (TensorLike): [B, N, number] or [B, number, ...]
        padding_mask (torch.Tensor): [B, number] bool
    """ 
    def swap_featuredims_and_maskdims(tensor:TensorLike, to_feature_rear = True, has_B = True):
        B_ = int(has_B)
        orig_idx = torch.arange(len(tensor.shape), dtype=torch.int64, device=tensor.device) # 
        permute_idx = torch.zeros_like(orig_idx) 
        if to_feature_rear:
            # from [B, ..., *maskshape] to [B, *maskshape, ...]
            permute_idx[B_:B_+len(mask_shape)]      = orig_idx[-len(mask_shape):]
            permute_idx[B_+len(mask_shape):]        = orig_idx[:-len(mask_shape)]
            tensor = torch.permute(tensor, permute_idx)
        else:
            # from [B, *maskshape, ...] to [B, ..., *maskshape]
            feature_shape = tensor.shape[1:-len(mask_shape)]
            permute_idx[B_:B_+len(feature_shape)]   = orig_idx[-len(feature_shape):]
            permute_idx[B_+len(feature_shape):]     = orig_idx[:-len(feature_shape)]
            tensor = torch.permute(tensor, permute_idx)
        return tensor

    if isinstance(tensor, CombinedTensor):
        assert tensor.shared_type == torch.Tensor, "The type of tensor should be torch.Tensor."
        assert feature_rear, "The feature dimension should be rear when the tensor is CombinedTensor."
    elif isinstance(tensor, torch.Tensor):
        pass
    else:
        raise TypeError("The type of tensor should be torch.Tensor or CombinedArrayLike.")

    assert isinstance(mask, torch.Tensor), "The type of mask should be torch.Tensor."
    assert tensor.shape[0] == mask.shape[0], "The batch size of tensor and mask should match."

    _mask_value = mask.float() # [B, *maskshape]
    mask = mask > 0

    mask_shape = mask.shape[1:]
    if feature_rear:
        assert tuple(tensor.shape[1:1+len(mask_shape)]) == tuple(mask_shape), "The shape of tensor and mask should match."
    else:
        assert tuple(tensor.shape[-len(mask_shape):]) == tuple(mask_shape),   "The shape of tensor and mask should match."
        swap_featuredims_and_maskdims(tensor, to_feature_rear=True) # [B, ..., *maskshape] -> [B, *maskshape, ...]

#     if mask.sum() == 0:
#         if number == "max" or number == "min":
#             number = 0
#         padding_mask = torch.ones((tensor.shape[0], number), device=tensor.device, dtype=torch.bool)
#         if isinstance(tensor, CombinedTensor):
#             results = tensor.gen_full((tensor.shape[0], number, *tensor.shape[2:]))
#         else:
#             results = torch.zeros((tensor.shape[0], number, *tensor.shape[1+len(mask_shape):]), device=tensor.device, dtype=tensor.dtype)
    # else:
    RawSerialTensor = tensor[mask] # [RAW_SERIAL_TOTAL_NUM, *maskshape, ...]
    # count = torch.sum(mask, dim=(tuple(np.arange(1, 1+len(mask_shape), dtype=np.int64).tolist()))).int() # [B]
    reduce_dims = tuple(range(1, 1 + len(mask_shape)))
    count = mask.sum(dim=reduce_dims).to(torch.int64)
    if return_list:
        return torch.split(RawSerialTensor, count.tolist(), dim=0) # B * [number, ...]
    else:
        results, padding_mask = stack_unequal_length(RawSerialTensor, number, select_mode, padding_mode, counts = count, importance=_mask_value[mask]) # [B, N, ...]

    if not feature_rear:
        # restore the original dim order
        results = torch.permute(results, (0, *list(range(2, len(results.shape))), 1)) # [B, N, ...]

    return results, padding_mask

@deprecated("This function is deprecated. Please use the new version of stack_unequal_length instead.")
def stack_unequal_length_old(tensorlikes: list[TensorLike]|TensorLike, number:int|Literal["max", "min"],
                            select_mode:Literal['random', 'seq'] = 'seq', 
                            padding_mode:Literal["resample", "zeros"] = "zeros", 
                            counts:Optional[torch.Tensor] = None,
                            importance:Optional[list[TensorLike]|TensorLike] = None) -> tuple[TensorLike, List[int]]:
    """_summary_

    Args:
        tensorlikes (list[TensorLike]): list of [?, *feature_shape]
        number (int): _description_
        select_mode (Literal[&#39;random&#39;, &#39;seq&#39;], optional): _description_. Defaults to 'seq'.
        padding_mode (Literal[&quot;resample&quot;, &quot;zeros&quot;], optional): _description_. Defaults to "zeros".
        importance (Optional[Tensor], optional): list of [?] of [RAW_SERIAL_TOTAL_NUM]

    Returns:
        results (TensorLike): [B, number, *feature_shape]
        padding_mask (torch.Tensor): [B, number] bool
    """
    def _sort_in_group(sorted_indices, sorted_group_id, stable = False):
        """
        Args:
            sorted_indices (Tensor): [M] torch.int64
            batch_indices (Tensor):  [M] torch.int64
        """
        sorted_indices          = sorted_indices[torch.argsort(sorted_group_id, stable=stable)] # [M]
        return sorted_indices

    def split_and_discard(indices:torch.Tensor, actual_num:torch.Tensor, number:torch.Tensor, B:torch.Tensor):
        """
        Args:
            indices (Tensor):               [M] torch.int64
            num_for_each_batach (Tensor):   int or [B] torch.int64 sum(actual_num) == M, all(actual_num >= number)
            number (int):                   int or [B] torch.int64
            B (int):                        int
        """
        split_division_list = torch.zeros((B, 2), dtype=torch.int64, device=indices.device) # [B, 2]
        split_division_list[:, 0] = number                              # to be selected
        split_division_list[:, 1] = actual_num - number # to be discarded
        splited_sorted_indices = torch.split(indices, split_division_list.flatten().tolist(), dim=0) # A list of length B*2, 

        _idx = torch.arange(indices.shape[0], device=indices.device)
        # bi = 

        return splited_sorted_indices[::2] # A list of length B, each element is a tensor of shape [number, ...]
    
    if isinstance(tensorlikes, (list, tuple)):
        assert counts is None, "The count should be None when the type of tensorlikes is list or tuple."
        Device = tensorlikes[0].device  
        Dtype  = tensorlikes[0].dtype
        is_combined_tensor = isinstance(tensorlikes[0], CombinedTensor)

        counts = torch.tensor([len(x) for x in tensorlikes], device=Device)
        RAW_SERIAL_TOTAL_NUM = counts.sum().item()
        RawSerialTensor:TensorLike = CombinedTensor.concatenate(tensorlikes, dim=0) # [RAW_SERIAL_TOTAL_NUM, *feature_shape]

        if number == "max":
            number = int(max([x.shape[0] for x in tensorlikes]))
        elif number == "min":
            number = int(min([x.shape[0] for x in tensorlikes]))
    elif isinstance(tensorlikes, (torch.Tensor, CombinedTensor)):
        assert counts is not None, "The count should not be None when the type of tensorlikes is torch.Tensor."
        Device = tensorlikes.device
        Dtype = tensorlikes.dtype
        is_combined_tensor = isinstance(tensorlikes, CombinedTensor)

        RAW_SERIAL_TOTAL_NUM = counts.sum().item()
        RawSerialTensor = tensorlikes
        if number == "max":
            number = counts.max().item()
        elif number == "min":
            number = counts.min().item()

    # if count is None:
    #     assert isinstance(tensorlikes, (list, tuple)), "The type of tensorlikes should be list or tuple."
    #     count = torch.tensor([len(x) for x in tensorlikes], device=Device)
    #     RAW_SERIAL_TOTAL_NUM = count.sum().item()
    #     RawSerialTensor:TensorLike = CombinedTensor.concatenate(tensorlikes, dim=0) # [RAW_SERIAL_TOTAL_NUM, *feature_shape]
    # else:
    #     assert isinstance(tensorlikes, (torch.Tensor, CombinedTensor)), "The type of tensorlikes should be torch.Tensor."
    #     RAW_SERIAL_TOTAL_NUM = count.sum().item()
    #     RawSerialTensor = tensorlikes
    #     assert RawSerialTensor.shape[0] == RAW_SERIAL_TOTAL_NUM, "The total number of elements should be equal to the sum of count."
    B = counts.shape[0]
    feature_shape = RawSerialTensor.shape[1: ] # Size([...])
            
    if not is_combined_tensor:
        results = torch.zeros((B, number, *feature_shape), device=Device, dtype=Dtype) # [B, number, ...]
    else:
        results = tensorlikes[0].gen_full((B, number)).to(Device).to(Dtype) # [B, number, ...]
    padding_mask = torch.zeros((B, number), dtype=torch.bool, device=Device)

    raw_serial_batch_indices = torch.arange(B, device=Device).repeat_interleave(counts) # [M+E+L]
    raw_serial_indices       = torch.arange(RAW_SERIAL_TOTAL_NUM, device=Device)       # [M+E+L]
    MoreThan_batch_BIdx = counts > number #  [B] BIdx = Bool Index
    Equal_batch_BIdx    = counts == number # [B]
    LessThan_batch_BIdx = counts < number #  [B]
    BM, BE, BL = MoreThan_batch_BIdx.sum().item(), Equal_batch_BIdx.sum().item(), LessThan_batch_BIdx.sum().item()
    MoreThan_serial_BIdx = torch.isin(raw_serial_batch_indices, torch.where(MoreThan_batch_BIdx)[0]) # [RAW_SERIAL_TOTAL_NUM]
    Equal_serial_BIdx    = torch.isin(raw_serial_batch_indices, torch.where(Equal_batch_BIdx)[0])    # [RAW_SERIAL_TOTAL_NUM]
    LessThan_serial_BIdx = torch.isin(raw_serial_batch_indices, torch.where(LessThan_batch_BIdx)[0]) # [RAW_SERIAL_TOTAL_NUM]
    # gt_mask = (counts > number)
    # eq_mask = (counts == number)
    # lt_mask = (counts < number)

    # 每个 raw 元素属于哪类：直接用 counts[batch_id] 比较
    # MoreThan_serial_BIdx = counts[raw_serial_batch_indices] > number
    # Equal_serial_BIdx    = counts[raw_serial_batch_indices] == number
    # LessThan_serial_BIdx = counts[raw_serial_batch_indices] < number
    M, E, L = MoreThan_serial_BIdx.sum().item(), Equal_serial_BIdx.sum().item(), LessThan_serial_BIdx.sum().item()

    # region: The Batches whose positive element surpasses `number` # [M, ...] -> [BM*number, ...]
    if MoreThan_batch_BIdx.sum() > 0:
        # 1. sorted along M
        _resort = True
        _stable = False
        if select_mode == 'random':
            sorted_indices = torch.randperm(M, dtype=torch.int64, device=Device) # [M]
        elif select_mode == 'seq':
            if importance is not None:
                if isinstance(importance, (list, tuple)):
                    importance = torch.cat(importance)
                assert len(importance) == RAW_SERIAL_TOTAL_NUM, "The length of importance should be equal to the total number of elements."
                values = importance[MoreThan_serial_BIdx] # [M] sorted by values
                sorted_indices = torch.argsort(values, descending=True) # [M]
                _stable = True
            else:
                sorted_indices = torch.arange(M, dtype=torch.int64, device=Device) # [M]
                _resort = False
        # 2. re-sort `sorted_indices` to keep the element in the same batch adjacent 
        if _resort:
            sorted_indices = _sort_in_group(sorted_indices, raw_serial_batch_indices[MoreThan_serial_BIdx][sorted_indices], _stable) # [M]
        sorted_indices = raw_serial_indices[MoreThan_serial_BIdx][sorted_indices] # [M] restore the original indices
        # 3. split and discard
        MoreThan_selected_indices = split_and_discard(sorted_indices, counts[MoreThan_batch_BIdx], number, BM) # BM * [number]
        MoreThan_selected_indices = torch.stack(MoreThan_selected_indices) # [BM, number]
        results[MoreThan_batch_BIdx] = RawSerialTensor[MoreThan_selected_indices] # [BM, number, ...]
    # endregion: 超出
    
    # region: Equal
    if Equal_batch_BIdx.sum() > 0:
        Equal_selected_indices = raw_serial_indices[Equal_serial_BIdx].reshape((BE, number)) # [BE, number]
        results[Equal_batch_BIdx] = RawSerialTensor[Equal_selected_indices] # [BE, number, ...]
    # endregion: Equal

    # region: LessThan
    if LessThan_batch_BIdx.sum() > 0:
        actual_num = counts[LessThan_batch_BIdx] # [BL]
        # for actual_num > 0
        valid_actual_num = actual_num[actual_num > 0] # [valid_BL]
        valid_BL = len(valid_actual_num)
        # assign the positive elements to the results
        _result, _indices = generate_length_mask(actual_num, torch.max(actual_num), return_indices=True)
        orig_positive = _indices[_result] 
        raw_LessThan_serial_batch_indices = raw_serial_batch_indices[LessThan_serial_BIdx]
        results[raw_LessThan_serial_batch_indices, orig_positive] = RawSerialTensor[LessThan_serial_BIdx] 
        # prepare the indices to be padded
        padlength = number - actual_num # [BL]
        valid_padlength = padlength[actual_num > 0] # [valid_BL]
        to_pad_bi = torch.unique(raw_LessThan_serial_batch_indices).repeat_interleave(valid_padlength) # [valid_BL*number - L]
        to_pad_j = split_and_discard(torch.arange(number-1, -1, -1, device=Device).repeat(valid_BL), number, valid_padlength, valid_BL) # valid_BL * [?]
        if len(to_pad_j) > 0:
            to_pad_j = torch.cat(to_pad_j) # [valid_BL*number - L]
            if padding_mode == "zeros":
                pass
            elif padding_mode == "resample":
                # random shuffle
                sorted_indices = split_and_discard(torch.arange(number, device=Device).repeat(L), actual_num*number, actual_num, BL) # BL * [?]
                sorted_indices = torch.cat(sorted_indices).repeat(number) # [L * number]
                _random_perm = torch.randperm(sorted_indices.shape[0]) # [L * number]
                sorted_indices = sorted_indices[_random_perm] # [L * number]
                sorted_indices = _sort_in_group(sorted_indices, raw_LessThan_serial_batch_indices.repeat(number)[_random_perm]) # [M]
                splited_sorted_indices = split_and_discard(sorted_indices, valid_actual_num*number, valid_padlength, valid_BL) # valid_BL * [?]
                source_pad_j = torch.cat(splited_sorted_indices) # [valid_BL*number - L]
                results[to_pad_bi, to_pad_j] = results[to_pad_bi, source_pad_j]
            padding_mask[to_pad_bi, to_pad_j] = True
        padding_mask[counts == 0] = True
        # 
    # endregion: LessThan

    return results, padding_mask

def stack_unequal_length(tensorlikes: list[TensorLike]|TensorLike, number:int|Literal["max", "min"],
                            select_mode:Literal['random', 'seq'] = 'seq', 
                            padding_mode:Literal["resample", "zeros"] = "zeros", 
                            counts:Optional[torch.Tensor] = None,
                            importance:Optional[list[TensorLike]|TensorLike] = None) -> tuple[TensorLike, List[int]]:
    """_summary_

    Args:
        tensorlikes (list[TensorLike]): list of [?, *feature_shape]
        number (int): _description_
        select_mode (Literal[&#39;random&#39;, &#39;seq&#39;], optional): _description_. Defaults to 'seq'.
        padding_mode (Literal[&quot;resample&quot;, &quot;zeros&quot;], optional): _description_. Defaults to "zeros".
        importance (Optional[Tensor], optional): list of [?] of [RAW_SERIAL_TOTAL_NUM]

    Returns:
        results (TensorLike): [B, number, *feature_shape]
        padding_mask (torch.Tensor): [B, number] bool
    """
    def _sort_in_group(sorted_indices, sorted_group_id, stable = False):
        """
        Args:
            sorted_indices (Tensor): [M] torch.int64
            batch_indices (Tensor):  [M] torch.int64
        """
        sorted_indices          = sorted_indices[torch.argsort(sorted_group_id, stable=stable)] # [M]
        return sorted_indices

    # def split_and_discard_morethan(indices:torch.Tensor, actual_num:torch.Tensor, number:int, B:int):
    #     """
    #     Args:
    #         indices (Tensor):               [M] torch.int64
    #         num_for_each_batach (Tensor):   [B] torch.int64 sum(actual_num) == M, all(actual_num >= number)
    #         number (int):                   int
    #         B (int):                        int
    #     """
    #     cum_num = torch.cumsum(actual_num, dim=0) # [B]
    #     cum_ind = torch.arange(indices.shape[0], device=indices.device) # [M]
    #     cum_seg = torch.zeros_like(cum_ind) # [M]
    #     cum_seg[cum_num[:-1]] = actual_num[:-1]
    #     cum_seg = torch.cumsum(cum_seg, dim=0) # [M]
    #     cum_ind = cum_ind - cum_seg # [M]
    #     valid_mask = cum_ind < number # [M]

    #     return indices[valid_mask].reshape(B, number) # [B*number]

    def split_and_discard_morethan(indices: torch.Tensor,
                                        actual_num: torch.Tensor,
                                        number: int) -> torch.Tensor:
        """
        indices:    [M] (long)
        actual_num: [B] (long), sum(actual_num)=M, all(actual_num >= number)
        return:     [B, number]
        """
        device = indices.device
        # 每段起点
        starts = actual_num.cumsum(0) - actual_num                  # [B]
        # 取每段前 number 个
        sel = starts[:, None] + torch.arange(number, device=device)  # [B, number]
        return indices[sel]                                          # [B, number]

    # def split_and_discard_lessthan(indices:torch.Tensor, actual_num:int, number:torch.Tensor, B:int):
    #     mask = generate_length_mask(number, actual_num) # [B, actual_num]
    #     return indices[mask.reshape(-1)]

    def split_and_discard_lessthan(indices: torch.Tensor,
                                        actual_num: int,
                                        number: torch.Tensor) -> torch.Tensor:
        """
        indices:   [B*actual_num] (long), 按 batch 连续分段
        number:    [B] (long/int), 0<=number[b]<=actual_num
        return:    [sum(number)]
        """
        device = indices.device
        number = number.to(torch.long)
        B = number.numel()
        K = int(number.sum().item())
        if K == 0:
            return indices[:0]

        # 每个要取的元素属于哪个 batch（长度 K）
        group = torch.repeat_interleave(torch.arange(B, device=device), number)  # [K]

        # 每个 batch 在输出中的起点，用来算组内 offset
        out_starts = (number.cumsum(0) - number)                                 # [B]
        within = torch.arange(K, device=device) - out_starts[group]              # [K] 组内 0..number[b)-1

        # 每个 batch 段在 indices 里的起点是 b*actual_num
        sel = group * actual_num + within                                        # [K]
        return indices[sel]

    def split_and_discard(indices:torch.Tensor, actual_num:torch.Tensor, number:torch.Tensor, B:torch.Tensor):
        """
        Args:
            indices (Tensor):               [M] torch.int64
            num_for_each_batach (Tensor):   int or [B] torch.int64 sum(actual_num) == M, all(actual_num >= number)
            number (int):                   int or [B] torch.int64
            B (int):                        int
        """
        split_division_list = torch.zeros((B, 2), dtype=torch.int64, device=indices.device) # [B, 2]
        split_division_list[:, 0] = number                              # to be selected
        split_division_list[:, 1] = actual_num - number # to be discarded
        splited_sorted_indices = torch.split(indices, split_division_list.flatten().tolist(), dim=0) # A list of length B*2,  

        return splited_sorted_indices[::2] # A list of length B, each element is a tensor of shape [number, ...]

    if isinstance(tensorlikes, (list, tuple)):
        assert counts is None, "The count should be None when the type of tensorlikes is list or tuple."
        Device = tensorlikes[0].device  
        Dtype  = tensorlikes[0].dtype
        is_combined_tensor = isinstance(tensorlikes[0], CombinedTensor)

        counts = torch.tensor([len(x) for x in tensorlikes], device=Device)
        RAW_SERIAL_TOTAL_NUM = counts.sum().item()
        RawSerialTensor:TensorLike = CombinedTensor.concatenate(tensorlikes, dim=0) # [RAW_SERIAL_TOTAL_NUM, *feature_shape]

        if number == "max":
            number = int(max([x.shape[0] for x in tensorlikes]))
        elif number == "min":
            number = int(min([x.shape[0] for x in tensorlikes]))
    elif isinstance(tensorlikes, (torch.Tensor, CombinedTensor)):
        assert counts is not None, "The count should not be None when the type of tensorlikes is torch.Tensor."
        Device = tensorlikes.device
        Dtype = tensorlikes.dtype
        is_combined_tensor = isinstance(tensorlikes, CombinedTensor)

        RAW_SERIAL_TOTAL_NUM = counts.sum().item()
        RawSerialTensor = tensorlikes
        if number == "max":
            number = counts.max().item()
        elif number == "min":
            number = counts.min().item()

    # if count is None:
    #     assert isinstance(tensorlikes, (list, tuple)), "The type of tensorlikes should be list or tuple."
    #     count = torch.tensor([len(x) for x in tensorlikes], device=Device)
    #     RAW_SERIAL_TOTAL_NUM = count.sum().item()
    #     RawSerialTensor:TensorLike = CombinedTensor.concatenate(tensorlikes, dim=0) # [RAW_SERIAL_TOTAL_NUM, *feature_shape]
    # else:
    #     assert isinstance(tensorlikes, (torch.Tensor, CombinedTensor)), "The type of tensorlikes should be torch.Tensor."
    #     RAW_SERIAL_TOTAL_NUM = count.sum().item()
    #     RawSerialTensor = tensorlikes
    #     assert RawSerialTensor.shape[0] == RAW_SERIAL_TOTAL_NUM, "The total number of elements should be equal to the sum of count."
    B = counts.shape[0]
    feature_shape = RawSerialTensor.shape[1: ] # Size([...])
            
    if not is_combined_tensor:
        results = torch.zeros((B, number, *feature_shape), device=Device, dtype=Dtype) # [B, number, ...]
    else:
        results = tensorlikes[0].gen_full((B, number)).to(Device).to(Dtype) # [B, number, ...]
    padding_mask = torch.zeros((B, number), dtype=torch.bool, device=Device)

    raw_serial_batch_indices = torch.arange(B, device=Device).repeat_interleave(counts) # [M+E+L]
    raw_serial_indices       = torch.arange(RAW_SERIAL_TOTAL_NUM, device=Device)       # [M+E+L]
    MoreThan_batch_BIdx = counts > number #  [B] BIdx = Bool Index
    Equal_batch_BIdx    = counts == number # [B]
    LessThan_batch_BIdx = counts < number #  [B]
    BM, BE, BL = MoreThan_batch_BIdx.sum().item(), Equal_batch_BIdx.sum().item(), LessThan_batch_BIdx.sum().item()
    # MoreThan_serial_BIdx = torch.isin(raw_serial_batch_indices, torch.where(MoreThan_batch_BIdx)[0]) # [RAW_SERIAL_TOTAL_NUM]
    # Equal_serial_BIdx    = torch.isin(raw_serial_batch_indices, torch.where(Equal_batch_BIdx)[0])    # [RAW_SERIAL_TOTAL_NUM]
    # LessThan_serial_BIdx = torch.isin(raw_serial_batch_indices, torch.where(LessThan_batch_BIdx)[0]) # [RAW_SERIAL_TOTAL_NUM]
    # gt_mask = (counts > number)
    # eq_mask = (counts == number)
    # lt_mask = (counts < number)

    # 每个 raw 元素属于哪类：直接用 counts[batch_id] 比较
    MoreThan_serial_BIdx = counts[raw_serial_batch_indices] > number
    Equal_serial_BIdx    = counts[raw_serial_batch_indices] == number
    LessThan_serial_BIdx = counts[raw_serial_batch_indices] < number
    M, E, L = MoreThan_serial_BIdx.sum().item(), Equal_serial_BIdx.sum().item(), LessThan_serial_BIdx.sum().item()

    # region: The Batches whose positive element surpasses `number` # [M, ...] -> [BM*number, ...]
    if MoreThan_batch_BIdx.sum() > 0:
        # 1. sorted along M
        _resort = True
        _stable = False
        if select_mode == 'random':
            sorted_indices = torch.randperm(M, dtype=torch.int64, device=Device) # [M]
        elif select_mode == 'seq':
            if importance is not None:
                if isinstance(importance, (list, tuple)):
                    importance = torch.cat(importance)
                assert len(importance) == RAW_SERIAL_TOTAL_NUM, "The length of importance should be equal to the total number of elements."
                values = importance[MoreThan_serial_BIdx] # [M] sorted by values
                sorted_indices = torch.argsort(values, descending=True) # [M]
                _stable = True
            else:
                sorted_indices = torch.arange(M, dtype=torch.int64, device=Device) # [M]
                _resort = False
        # 2. re-sort `sorted_indices` to keep the element in the same batch adjacent 
        if _resort:
            sorted_indices = _sort_in_group(sorted_indices, raw_serial_batch_indices[MoreThan_serial_BIdx][sorted_indices], _stable) # [M]
        sorted_indices = raw_serial_indices[MoreThan_serial_BIdx][sorted_indices] # [M] restore the original indices
        # 3. split and discard
        MoreThan_selected_indices = split_and_discard_morethan(sorted_indices, counts[MoreThan_batch_BIdx], number) # BM * [number]
        # MoreThan_selected_indices = torch.stack(MoreThan_selected_indices) # [BM, number]
        results[MoreThan_batch_BIdx] = RawSerialTensor[MoreThan_selected_indices] # [BM, number, ...]
    # endregion: 超出
    
    # region: Equal
    if Equal_batch_BIdx.sum() > 0:
        Equal_selected_indices = raw_serial_indices[Equal_serial_BIdx].reshape((BE, number)) # [BE, number]
        results[Equal_batch_BIdx] = RawSerialTensor[Equal_selected_indices] # [BE, number, ...]
    # endregion: Equal

    # region: LessThan
    if LessThan_batch_BIdx.sum() > 0:
        actual_num = counts[LessThan_batch_BIdx] # [BL]
        # for actual_num > 0
        valid_actual_num = actual_num[actual_num > 0] # [valid_BL]
        valid_BL = len(valid_actual_num)
        # assign the positive elements to the results
        _result, _indices = generate_length_mask(actual_num, torch.max(actual_num), return_indices=True)
        orig_positive = _indices[_result] 
        raw_LessThan_serial_batch_indices = raw_serial_batch_indices[LessThan_serial_BIdx]
        results[raw_LessThan_serial_batch_indices, orig_positive] = RawSerialTensor[LessThan_serial_BIdx] 
        # prepare the indices to be padded
        padlength = number - actual_num # [BL]
        valid_padlength = padlength[actual_num > 0] # [valid_BL]
        to_pad_bi = torch.unique(raw_LessThan_serial_batch_indices).repeat_interleave(valid_padlength) # [valid_BL*number - L]
        # to_pad_j = split_and_discard(torch.arange(number-1, -1, -1, device=Device).repeat(valid_BL), number, valid_padlength, valid_BL) # valid_BL * [?]
        to_pad_j = split_and_discard_lessthan(torch.arange(number-1, -1, -1, device=Device).repeat(valid_BL), number, valid_padlength) # valid_BL * [?]
        if len(to_pad_j) > 0:
            # to_pad_j = torch.cat(to_pad_j) # [valid_BL*number - L]
            if padding_mode == "zeros":
                pass
            elif padding_mode == "resample":
                # random shuffle
                sorted_indices = split_and_discard(torch.arange(number, device=Device).repeat(L), actual_num*number, actual_num, BL) # BL * [?]
                sorted_indices = torch.cat(sorted_indices).repeat(number) # [L * number]
                _random_perm = torch.randperm(sorted_indices.shape[0]) # [L * number]
                sorted_indices = sorted_indices[_random_perm] # [L * number]
                sorted_indices = _sort_in_group(sorted_indices, raw_LessThan_serial_batch_indices.repeat(number)[_random_perm]) # [M]
                splited_sorted_indices = split_and_discard(sorted_indices, valid_actual_num*number, valid_padlength, valid_BL) # valid_BL * [?]
                source_pad_j = torch.cat(splited_sorted_indices) # [valid_BL*number - L]
                results[to_pad_bi, to_pad_j] = results[to_pad_bi, source_pad_j]
            padding_mask[to_pad_bi, to_pad_j] = True
        padding_mask[counts == 0] = True
        # 
    # endregion: LessThan

    return results, padding_mask


def concat_stacked_unequal_length(tensorlikes: list[TensorLike], padding_masks: list[TensorLike], number:int|Literal["max", "min"]):
    """_summary_

    Args:
        tensorlikes (list[TensorLike]): list of [B, N, ...]
        padding_masks (list[TensorLike]): list of [B, N]
        number (int | Literal[&quot;max&quot;, &quot;min&quot;]): 
    """
    assert isinstance(tensorlikes, (list, tuple)), "The type of tensorlikes should be list or tuple."
    assert isinstance(padding_masks, (list, tuple)), "The type of padding_masks should be list or tuple."
    assert len(tensorlikes) == len(padding_masks), "The length of tensorlikes and padding_masks should be equal."
    assert len(tensorlikes) > 0, "The length of tensorlikes should be greater than 0."
    B = tensorlikes[0].shape[0]
    feature_shape = tensorlikes[0].shape[2:]
    assert all([x.shape[0] == B for x in tensorlikes]), "The batch size of tensorlikes should be equal."
    assert all([x.shape[0] == B for x in padding_masks]), "The batch size of padding_masks should be equal."
    assert all([x.shape[2:] == feature_shape for x in tensorlikes]), "The feature shape of tensorlikes should be equal."
    # TODO 优化这个逻辑，完全是浪费时间
    _tensorlikes_cat:TensorLike    = torch.cat(tensorlikes, dim=1) # [B, NN, ...]
    _masks_cat:TensorLike          = ~torch.cat(padding_masks, dim=1) # [B, NN]

    _new_mask_cat = generate_length_mask(_masks_cat.sum(dim=1), _masks_cat.shape[1]) # [B, NN]
    _new_tensorlikes_cat = torch.zeros_like(_tensorlikes_cat) # [B, NN, ...]
    _new_tensorlikes_cat[_new_mask_cat] = _tensorlikes_cat[_masks_cat]

    return _new_tensorlikes_cat, ~_new_mask_cat


    if number == "max":
        number = _masks_cat.sum(dim=1).max().item()
    elif number == "min":
        number = _masks_cat.sum(dim=1).min().item()
    else:
        assert isinstance(number, int), "The type of number should be int."

    results, padding_mask = batch_mask_slice(_tensorlikes_cat, _masks_cat, number)
    return results, padding_mask

def generate_length_mask(length: torch.Tensor, max_len: int, return_indices: bool = False):
    device = length.device
    base = torch.arange(max_len, device=device)
    view = (1,) * length.ndim + (max_len,)
    idx = base.view(view).expand(*length.shape, max_len)          # 不复制
    mask = idx < length.unsqueeze(-1)
    return (mask, idx) if return_indices else mask


def sample_tensor_by_prob(tensor:torch.Tensor, prob:torch.Tensor, number:int):
    """_summary_

    Args:
        tensor (torch.Tensor): [B, *SHAPE, ...]
        prob (torch.Tensor): [B, *SHAPE]
        number (int): _description_
    """
    B           = prob.shape[0]
    SHAPE       = prob.shape[1:]
    FEATURE     = tensor.shape[1+len(SHAPE):]    
    
    tensor  = tensor.reshape(B, -1, *FEATURE) # [B, prod(SHAPE), ...]
    empty_tensor = torch.zeros_like(tensor) # [B, prod(SHAPE), ...]
    prob    = prob.reshape(B, -1)  # [B, prod(SHAPE)]
    
    _sampled_idx = torch.multinomial(prob, number, replacement=False) # [B, number]
    _sampled_idx = torch.reshape(_sampled_idx, (-1,)) # [B*number]
    B_idx = torch.arange(B, device=prob.device).repeat_interleave(number) # [B*number]
    empty_tensor[B_idx, _sampled_idx] = tensor[B_idx, _sampled_idx] # [B, prod(SHAPE), ...]

    empty_tensor = empty_tensor.reshape(B, *SHAPE, *FEATURE) # [B, *SHAPE, ...]
    return empty_tensor

def sort_in_group(group_ids:torch.Tensor, array:torch.Tensor, return_group_ids:bool = False):
    """
    Args:
        group_indices (Tensor): [M]
        sorted_arg (Tensor): [M]
    """
    sorted_arg = torch.argsort(array) # [M]
    sorted_arg = resort_sorted_arg_in_group(group_ids, sorted_arg)
    if return_group_ids:
        return group_ids[sorted_arg], group_ids[sorted_arg]
    else:
        return array[sorted_arg]
    
def sum_in_group(group_ids:torch.Tensor, array:torch.Tensor):
    """_summary_

    Args:
        group_ids (torch.Tensor): [GN]
        array (torch.Tensor): [GN, ...]
        dim (int, optional): . Defaults to -1.
        issorted (bool, optional): _description_. Defaults to True.

    Returns:
        _type_: _description_
    """
    fst_idx, ids, counts    = first_in_group(group_ids, backward=False, return_group_ids = True, return_counts=True) # [N]    
    lst_idx                 = first_in_group(group_ids, backward=True, return_group_ids=False) # [N]
    cum                     = torch.cumsum(array, dim=0)        # [GN, ...]
    cum_base                = torch.zeros_like(cum)             # [GN, ...]
    cum_base[lst_idx[1:]]   = cum[lst_idx[:-1]]               # [GN, ...]

    group_cum               = (cum - cum_base)[lst_idx] # [N]

    return group_cum, ids, counts 

def resort_sorted_arg_in_group(group_ids:torch.Tensor, sorted_arg:torch.Tensor):
    """
    Args:
        group_indices (Tensor): [M]
        sorted_arg (Tensor): [M]
    """
    group_ids   = group_ids[sorted_arg] # [M]
    sorted_arg = sorted_arg[torch.argsort(group_ids)] # [M]
    return sorted_arg

def get_continuous_group_ids_argsort(group_ids:torch.Tensor):
    pass

def first_in_group(group_ids:torch.Tensor, backward:bool = False,  
                   return_group_ids:bool = False, return_counts:bool = False, safe:bool = False):
    """
    Args:
        group_ids (Tensor): [M]
    """
    if group_ids.numel() == 0:
        return torch.empty(0, dtype=torch.int32, device=group_ids.device)

    # uniq_gids, counts = torch.unique(group_ids, return_counts=True) # unique 会排序
    
    # assert continuous, "The group_ids should be continuous."
    if not backward:
        _diff = torch.diff(group_ids, prepend=torch.tensor([-1], dtype=group_ids.dtype, device=group_ids.device)) # [M]
        if safe:
            assert (_diff!=0).sum() == len(torch.unique(group_ids)), "The group_ids should be continuous."
    
        idx     = torch.where(_diff != 0)[0] # [N] 索引
        idx_c   = torch.concat((idx, torch.tensor([len(group_ids)], device=group_ids.device))) # [N+1] 索引
        counts   = torch.diff(idx_c) # [N] 每个组的长度
    else:
        _diff = torch.diff(group_ids, append=torch.tensor([-1], dtype=group_ids.dtype, device=group_ids.device))
        if safe:
            assert (_diff!=0).sum() == len(torch.unique(group_ids)), "The group_ids should be continuous."

        idx     = torch.where(_diff != 0)[0] # [N] 索引
        idx_c   = torch.concat((torch.tensor([-1], device=group_ids.device), idx))
        counts   = torch.diff(idx_c) # [N] 每个组的长度
    
    # if not backward:
    #     idx = torch.cumsum(counts, dim=0) # [N]
    #     idx = torch.roll(idx, 1, 0) # [N]
    #     idx[0] = 0
    # else:
    #     idx = torch.cumsum(counts, dim=0) - 1 # [N]    

    results = [idx]
    if return_group_ids:
        results.append(group_ids[idx])
    if return_counts:
        results.append(counts)
    if len(results) == 1:
        return results[0]
    return results

def kmeans_gpu(data, k, max_iters=100, tol=1e-4, equalize_label_count = False):
    """
    使用 PyTorch 在 GPU 上运行 K-Means 聚类。
    :param data: 输入数据，形状 [N, D]，如 [N, 2] 表示 N 个二维点
    :param k: 类别数
    :param max_iters: 最大迭代次数
    :param tol: 收敛阈值
    :return: 聚类中心 (centroids) 和 每个点的类别索引 (labels)
    """
    device = data.device  # 确保数据在 GPU 上
    N, D = data.shape
    # 随机初始化聚类中心
    indices = torch.randperm(N, device=device)[:k]  # 随机选择 k 个点作为初始中心
    centroids = data[indices]  # 形状 [k, D]
    if equalize_label_count:
        cluster_rank_index = torch.zeros((N, ), device=device, dtype=torch.int32) # [N]
        avg_cluster_num = int(int(N / k * (1 - 0.01/k)))
        _N = torch.arange(N, device=device, dtype=torch.int32) # [N]

    for _ in range(max_iters):
        # 计算所有点到聚类中心的欧氏距离
        distances = torch.cdist(data, centroids)  # 形状 [N, k]

        if equalize_label_count:
            # 确保每个类的数量一致
            cluster_rank = torch.argsort(distances, dim=1)  # 每个点到中心的排序 # [N, k]
            cluster_rank_index[:] = 0
            while True:
                labels = cluster_rank[_N, cluster_rank_index] # [N]
                dists = distances[_N, labels] # [N]
                sorted_arg = torch.argsort(dists) # [M]
                sorted_arg = resort_sorted_arg_in_group(labels, sorted_arg)
                # sort_in_group_dists = dists[sorted_arg]
                sort_in_group_label = labels[sorted_arg]
                sort_in_group_N     = _N[sorted_arg]
                _, counts = torch.unique(sort_in_group_label, return_counts=True)
                if torch.all(counts >= avg_cluster_num):
                    break
                else:
                    equalized_N, padding_mask =\
                        stack_unequal_length(sort_in_group_N, number=avg_cluster_num, select_mode='seq', padding_mode='zeros', counts=counts) # [k, avg_cluster_num], [k, avg_cluster_num]
                    ok_N = equalized_N[~padding_mask]
                    cluster_rank_index[:]       += 1
                    cluster_rank_index[ok_N]    -= 1
        else:
            labels = torch.argmin(distances, dim=1) 

        # 计算新的聚类中心
        new_centroids = torch.stack([data[labels == i].mean(dim=0) for i in range(k)])

        # 处理空类别的情况
        nan_mask = torch.isnan(new_centroids)
        new_centroids[nan_mask] = centroids[nan_mask]  # 保持旧值不变

        # 检查收敛 (如果聚类中心变化小于 tol，则停止)
        if torch.norm(new_centroids - centroids, dim=-1).mean() < tol:
            print(torch.unique(labels, return_counts=True)[1])
            break

        if equalize_label_count:
            torch.cuda.empty_cache()

        centroids = new_centroids

    return centroids, labels

# region: functions for morphological operations

def dilation_operation(tensor:torch.Tensor, kernel_size, shape="rectangular"):
    """
    Perform a single dilation operation on a 4D tensor.

    Parameters:
        tensor (torch.Tensor): Input tensor of shape [B, C, H, W].
        kernel_size (int or tuple): Size of the kernel. If `shape` is "circular", provide an integer radius.
        shape (str): Shape of the kernel, either "rectangular" or "circular".

    Returns:
        torch.Tensor: Dilated tensor of the same shape as the input.
    """
    if shape == "rectangular":
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        kernel = torch.ones(1, 1, *kernel_size, device=tensor.device)
    elif shape == "circular":
        if not isinstance(kernel_size, int):
            raise ValueError("For circular kernels, `kernel_size` must be an integer radius.")
        radius = kernel_size
        diameter = 2 * radius + 1
        y, x = torch.meshgrid(torch.arange(diameter), torch.arange(diameter))
        center = radius
        dist_sq = (x - center) ** 2 + (y - center) ** 2
        kernel = (dist_sq <= radius ** 2).float().unsqueeze(0).unsqueeze(0).to(tensor.device)
    else:
        raise ValueError("Unsupported shape. Use 'rectangular' or 'circular'.")

    # Apply dilation
    B, C, H, W = tensor.shape
    padded_tensor = F.pad(tensor, [kernel.size(-1) // 2, kernel.size(-1) // 2,
                                   kernel.size(-2) // 2, kernel.size(-2) // 2], mode="constant", value=0)
    padded_tensor = padded_tensor.float()
    dilated = F.conv2d(padded_tensor, kernel.repeat(C, 1, 1, 1), groups=C)
    return (dilated > 0).float()  # Binary dilation

def erosion_operation(tensor: torch.Tensor, kernel_size, shape="rectangular"):
    """
    Perform a single erosion operation on a 4D tensor.

    Parameters:
        tensor (torch.Tensor): Input tensor of shape [B, C, H, W].
        kernel_size (int or tuple): Size of the kernel. If `shape` is "circular", provide an integer radius.
        shape (str): Shape of the kernel, either "rectangular" or "circular".

    Returns:
        torch.Tensor: Eroded tensor of the same shape as the input.
    """
    if shape == "rectangular":
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        kernel = torch.ones(1, 1, *kernel_size, device=tensor.device)
    elif shape == "circular":
        if not isinstance(kernel_size, int):
            raise ValueError("For circular kernels, `kernel_size` must be an integer radius.")
        radius = kernel_size
        diameter = 2 * radius + 1
        y, x = torch.meshgrid(torch.arange(diameter), torch.arange(diameter), indexing="ij")
        center = radius
        dist_sq = (x - center) ** 2 + (y - center) ** 2
        kernel = (dist_sq <= radius ** 2).float().unsqueeze(0).unsqueeze(0).to(tensor.device)
    else:
        raise ValueError("Unsupported shape. Use 'rectangular' or 'circular'.")

    # Apply erosion
    B, C, H, W = tensor.shape
    padded_tensor = F.pad(tensor, [kernel.size(-1) // 2, kernel.size(-1) // 2,
                                   kernel.size(-2) // 2, kernel.size(-2) // 2], mode="constant", value=1)
    eroded = F.conv2d(padded_tensor, kernel.repeat(C, 1, 1, 1), groups=C)
    return (eroded == kernel.sum()).float()  # Binary erosion


# endregion

class _CudaSectionTimer:
    """Record CUDA section time with cuda events; fallback to perf_counter on CPU."""
    global_disabled = False
    def __init__(self, device: torch.device, enabled: bool = True):
        self.enabled = enabled
        if self.global_disabled:
            self.enabled = False
        # self.enabled = False  # Disable for now
        self.is_cuda = enabled and (device.type == "cuda") and torch.cuda.is_available()
        self.events = {}   # name -> (start_event, end_event) OR (t0, t1)
        self.order = []

    def start(self, name: str):
        if not self.enabled:
            return
        self.order.append(name)
        if self.is_cuda:
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()  # on current stream
            self.events[name] = [s, e]
        else:
            self.events[name] = [time.perf_counter(), None]

    def stop(self, name: str):
        if not self.enabled:
            return
        if self.is_cuda:
            self.events[name][1].record()
        else:
            self.events[name][1] = time.perf_counter()

    def report(self, prefix: str = "", as_print: bool = True):
        if not self.enabled:
            return {}
        out_ms = {}
        if self.is_cuda:
            torch.cuda.synchronize()
            for name in self.order:
                s, e = self.events[name]
                out_ms[name] = float(s.elapsed_time(e))  # ms
        else:
            for name in self.order:
                t0, t1 = self.events[name]
                out_ms[name] = float((t1 - t0) * 1000.0)  # ms

        if as_print:
            for name in self.order:
                print(f"{prefix}{name}: {out_ms[name]:.3f} ms")
        return out_ms

if __name__ == "__main__":
    depth = np.random.rand(480, 640)
    intr = np.array([[525.0, 0.0, 319.5], [0.0, 525.0, 239.5], [0.0, 0.0, 1.0]])

    pcd_map = depth_to_pcd_map(depth, intr)
    print(depth.shape, ' ',pcd_map.shape)
    
    test_ = depth_to_pcd_map(depth, intr)
    pcd_map = depth_to_pcd_map(depth[np.newaxis, :, :], intr)
    print(test_.shape, ' ',pcd_map.shape)

    test_ = depth[:, :, np.newaxis]
    pcd_map = depth_to_pcd_map(test_, intr)
    print(test_.shape, ' ',pcd_map.shape)
    
    test_ = depth[np.newaxis, np.newaxis,:, :]
    pcd_map = depth_to_pcd_map(test_, intr)
    print(test_.shape, ' ',pcd_map.shape)

    test_ = depth[np.newaxis, :, :, np.newaxis]
    pcd_map = depth_to_pcd_map(depth[np.newaxis, :, :, np.newaxis], intr)
    print(test_.shape, ' ',pcd_map.shape)


    intr = np.repeat(intr[np.newaxis, :, :], 4, axis=0)
    depth = np.random.rand(4, 480, 640)
    
