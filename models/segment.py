try:
    from .fastsam_lib import FastSAM, FastSAMPrompt, FastSAMPredictor
    from .fastsam_lib.predict import Results
    from . import ConfigDict, WeightsDict
    from .utils import stack_unequal_length, batch_mask_slice, dilation_operation, erosion_operation
except ImportError:
    from fastsam_lib import FastSAM, FastSAMPrompt, FastSAMPredictor
    from fastsam_lib.predict import Results
    from __init__ import ConfigDict, WeightsDict
    from utils import stack_unequal_length, batch_mask_slice, dilation_operation, erosion_operation
import cv2
import numpy as np
import time
import matplotlib.pyplot as plt
import os
import torch
from torchvision.ops import box_iou
from ultralytics.nn.tasks import feature_visualization
from typing import Optional


from typing import Iterable, Union


# def bbox_ccl(ccl_mat:torch.Tensor):
#     """_summary_

#     Args:
#         ccl_mat (torch.Tensor): [N, N]
#     """
#     Device = ccl_mat.device
#     ccl_mat_copy = ccl_mat.clone()
    
#     # 1
#     start = time.time()
#     N = ccl_mat.size(0)
#     k = 0
#     for i in range(N):
#         swap_from   = torch.where(ccl_mat[i, k:] == 1)[0] + k
#         swap_to     = torch.arange(k, k+len(swap_from), device=Device, dtype=torch.long)
#         inc_k = len(swap_from)
#         mask1 = torch.isin(swap_from, swap_to)
#         mask2 = torch.isin(swap_to, swap_from)
#         swap_from = swap_from[~mask1]
#         swap_to = swap_to[~mask2]
#         ccl_mat[:, swap_from], ccl_mat[:, swap_to] = ccl_mat[:, swap_to].clone(), ccl_mat[:, swap_from].clone()
#         ccl_mat[swap_from, :], ccl_mat[swap_to, :] = ccl_mat[swap_to, :].clone(), ccl_mat[swap_from, :].clone()
#         # ccl_mat[:, _swap[:, (0,1)]] = ccl_mat[:, _swap[:, (1,0)]]
#         # ccl_mat[_swap[:, (0,1)], :] = ccl_mat[_swap[:, (1,0)], :]
#         k += inc_k
#     # print("1:", time.time() - start)

#     # 2
#     # start = time.time()
#     # N = ccl_mat_copy.size(0)
#     # k = 1
#     # indices = torch.arange(N)
#     # for i in range(N):
#     #     swap_from   = torch.where(ccl_mat_copy[i, k:] == 1)[0] + k
#     #     swap_to     = torch.arange(k, k+len(swap_from), device=Device, dtype=torch.long)
#     #     inc_k = len(swap_from)
#     #     mask1 = torch.isin(swap_from, swap_to)
#     #     mask2 = torch.isin(swap_to, swap_from)
#     #     swap_from = swap_from[~mask1]
#     #     swap_to = swap_to[~mask2]

#     #     ####
#     #     ccl_mat_copy_copy = ccl_mat_copy.clone()
#     #     ccl_mat_copy_copy = ccl_mat_copy_copy[indices, :]
#     #     ccl_mat_copy_copy = ccl_mat_copy_copy[:, indices]
#     #     ####

#     #     indices[swap_from], indices[swap_to] = indices[swap_to].clone(), indices[swap_from].clone()
#     #     k += inc_k
#     # ###
#     # orig_indices = torch.arange(N)
#     # ccl_mat_copy = ccl_mat_copy[indices, :]
#     # ccl_mat_copy = ccl_mat_copy[:, indices]
#     # ###
#     # print("2:", time.time() - start)

def bbox_ccl_optimized(ccl_mat: torch.Tensor):
    import scipy.sparse as sp
    import scipy.sparse.csgraph as csgraph
    """
    对输入的连通性矩阵进行连通分量划分，并按照连通分量进行排列，
    避免了逐行交换的 for 循环操作。
    
    Args:
        ccl_mat (torch.Tensor): [N, N] 的二值连通性矩阵
    
    Returns:
        permuted_mat (torch.Tensor): 根据连通分量排列后的矩阵
        n_components (int): 连通分量个数
        labels (np.ndarray): 每个节点的连通分量标签
    """
    # 将张量转换为 NumPy 数组，构造稀疏矩阵
    mat_np = ccl_mat.cpu().numpy()
    sparse_mat = sp.csr_matrix(mat_np)
    
    # 计算连通分量（无向图的弱连通性）
    n_components, labels = csgraph.connected_components(sparse_mat, directed=False, connection='weak')
    
    # 根据标签生成排列，保证同一连通分量内的节点相邻
    perm = np.argsort(labels)
    
    # 对行和列同时进行排列
    permuted_mat = ccl_mat[perm][:, perm]
    return permuted_mat, n_components, labels

def filter_masks(masks:torch.Tensor, bbox:torch.Tensor):
    # 删除连通性判断，在二阶段依赖cttmap来判断范围，而不是mask，因为即使mask有误，在有误的位置cttmap的分数是0，所以经过训练之后，还可以用过cttmap来
    masks = masks.to(torch.bool)
    H, W = masks.shape[1:]
    bbox_w = bbox[:, 2] - bbox[:, 0]
    bbox_h = bbox[:, 3] - bbox[:, 1]
    bbox_outlier = (bbox_w > W*0.85) | (bbox_h > H*0.8)

    # adjacent_border =   (bbox[:, 0] < W*0.01) | \
    #                     (bbox[:, 1] < H*0.01) | \
    #                     (bbox[:, 2] > W*0.99) | \
    #                     (bbox[:, 3] > H*0.99)
    border_mask = torch.zeros(masks.shape[1:], dtype=torch.bool, device=masks.device)
    border_mask[0, :] = True
    border_mask[-1, :] = True
    border_mask[:, 0] = True
    border_mask[:, -1] = True
    border_length = torch.sum(border_mask).item()
    border_mask = border_mask[None, ...] # [?, H, W]

    adjacent_border = (border_mask * masks).sum(dim=(1, 2)) > border_length * 0.4

    _size = masks[0].numel()
    pixel_nums = torch.sum(masks, dim=(1, 2))
    valid_indices = (pixel_nums > _size * 0.002) & (pixel_nums < _size * 0.3) & (~adjacent_border) & (~bbox_outlier)# [?, H, W]

    masks = masks[valid_indices] # [?, H, W]
    bbox = bbox[valid_indices]

    # # exclude those covered by others
    # masks_count = torch.sum(masks, dim=(1, 2)) # [?]
    # masks_union = torch.sum(masks[:, None, ...] & masks[None, ...], dim=(2, 3))   # [?, ?]
    # masks_union[torch.eye(masks_union.size(0)).to(torch.bool)] = 0
    # to_exclude = torch.any(masks_union > masks_count[:, None]*0.90, dim=-1) # [?]
    # masks = masks[~to_exclude]
    # bbox = bbox[~to_exclude]

    # bbox_expanded = bbox.clone()
    # bbox_expanded[:, 0] = torch.clamp(bbox_expanded[:, 0] - int(H*0.05), min=0)
    # bbox_expanded[:, 1] = torch.clamp(bbox_expanded[:, 1] - int(H*0.05), min=0)
    # bbox_expanded[:, 2] = torch.clamp(bbox_expanded[:, 2] + int(H*0.05), max=W)
    # bbox_expanded[:, 3] = torch.clamp(bbox_expanded[:, 3] + int(H*0.05), max=H)
    # ccl = box_iou(bbox_expanded, bbox_expanded) > 0
    # _, _, labels = bbox_ccl_optimized(ccl)
    # to_include = labels == int(np.argmax(np.unique(labels, return_counts=True)[1]))
    # masks = masks[to_include]
    # bbox = bbox[to_include]
    
    return masks, bbox
    

class yolo_detection_predict_once():
    def __init__(self, obj, wohead = False) -> None:
        self.feature_map = ()
        self.obj = obj
        self.wohead = wohead

    def __call__(self, x, profile=False, visualize=False):
        B = x.shape[0]
        y, dt = [], []  # outputs
        for idx, m in enumerate(self.obj.model):
            if self.wohead and idx > 21:
                x = ([None for _ in range(B)], None)  # no head
                break
            if m.f != -1:  # if not from previous layer
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]  # from earlier layers
            if profile:
                self.obj._profile_one_layer(m, x, dt)
            x = m(x)  # run
            y.append(x if m.i in self.obj.save else None)  # save output
            if visualize:
                feature_visualization(x, m.type, m.i, save_dir=visualize)
        self.feature_map = (y[15], y[18], y[21]) 
        return x

def yolo_postprocess(cls_:FastSAMPredictor, wohead):
    _raw_func = cls_.postprocess
    def wrapper(obj_, preds, img, orig_imgs):    
        if wohead:
            results = []
            for b in range(len(preds[0])):
                results.append(Results(orig_img=orig_imgs[b], path=None, names=None))
            return results
        else:
            return _raw_func(obj_, preds, img, orig_imgs)
    return wrapper

class MySegmentLayer(torch.nn.Module):
    # yolo 中间可能是有很多其他操作降低了效率，自己构建一个网络
    def __init__(self, config, wohead=False):
        super(MySegmentLayer, self).__init__()
        self.config:ConfigDict = config
        self.fsam_size = self.config["fsam_size"]
        self.wohead = wohead
        if self.fsam_size == "s":
            weight_path = r"base_weights\FastSAM-s.pt"
        elif self.fsam_size == "x":
            weight_path = r"base_weights\FastSAM-x.pt"
        else:
            raise ValueError("fsam_size should be 's' or 'x'.")
        if os.path.exists(weight_path):
            self.fsam = FastSAM(weight_path)
            self.get_feature_callback = yolo_detection_predict_once(self.fsam.model, wohead)
            self.fsam.model._predict_once   = self.get_feature_callback
            FastSAMPredictor.postprocess    = yolo_postprocess(FastSAMPredictor, wohead)
            # self.fsam.predictor.postprocess = yolo_postprocess(self.fsam, wohead)

            # self.config["color_feature_dim"] = self.fsam.model.model[15].cv2.conv.out_channels
            # self.proj = torch.nn.Sequential(
            #     torch.nn.Linear(self.config["color_feature_dim"], self.config["color_proj_dim"]),
            #     torch.nn.ReLU()
            # )
        else:
            raise FileNotFoundError(f"File {weight_path} not found.")
        
        self.init_done = False

    def forward(self, rgb:Union[np.ndarray, Iterable[np.ndarray]]):
        from ultralytics.yolo.utils import DEFAULT_CFG, LOGGER, SETTINGS, callbacks, colorstr, ops
        if isinstance(rgb, Iterable):
            _shape = rgb[0].shape
            assert all([x.shape == _shape for x in rgb]), "The shape of all images should be the same."
        else:
            _shape = rgb.shape
        if self.fsam is None:
            return None
        
        if isinstance(rgb, np.ndarray):
            if rgb.ndim == 2:
                rgb = [rgb]
            elif rgb.ndim == 3:
                pass
        if isinstance(rgb, list):
            rgb = [x.cpu().numpy() if isinstance(x, torch.Tensor) else x for x in rgb]

        if not self.init_done:
            everything_results = self.fsam(rgb, retina_masks=True, imgsz=max(_shape), conf=0.6, iou=0.9, verbose = False)
            self.init_done = True

        profilers = (ops.Profile(), ops.Profile(), ops.Profile())
        predictor = self.fsam.predictor
        # 调用预处理
        with profilers[0]:
            im = predictor.preprocess(rgb)
        # 调用预测
        preds = predictor.model(im, augment=predictor.args.augment, visualize=False)

        # 无需调用后处理
        # with profilers[2]:
        #     self.results = self.postprocess(preds, im, None)

        return None, list(self.get_feature_callback.feature_map)

class SegmentLayer(torch.nn.Module):
    def __init__(self, config, wohead=False):
        super(SegmentLayer, self).__init__()

        self.config:ConfigDict = config
        self.fsam_size = self.config["fsam_size"]
        self.wohead = wohead
        if self.fsam_size == "s":
            weight_path = r"base_weights\FastSAM-s.pt"
        elif self.fsam_size == "x":
            weight_path = r"base_weights\FastSAM-x.pt"
        else:
            raise ValueError("fsam_size should be 's' or 'x'.")
        if os.path.exists(weight_path):
            self.fsam = FastSAM(weight_path)
            self.get_feature_callback = yolo_detection_predict_once(self.fsam.model, wohead)
            self.fsam.model._predict_once   = self.get_feature_callback
            FastSAMPredictor.postprocess    = yolo_postprocess(FastSAMPredictor, wohead)
            # self.fsam.predictor.postprocess = yolo_postprocess(self.fsam, wohead)

            # self.config["color_feature_dim"] = self.fsam.model.model[15].cv2.conv.out_channels
            # self.proj = torch.nn.Sequential(
            #     torch.nn.Linear(self.config["color_feature_dim"], self.config["color_proj_dim"]),
            #     torch.nn.ReLU()
            # )
        else:
            raise FileNotFoundError(f"File {weight_path} not found.")
        
    @classmethod
    def filter_mask_results(cls, everything_results, primary_num=36, secondary_num=12):
        import scipy.sparse as sp
        import scipy.sparse.csgraph as csgraph

        # stack
        
        masks, masks_padding_ = stack_unequal_length([r.masks.data for r in everything_results], number=primary_num)
        boxes, boxes_padding_ = stack_unequal_length([r.boxes.data[:, :4] for r in everything_results], number=primary_num)
        B       = masks.shape[0]
        H, W    = masks.shape[-2:]
        # [B, primary_num, H, W], [B, primary_num, 4]
        valid_mask = ~masks_padding_
        
        masks = masks.to(torch.bool)
        H, W = masks.shape[-2:]
        adjacent_border =   (boxes[..., 0] < W*0.01) | \
                            (boxes[..., 1] < H*0.01) | \
                            (boxes[..., 2] > W*0.99) | \
                            (boxes[..., 3] > H*0.99) # [B, primary_num]
        
        _size = H * W
        pixel_nums = torch.sum(masks, dim=(-2, -1)) # [B, primary_num]
        valid_mask = (pixel_nums > _size * 0.002) & (~adjacent_border) # [B, primary_num]

        # masks_count = pixel_nums # [B, primary_num]
        # masks_union = torch.sum(masks[:, :, None, ...] & masks[:, None, ...], dim=(-2, -1)) # [B, primary_num, primary_num]
        # masks_union[torch.eye(primary_num).to(torch.bool)[None, ...].tile(B, 1, 1)] = 0     # [B, primary_num, primary_num]
        # to_exclude = torch.any(masks_union > masks_count[:, None]*0.90, dim=-1)             # [B, primary_num]
        # valid_mask = (~to_exclude) & valid_mask
        
        # bbox_expanded = boxes.clone()
        # bbox_expanded[..., 0] = torch.clamp(bbox_expanded[..., 0] - int(H*0.05), min=0) # [B, primary_num]
        # bbox_expanded[..., 1] = torch.clamp(bbox_expanded[..., 1] - int(H*0.05), min=0) # [B, primary_num]
        # bbox_expanded[..., 2] = torch.clamp(bbox_expanded[..., 2] + int(H*0.05), max=W) # [B, primary_num]
        # bbox_expanded[..., 3] = torch.clamp(bbox_expanded[..., 3] + int(H*0.05), max=H) # [B, primary_num]
        # ccl = box_iou(bbox_expanded, bbox_expanded) > 0 # [B, primary_num, primary_num]
        
        # ccl = ccl & valid_mask[..., None] & valid_mask[..., None, :]
        
        # ccl_numpy = ccl.cpu().numpy()
        # to_include_list = []
        # for i in range(ccl_numpy.shape[0]):
        #     sparse_mat = sp.csr_matrix(ccl_numpy[i])
        #     n_components, labels = csgraph.connected_components(sparse_mat, directed=False, connection='weak')
        #     perm = np.argsort(labels)
        #     permuted_mat = ccl_numpy[i][perm][:, perm]
        #     to_include = labels == int(np.argmax(np.unique(labels, return_counts=True)[1])) # [primary_num]
        #     to_include_list.append(to_include)
        # to_include_list = np.stack(to_include_list, axis=0) # [B, primary_num]
        
        # valid_mask = valid_mask & torch.from_numpy(to_include_list).cuda()
        
        masks, _ = batch_mask_slice(masks, valid_mask, secondary_num) # [B, 12, ...]
        boxes, _ = batch_mask_slice(boxes, valid_mask, secondary_num) # [B, 12, ...]
        
        return masks, boxes
        
    def forward(self, rgb:Union[np.ndarray, Iterable[np.ndarray]]):
        if isinstance(rgb, Iterable):
            _shape = rgb[0].shape
            assert all([x.shape == _shape for x in rgb]), "The shape of all images should be the same."
        else:
            _shape = rgb.shape
        if self.fsam is None:
            return None
        
        if isinstance(rgb, np.ndarray):
            if rgb.ndim == 2:
                rgb = [rgb]
            elif rgb.ndim == 3:
                pass
        if isinstance(rgb, list):
            rgb = [x.cpu().numpy() if isinstance(x, torch.Tensor) else x for x in rgb]

        everything_results = self.fsam(rgb, retina_masks=True, imgsz=max(_shape), conf=0.6, iou=0.9, verbose = False)
        return None, list(self.get_feature_callback.feature_map)
        mask_results = []
        box_results  = []
        for r in everything_results:
            tensor_masks = r.masks.data
            tensor_boxes = r.boxes.data[:, :4]
            masks, boxes = filter_masks(tensor_masks, tensor_boxes) # [?, H, W], [?, 4]
            if masks.shape[0] == 0:
                masks = tensor_masks
                boxes = tensor_boxes
            if self.config["return_scene_mask"]:
                masks = torch.any(masks, dim=0, keepdim=True) # [1, H, W]
                boxes_ = torch.zeros((1,4), device=masks.device) # [1, 4]
                boxes_[:, :2] = torch.min(boxes, dim=0).values[:2]
                boxes_[:, 2:] = torch.max(boxes, dim=0).values[2:]
                boxes = boxes_
            mask_results.append(masks)
            box_results.append(boxes)
        if self.config["return_scene_mask"]:
            mask_results = torch.stack(mask_results, dim=0) # [B, 1, H, W]
            box_results  = torch.stack(box_results, dim=0)  # [B, 1, 4]
        else:
            mask_results = stack_unequal_length(mask_results, self.config["max_object_num"])[0]
            box_results  = stack_unequal_length(box_results, self.config["max_object_num"])[0]

        feature_maps = self.get_feature_callback.feature_map # [[B, C, H/8, W/8], [B, C, H/16, W/16], [B, 2C, H/32, W/32]]
        # feature_maps = [torch.permute(x, (0, 2, 3, 1)) for x in feature_maps] # [B, H/8, W/8, C]
        # feature_maps = self.proj(feature_maps) # [B, H/8, W/8, C']
        return (mask_results, box_results), list(feature_maps)

if __name__ == "__main__":
    from DatasetTemplate.utils import load_yaml
    import cv2

    cfg = load_yaml(r"cfg\config.yaml")
    cfg["fsam_size"] = "x"
    sl = SegmentLayer(cfg, wohead=False)

    rgb = cv2.imread(r"G:\datasets\GraspNet1billion\scenes\scene_0101\kinect\rgb\0000.png", cv2.IMREAD_COLOR)
    rgb = [cv2.imread(r"G:\datasets\GraspNet1billion\scenes\scene_0101\kinect\rgb\{}.png".format(str(x).rjust(4, '0')), cv2.IMREAD_COLOR) for x in range(8)]
    # rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)

    for i in range(10):
        start = time.time()
        sl(rgb)
        # print("Time:", time.time() - start)

    # print(mask_results.shape)
    # print([x.shape for x in feature_maps])