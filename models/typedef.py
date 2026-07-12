from typing import TypedDict,Literal
from DatasetTemplate.utils import parse_TypedDict, load_yaml

class ConfigDict(TypedDict):
    device:str = "cuda"

    # FSAM
    fsam_size:Literal['s', 'x']
    max_object_num:int = 10
    color_feature_dim = 320
    color_proj_dim = 256

    # DUAD
    ratio = 1.0
    centroid_point_num = 64
    with_centorid_head = False
    duad_feature_dim = 256
    ctc_net_input_type = "distance"

    max_2d_width = 128 # pixel
    max_3d_width = 100 # mm
    min_3d_width = 10 # mm
    max_friction = 1.2

    ctt_conf_thres =    0.6
    app_conf_thres =    0.6
    conf_filter_num =   500
    nms_filter_num =    200
    nms_thresh =        0.3
    ball_query_num =    2048

class WeightsDict(TypedDict):
    segment:str
    moco_localpoints:str
    object_encoder:str
    centroid_head:str
    grasping_head:str