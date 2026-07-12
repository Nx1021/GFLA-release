# GraspNetAPI example for evaluate grasps for a scene.
# change the graspnet_root path
import numpy as np
from graspnetAPI import GraspNetEval, GraspGroup
from graspnetAPI.graspnet_eval import get_config, create_table_points, voxel_sample_points, get_scene_name, transform_points, eval_grasp
import open3d as o3d
import os
from typing import Optional, Literal
from tqdm import tqdm
from multiprocessing import Pool, Process, Manager
from LauncherTemplate import wait_until, load_yaml
from models.utils import visualize_points_by_sphere, visualize_points
from models.CSSA import _Base_GPCDataset, init_gpc_dataset, _Base_BOP, \
    GPCDataset_Grasp1B, GPCDataset_Tless, GPCDataset_HB, GPCDataset_YCB, GPCDataset_LMO
import gc
TEST_NUM = 256

def listener(queue, scene_ids):
    # 初始化进度条
    progress_bars = {
        sceneId: tqdm(total=TEST_NUM, desc=f"Scene {sceneId}", position=i, leave=True)
        for i, sceneId in enumerate(scene_ids)
    }
    while True:
        task_info = queue.get()
        if task_info == "DONE":
            break
        sceneId, progress = task_info
        if sceneId in progress_bars:
            if progress == 1:
                progress_bars[sceneId].update(progress)
            elif isinstance(progress, dict):
                progress_bars[sceneId].set_postfix(progress)
    
    for pb in progress_bars.values():
        pb.close()


# class MyGraspNetEval(GraspNetEval):
#     def eval_scene(self, sceneId, dump_folder, TOP_K=50, return_list=False, vis=False, max_width=0.1, queue=None):
#         '''
#         与原 `eval_scene` 相同，但增加 `queue` 参数以支持进度更新
#         '''
#         def put(value):
#             if queue is not None:
#                 queue.put(value)
#             else:
#                 pass

#         def visualize(grasp_list, score_list, collision_mask_list, model_sampled_list, pose_list, table):
#             model_list = []
#             for pcd, pose in zip(model_sampled_list, pose_list):
#                 pcd = transform_points(pcd, pose)
#                 model_list.append(pcd)
#             model_list = np.concatenate(model_list)

#             grasp_list = np.concatenate(grasp_list)
#             score_list = np.concatenate(score_list)
#             collision_mask_list = np.concatenate(collision_mask_list)

#             grasp_geos = [  ]

#             for g, s, c in zip(grasp_list, score_list, collision_mask_list):
#                 grasp = GraspGroup(np.array([g]))
#                 grasp_geo = grasp.to_open3d_geometry_list()[0]
#                 if c:
#                     grasp_geo.paint_uniform_color(np.array([1, 0, 0]))
#                 else:
#                     grasp_geo.paint_uniform_color(np.array([0, 1, 0])*s)
#                 grasp_geos.append(grasp_geo)

#             model_geos = visualize_points(model_list, return_geometry=True)
#             table_geos = visualize_points(table, return_geometry=True)
#             o3d.visualization.draw_geometries([*model_geos, *grasp_geos, *table_geos])

#         config = get_config()
#         table = create_table_points(1.0, 1.0, 0.05, dx=-0.5, dy=-0.5, dz=-0.05, grid_size=0.008)
#         list_coe_of_friction = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2]
#         model_list, dexmodel_list, _ = self.get_scene_models(sceneId, ann_id=0)
#         model_sampled_list = [voxel_sample_points(model, 0.008) for model in model_list]

#         scene_accuracy = []
#         grasp_list_list = []
#         score_list_list = []
#         collision_list_list = []

#         for annId in tqdm(range(TEST_NUM), desc=f"Scene {sceneId}"):
#             # time.sleep(0.01)  # 模拟处理时间
#             # continue
#             grasp_group = GraspGroup().from_npy(self.get_dump_path(dump_folder, sceneId, annId))
#             if grasp_group.grasp_group_array.shape[0] == 0:
#                 grasp_group.grasp_group_array = np.zeros((1, 17))
#             ###
#             # from models.contact_grasp import ContactGrasp
#             # grasp_group.widths -= ContactGrasp._WIDTH_REDUNDANT / 2
#             ###
#             _, pose_list, camera_pose, align_mat = self.get_model_poses(sceneId, annId)
#             table_trans = transform_points(table, np.linalg.inv(np.matmul(align_mat, camera_pose)))

#             gg_array = grasp_group.grasp_group_array
#             min_width_mask = (gg_array[:, 1] < 0)
#             max_width_mask = (gg_array[:, 1] > max_width)
#             gg_array[min_width_mask, 1] = 0
#             gg_array[max_width_mask, 1] = max_width
#             grasp_group.grasp_group_array = gg_array

#             grasp_list, score_list, collision_mask_list = eval_grasp(
#                 grasp_group, model_sampled_list, dexmodel_list, pose_list, config,
#                 table=table_trans, voxel_size=0.008, TOP_K=TOP_K
#             )

#             # visualize(grasp_list, score_list, collision_mask_list, model_sampled_list, pose_list, table_trans)

#             grasp_list = [x for x in grasp_list if len(x) != 0]
#             score_list = [x for x in score_list if len(x) != 0]
#             collision_mask_list = [x for x in collision_mask_list if len(x) != 0]

#             if len(grasp_list) == 0:
#                 grasp_accuracy = np.zeros((TOP_K, len(list_coe_of_friction)))
#                 scene_accuracy.append(grasp_accuracy)
#                 put((sceneId, 1))  # 更新进度
#                 continue

#             grasp_list, score_list, collision_mask_list = (
#                 np.concatenate(grasp_list),
#                 np.concatenate(score_list),
#                 np.concatenate(collision_mask_list),
#             )

#             grasp_confidence = grasp_list[:, 0]
#             indices = np.argsort(-grasp_confidence)
#             grasp_list, score_list, collision_mask_list = grasp_list[indices], score_list[indices], collision_mask_list[indices]

#             grasp_list_list.append(grasp_list)
#             score_list_list.append(score_list)
#             collision_list_list.append(collision_mask_list)

#             grasp_accuracy = np.zeros((TOP_K, len(list_coe_of_friction)))
#             for fric_idx, fric in enumerate(list_coe_of_friction):
#                 for k in range(0, TOP_K):
#                     if k + 1 > len(score_list):
#                         grasp_accuracy[k, fric_idx] = np.sum(((score_list <= fric) & (score_list > 0)).astype(int)) / (k + 1)
#                     else:
#                         grasp_accuracy[k, fric_idx] = np.sum(((score_list[0:k + 1] <= fric) & (score_list[0:k + 1] > 0)).astype(int)) / (k + 1)

#             scene_accuracy.append(grasp_accuracy)
#             put((sceneId, 1))  # 更新进度

#         model_list.clear()
#         dexmodel_list.clear()
#         model_sampled_list.clear()

#         del table
#         del model_list
#         del dexmodel_list
#         del model_sampled_list
#         gc.collect()

#         if not return_list:
#             np_acc = np.array(scene_accuracy)
#             put((sceneId, {"acc": "{:.3f}".format(np.mean(np_acc))}))  # 更新进度
#             return scene_accuracy
#         else:
#             return scene_accuracy, grasp_list_list, score_list_list, collision_list_list

#     def get_dump_path(self, dump_folder, sceneId, annId):
#         return os.path.join(dump_folder, get_scene_name(sceneId), self.camera, '%04d.npy' % annId)

#     def eval_custom(self, dump_folder, scene_ids, proc = 2):
#         '''
#         **Input:**

#         - dump_folder: string of the folder that saves the npy files.

#         - proc: int of the number of processes to use to evaluate.

#         **Output:**

#         - res: numpy array of the detailed accuracy.

#         - ap: float of the AP for seen split.
#         '''
#         res = np.array(self.parallel_eval_scenes(scene_ids = scene_ids, dump_folder = dump_folder, proc = proc))
#         ap = np.mean(res)
#         print('\nEvaluation Result:\n----------\n{}, AP Seen={}'.format(self.camera, ap))
#         return res, ap

#     def parallel_eval_scenes(self, scene_ids, dump_folder, proc=2):
#         '''
#         修改为支持多进度条显示
#         '''
#         with Manager() as manager:
#             queue = manager.Queue()
#             pool = Pool(processes=proc)

#             # 启动更新进度条的进程
#             listener_process = Process(target=listener, args=(queue, scene_ids))
#             listener_process.start()

#             # 提交任务到进程池
#             results = [
#                 pool.apply_async(self.eval_scene, (sceneId, dump_folder), {"queue": queue})
#                 for sceneId in scene_ids
#             ]

#             # 等待所有任务完成
#             for result in results:
#                 result.wait()

#             # 通知监听器进程结束
#             queue.put("DONE")
#             listener_process.join()

#             # 清理进度条
#             # for pb in progress_bars.values():
#             #     pb.close()

#             pool.close()
#             pool.join()

#             # 获取结果
#             return [result.get() for result in results]


class MyGraspNetEval(GraspNetEval):
    def __init__(self, dataset:GPCDataset_Grasp1B):
        super().__init__(dataset.root, dataset.camera, "test")
        assert isinstance(dataset, GPCDataset_Grasp1B), "dataset must be an instance of GPCDataset_Grasp1B"
        self.dataset:GPCDataset_Grasp1B = dataset

    def eval_scene(self, sceneId, dump_folder, TOP_K=50, return_list=False, vis=False, max_width=0.1, queue=None, waiting = False):
        '''
        与原 `eval_scene` 相同，但增加 `queue` 参数以支持进度更新
        '''
        def put(value):
            if queue is not None:
                queue.put(value)
            else:
                pass

        def visualize(grasp_list, score_list, collision_mask_list, model_sampled_list, pose_list, table):
            model_list = []
            for pcd, pose in zip(model_sampled_list, pose_list):
                pcd = transform_points(pcd, pose)
                model_list.append(pcd)
            model_list = np.concatenate(model_list)

            grasp_list = np.concatenate(grasp_list)
            score_list = np.concatenate(score_list)
            collision_mask_list = np.concatenate(collision_mask_list)

            grasp_geos = [  ]

            for g, s, c in zip(grasp_list, score_list, collision_mask_list):
                grasp = GraspGroup(np.array([g]))
                grasp_geo = grasp.to_open3d_geometry_list()[0]
                if c:
                    grasp_geo.paint_uniform_color(np.array([1, 0, 0]))
                else:
                    grasp_geo.paint_uniform_color(np.array([0, 1, 0])*s)
                grasp_geos.append(grasp_geo)

            model_geos = visualize_points(model_list, return_geometry=True)
            table_geos = visualize_points(table, return_geometry=True)
            o3d.visualization.draw_geometries([*model_geos, *grasp_geos, *table_geos])

        config = get_config()
        table = create_table_points(1.0, 1.0, 0.05, dx=-0.5, dy=-0.5, dz=-0.05, grid_size=0.008)
        list_coe_of_friction = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2]
        # model_list, dexmodel_list, _ = self.get_scene_models(sceneId, 0)
        # model_sampled_list = [voxel_sample_points(model, 0.008) for model in model_list]
        model_list      = []
        dexmodel_list   = []
        model_sampled_list = []
        has_results = False

        scene_accuracy = []
        grasp_list_list = []
        score_list_list = []
        collision_list_list = []

        for annId in tqdm(range(self.get_annId_num(sceneId)), desc=f"Scene {sceneId}"):
            # time.sleep(0.01)  # 模拟处理时间
            # continue
            if not os.path.exists(result_path := self.get_dump_path(dump_folder, sceneId, annId)):
                if len(model_list) > 0 and waiting:
                    while (not os.path.exists(result_path := self.get_dump_path(dump_folder, sceneId, annId))):
                        time.sleep(1)
                        continue
                else:
                    continue  # 如果没有结果文件，则跳过
            else:
                if len(model_list) == 0:
                    # 惰性加载
                    model_list, dexmodel_list, _ = self.get_scene_models(sceneId, 0)
                    model_sampled_list = [voxel_sample_points(model, 0.008) for model in model_list]
                    has_results = True
            grasp_group = GraspGroup().from_npy(result_path)
            if grasp_group.grasp_group_array.shape[0] == 0:
                grasp_group.grasp_group_array = np.zeros((1, 17))
            ###
            # from models.contact_grasp import ContactGrasp
            # grasp_group.widths -= ContactGrasp._WIDTH_REDUNDANT / 2
            ###
            _, pose_list, camera_pose, align_mat = self.get_model_poses(sceneId, annId)
            table_trans = transform_points(table, np.linalg.inv(np.matmul(align_mat, camera_pose)))

            gg_array = grasp_group.grasp_group_array
            min_width_mask = (gg_array[:, 1] < 0)
            max_width_mask = (gg_array[:, 1] > max_width)
            gg_array[min_width_mask, 1] = 0
            gg_array[max_width_mask, 1] = max_width
            grasp_group.grasp_group_array = gg_array

            grasp_list, score_list, collision_mask_list = eval_grasp(
                grasp_group, model_sampled_list, dexmodel_list, pose_list, config,
                table=table_trans, voxel_size=0.008, TOP_K=TOP_K
            )

            # visualize(grasp_list, score_list, collision_mask_list, model_sampled_list, pose_list, table_trans)

            grasp_list = [x for x in grasp_list if len(x) != 0]
            score_list = [x for x in score_list if len(x) != 0]
            collision_mask_list = [x for x in collision_mask_list if len(x) != 0]

            if len(grasp_list) == 0:
                grasp_accuracy = np.zeros((TOP_K, len(list_coe_of_friction)))
                scene_accuracy.append(grasp_accuracy)
                put((sceneId, 1))  # 更新进度
                continue

            grasp_list, score_list, collision_mask_list = (
                np.concatenate(grasp_list),
                np.concatenate(score_list),
                np.concatenate(collision_mask_list),
            )

            grasp_confidence = grasp_list[:, 0]
            indices = np.argsort(-grasp_confidence)
            grasp_list, score_list, collision_mask_list = grasp_list[indices], score_list[indices], collision_mask_list[indices]

            grasp_list_list.append(grasp_list)
            score_list_list.append(score_list)
            collision_list_list.append(collision_mask_list)

            grasp_accuracy = np.zeros((TOP_K, len(list_coe_of_friction)))
            for fric_idx, fric in enumerate(list_coe_of_friction):
                for k in range(0, TOP_K):
                    if k + 1 > len(score_list):
                        grasp_accuracy[k, fric_idx] = np.sum(((score_list <= fric) & (score_list > 0)).astype(int)) / (k + 1)
                    else:
                        grasp_accuracy[k, fric_idx] = np.sum(((score_list[0:k + 1] <= fric) & (score_list[0:k + 1] > 0)).astype(int)) / (k + 1)

            scene_accuracy.append(grasp_accuracy)
            put((sceneId, 1))  # 更新进度

        if has_results:
            model_list.clear()
            dexmodel_list.clear()
            model_sampled_list.clear()

            del table
            del model_list
            del dexmodel_list
            del model_sampled_list
            gc.collect()

        if not return_list:
            np_acc = np.array(scene_accuracy)
            put((sceneId, {"acc": "{:.3f}".format(np.mean(np_acc))}))  # 更新进度
            return scene_accuracy
        else:
            return scene_accuracy, grasp_list_list, score_list_list, collision_list_list

    def get_annId_num(self, sceneId):
        return 256

    def get_dump_path(self, dump_folder, sceneId, annId):
        return self.dataset.get_save_path(dump_folder, (sceneId, self.dataset.camera, annId))

    def eval_custom(self, dump_folder, scene_ids, proc = 2):
        '''
        **Input:**

        - dump_folder: string of the folder that saves the npy files.

        - proc: int of the number of processes to use to evaluate.

        **Output:**

        - res: numpy array of the detailed accuracy.

        - ap: float of the AP for seen split.
        '''
        res = np.array(self.parallel_eval_scenes(scene_ids = scene_ids, dump_folder = dump_folder, proc = proc))
        ap = np.mean(res)
        print('\nEvaluation Result:\n----------\n{}, AP Seen={}'.format(self.camera, ap))
        return res, ap

    def parallel_eval_scenes(self, scene_ids, dump_folder, proc=2):
        '''
        修改为支持多进度条显示
        '''
        with Manager() as manager:
            queue = manager.Queue()
            pool = Pool(processes=proc)

            # 启动更新进度条的进程
            listener_process = Process(target=listener, args=(queue, scene_ids))
            listener_process.start()

            # 提交任务到进程池
            results = [
                pool.apply_async(self.eval_scene, (sceneId, dump_folder), {"queue": queue})
                for sceneId in scene_ids
            ]

            # 等待所有任务完成
            for result in results:
                result.wait()

            # 通知监听器进程结束
            queue.put("DONE")
            listener_process.join()

            # 清理进度条
            # for pb in progress_bars.values():
            #     pb.close()

            pool.close()
            pool.join()

            # 获取结果
            return [result.get() for result in results]




class UnseenDatasetEval(MyGraspNetEval):
    def __init__(self, dataset:_Base_BOP):
        # super(MyGraspNetEval, self).__init__(dataset.root, "kinect")
        assert isinstance(dataset, _Base_BOP), "dataset must be an instance of _Base_BOP"
        self.dataset:_Base_BOP = dataset
    
    def get_annId_num(self, sceneId):
        return self.dataset._annId_num_list[sceneId]

    def get_dump_path(self, dump_folder, sceneId, annId):
        # idx = self.dataset._annId_num_cum[sceneId - 1] + annId if sceneId > 0 else annId
        # return self.dataset.get_save_path(dump_folder, idx)
        return self.dataset.get_save_path(dump_folder, (sceneId, annId))

    def get_scene_models(self, sceneId, annId):
        from graspnetAPI.utils.eval_utils import ObjFile, SdfFile, GraspableObject3D
        import torch
        import pickle as pkl

        # of = ObjFile('{}.obj'.format(data_path))
        # sf = SdfFile('{}.sdf'.format(data_path))
        # mesh = of.read()
        # sdf = sf.read()
        # obj = GraspableObject3D(sdf, mesh)
        # return obj
        mesh_list, obj_ids = self.dataset._load_objs(sceneId, annId, in_Cam=False, in_Table=False, return_obj_ids=True, load_mesh=True)
        model_list    = [np.asarray(mesh.vertices, dtype=np.float32) for mesh in mesh_list]

        # load dexmodel
        dexmodel_list = []
        for i, obj_i in tqdm(enumerate(obj_ids), desc="Loading models", leave=False):
            pkl_path = os.path.join(self.dataset.models_dir, "obj_{}.pkl".format(str(obj_i).zfill(self.dataset._OBJID_ZFILL)))
            if os.path.exists(pkl_path):
                with open(pkl_path, 'rb') as f:
                    pkl_data = pkl.load(f)
                sdf = pkl_data["sdf"]
                mesh = pkl_data["mesh"]
            else:
                obj_i = int(obj_i)
                obj_path = os.path.join(self.dataset.models_dir, "obj_{}.obj".format(str(obj_i).zfill(self.dataset._OBJID_ZFILL)))
                if not os.path.exists(obj_path):
                    o3d.io.write_triangle_mesh(obj_path, mesh_list[i], write_ascii=True, compressed=False)
                of = ObjFile(obj_path)
                mesh = of.read()

                sdf_path = os.path.join(self.dataset.models_dir, "obj_{}.sdf".format(str(obj_i).zfill(self.dataset._OBJID_ZFILL)))
                if not os.path.exists(sdf_path):
                    _Base_GPCDataset._generate_sdf_file(torch.tensor(np.asarray(mesh_list[i].vertices),
                                                            dtype=torch.float32, device="cuda"),
                                                        torch.tensor(np.asarray(mesh_list[i].vertex_normals),
                                                            dtype=torch.float32, device="cuda"),
                                                        sdf_path)
                sf = SdfFile(sdf_path)
                sdf = sf.read()
                with open(pkl_path, 'wb') as f:
                    pkl.dump({"sdf": sdf, "mesh": mesh}, f)

            dexmodel = GraspableObject3D(sdf, mesh)
            dexmodel_list.append(dexmodel)

        return model_list, dexmodel_list, obj_ids

    def get_model_poses(self, sceneId, annId):
        import torch
        # return tuple[Mesh]
        gt = self.dataset._gt_list[sceneId][annId + self.dataset._ANN_START]
        obj_ids = [x["obj_id"] for x in gt]

        pose_list = []
        
        for i, oi in enumerate(obj_ids):
            T_O_in_Cn   = self.dataset._load_T_O_in_Cn(sceneId, annId, i)   # [4, 4]
            pose_list.append(T_O_in_Cn)

        align_mat   = T_C0_in_T = self.dataset.load_T_Cn_in_T(sceneId, 0) # [4, 4] # align_mat
        T_Cn_in_T   = self.dataset.load_T_Cn_in_T(sceneId, annId)       # [4, 4]
        camera_pose = T_Cn_in_C0  = np.matmul(np.linalg.inv(T_C0_in_T), T_Cn_in_T)                # [4, 4]
        
        return obj_ids, pose_list, camera_pose, align_mat

def my_eval_grasp(graspnet_root, dump_folder, camera):
    ge_k = MyGraspNetEval(root = graspnet_root, camera = camera, split = 'test')
    res, ap = ge_k.eval_seen(dump_folder, proc = 4)
    print('mean accuracy:{}'.format(np.mean(res)))
    print('mean ap:{}'.format(np.mean(ap)))

# def my_eval_scene(graspnet_root, dump_folder, sceneId_list:list[int], camera, TOP_K=50):
#     save_path = os.path.join(dump_folder, "eval_result")
#     os.makedirs(save_path, exist_ok=True)
#     res_list  = []
#     ge_k = MyGraspNetEval(root = graspnet_root, camera = camera, split = 'test')
#     for sceneId in sceneId_list:
#         if os.path.exists(os.path.join(save_path, f"scene_{str(sceneId).zfill(4)}.npy")):
#             continue
#         try:
#             res = ge_k.eval_scene(sceneId = sceneId, dump_folder = dump_folder, TOP_K=TOP_K)
#             res = np.array(res)

#             np.save(os.path.join(save_path, f"scene_{str(sceneId).zfill(4)}.npy"), res)
#             res_list.append(res)
#         except Exception as e:
#             print(f"Error processing scene {sceneId}: {e}")
#             continue
    
#     res_list = np.stack(res_list)

#     return res_list

# def my_eval_unseen_scene(dataset:_Base_BOP, dump_folder, sceneId_list:list[int], TOP_K=50):
#     save_path = os.path.join(dump_folder, "eval_result", dataset.__class__.__name__)
#     os.makedirs(save_path, exist_ok=True)
#     res_list  = []
#     ge_k = UnseenDatasetEval(dataset)
#     for sceneId in sceneId_list:
#         res_path = os.path.join(save_path, f"{str(sceneId).zfill(ge_k.dataset._SCENEID_ZFILL)}.npy")
#         if (os.path.exists(res_path)):
#             res = np.load(res_path)
#             res_list.append(res)
#         try:
#             res = ge_k.eval_scene(sceneId = sceneId, dump_folder = dump_folder, TOP_K=TOP_K)
#             res = np.array(res)

#             np.save(res_path, res)
#             res_list.append(res)
#         except Exception as e:
#             print(f"Error processing scene {sceneId}: {e}")
#             continue
    
#     res_list = np.concatenate(res_list)

#     res_array = res_list[:,:TOP_K, :]
#     acc = np.mean(res_array)
#     acc_ = np.mean(res_array, (0,1))
#     acc_04 = acc_[1]
#     acc_08 = acc_[3]
#     print(dataset.__class__.__name__, ": ", "acc: ", acc, "acc_08:", acc_08, "acc_04: ", acc_04) 


#     return res_list

def my_eval_scene(dump_folder, dataset_list:list[_Base_GPCDataset], TOP_K=50, polling = False):
    evaler_list     = []
    save_path_list  = []

    for dataset in dataset_list:
        save_path = os.path.join(dump_folder, "eval_result", dataset.__class__.__name__)
        res_list  = []
        if isinstance(dataset, _Base_BOP):
            evaler = UnseenDatasetEval(dataset)
        elif isinstance(dataset, GPCDataset_Grasp1B):
            evaler = MyGraspNetEval(dataset)
            save_path = os.path.join(save_path, dataset.camera)
        os.makedirs(save_path, exist_ok=True)

        evaler_list.append(evaler)
        save_path_list.append(save_path)

    dataset_i = 0
    while dataset_i < len(dataset_list):
        dataset   = dataset_list[dataset_i]
        save_path = save_path_list[dataset_i]
        evaler:MyGraspNetEval|UnseenDatasetEval    = evaler_list[dataset_i]

        sceneId_list = dataset._get_scene_list()
        for sceneId in sceneId_list:
            res_path = os.path.join(save_path, f"{str(sceneId).zfill(6)}.npy")
            if (os.path.exists(res_path)):
                if not polling:
                    res = np.load(res_path).astype(np.float64)
                    res_list.append(res)
                continue

            lock_file_path = os.path.join(save_path, f"{str(sceneId).zfill(6)}.lock")
            if os.path.exists(lock_file_path):
                continue

            with open(lock_file_path, 'w') as f:
                f.write("locked")

            try:
                res = evaler.eval_scene(sceneId = sceneId, dump_folder = dump_folder, TOP_K=TOP_K, waiting=polling)
                res = np.array(res)

                if res.ndim == 3 and res.shape[1] == TOP_K:
                    np.save(res_path, res)
                    res_list.append(res)
                # time.sleep(0.01) # 模拟处理时间
                # np.save(res_path, np.zeros((256, TOP_K, 6)))  # 模拟结果
            except Exception as e:
                # print(f"Error processing scene {sceneId}: {e}")
                raise e
                continue
            finally:
                if os.path.exists(lock_file_path):
                    os.remove(lock_file_path)

        dataset_i += 1
        if not polling:
            res_list = np.concatenate(res_list)

            if len(res_list) > 0:
                res_array = res_list[:,:TOP_K, :]
                acc = np.mean(res_array)
                acc_ = np.mean(res_array, (0,1))
                acc_04 = acc_[1]
                acc_08 = acc_[3]
                print(dataset.__class__.__name__, ": ", "acc: ", acc, "acc_08:", acc_08, "acc_04: ", acc_04) 
        else:
            if (dataset_i == len(dataset_list)):
                dataset_i = 0
                print("waiting for result")
                time.sleep(1.0 + float(np.random.random()))

    return res_list

# 发现效率低的原因是对每个摩擦系数都计算了一次接触点位置，预期效率提升6倍
import graspnetAPI.utils.eval_utils 
from graspnetAPI.utils.dexnet.grasping.quality import PointGraspMetrics3D
from graspnetAPI.utils.dexnet.grasping.grasp import PointGrasp
from graspnetAPI.utils.dexnet.grasping.graspable_object import GraspableObject3D
from graspnetAPI.utils.dexnet.grasping.grasp_quality_config import GraspQualityConfig


def My_grasp_quality(grasp, obj, params_list, contacts=None, vis=False):
        """
        Computes the quality of a two-finger point grasps on a given object using a quasi-static model.

        Parameters
        ----------
        grasp : :obj:`ParallelJawPtGrasp3D`
            grasp to evaluate
        obj : :obj:`GraspableObject3D`
            object to evaluate quality on
        params : :obj:`GraspQualityConfig`
            parameters of grasp quality function
        """
        start = time.time()
        if not isinstance(grasp, PointGrasp):
            raise ValueError('Must provide a point grasp object')
        if not isinstance(obj, GraspableObject3D):
            raise ValueError('Must provide a 3D graspable object')
        if any([not isinstance(params, GraspQualityConfig) for params in params_list]):
            raise ValueError('Must provide GraspQualityConfig')

        # read in params
        method = params_list[0].quality_method
        # friction_coef = params.friction_coef
        num_cone_faces = params_list[0].num_cone_faces
        soft_fingers = params_list[0].soft_fingers
        check_approach = params_list[0].check_approach
        if not hasattr(PointGraspMetrics3D, method):
            raise ValueError('Illegal point grasp metric %s specified' % (method))

        # get point grasp contacts
        contacts_start = time.time()
        if contacts is None:
            contacts_found, contacts = grasp.close_fingers(obj, check_approach=check_approach, vis=vis)
            if not contacts_found:
                return [0 for params in params_list]

        if method == 'force_closure':
            # Use fast force closure test (Nguyen 1988) if possible.
            if len(contacts) == 2:
                c1, c2 = contacts
                return [PointGraspMetrics3D.force_closure(c1, c2, params.friction_coef) for params in params_list]

            # Default to QP force closure test.
            method = 'force_closure_qp'
        else:
            raise NotImplementedError
        # # add the forces, torques, etc at each contact point
        # forces_start = time.time()
        # num_contacts = len(contacts)
        # forces = np.zeros([3, 0])
        # torques = np.zeros([3, 0])
        # normals = np.zeros([3, 0])
        # for i in range(num_contacts):
        #     contact = contacts[i]
        #     if vis:
        #         if i == 0:
        #             contact.plot_friction_cone(color='y')
        #         else:
        #             contact.plot_friction_cone(color='c')

        #     # get contact forces
        #     force_success, contact_forces, contact_outward_normal = contact.friction_cone(num_cone_faces, friction_coef)

        #     if not force_success:
        #         print('Force computation failed')
        #         logging.debug('Force computation failed')
        #         if params.all_contacts_required:
        #             return 0

        #     # get contact torques
        #     torque_success, contact_torques = contact.torques(contact_forces)
        #     if not torque_success:
        #         print('Torque computation failed')
        #         logging.debug('Torque computation failed')
        #         if params.all_contacts_required:
        #             return 0

        #     # get the magnitude of the normal force that the contacts could apply
        #     n = contact.normal_force_magnitude()

        #     forces = np.c_[forces, n * contact_forces]
        #     torques = np.c_[torques, n * contact_torques]
        #     normals = np.c_[normals, n * -contact_outward_normal]  # store inward pointing normals

        # if normals.shape[1] == 0:
        #     logging.debug('No normals')
        #     print('No normals')
        #     return 0

        # # normalize torques
        # if 'torque_scaling' not in list(params.keys()):
        #     torque_scaling = 1.0
        #     if method == 'ferrari_canny_L1':
        #         mn, mx = obj.mesh.bounding_box()
        #         torque_scaling = 1.0 / np.median(mx)
        #         print("torque scaling", torque_scaling)
        #     params.torque_scaling = torque_scaling

        # if vis:
        #     ax = plt.gca()
        #     ax.set_xlim3d(0, obj.sdf.dims_[0])
        #     ax.set_ylim3d(0, obj.sdf.dims_[1])
        #     ax.set_zlim3d(0, obj.sdf.dims_[2])
        #     plt.show()

        # # evaluate the desired quality metric
        # quality_start = time.time()
        # Q_func = getattr(PointGraspMetrics3D, method)
        # quality = Q_func(forces, torques, normals,
        #                  soft_fingers=soft_fingers,
        #                  params=params)

        # end = time.time()
        # logging.debug('Contacts took %.3f sec' % (forces_start - contacts_start))
        # logging.debug('Forces took %.3f sec' % (quality_start - forces_start))
        # logging.debug('Quality eval took %.3f sec' % (end - quality_start))
        # logging.debug('Everything took %.3f sec' % (end - start))

        # return quality

def My_get_grasp_score(grasp, obj, fc_list, force_closure_quality_config):
    force_closure_quality_config_list = [force_closure_quality_config[round(x, 2)] for x in fc_list]

    is_force_closure_list = My_grasp_quality(grasp, obj, force_closure_quality_config_list)
    
    tmp = False
    quality = -1
    for ind_, is_force_closure in enumerate(is_force_closure_list):
        if tmp and not is_force_closure: 
            # 上一个是，这个不是
            quality = round(fc_list[ind_ - 1], 2)
            break
        elif is_force_closure and ind_ == len(is_force_closure_list)-1:
            # 这个是，且已经到末尾
            quality = fc_list[-1]
            break
        elif ind_ == 0 and not is_force_closure:
            # 首个最大的摩擦系数不是，说明后面的都不会是了
            break
        tmp = is_force_closure
    return quality

    tmp, is_force_closure = False, False
    quality = -1
    for ind_, value_fc in enumerate(fc_list):
        value_fc = round(value_fc, 2)
        tmp = is_force_closure
        is_force_closure = My_grasp_quality(grasp, obj, force_closure_quality_config[value_fc])
        if tmp and not is_force_closure: 
            # 上一个是，这个不是
            quality = round(fc_list[ind_ - 1], 2)
            break
        elif is_force_closure and value_fc == fc_list[-1]:
            # 这个是，且已经到末尾
            quality = value_fc
            break
        elif value_fc == fc_list[0] and not is_force_closure:
            # 首个最大的摩擦系数不是，说明后面的都不会是了
            break
    return quality

graspnetAPI.utils.eval_utils.get_grasp_score = My_get_grasp_score

# 0.005: GPCDataset_YCB :  acc:  0.22754541748358395 acc_08: 0.28636739081850826 acc_04:  0.17467815568900152
# 0.01 : GPCDataset_YCB :  acc:  0.23637422480237613 acc_08: 0.29623291701458443 acc_04:  0.1809444346444538
# GPCDataset_YCB :  acc:  0.2643143663087144 acc_08: 0.3274793695290475 acc_04:  0.20411358230616994
# 0.015: GPCDataset_YCB :  acc:  0.23962742924365762 acc_08: 0.3005455187301618 acc_04:  0.18477347657044105
import argparse
import time


def _normalize_dump_folder(dump_folder: str) -> str:
    dump_folder = os.path.abspath(dump_folder)
    if os.path.basename(dump_folder) == "GPCDataset_Grasp1B":
        return os.path.dirname(dump_folder)
    return dump_folder
def _build_eval_datasets(args):
    train_cfg = load_yaml(args.trainer_config)
    if args.dataset == "all":
        dataset_names = ["Grasp1B_kinect_val", "Grasp1B_realsense_val", "HB", "YCB", "Tless", "LMO"]
    elif args.dataset == "grasp1b":
        dataset_names = [f"Grasp1B_{args.camera}_val"]
    elif args.dataset == "hb-ycb":
        dataset_names = ["HB", "YCB"]
    else:
        dataset_names = [args.dataset.upper()]

    datasets = init_gpc_dataset(train_cfg, True, *dataset_names).datasets
    if args.dataset == "grasp1b":
        grasp1b_dataset = datasets[0]
        grasp1b_dataset.cfd_dataset.sceneIds = list(range(args.scene_start, args.scene_end))
    return datasets


def main():
    parser = argparse.ArgumentParser(description="Run grasp accuracy evaluation from predicted .npy results.")
    parser.add_argument("--dump-folder", "--dump_folder", dest="dump_folder", type=str, required=True,
                        help="Path to the predictor results folder, e.g. logs/test_outputs/kinect_best/results")
    parser.add_argument("--trainer-config", default="cfg/trainer_config.yaml")
    parser.add_argument("--dataset", choices=("grasp1b", "ycb", "hb", "lmo", "tless", "hb-ycb", "all"), default="grasp1b")
    parser.add_argument("--camera", choices=("kinect", "realsense"), default="kinect")
    parser.add_argument("--scene-start", type=int, default=100)
    parser.add_argument("--scene-end", type=int, default=190)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--polling", action="store_true", help="Wait for missing prediction files instead of skipping them.")
    args = parser.parse_args()

    dataset_list = _build_eval_datasets(args)
    my_eval_scene(args.dump_folder, dataset_list, TOP_K=args.top_k, polling=args.polling)


if __name__ == "__main__":
    main()

# if __name__ == "__main__":
#     from models.CSSA import GPCDataset_YCB

#     dataset_list = init_gpc_dataset(load_yaml(r"cfg\trainer_config.yaml"), True,  "Grasp1B_realsense_val").datasets

#     my_eval_scene(r"E:\Shared\code\LPG\logs\CFG_Predictor_logs\TEST0805\results", dataset_list, polling = True)



#     ###################################################################
#     lb = 0
#     rb = 15
#     dump_folder = r'E:\Shared\code\LPG\logs\CFG_Predictor_logs\kinetic20250527' # pred scene 100 测试
#     graspnet_root = r'G:\datasets\GraspNet1billion' # ROOT PATH FOR GRASPNET
#     # dump_folder = r'logs\CFG_Predictor_GTTEST_logs\20250321210737Windows\results' # ROOT PATH FOR DUMP
#     # dump_folder = r'logs\CFG_Predictor_GTTEST_logs\20250322175008Windows\results' # tgt scene 100 测试
#     # dump_folder = r'logs\CFG_Predictor_GTTEST_logs\20250328191152Windows\results' # pred scene 100 测试
#     # my_eval_scene(graspnet_root, dump_folder, 100, TOP_K=50)
#     ####################################################################

#     # dump_folder = r'logs\CFG_Predictor_GTTEST_logs\20250329105057Windows\results' # pred scene 100 测试
#     # ge_k = MyGraspNetEval(root = graspnet_root, camera = 'kinect', split = 'test')
#     # res, ap = ge_k.eval_custom(dump_folder, np.linspace(100, 130, 10, endpoint=False, dtype=np.int32).tolist(), proc = 4)

#     res = my_eval_scene(graspnet_root, dump_folder, 50)

#     my_eval_scene(graspnet_root, dump_folder, 100, TOP_K=50)
#     np.save(os.path.join(dump_folder, "eval_result.npy"), res)

#     my_eval_grasp(graspnet_root, dump_folder)
#     my_eval_grasp(graspnet_root, dump_folder+"_estimate_with_normal")
#     my_eval_scene(graspnet_root, dump_folder, 100)

#     sceneId = 100
#     camera = 'kinect'    
#     ge_k = GraspNetEval(root = graspnet_root, camera = 'kinect', split = 'test')
#     # ge_r = GraspNetEval(root = graspnet_root, camera = 'realsense', split = 'test')
#     scene = ge_k.loadScenePointCloud(sceneId, camera, 0)
#     graspgroup = GraspGroup(os.path.join(dump_folder, r"scene_0100\kinect\0000.npy"))
#     o3d.visualization.draw_geometries([scene, *graspgroup.to_open3d_geometry_list()])



#     # eval a single scene
#     print('Evaluating scene:{}, camera:{}'.format(sceneId, camera))
#     acc = ge_k.eval_scene(sceneId = sceneId, dump_folder = dump_folder)
#     np_acc = np.array(acc)
#     print('mean accuracy:{}'.format(np.mean(np_acc)))

#     # eval all data for kinect
#     print('Evaluating kinect')
#     res, ap = ge_k.eval_all(dump_folder, proc = 24)