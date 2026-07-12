import argparse
import os
from pathlib import Path
from typing import Iterable

import numpy as np
from tqdm import tqdm


def parse_int_ranges(value: str) -> list[int]:
    result: list[int] = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            result.extend(range(int(start), int(end) + 1))
        else:
            result.append(int(part))
    return sorted(set(result))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare GraspNet derived data safely. Defaults to train scenes 0-99 and never overwrites existing files."
    )
    parser.add_argument(
        "--task",
        choices=("cfd-zip", "gpc-zip", "downsample", "contact-map", "normal-map", "all"),
        default="all",
    )
    parser.add_argument("--trainer-config", default="cfg/trainer_config.yaml")
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--scenes", default="0-99", help="Scene ids, e.g. 0-99 or 0-9,20,30-39.")
    parser.add_argument("--ann-start", type=int, default=0)
    parser.add_argument("--ann-end", type=int, default=256)
    parser.add_argument("--camera", choices=("kinect", "realsense", "both"), default="both")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--num-saving-workers", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true", help="Regenerate existing derived files.")
    parser.add_argument("--dry-run", action="store_true", help="Only print planned work; do not write files.")
    return parser.parse_args()


def load_dataset_root(args) -> str:
    if args.dataset_root:
        return args.dataset_root

    import yaml

    with open(args.trainer_config, "r", encoding="utf-8") as f:
        train_cfg = yaml.safe_load(f)
    return train_cfg["dataset_path"]["Grasp1B"]


def cameras(value: str) -> list[str]:
    return ["kinect", "realsense"] if value == "both" else [value]


def ann_ids(args) -> list[int]:
    return list(range(args.ann_start, args.ann_end))


def should_create(path: str | Path, overwrite: bool) -> bool:
    return overwrite or not Path(path).exists()


def remove_if_overwrite(path: str | Path, overwrite: bool, dry_run: bool):
    path = Path(path)
    if overwrite and path.exists() and not dry_run:
        path.unlink()


def cfd_zip_path(dataset, scene_id: int, ann_id: int) -> str:
    return os.path.join(
        dataset.zip_dir,
        f"scene_{scene_id:04d}",
        dataset.camera,
        f"{ann_id:04d}.npz",
    )


def prepare_cfd_zip(root: str, scenes: list[int], args):
    from models.CFD import CFDDataset_Grasp1B

    for camera in cameras(args.camera):
        dataset = CFDDataset_Grasp1B(root, scenes, camera)
        dataset.use_zip = True
        items = [(scene_id, ann_id) for scene_id in scenes for ann_id in ann_ids(args)]
        for scene_id, ann_id in tqdm(items, desc=f"CFD zip {camera}"):
            path = cfd_zip_path(dataset, scene_id, ann_id)
            if not should_create(path, args.overwrite):
                continue
            if args.dry_run:
                print("would create", path)
                continue
            remove_if_overwrite(path, args.overwrite, args.dry_run)
            dataset.load_data(scene_id, ann_id, use_zip=True)


def patch_selected_ann_ids(dataset, selected_ann_ids: list[int]):
    if selected_ann_ids == list(range(dataset._get_annId_num(dataset._get_scene_list()[0]))):
        return

    original_get_ann_num = dataset._get_annId_num
    original_vis_path = dataset._get_down_sampled_scene_visibility_path
    original_load_t = dataset.load_T_Cn_in_T
    original_load_mask = dataset.load_mask

    def map_ann(local_ann_id: int) -> int:
        return selected_ann_ids[local_ann_id]

    dataset._get_annId_num = lambda scene_id: len(selected_ann_ids)
    dataset._get_down_sampled_scene_visibility_path = (
        lambda scene_id, ann_id: original_vis_path(scene_id, map_ann(ann_id))
    )
    dataset.load_T_Cn_in_T = lambda scene_id, ann_id: original_load_t(scene_id, map_ann(ann_id))
    dataset.load_mask = (
        lambda scene_id, ann_id, scene_mask=True: original_load_mask(scene_id, map_ann(ann_id), scene_mask=scene_mask)
    )
    dataset._original_get_ann_num = original_get_ann_num


def prepare_downsample(root: str, scenes: list[int], args):
    from models.CSSA import GPCDataset_Grasp1B

    cover = "all" if args.overwrite else "not"
    selected_ann_ids = ann_ids(args)
    for camera in cameras(args.camera):
        dataset = GPCDataset_Grasp1B(root, scenes, camera, check_completion=False)
        patch_selected_ann_ids(dataset, selected_ann_ids)
        if args.dry_run:
            print(f"would generate downsample/visibility for {camera}, scenes={scenes}, anns={selected_ann_ids}")
            continue
        dataset._generate_down_sample_scene(cover=cover)


def prepare_gpc_zip(root: str, scenes: list[int], args):
    from models.CSSA import GPCDataset_Grasp1B

    for camera in cameras(args.camera):
        dataset = GPCDataset_Grasp1B(root, scenes, camera, check_completion=False)
        dataset.use_zip = True
        items = [(scene_id, ann_id) for scene_id in scenes for ann_id in ann_ids(args)]
        for scene_id, ann_id in tqdm(items, desc=f"GPC zip {camera}"):
            path = dataset._zip_save_path(scene_id, ann_id)
            if not should_create(path, args.overwrite):
                continue
            if args.dry_run:
                print("would create", path)
                continue
            remove_if_overwrite(path, args.overwrite, args.dry_run)
            dataset.load_data(scene_id, ann_id)


class IndexSubset:
    def __init__(self, dataset, indices: Iterable[int]):
        self.dataset = dataset
        self.indices = list(indices)
        self.cttgn = dataset.cttgn

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        return self.dataset[self.indices[idx]]

    def get_data_keys(self, idx: int):
        return self.dataset.get_data_keys(self.indices[int(idx)])


def contact_map_path(cttgn, scene_id: int, camera: str, ann_id: int) -> str:
    return os.path.join(cttgn.root, cttgn.ctt_map_dir, f"scene_{scene_id:04d}", camera, f"{ann_id:04d}.npz")


def prepare_contact_map(root: str, scenes: list[int], args):
    from models.contact_grasp import CttGraspNet, _ContactMapDataset, calcContactMap_torch

    cttgn = CttGraspNet(root, split=scenes)
    base_dataset = _ContactMapDataset(scenes, cttgn)
    selected_indices = []
    for scene_pos, scene_id in enumerate(scenes):
        for camera in cameras(args.camera):
            camera_offset = 0 if camera == "kinect" else 1
            for ann_id in ann_ids(args):
                path = contact_map_path(cttgn, scene_id, camera, ann_id)
                if should_create(path, args.overwrite):
                    selected_indices.append(scene_pos * 512 + ann_id * 2 + camera_offset)
                    if args.overwrite and not args.dry_run and Path(path).exists():
                        Path(path).unlink()
                    elif args.dry_run:
                        print("would create", path)

    if args.dry_run or not selected_indices:
        return

    predictor = calcContactMap_torch(
        IndexSubset(base_dataset, selected_indices),
        batch_size=args.batch_size,
        num_loading_workers=args.num_workers,
        num_saving_workers=args.num_saving_workers,
    )
    predictor.if_save_result = True
    predictor.predict_all()


def normal_map_path(cttgn, scene_id: int, camera: str, ann_id: int) -> str:
    return os.path.join(cttgn.root, cttgn.normal_map_dir, f"scene_{scene_id:04d}", camera, f"{ann_id:04d}.npz")


def prepare_normal_map(root: str, scenes: list[int], args):
    import torch
    from torch.utils.data import DataLoader
    from models.contact_grasp import CttGraspNet, _NormalDataset, _calcNormalMap_torch

    cttgn = CttGraspNet(root, split=scenes)
    base_dataset = _NormalDataset(scenes, cttgn)
    selected_indices = []
    for scene_pos, scene_id in enumerate(scenes):
        for camera in cameras(args.camera):
            camera_offset = 0 if camera == "kinect" else 1
            for ann_id in ann_ids(args):
                path = normal_map_path(cttgn, scene_id, camera, ann_id)
                if should_create(path, args.overwrite):
                    selected_indices.append(scene_pos * 512 + ann_id * 2 + camera_offset)
                    if args.overwrite and not args.dry_run and Path(path).exists():
                        Path(path).unlink()
                    elif args.dry_run:
                        print("would create", path)

    if args.dry_run or not selected_indices:
        return

    dataloader = DataLoader(IndexSubset(base_dataset, selected_indices), batch_size=args.batch_size, num_workers=args.num_workers)
    ratio = 2
    for datas, indices in tqdm(dataloader, desc="Normal map"):
        intr, depth = [x.cuda(non_blocking=True) for x in datas]
        normals = _calcNormalMap_torch(depth, intr, ratio).cpu().numpy().astype(np.float16)
        scene_ids, camera_names, ann_ids = indices
        for i in range(len(normals)):
            scene_id = int(scene_ids[i])
            camera = str(camera_names[i])
            ann_id = int(ann_ids[i])
            path = normal_map_path(cttgn, scene_id, camera, ann_id)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            np.savez_compressed(path, normals=normals[i])


def run_task(task: str, root: str, scenes: list[int], args):
    if task == "cfd-zip":
        prepare_cfd_zip(root, scenes, args)
    elif task == "downsample":
        prepare_downsample(root, scenes, args)
    elif task == "gpc-zip":
        prepare_gpc_zip(root, scenes, args)
    elif task == "contact-map":
        prepare_contact_map(root, scenes, args)
    elif task == "normal-map":
        prepare_normal_map(root, scenes, args)
    else:
        raise ValueError(f"Unsupported task: {task}")


def main():
    args = parse_args()
    scenes = parse_int_ranges(args.scenes)
    root = load_dataset_root(args)
    tasks = ["contact-map", "normal-map", "cfd-zip", "downsample", "gpc-zip"] if args.task == "all" else [args.task]

    print("Dataset root:", root)
    print("Scenes:", f"{scenes[0]}..{scenes[-1]}" if scenes else "none")
    print("Ann ids:", f"{args.ann_start}..{args.ann_end - 1}")
    print("Camera:", args.camera)
    print("Overwrite:", args.overwrite)
    print("Dry run:", args.dry_run)
    print("Tasks:", ", ".join(tasks))

    for task in tasks:
        run_task(task, root, scenes, args)


if __name__ == "__main__":
    main()
