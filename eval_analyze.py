import argparse
import os
from pathlib import Path

import numpy as np


DS_CFG = {
    Path("GPCDataset_Grasp1B") / "kinect": {
        "seen": (100, 130),
        "similar": (130, 160),
        "novel": (160, 190),
    },
    Path("GPCDataset_Grasp1B") / "realsense": {
        "seen": (100, 130),
        "similar": (130, 160),
        "novel": (160, 190),
    },
    Path("GPCDataset_HB"): {
        "kinect": (0, 13),
        "primesense": (13, 26),
    },
    Path("GPCDataset_YCB"): {
        "ycb": (0, 12),
    },
    Path("GPCDataset_Tless"): {
        "kinect": (0, 20),
        "primesense": (20, 40),
    },
    Path("GPCDataset_LMO"): {
        "lmo": (0, 40),
    },
}


def normalize_eval_result_dir(path: str) -> Path:
    p = Path(path).resolve()
    if p.name == "GPCDataset_Grasp1B":
        p = p.parent
    if p.name == "results":
        p = p / "eval_result"
    return p


def collect_scene_results(subdir: Path, scene_range: tuple[int, int]) -> list[np.ndarray]:
    groups = []
    for scene_id in range(scene_range[0], scene_range[1]):
        path = subdir / f"{scene_id:06d}.npy"
        if path.exists():
            groups.append(np.load(path))
    return groups


def summarize(groups: list[np.ndarray], top_k: int) -> tuple[float, float, float] | None:
    if not groups:
        return None
    res_array = np.concatenate(groups, axis=0)
    if res_array.ndim != 3:
        return None
    res_array = res_array[:, :top_k, :]
    acc = round(100 * float(np.mean(res_array)), 2)
    acc_by_friction = np.mean(res_array, axis=(0, 1))
    acc_04 = round(100 * float(acc_by_friction[1]), 2)
    acc_08 = round(100 * float(acc_by_friction[3]), 2)
    return acc, acc_08, acc_04


def print_eval_results(eval_result_dir: Path, top_k: int, camera: str | None):
    print(f"Eval result dir: {eval_result_dir}")
    printed = False
    for ds_name, ds_subsplit in DS_CFG.items():
        if camera and ds_name.parts[0] == "GPCDataset_Grasp1B" and ds_name.parts[1] != camera:
            continue
        subdir = eval_result_dir / ds_name
        for sub_name, sub_range in ds_subsplit.items():
            summary = summarize(collect_scene_results(subdir, sub_range), top_k)
            if summary is None:
                continue
            acc, acc_08, acc_04 = summary
            print(f"{ds_name} {sub_name}: acc: {acc} acc_08: {acc_08} acc_04: {acc_04}")
            printed = True
    if not printed:
        print("No eval result .npy files found for the selected ranges.")


def parse_args():
    parser = argparse.ArgumentParser(description="Summarize grasp accuracy eval_result files.")
    parser.add_argument(
        "--eval-result-dir",
        "--eval_result_dir",
        "--results-dir",
        "--results_dir",
        "--dump-folder",
        "--dump_folder",
        dest="eval_result_dir",
        default="logs/test_outputs/kinect_best/results/eval_result",
        help="Path to eval_result, results, or results/GPCDataset_Grasp1B.",
    )
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--camera", choices=("kinect", "realsense"), default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    eval_result_dir = normalize_eval_result_dir(args.eval_result_dir)
    print_eval_results(eval_result_dir, args.top_k, args.camera)


if __name__ == "__main__":
    main()
