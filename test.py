import argparse
import os
from datetime import datetime


def parse_args():
    parser = argparse.ArgumentParser(description="Predict CFGNet grasps on test datasets.")
    parser.add_argument("--config", default="cfg/config.yaml")
    parser.add_argument("--trainer-config", default="cfg/trainer_config.yaml")
    parser.add_argument("--camera", choices=("kinect", "realsense"), default="kinect")
    parser.add_argument("--weight", required=True, help="Full CFGNet checkpoint used for prediction.")
    parser.add_argument("--output-dir", default=None, help="Directory that will contain the results folder.")
    parser.add_argument("--dataset", choices=("grasp1b", "ycb", "hb", "lmo", "tless", "hb-ycb"), default="grasp1b")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--scene-start", type=int, default=100)
    parser.add_argument("--scene-end", type=int, default=190)
    parser.add_argument("--volume-per-batch", type=int, default=8)
    parser.add_argument("--num-saving-workers", type=int, default=0)
    parser.add_argument("--strict", action="store_true", help="Use strict checkpoint loading.")
    return parser.parse_args()


def build_dataset(train_cfg, args):
    from models.CFG_main import GPCDataset_Grasp1B, init_gpc_dataset

    if args.dataset == "grasp1b":
        dataset = init_gpc_dataset(train_cfg, True, f"Grasp1B_{args.camera}_val")
        grasp1b_dataset: GPCDataset_Grasp1B = dataset.datasets[0]
        grasp1b_dataset.cfd_dataset.sceneIds = list(range(args.scene_start, args.scene_end))
        return dataset
    if args.dataset == "hb-ycb":
        return init_gpc_dataset(train_cfg, True, "HB", "YCB")
    return init_gpc_dataset(train_cfg, True, args.dataset.upper())


def default_output_dir(args):
    weight_name = os.path.splitext(os.path.basename(args.weight))[0]
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    return os.path.abspath(os.path.join("logs", "test_outputs", f"{timestamp}_{args.camera}_{weight_name}"))


def main():
    args = parse_args()

    import torch
    from LauncherTemplate import load_yaml
    from models.CFG_main import CFGNet, CFG_Predictor

    cfg = load_yaml(args.config)
    train_cfg = load_yaml(args.trainer_config)
    train_cfg["num_workers"] = args.num_workers
    train_cfg["shuffle_training"] = False
    train_cfg["persistent_workers"] = args.num_workers > 0
    train_cfg["batch_size"] = args.batch_size
    train_cfg["weight_path"] = args.weight
    train_cfg["if_save_result"] = True
    train_cfg["num_saving_workers"] = args.num_saving_workers

    model = CFGNet(cfg).cuda()
    state = torch.load(args.weight)
    model.load_state_dict(state, strict=args.strict)
    model.gpc_net.config["volume_per_batch"] = args.volume_per_batch

    dataset = build_dataset(train_cfg, args)
    output_dir = os.path.abspath(args.output_dir) if args.output_dir else default_output_dir(args)

    predictor = CFG_Predictor(model, train_cfg, dataset, log_dir=output_dir)
    predictor.if_save_result = True
    predictor.predict_all()

    print(f"Prediction results saved to: {predictor.save_result_dir}")
    print("Each .npy file stores grasps as [N, 17]: score, width, height, depth, rotation(9), translation(3), object_id.")


if __name__ == "__main__":
    main()
