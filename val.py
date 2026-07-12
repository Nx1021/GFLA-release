import argparse


def parse_args():
    parser = argparse.ArgumentParser(description="Validate CFGNet.")
    parser.add_argument("--config", default="cfg/config.yaml")
    parser.add_argument("--trainer-config", default="cfg/trainer_config.yaml")
    parser.add_argument("--camera", choices=("kinect", "realsense"), default="kinect")
    parser.add_argument("--weight", required=True, help="Checkpoint used for validation.")
    parser.add_argument("--cfd-weight", default=None, help="Optional CFD-only checkpoint.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--val-scene-start", type=int, default=160)
    parser.add_argument("--val-scene-end", type=int, default=190)
    parser.add_argument("--strict", action="store_true", help="Use strict checkpoint loading.")
    return parser.parse_args()


def main():
    args = parse_args()

    import torch
    from LauncherTemplate import LossManager, load_yaml
    from models.CFG_main import (
        CFGLoss,
        CFGNet,
        CFG_Trainer,
        GPCDataset_Grasp1B,
        init_gpc_dataset,
    )

    cfg = load_yaml(args.config)
    train_cfg = load_yaml(args.trainer_config)
    train_cfg["num_workers"] = args.num_workers
    train_cfg["shuffle_training"] = True
    train_cfg["persistent_workers"] = True
    train_cfg["batch_size"] = args.batch_size
    train_cfg["weight_path"] = args.weight

    model = CFGNet(cfg).cuda()
    model.load_state_dict(torch.load(args.weight), strict=args.strict)
    if args.cfd_weight:
        model.cfd_net.load_state_dict(torch.load(args.cfd_weight), strict=True)

    criterion = LossManager(CFGLoss(cfg))
    dataset_train = init_gpc_dataset(
        train_cfg,
        True,
        f"Grasp1B_{args.camera}_train",
        with_augment=True,
    )
    dataset_val = init_gpc_dataset(train_cfg, True, f"Grasp1B_{args.camera}_val")
    val_dataset: GPCDataset_Grasp1B = dataset_val.datasets[0]
    val_dataset.cfd_dataset.sceneIds = list(range(args.val_scene_start, args.val_scene_end))

    trainer = CFG_Trainer(model, criterion, dataset_train, dataset_val, train_cfg)
    trainer.model.csf_net.return_coord_only = True
    trainer.val()


if __name__ == "__main__":
    main()