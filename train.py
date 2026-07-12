import argparse


def parse_args():
    parser = argparse.ArgumentParser(description="Train CFG in staged mode.")
    parser.add_argument(
        "--stage",
        choices=("all", "cfd", "gpc", "joint"),
        default="all",
        help="Training stage. Default runs CFD -> GPC -> joint CFG.",
    )
    parser.add_argument("--config", default="cfg/config.yaml")
    parser.add_argument("--trainer-config", default="cfg/trainer_config.yaml")
    parser.add_argument("--camera", choices=("kinect", "realsense"), default="kinect")

    parser.add_argument("--cfd-weight", default=None, help="Checkpoint for CFD stage or CFD submodule.")
    parser.add_argument("--gpc-weight", default=None, help="Checkpoint for GPC stage or GPC submodule.")
    parser.add_argument("--joint-weight", default=None, help="Checkpoint for full CFGNet joint stage.")
    parser.add_argument("--strict", action="store_true", help="Use strict checkpoint loading.")

    parser.add_argument("--batch-size", type=int, default=4, help="Batch size for GPC and joint stages.")
    parser.add_argument("--num-workers", type=int, default=2, help="Worker count for GPC and joint stages.")
    parser.add_argument("--cfd-batch-size", type=int, default=32)
    parser.add_argument("--cfd-num-workers", type=int, default=4)

    parser.add_argument("--train-scene-start", type=int, default=0)
    parser.add_argument("--train-scene-end", type=int, default=100)
    parser.add_argument("--cfd-val-scene-start", type=int, default=100)
    parser.add_argument("--cfd-val-scene-end", type=int, default=130)
    parser.add_argument("--val-scene-start", type=int, default=160)
    parser.add_argument("--val-scene-end", type=int, default=190)
    parser.add_argument("--no-zip", action="store_true", help="Disable Grasp1B zip cache for CFD stage.")
    return parser.parse_args()


def load_cfg(args):
    from LauncherTemplate import load_yaml

    cfg = load_yaml(args.config)
    train_cfg = load_yaml(args.trainer_config)
    return cfg, train_cfg


def set_common_train_cfg(train_cfg, batch_size, num_workers, shuffle=True):
    train_cfg["batch_size"] = batch_size
    train_cfg["num_workers"] = num_workers
    train_cfg["shuffle_training"] = shuffle
    train_cfg["persistent_workers"] = num_workers > 0
    return train_cfg


def load_state(module, path, strict=False):
    if not path:
        return
    import torch

    module.load_state_dict(torch.load(path), strict=strict)


def run_cfd_stage(args, cfg, train_cfg):
    from LauncherTemplate import LossManager
    from models.CFD import CFD, CFDLoss, CFDDataset, CFDDataset_Grasp1B, CFD_Trainer

    cfg = dict(cfg)
    cfg["CPDN_with_offset"] = False
    train_cfg = dict(train_cfg)
    set_common_train_cfg(train_cfg, args.cfd_batch_size, args.cfd_num_workers)

    model = CFD(cfg).cuda()
    load_state(model, args.cfd_weight, strict=args.strict)
    criterion = LossManager(CFDLoss(cfg))

    train_scenes = list(range(args.train_scene_start, args.train_scene_end))
    val_scenes = list(range(args.cfd_val_scene_start, args.cfd_val_scene_end))
    base_train = CFDDataset_Grasp1B(train_cfg["dataset_path"]["Grasp1B"], train_scenes, args.camera)
    base_val = CFDDataset_Grasp1B(train_cfg["dataset_path"]["Grasp1B"], val_scenes, args.camera)
    base_train.use_zip = not args.no_zip
    base_val.use_zip = not args.no_zip

    dataset_train = CFDDataset(base_train, augment_args=train_cfg["augment"])
    dataset_val = CFDDataset(base_val)
    trainer = CFD_Trainer(model, criterion, dataset_train, dataset_val, train_cfg)
    trainer.train()
    return trainer.model


def run_gpc_stage(args, cfg, train_cfg):
    from LauncherTemplate import LossManager
    from models.CSSA import GPC, GPCLoss, GPCTrainer, init_gpc_dataset

    train_cfg = dict(train_cfg)
    set_common_train_cfg(train_cfg, args.batch_size, args.num_workers)

    model = GPC(cfg).cuda()
    load_state(model, args.gpc_weight, strict=args.strict)
    criterion = LossManager(GPCLoss(cfg))

    dataset_train = init_gpc_dataset(
        train_cfg,
        False,
        f"Grasp1B_{args.camera}_train",
        with_augment=True,
    )
    dataset_val = init_gpc_dataset(train_cfg, False, f"Grasp1B_{args.camera}_val")
    val_dataset = dataset_val.datasets[0]
    val_dataset.cfd_dataset.sceneIds = list(range(args.val_scene_start, args.val_scene_end))

    trainer = GPCTrainer(model, criterion, dataset_train, dataset_val, train_cfg)
    trainer.train()
    return trainer.model


def run_joint_stage(args, cfg, train_cfg, cfd_model=None, gpc_model=None):
    from LauncherTemplate import LossManager
    from models.CFG_main import CFGLoss, CFGNet, CFG_Trainer, init_gpc_dataset

    train_cfg = dict(train_cfg)
    set_common_train_cfg(train_cfg, args.batch_size, args.num_workers)
    if args.joint_weight:
        train_cfg["weight_path"] = args.joint_weight

    model = CFGNet(cfg).cuda()
    load_state(model, args.joint_weight, strict=args.strict)
    if cfd_model is not None:
        model.cfd_net.load_state_dict(cfd_model.state_dict(), strict=False)
    elif args.cfd_weight:
        model.cfd_net.load_state_dict(__import__("torch").load(args.cfd_weight), strict=args.strict)
    if gpc_model is not None:
        model.gpc_net.load_state_dict(gpc_model.state_dict(), strict=False)
    elif args.gpc_weight:
        model.gpc_net.load_state_dict(__import__("torch").load(args.gpc_weight), strict=args.strict)

    criterion = LossManager(CFGLoss(cfg))
    dataset_train = init_gpc_dataset(
        train_cfg,
        True,
        f"Grasp1B_{args.camera}_train",
        with_augment=True,
    )
    dataset_val = init_gpc_dataset(train_cfg, True, f"Grasp1B_{args.camera}_val")
    val_dataset = dataset_val.datasets[0]
    val_dataset.cfd_dataset.sceneIds = list(range(args.val_scene_start, args.val_scene_end))

    trainer = CFG_Trainer(model, criterion, dataset_train, dataset_val, train_cfg)
    trainer.model.csf_net.return_coord_only = True
    trainer.train()
    return trainer.model


def main():
    args = parse_args()
    cfg, train_cfg = load_cfg(args)

    cfd_model = None
    gpc_model = None
    if args.stage in ("all", "cfd"):
        cfd_model = run_cfd_stage(args, cfg, train_cfg)
    if args.stage in ("all", "gpc"):
        gpc_model = run_gpc_stage(args, cfg, train_cfg)
    if args.stage in ("all", "joint"):
        run_joint_stage(args, cfg, train_cfg, cfd_model=cfd_model, gpc_model=gpc_model)


if __name__ == "__main__":
    main()