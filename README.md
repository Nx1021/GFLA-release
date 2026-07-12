# GFLA-release

This repository contains the training, testing, and evaluation code for the CFG/GFLA grasp prediction pipeline. The project is built around GraspNet-style RGB-D data, staged model training, cached dataset preprocessing, prediction of 6D grasps, and GraspNet accuracy evaluation.

## Paper Overview

**GFLA: A Grasping Framework with Learning-Based Perception and Analytical Modeling for Single-View Scenes** addresses antipodal grasping from a single RGB-D view, where occlusion and partial observability make purely analytical grasp inference difficult. GFLA combines learning-based perception with analytical grasp synthesis: CPDN predicts visible contact projections, SCN completes scene geometry as an SDF, and the post-processing stage inverse-projects contact families, scores candidates with force closure, and filters collisions against the completed scene.

![GFLA overview](doc/images/paper_intro.png)

The network is composed of a Contact Projection Detection Network (CPDN) for RGB-D contact projection prediction and a Scene Completion Network (SCN) based on a 3D U-Net for local volumetric SDF completion.

![Network architecture](doc/images/paper_network.jpg)

### Key Results

GraspNet-1Billion accuracy:

| Camera | Seen AP | Similar AP | Novel AP | Mean AP |
| --- | ---: | ---: | ---: | ---: |
| Kinect | 73.73 | 63.57 | 37.70 | 58.33 |
| RealSense | 71.76 | 65.89 | 35.88 | 57.84 |

Cross-dataset generalization without fine-tuning:

| Dataset | AP | AP0.8 | AP0.4 |
| --- | ---: | ---: | ---: |
| G1B RealSense novel | 35.88 | 44.35 | 23.45 |
| G1B Kinect novel | 37.70 | 46.17 | 25.88 |
| HB Kinect | 20.82 / 30.04 | 26.14 / 37.47 | 13.83 / 19.82 |
| HB PrimeSense | 29.68 / 37.70 | 36.36 / 45.50 | 22.09 / 29.32 |
| YCB | 31.08 / 30.76 | 36.12 / 35.99 | 28.28 / 27.20 |

Real-robot grasping results:

| Scenario | Trials / Attempts | Successes | SR | CR |
| --- | ---: | ---: | ---: | ---: |
| Single-object scenes | 240 | 229 | 95.42% | - |
| Cluttered scenes | 162 | 146 | 90.12% | 100.00% |
| Tiny objects | 250 | 212 | 84.80% | - |

Representative cluttered-scene grasping results from Fig. 15 of the paper:

![Cluttered-scene grasping results](doc/images/paper_fig15_cluttered_grasp.jpg)

## Code Entry Points

The main entry files are:

- `train.py`: staged training entry. Default order is CFD -> GPC -> joint CFG.
- `test.py`: test/prediction entry. It saves predicted grasp arrays.
- `eval.py`: accuracy evaluation from predicted grasp arrays.
- `eval.ps1`: parallel evaluation launcher; after all workers finish, it runs `eval_analyze.py` automatically.
- `eval_analyze.py`: prints summarized evaluation results.
- `prepare_dataset.py`: safe dataset preprocessing/cache generation. Defaults to train scenes `0-99` and does not overwrite existing files.

## 1. Environment

The current tested environment is:

- Windows
- Python 3.11
- CUDA 12.1
- PyTorch 2.3.1 + cu121
- GPU with CUDA support

Create and activate a conda environment:

```powershell
conda create -n LPCG python=3.11 -y
conda activate LPCG
```

Install PyTorch first:

```powershell
pip install torch==2.3.1+cu121 torchvision==0.18.1+cu121 --extra-index-url https://download.pytorch.org/whl/cu121
```

Install project dependencies:

```powershell
pip install -r requirememt.txt
```

Note: the file name is currently `requirememt.txt` in this repository.

If `pytorch3d==0.7.7` cannot be installed directly on Windows, install a wheel that matches your Python, CUDA, and PyTorch versions, then rerun the rest of the dependency installation.

## 2. Install Private Helper Libraries

This project depends on two helper libraries by `Nx1021`.

Install them from GitHub:

```powershell
pip install git+https://github.com/Nx1021/LauncherTemplate.git
pip install git+https://github.com/Nx1021/DatasetTemplate.git
```

The dependency file already lists them as Git dependencies:

```text
git+https://github.com/Nx1021/LauncherTemplate.git
git+https://github.com/Nx1021/DatasetTemplate.git
```

After installation, verify:

```powershell
python -c "import LauncherTemplate; print('LauncherTemplate OK')"
python -c "import DatasetTemplate; print('DatasetTemplate OK')"
```

## 3. Optional Native Extension

Prediction uses `models/my_grasp_nms/grasp_nms.cpp` through a Python extension named `grasp_nms_cpp`.

If running `test.py` raises an import error for `grasp_nms_cpp`, you need to provide a compiled extension for your Python version and platform. Put the compiled file, for example `grasp_nms_cpp.cp311-win_amd64.pyd`, under:

```text
models/my_grasp_nms/
```

If you have an older working copy of this project, you can copy the compiled extension from that environment.

## 4. Download Datasets

### Required Dataset

The main required dataset is GraspNet-1Billion. Keep the official GraspNet directory structure. A typical root looks like:

```text
G:/datasets/GraspNet1billion/
  scenes/
    scene_0000/
      kinect/
      realsense/
    scene_0001/
      kinect/
      realsense/
  models/
  dex_models/
  grasp_label/
  collision_label/
```

This code expects both `kinect` and `realsense` subfolders if you use `--camera both`.

### Optional Datasets

The config also contains paths for optional evaluation datasets:

```yaml
Tless:   'G:/datasets/t-less_v2'
HB:      'G:/datasets/HB'
YCB:     'G:/datasets/ycbv_test_all'
```

These are only needed when you run BOP/YCB/HB/Tless/LMO prediction or evaluation.

## 5. Configure Dataset Paths

Edit:

```text
cfg/trainer_config.yaml
```

Set `dataset_path` to your local dataset locations:

```yaml
dataset_path:
  Grasp1B: 'G:/datasets/GraspNet1billion'
  Tless:   'G:/datasets/t-less_v2'
  HB:      'G:/datasets/HB'
  YCB:     'G:/datasets/ycbv_test_all'
```

Only `Grasp1B` is required for the normal GraspNet train/test workflow.

## 6. Download and Configure Weights

Pretrained weights are provided in the GitHub release:

- [GFLA v1.0.0 release](https://github.com/Nx1021/GFLA-release/releases/tag/v1.0.0)

Download the files and put them under `base_weights/`:

| File | Direct download | Used for |
| --- | --- | --- |
| `kinect_best.pth` | [download](https://github.com/Nx1021/GFLA-release/releases/download/v1.0.0/kinect_best.pth) | Kinect CFGNet testing |
| `realsense_best.pth` | [download](https://github.com/Nx1021/GFLA-release/releases/download/v1.0.0/realsense_best.pth) | RealSense CFGNet testing |
| `FastSAM-x.pt` | release asset | Default FastSAM segmentation weight |
| `FastSAM-s.pt` | release asset | Optional smaller FastSAM segmentation weight |

Expected layout:

```text
base_weights/
  kinect_best.pth
  realsense_best.pth
  FastSAM-x.pt
  FastSAM-s.pt
```

There are two types of weights:

### 6.1 FastSAM Segmentation Weights

The segmentation model path is configured in:

```text
cfg/weights.yaml
```

Current default:

```yaml
segment: base_weights\FastSAM-x.pt
```

Put FastSAM weights here:

```text
base_weights/FastSAM-x.pt
base_weights/FastSAM-s.pt
```

If you put the file somewhere else, update `cfg/weights.yaml`.

### 6.2 CFGNet Model Weights

Full CFGNet prediction weights should be placed under:

```text
base_weights/
```

The expected default files used by launch configs are:

```text
base_weights/kinect_best.pth
base_weights/realsense_best.pth
```

These are full model checkpoints containing:

```text
cfd_net
gpc_net
csf_net
auc
```

They are passed with `--weight` when running `test.py`; they are not read from `cfg/config.yaml`.

Example:

```powershell
python test.py --camera kinect --weight "base_weights\kinect_best.pth"
```

If your file names are different, either pass the path manually or update `.vscode/launch.json`.

## 7. Prepare Dataset Caches

The project can generate several derived/cache folders:

```text
ctt_map_dir/
normal_map/
downsampled_scenes/
CFDDataset_Grasp1B_zip_data/
GPCDataset_Grasp1B_zip_data/
```

Use:

```powershell
python prepare_dataset.py
```

Default behavior:

- task: `all`
- scenes: `0-99`
- annotations: `0-255`
- camera: `both`
- overwrite: `False`

This means it only prepares train scenes by default and does not overwrite existing derived files.

Preview without writing anything:

```powershell
python prepare_dataset.py --dry-run
```

Prepare only one task:

```powershell
python prepare_dataset.py --task cfd-zip --scenes 0-99 --camera kinect
python prepare_dataset.py --task gpc-zip --scenes 0-99 --camera realsense
python prepare_dataset.py --task downsample --scenes 0-99 --camera both
python prepare_dataset.py --task contact-map --scenes 0-99 --camera both
python prepare_dataset.py --task normal-map --scenes 0-99 --camera both
```

Fine-grained scene and annotation selection:

```powershell
python prepare_dataset.py --task downsample --scenes 0-9,20,30-39 --ann-start 0 --ann-end 64 --camera kinect
```

Only use overwrite if you really want to regenerate existing derived files:

```powershell
python prepare_dataset.py --overwrite
```

## 8. Train

Default training runs all stages:

```powershell
python train.py
```

The default stage order is:

1. Train CFD.
2. Train GPC.
3. Train joint CFG.

Train only one stage:

```powershell
python train.py --stage cfd
python train.py --stage gpc
python train.py --stage joint
```

Use existing weights:

```powershell
python train.py --stage cfd --cfd-weight "path\to\cfd.pth"
python train.py --stage gpc --gpc-weight "path\to\gpc.pth"
python train.py --stage joint --cfd-weight "path\to\cfd.pth" --gpc-weight "path\to\gpc.pth"
python train.py --stage joint --joint-weight "path\to\cfgnet.pth"
```

Adjust scene ranges:

```powershell
python train.py --train-scene-start 0 --train-scene-end 100 --val-scene-start 160 --val-scene-end 190
```

## 9. Predict Test Grasps

Prediction saves one `.npy` file per scene/annotation.

Kinect:

```powershell
python test.py --camera kinect --weight "base_weights\kinect_best.pth" --output-dir "logs\test_outputs\kinect_best"
```

Realsense:

```powershell
python test.py --camera realsense --weight "base_weights\realsense_best.pth" --output-dir "logs\test_outputs\realsense_best"
```

Output example:

```text
logs/test_outputs/kinect_best/results/GPCDataset_Grasp1B/scene_0100/kinect/0000.npy
```

Each `.npy` contains an `N x 17` grasp array:

```text
score, width, height, depth, rotation_matrix(9), translation_xyz(3), object_id
```

Reduce GPU memory usage:

```powershell
python test.py --camera kinect --weight "base_weights\kinect_best.pth" --batch-size 1 --volume-per-batch 4
```

## 10. Evaluate Accuracy

After prediction, run GraspNet accuracy evaluation.

Single-process Kinect:

```powershell
python eval.py --dataset grasp1b --camera kinect --dump-folder "logs\test_outputs\kinect_best\results" --scene-start 100 --scene-end 190
```

Single-process Realsense:

```powershell
python eval.py --dataset grasp1b --camera realsense --dump-folder "logs\test_outputs\realsense_best\results" --scene-start 100 --scene-end 190
```

The script also accepts paths ending with `GPCDataset_Grasp1B`; it will normalize them to the parent `results` folder.

## 11. Parallel Evaluation and Automatic Summary

Use `eval.ps1` to start multiple evaluation workers. The workers coordinate through `.lock` files. When all workers finish, `eval_analyze.py` runs automatically.

Kinect:

```powershell
.\eval.ps1 -Camera kinect -Workers 3
```

Realsense:

```powershell
.\eval.ps1 -Camera realsense -Workers 3
```

Custom folder:

```powershell
.\eval.ps1 -Camera kinect -Workers 4 -DumpFolder "logs\test_outputs\kinect_best\results"
```

Run evaluation only, without automatic summary:

```powershell
.\eval.ps1 -Camera kinect -Workers 3 -NoAnalyze
```

Polling mode waits for missing prediction files. In polling mode automatic summary is skipped because the workers keep waiting:

```powershell
.\eval.ps1 -Camera kinect -Workers 3 -Polling
```

## 12. Analyze Existing Evaluation Results

If evaluation has already been computed, summarize it directly:

```powershell
python eval_analyze.py --camera kinect --eval-result-dir "logs\test_outputs\kinect_best\results\eval_result"
```

or:

```powershell
python eval_analyze.py --camera realsense --eval-result-dir "logs\test_outputs\realsense_best\results\eval_result"
```

Typical output:

```text
GPCDataset_Grasp1B\kinect seen: acc: 73.81 acc_08: 81.66 acc_04: 70.34
GPCDataset_Grasp1B\kinect similar: ...
GPCDataset_Grasp1B\kinect novel: ...
```

If only `seen` appears, the corresponding `similar` or `novel` scene evaluation files have not been generated yet.

## 13. VS Code Launch Configurations

The repository includes `.vscode/launch.json` with these useful entries:

- `Python: CFG Train`
- `Python: CFG Test Kinect`
- `Python: CFG Test Realsense`
- `Python: CFG Eval Accuracy Kinect`
- `Python: CFG Eval Accuracy Realsense`
- `PowerShell: CFG Eval Accuracy Parallel Kinect`
- `PowerShell: CFG Eval Accuracy Parallel Realsense`
- `Python: CFG Analyze Eval Kinect`
- `Python: CFG Analyze Eval Realsense`

Before using them, check that weight paths and dataset paths match your machine.

## 14. Troubleshooting

### `LauncherTemplate` not found

Install the private helper library:

```powershell
pip install git+https://github.com/Nx1021/LauncherTemplate.git
```

### `grasp_nms_cpp` import fails

Provide a compiled `grasp_nms_cpp` extension under:

```text
models/my_grasp_nms/
```

The repository currently contains the C++ source file `grasp_nms.cpp`; you may need to compile it for your Python version.

### Dataset path error

Check:

```text
cfg/trainer_config.yaml
```

and make sure `dataset_path.Grasp1B` points to the GraspNet root folder, not to `scenes` or an individual scene.

### Weight path contains spaces

Use quotes in PowerShell:

```powershell
python test.py --weight "base_weights\kinect_best.pth"
```

### Timing logs are too verbose

Timing output is controlled by:

```text
cfg/config.yaml
```

Default:

```yaml
print_timing: False
```

Set it to `True` only when profiling.
