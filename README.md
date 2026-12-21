# MCWNet

**Matching-Based Coarse-to-Fine Warp Network for Cross-View Object Geo-Localization**

Official implementation of the paper *MCWNet: Matching-Based Coarse-to-Fine Warp Network for Cross-View Object Geo-Localization*.

---

## Abstract

> Point-prompted Drone-to-Satellite cross-view object geo-localization (CVOGL) locates a user-clicked target from an unmanned aerial vehicle (UAV) image inside a satellite image. When a scene has many similar objects, single-shot detectors mix global search with box regression in one feature space. They often rely on global scene context and output a single box that ignores the point prompt. To solve these problems, we treat point-prompted CVOGL as explicit multi-hypothesis spatial verification and propose the Matching-Based Coarse-to-Fine Warp Network (MCWNet). The network uses three separation designs. First, it separates global semantic search in a frozen shared encoder from local geometric alignment in trainable view-specific feature pyramids. Second, it keeps multiple parallel hypotheses from a Prompt-conditioned Anchor Decoder and updates them through three local-correlation Object Warp Refiner stages before making a final choice. Third, a Cross-view Reranker scores each candidate using matching features and refinement history, while blocking direct ranking gradients from reaching the Fine Feature Pyramids and final box states. On the CVOGL Drone-to-Satellite test split, MCWNet reaches $80.68\%$ Acc@0.25 and $71.74\%$ Acc@0.50. On the CVOGL-MO multi-object target-switching protocol, standalone MCWNet gets $7.31\%$ SelfIoU, $50.58\%$ Target-Switch Rate (TSR), and $46.88\%$ Prompt Consistency Score (PCS) without contrastive loss supervision. Adding CVMCL further improves the results to $5.91\%$ SelfIoU, $54.91\%$ TSR, and $51.66\%$ PCS. Further analysis shows that cross-view ranking, not candidate generation, is the main bottleneck under large viewpoint changes.\end{abstract}


---

## Overview

**Figure 1** illustrates the coarse-to-fine candidate evolution during inference. The initial coarse candidate is offset from the ground-truth box; successive Object Warp Refiner stages calibrate its geometry against prompt-local query evidence, and the Cross-view Reranker selects the final matched box.

<div align="center">
  <img src="figs/1.png" alt="Figure 1: coarse-to-fine candidate evolution" width="88%">
</div>

**Figure 2** presents the MCWNet architecture. The shared Coarse Semantic Encoder and two view-specific Fine Feature Pyramid branches feed the Prompt-conditioned Anchor Decoder, the stage1–stage3 Object Warp Refiner stages, and the Cross-view Reranker.

<div align="center">
  <img src="figs/2.png" alt="Figure 2: MCWNet model architecture" width="94%">
</div>

---

## Downloads

### Pretrained Models

| Model                | Task                | Description                                    | Link                                                                                              |
| :------------------- | :------------------ | :--------------------------------------------- | :------------------------------------------------------------------------------------------------ |
| `DroneAerial.pth`    | Drone-to-Satellite  | Best validation checkpoint trained on CVOGL    | [Download](https://drive.google.com/file/d/1r1sLfu3F5jZdlWJC5CskkFE_t1MqosFr/view?usp=drive_link) |
| `DroneAerial_MO.pth` | Drone-to-Satellite  | Best validation checkpoint trained on CVOGL-MO | [Download](https://drive.google.com/file/d/1eJF5O5szQyFWNx6KsB9EZP834DULy4tV/view?usp=drive_link) |
| `SVI.pth`            | Ground-to-Satellite | Best validation checkpoint trained on CVOGL    | [Download](https://drive.google.com/file/d/1_1u14Ypq1a9PBD4U_SPnXwpKjjYynqAM/view?usp=drive_link) |
| `SVI_MO.pth`         | Ground-to-Satellite | Best validation checkpoint trained on CVOGL-MO | [Download](https://drive.google.com/file/d/1Z-ffJTBdseBVhQ3SWwELB0s6KP0hBe_J/view?usp=drive_link) |

Place the downloaded weights under `saved_models/`:

```text
saved_models/
├── DroneAerial.pth
├── DroneAerial-MO.pth
├── SVI.pth
└── SVI-MO.pth
```

### Dataset

The CVOGL benchmark contains two object-level cross-view tasks:

- **Drone-to-Satellite** (`CVOGL_DroneAerial`): a 256×256 Drone query and a 1024×1024 satellite reference.
- **Ground-to-Satellite** (`CVOGL_SVI`): a 256×512 street-view query and a 1024×1024 satellite reference.

| Dataset  | Description                                         | Link                                                                                                     |
| :------- | :-------------------------------------------------- | :------------------------------------------------------------------------------------------------------- |
| CVOGL    | Original query/satellite images and split files     | [Download](https://drive.google.com/file/d/1WCwnK_rrU--ZOIQtmaKdR0TXcmtzU4cf/view?usp=sharing)           |
| CVOGL-MO | Multi-object test annotations (`*_test_merged.pth`) | Download from the official CVOGL-MO repository (git clone https://github.com/Sunny-Fresher/CVOGL-MO.git) |

After downloading the original CVOGL dataset, extract it under `data/`. To run the multi-object target-switching evaluation, download the CVOGL-MO files from the CVOGL-MO repository and move `CVOGL_DroneAerial_test_merged.pth` and `CVOGL_SVI_test_merged.pth` into the corresponding dataset directories in this repository (`data/CVOGL_DroneAerial/` and `data/CVOGL_SVI/`):

```text
data/
├── CVOGL_DroneAerial/
│   ├── CVOGL_DroneAerial_train.pth
│   ├── CVOGL_DroneAerial_val.pth
│   ├── CVOGL_DroneAerial_test.pth
│   ├── CVOGL_DroneAerial_test_merged.pth
│   ├── query/        # Drone query images
│   └── satellite/    # satellite reference images
└── CVOGL_SVI/
    ├── CVOGL_SVI_train.pth
    ├── CVOGL_SVI_val.pth
    ├── CVOGL_SVI_test.pth
    ├── CVOGL_SVI_test_merged.pth
    ├── query/        # Ground (street-view) query images
    └── satellite/    # satellite reference images
```

---

## Environment Setup

The reference environment used in the paper is:

- Ubuntu 20.04.6 LTS
- AMD Ryzen 9 5900X 12-Core Processor
- NVIDIA GeForce RTX 3090 (24 GB)
- Python 3.10.20

Create a Python 3.10 environment, install PyTorch with a CUDA build matching your driver, and then install the remaining dependencies:

```bash
conda create -n mcwnet python=3.10

conda activate mcwnet

pip install -r requirements.txt
```

Dependencies (`requirements.txt`): `torch==2.1.2`, `torchvision==0.16.2`, `numpy==1.26.4`, `opencv-python-headless==4.9.0.80`, `albumentations==2.0.8`, `matplotlib>=3.7,<4`.

---

## Training

MCWNet trains the two CVOGL tasks **separately**. The default hyperparameters follow the paper: 40 epochs, batch size 12, head learning rate 1e-4, fine-backbone learning rate 1e-5, and 2 warm-up epochs. All hyperparameters, candidate budgets (`--topk`), and checkpoints are selected on the validation split before test evaluation, and each ablation or Top-$K$ variant is retrained separately.

### Drone-to-Satellite

```bash
python src/train.py --data_name CVOGL_DroneAerial --checkpoint saved_models/DroneAerial.pth
```

### Ground-to-Satellite

```bash
python src/train.py --data_name CVOGL_SVI --checkpoint saved_models/SVI.pth
```

Key options (`python src/train.py --help` for the full list):

| Option          | Default                        | Description                              |
| :-------------- | :----------------------------- | :--------------------------------------- |
| `--data_root`   | `./data`                       | Dataset root directory                   |
| `--data_name`   | `CVOGL_DroneAerial`            | `CVOGL_DroneAerial` or `CVOGL_SVI`       |
| `--epochs`      | `40`                           | Main training epochs                     |
| `--batch_size`  | `12`                           | Batch size                               |
| `--lr`          | `1e-4`                         | Head learning rate                       |
| `--backbone_lr` | `1e-5`                         | Fine feature pyramid learning rate       |
| `--topk`        | `7`                            | Number of retained candidate regions     |
| `--checkpoint`  | `saved_models/MCWNet_best.pth` | Path to save the best validation weights |

### Evaluation

Evaluate a trained checkpoint on the validation or test split:

```bash
# Drone-to-Satellite
python src/train.py --data_name CVOGL_DroneAerial --eval --resume saved_models/DroneAerial.pth --split test

# Ground-to-Satellite
python src/train.py --data_name CVOGL_SVI --eval --resume saved_models/SVI.pth --split test
```

Reported metrics include `iou`, `acc25`, `acc50`, and candidate-level `oracle_*` / `selection_*` diagnostics.

---

## Inference

`src/demo.py` runs a single sample through MCWNet and exports the candidate lifecycle as a sequence of images (point prompt, ground truth, coarse Top-$K$ candidates, stage3/stage1 refinement, and the final reranked prediction).

```bash
python src/demo.py --data_name CVOGL_DroneAerial --split test --index 0 --checkpoint saved_models/DroneAerial.pth --save_dir vis
```

This writes `01_query_point_prompt.png` … `06_final_reranked_prediction.png` into `vis/`.

| Option         | Default                        | Description                        |
| :------------- | :----------------------------- | :--------------------------------- |
| `--data_name`  | `CVOGL_DroneAerial`            | `CVOGL_DroneAerial` or `CVOGL_SVI` |
| `--split`      | `test`                         | `train`, `val`, or `test`          |
| `--index`      | `0`                            | Sample index within the split      |
| `--checkpoint` | `saved_models/MCWNet_best.pth` | Checkpoint to load                 |
| `--save_dir`   | `vis`                          | Output directory                   |

## Object-click sensitivity experiment

Download the CVOGL-MO annotations and place them under the matching dataset directory:

```text
data/CVOGL_DroneAerial/CVOGL_DroneAerial_train_expand.pth
data/CVOGL_DroneAerial/CVOGL_DroneAerial_test_merged.pth
data/CVOGL_SVI/CVOGL_SVI_train_expand.pth
data/CVOGL_SVI/CVOGL_SVI_test_merged.pth
```

The images remain in the existing `query/` and `satellite/` directories.

### Train on CVOGL-MO

```bash
python src/train.py --data_name CVOGL-MO_DroneAerial --checkpoint saved_models/CVOGL-MO_DroneAerial.pth
python src/train.py --data_name CVOGL-MO_SVI --checkpoint saved_models/CVOGL-MO_SVI.pth

# MCWNet + CVMCL
python cvmcl/train.py --data_name CVOGL-MO_DroneAerial --checkpoint saved_models/DroneAerial_MO.pth
python cvmcl/train.py --data_name CVOGL-MO_SVI --checkpoint saved_models/SVI_MO.pth
```

Training automatically uses the expanded CVOGL-MO training annotations.

### Point-sensitivity inference

Run `point_sensitivity.py` with an original CVOGL checkpoint or a CVOGL-MO checkpoint:

```bash
python src/point_sensitivity.py --data_name CVOGL-MO_DroneAerial --checkpoint saved_models/CVOGL-MO_DroneAerial.pth
python src/point_sensitivity.py --data_name CVOGL-MO_SVI --checkpoint saved_models/CVOGL-MO_SVI.pth
```

The script evaluates SelfIoU, Target-Switch Rate (TSR), and Prompt Consistency Score (PCS), and saves the detailed report to `results/<data_name>.json`. Use `--max_samples N` for a quick run, `--batch_size N` to control memory, or `--results PATH` to change the output path.
