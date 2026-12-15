# MCWNet

**Matching-Based Coarse-to-Fine Warp Network for Cross-View Object Geo-Localization**

Official implementation of the paper *MCWNet: Matching-Based Coarse-to-Fine Warp Network for Cross-View Object Geo-Localization*.

---

## Abstract

> Point-prompted cross-view object geo-localization must identify the satellite counterpart of the clicked object, including when several objects share the same query--reference image pair. Accurate prediction of the originally annotated object alone does not establish this correspondence: a model can rely on scene-level cues and remain insensitive to a changed target. We study matching-based candidate selection with the Matching-Based Coarse-to-Fine Warp Network (MCWNet). A Prompt-conditioned Anchor Decoder retains multiple candidate regions, an Object Warp Refiner updates each candidate using local cross-view correlations, and a Cross-view Reranker compares prompt-local evidence before final selection. On the original CVOGL test sets, MCWNet achieves $80.68\%/71.74\%$ Acc@0.25/Acc@0.50 for Drone-to-Satellite and $52.31\%/45.84\%$ for Ground-to-Satellite. Under the CVOGL-MO target-switching protocol, MCWNet reaches $40.59\%$ Target-Switch Rate and $35.84\%$ Prompt Consistency Score on Drone queries, while Ground queries remain at $17.50\%$ Target-Switch Rate.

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

| Model             | Task                | Description                | Link                                                                                              |
| :---------------- | :------------------ | :------------------------- | :------------------------------------------------------------------------------------------------ |
| `DroneAerial.pth` | Drone-to-Satellite  | Best validation checkpoint | [Download](https://drive.google.com/file/d/1r1sLfu3F5jZdlWJC5CskkFE_t1MqosFr/view?usp=drive_link) |
| `SVI.pth`         | Ground-to-Satellite | Best validation checkpoint | [Download](https://drive.google.com/file/d/1_1u14Ypq1a9PBD4U_SPnXwpKjjYynqAM/view?usp=drive_link) |

Place the downloaded weights under `saved_models/`:

```text
saved_models/
├── DroneAerial.pth
└── SVI.pth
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

### CVOGL-MO Table IV (existing checkpoints, no training)

Move the two required annotation files downloaded from the CVOGL-MO repository into `data/`:

- `data/CVOGL_DroneAerial/CVOGL_DroneAerial_test_merged.pth`
- `data/CVOGL_SVI/CVOGL_SVI_test_merged.pth`

The `train_expand.pth` files are not needed. Images come from the existing `query/` and `satellite/` directories. This evaluation uses real annotated objects; Grounding DINO and Transformers are not required.

```bash
python src/point_sensitivity.py --data_name CVOGL_DroneAerial --checkpoint saved_models/DroneAerial.pth
python src/point_sensitivity.py --data_name CVOGL_SVI --checkpoint saved_models/SVI.pth
```

The script groups annotations by **both query and satellite image filenames**, predicts each clicked object once, and then evaluates all within-scene object switches following Eqs. (17)–(19) of the CVOGL-MO paper:

- **SelfIoU**: mean IoU between predictions for two different object clicks in the same scene.
- **TSR**: fraction of switches whose destination prediction achieves IoU >= 0.5 with the destination object's satellite ground truth.
- **PCS**: `TSR * (1 - SelfIoU)`, computed from fractional aggregate metrics.

All three metrics are printed as percentages and weighted by object switches rather than averaged per scene. RGB/ImageNet normalization and integer-pixel Gaussian click maps follow the original dataset conventions; target boxes are clipped to `[0, 1023]`.

The default `--pair_order ordered` enumerates both `i -> j` and `j -> i` to avoid annotation-order dependence; pass `--pair_order unordered` to evaluate `i < j` with `j` as the destination. The complete sets contain 450 Drone scenes (1,091 objects / 1,732 directed switches) and 343 Ground scenes (828 objects / 1,314 directed switches), without detector-based filtering or farthest-pair selection.

Reports are saved to `results/<data_name>.json`, including per-object predictions/targets, all switch pairs, and aggregate metrics. Use `--results` to override the output path, `--source_pth` to override the annotation file, `--max_samples N` for partial smoke tests, `--batch_size` to control inference memory, and `--cpu_threads` (default `4`) for CPU evaluation.

These commands evaluate MCWNet trained on the original CVOGL training splits without CVOGL-MO fine-tuning or CVMCL.
