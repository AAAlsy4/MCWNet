# PCWNet

**Probabilistic Coarse-to-Fine Warp Network for Cross-View Object Geo-Localization**

Official implementation of the paper *PCWNet: Probabilistic Coarse-to-Fine Warp Network for Cross-View Object Geo-Localization*.

---

## Abstract

> Cross-view object geo-localization (CVOGL) seeks the satellite-image bounding box of an object indicated by a point prompt in a Ground or Drone query. Viewpoint, scale, and appearance changes can leave several satellite regions equally plausible. Existing one-shot pipelines nevertheless commit to a single location without the chance for correction. We propose the Probabilistic Coarse-to-Fine Warp Network (PCWNet), drawing its order of reasoning from remote-sensing image registration. The Prompt-conditioned Anchor Decoder does not treat the strongest anchor as a final answer; it retains the Top-$K$ distinct modes of the anchor score distribution. Each mode carries an object state with center, size, and a learned confidence score, which the Object Warp Refiner updates through candidate-conditioned local correlations across the feature pyramid. Only after these updates does the Cross-view Reranker compare prompt-local interactions, anchor evidence, geometry, confidence, and refinement history. In this way, PCWNet turns CVOGL into the progressive verification and calibration of multiple hypotheses. On the CVOGL test split, Drone-to-Satellite reaches $80.68\%$ Acc@0.25 and $71.74\%$ Acc@0.50, while Ground-to-Satellite reaches $52.31\%$ Acc@0.25 and $45.84\%$ Acc@0.50.

---

## Overview

**Figure 1** shows an inference example of the coarse-to-fine candidate evolution. The initial coarse candidate is offset from the ground-truth box; the successive Object Warp Refiner stages correct its geometry, and the Cross-view Reranker selects the final corrected candidate.

<div align="center">
  <img src="figs/1.png" alt="Figure 1: coarse-to-fine candidate evolution" width="88%">
</div>

**Figure 2** presents the PCWNet model architecture. The shared Coarse Semantic Encoder and the two Fine Feature Pyramid branches feed the Prompt-conditioned Anchor Decoder, the stage1–stage3 Object Warp Refiner stages, and the Cross-view Reranker.

<div align="center">
  <img src="figs/2.png" alt="Figure 2: PCWNet model architecture" width="94%">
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

| Dataset | Link                                                                                           |
| :------ | :--------------------------------------------------------------------------------------------- |
| CVOGL   | [Download](https://drive.google.com/file/d/1WCwnK_rrU--ZOIQtmaKdR0TXcmtzU4cf/view?usp=sharing) |

After downloading, extract it so that the directory layout matches:

```text
data/
├── CVOGL_DroneAerial/
│   ├── CVOGL_DroneAerial_train.pth
│   ├── CVOGL_DroneAerial_val.pth
│   ├── CVOGL_DroneAerial_test.pth
│   ├── query/        # Drone query images
│   └── satellite/    # satellite reference images
└── CVOGL_SVI/
    ├── CVOGL_SVI_train.pth
    ├── CVOGL_SVI_val.pth
    ├── CVOGL_SVI_test.pth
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

Create a Python 3.10 environment and install PyTorch with a CUDA build that matches your driver, then install the remaining dependencies:

```bash
conda create -n pcwnet python=3.10

conda activate pcwnet

pip install -r requirements.txt
```

Dependencies (`requirements.txt`): `torch>=2.1`, `torchvision>=0.16`, `numpy`, `opencv-python-headless`, `albumentations`, `matplotlib`.

---

## Training

PCWNet trains the two CVOGL tasks **separately**. The default hyperparameters follow the paper: 40 epochs, batch size 12, head learning rate 1e-4, backbone learning rate 1e-5 and 2 warm-up epochs.

### Drone-to-Satellite

```bash
python src/train.py --data_name CVOGL_DroneAerial --checkpoint saved_models/DroneAerial.pth
```

### Ground-to-Satellite

```bash
python src/train.py --data_name CVOGL_SVI --checkpoint saved_models/SVI.pth
```

Key options (`python src/train.py --help` for the full list):

| Option          | Default                        | Description                             |
| :-------------- | :----------------------------- | :-------------------------------------- |
| `--data_root`   | `./data`                       | Dataset root directory                  |
| `--data_name`   | `CVOGL_DroneAerial`            | `CVOGL_DroneAerial` or `CVOGL_SVI`      |
| `--epochs`      | `40`                           | Main training epochs                    |
| `--batch_size`  | `12`                           | Batch size                              |
| `--lr`          | `1e-4`                         | Head learning rate                      |
| `--backbone_lr` | `1e-5`                         | Fine feature pyramid learning rate      |
| `--topk`        | `7`                            | Number of retained candidate hypotheses |
| `--checkpoint`  | `saved_models/PCWNet_best.pth` | Where the best checkpoint is saved      |

### Evaluation

Evaluate a trained checkpoint on the validation or test split:

```bash
# Drone-to-Satellite
python src/train.py --data_name CVOGL_DroneAerial --eval --resume saved_models/DroneAerial.pth --split test

# Ground-to-Satellite
python src/train.py --data_name CVOGL_SVI --eval --resume saved_models/SVI.pth --split test
```

Reported metrics include `iou`, `acc25`, `acc50`, and the candidate-level `oracle_*` / `selection_*` diagnostics.

---

## Inference

`src/demo.py` runs a single sample through the model and exports the candidate lifecycle as a set of images (point prompt, ground truth, coarse Top-K candidates, stage3/stage1 refinement, and the final reranked prediction).

```bash
python src/demo.py --data_name CVOGL_DroneAerial --split test --index 0 --checkpoint saved_models/DroneAerial.pth --save_dir vis
```

This writes `01_query_point_prompt.png` … `06_final_reranked_prediction.png` into `vis/`.

| Option         | Default                        | Description                        |
| :------------- | :----------------------------- | :--------------------------------- |
| `--data_name`  | `CVOGL_DroneAerial`            | `CVOGL_DroneAerial` or `CVOGL_SVI` |
| `--split`      | `test`                         | `train`, `val`, or `test`          |
| `--index`      | `0`                            | Sample index within the split      |
| `--checkpoint` | `saved_models/PCWNet_best.pth` | Checkpoint to load                 |
| `--save_dir`   | `vis`                          | Output directory                   |

## Object-click sensitivity experiment

`src/point_sensitivity.py` has two modes selected by `--mode`. This experiment
measures whether changing the clicked object changes the predicted satellite box.
It does not evaluate localization correctness and requires no new satellite labels.

Generation uses the official **Grounding DINO Base** (Swin-B) weights from
[IDEA Research](https://huggingface.co/IDEA-Research/grounding-dino-base),
the open-set detector described in the [ECCV 2024 paper](https://arxiv.org/abs/2303.05499).
Its open vocabulary includes buildings, unlike standard COCO detector classes.
Detection accuracy on these query images still needs inspection; no detector
guarantees that every selected box is a distinct real object.

Generate paired clicks from the original test split:

```bash
python src/point_sensitivity.py --mode generate --data_name CVOGL_DroneAerial --text "building." --preview_dir vis/drone_point_pairs
```

The first run downloads the detector. `--detector` also accepts a local model
directory. For an initial trial, add `--max_samples 20`. By default, each pair
contains two same-label boxes with confidence >= 0.4, area >= 0.5% of the query,
center separation >= 30% of the image diagonal, and intersection <= 10% of the
smaller box. The farthest qualifying pair is selected. Images without a valid
pair are skipped and recorded; fixed-coordinate clicks are never substituted.
Use `--text`, `--box_threshold`, `--text_threshold`, `--min_area`,
`--min_distance`, and `--max_overlap` to control generation. Inspect the previews
before fixing the generated file for all comparison methods.

Evaluate the frozen PCWNet checkpoint on those clicks:

```bash
python src/point_sensitivity.py --mode evaluate --data_name CVOGL_DroneAerial --checkpoint saved_models/DroneAerial.pth
```

For Ground-to-Satellite, use `--data_name CVOGL_SVI` in both commands and
`--checkpoint saved_models/SVI.pth` for evaluation. Evaluation does not require
Transformers or the detection model. The checkpoint's candidate budget is preserved
unless `--topk` is provided.

Default paired-file path: `data/<data_name>/<data_name>_point_pairs.pth`.
Override with `--pairs_pth`; override the original test metadata with `--source_pth`.
The saved dictionary contains `records` (two original eight-field CVOGL records
per pair with updated pixel click coordinates), `pairs` (record indices, source
index, query dimensions, detector boxes/scores/labels), generation settings,
and skipped records. `records` retains the original satellite-box fields only
for format compatibility; these fields are not labels for the new clicks and
are never used by this evaluation. The dictionary itself is not a standard
RSDataset split; other baselines can read its `records` and `pairs` directly.

Evaluation saves per-pair clicks, both normalized satellite predictions, and
their IoU in `<pairs_pth stem>.results.json` (override with `--results`). It reports
mean/median/std IoU and fractions with IoU >= 0.5/0.9. Lower pair IoU indicates
greater response to the changed click. Reuse exactly the same paired file for
all baselines and report the processed/retained sample counts.
