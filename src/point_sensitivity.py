"""Evaluate CVOGL-MO with an existing MCWNet checkpoint."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from itertools import combinations, permutations
from dataclasses import fields
from pathlib import Path
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.data_loader import SUPPORTED_DATASETS, get_dataset_spec

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_root", default="data")
    parser.add_argument("--data_name", default="CVOGL_DroneAerial",
                        choices=SUPPORTED_DATASETS)
    parser.add_argument("--source_pth", help="Defaults to <base_name>_test_merged.pth")
    parser.add_argument("--checkpoint", required=True, help="Existing MCWNet checkpoint")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--cpu_threads", type=int, default=4)
    parser.add_argument("--max_samples", type=int, default=-1,
                        help="First N complete scenes; -1 means all")
    parser.add_argument("--pair_order", choices=["ordered", "unordered"], default="ordered",
                        help="Both switch directions, or i<j in metadata order")
    parser.add_argument("--print_freq", type=int, default=100)
    parser.add_argument("--topk", type=int, default=None,
                        help="Override candidate budget; default preserves checkpoint config")
    parser.add_argument("--results", help="Defaults to results/<data_name>.json")
    args = parser.parse_args(argv)
    if args.max_samples != -1 and args.max_samples < 1:
        parser.error("--max_samples must be -1 or positive")
    if args.topk is not None and args.topk < 1:
        parser.error("--topk must be positive")
    if args.batch_size < 1 or args.cpu_threads < 1:
        parser.error("--batch_size and --cpu_threads must be positive")
    spec = get_dataset_spec(args.data_name)
    directory = Path(args.data_root) / spec.base_name
    args.source_pth = Path(args.source_pth or directory / f"{spec.base_name}_test_merged.pth")
    args.results = Path(args.results or Path("results") / f"{args.data_name}.json")
    if args.results.resolve() in {args.source_pth.resolve(), Path(args.checkpoint).resolve()}:
        parser.error("--results must not overwrite input files")
    return args


def load_pth(path):
    # Trusted CVOGL metadata contains NumPy objects, requiring full loading.
    return torch.load(path, map_location="cpu", weights_only=False)


def read_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def image_tensor(image):
    array = (np.asarray(image).astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(array)).permute(2, 0, 1)


def pixel_prompt_map(click_xy, height, width, device):
    """Match original dataset's int(pixel coordinate) without round-trip rounding."""
    x, y = (int(float(value)) for value in click_xy)
    if not (0 <= x < width and 0 <= y < height):
        raise ValueError(f"Click {click_xy} is outside query dimensions {(width, height)}")
    yy, xx = torch.meshgrid(torch.arange(height, device=device, dtype=torch.float32),
                            torch.arange(width, device=device, dtype=torch.float32), indexing="ij")
    return torch.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (0.02 * (height ** 2 + width ** 2)))


def iou_xyxy(first, second):
    a, b = np.asarray(first, dtype=np.float64), np.asarray(second, dtype=np.float64)
    intersection = np.maximum(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0).prod()
    union = np.maximum(a[2:] - a[:2], 0).prod() + np.maximum(b[2:] - b[:2], 0).prod() - intersection
    return float(intersection / max(float(union), 1e-12))


def load_model(args, device):
    from model.MCWNet import MCWNet, MCWNetConfig

    checkpoint = load_pth(args.checkpoint)
    saved = checkpoint.get("config", {})
    valid = {field.name for field in fields(MCWNetConfig)}
    values = {key: value for key, value in saved.items() if key in valid}
    if args.topk is not None:
        values["topk"] = args.topk
    if "query_patch_scales" not in values:
        values["query_patch_scales"] = get_dataset_spec(args.data_name).query_patch_scales
    model = MCWNet(MCWNetConfig(**values)).to(device)
    model.load_state_dict(checkpoint.get("state_dict", checkpoint))
    return model.eval()


def group_mo_records(records):
    """A scene is one fixed query/reference image pair, not just a scene ID."""
    groups = defaultdict(list)
    for index, record in enumerate(records):
        if len(record) != 8:
            raise ValueError(f"Record {index}: expected 8 CVOGL fields")
        click, box = np.asarray(record[4], dtype=float), np.asarray(record[5], dtype=float)
        if click.shape != (2,) or box.shape != (4,) or not np.isfinite(click).all() or not np.isfinite(box).all():
            raise ValueError(f"Record {index}: invalid click or target box")
        if (box[2:] <= box[:2]).any():
            raise ValueError(f"Record {index}: target box has nonpositive size")
        groups[(str(record[1]), str(record[2]))].append(index)
    return groups


def metrics(scene_predictions, pair_order="ordered"):
    """Equations (17)-(19), globally pair-weighted, reported as percentages.

    Ordered pairs include both i->j and j->i. Unordered pairs use metadata i<j,
    where only j is the switched target for Eq. (18). No averaging per scene.
    """
    pair_rows = []
    for scene in scene_predictions:
        objects = scene["objects"]
        enumerate_pairs = permutations if pair_order == "ordered" else combinations
        for a, b in enumerate_pairs(objects, 2):
            overlap = iou_xyxy(a["prediction"], b["prediction"])
            target_iou = iou_xyxy(b["prediction"], b["target"])
            pair_rows.append({"query": scene["query"], "reference": scene["reference"],
                              "from_record": a["record_index"], "to_record": b["record_index"],
                              "self_iou": overlap, "shifted_target_iou": target_iou,
                              "switch_success": bool(target_iou >= 0.5)})
    if not pair_rows:
        raise ValueError("No scenes with two or more annotated objects")
    self_iou = float(np.mean([row["self_iou"] for row in pair_rows]))
    tsr = float(np.mean([row["switch_success"] for row in pair_rows]))
    return {"SelfIoU_percent": 100 * self_iou, "TSR_percent": 100 * tsr,
            "PCS_percent": 100 * tsr * (1 - self_iou),
            "num_switch_pairs": len(pair_rows)}, pair_rows


def evaluate(args, device, model=None):
    """Evaluate existing weights on all real object switches in CVOGL-MO."""
    records = load_pth(args.source_pth)
    if not isinstance(records, (list, tuple)) or not records:
        raise ValueError("Expected a nonempty CVOGL-MO test_merged record list")
    groups = group_mo_records(records)
    eligible = [(key, indices) for key, indices in groups.items() if len(indices) >= 2]
    selected = eligible if args.max_samples == -1 else eligible[:args.max_samples]
    if not selected:
        raise ValueError("No multi-object scenes available")
    # Validate image paths before expensive model construction/inference.
    spec = get_dataset_spec(args.data_name)
    directory = Path(args.data_root) / spec.base_name
    for (query_name, reference_name), _ in selected:
        for subdir, filename in (("query", query_name), ("satellite", reference_name)):
            path = directory / subdir / filename
            if not path.is_file():
                raise FileNotFoundError(path)
    model = model if model is not None else load_model(args, device)
    model.eval()
    scenes = []
    expected_query = (spec.query_hw[1], spec.query_hw[0])
    for scene_index, ((query_name, reference_name), indices) in enumerate(selected):
        query = read_rgb(directory / "query" / query_name)
        reference = read_rgb(directory / "satellite" / reference_name)
        if query.size != expected_query or reference.size != (1024, 1024):
            raise ValueError(f"Unexpected input sizes for {query_name}: query={query.size}, reference={reference.size}")
        query_tensor, reference_tensor = image_tensor(query), image_tensor(reference)
        objects = []
        for start in range(0, len(indices), args.batch_size):
            batch_indices = indices[start:start + args.batch_size]
            prompts = torch.stack([pixel_prompt_map(records[i][4], query.height, query.width, device) for i in batch_indices])
            count = len(batch_indices)
            with torch.inference_mode():
                boxes = model(query_tensor[None].to(device).repeat(count, 1, 1, 1),
                              reference_tensor[None].to(device).repeat(count, 1, 1, 1), prompts)["boxes"].detach().cpu().numpy()
            if boxes.shape != (count, 4) or not np.isfinite(boxes).all() or (boxes[:, 2:] <= boxes[:, :2]).any():
                raise ValueError(f"Invalid model boxes in scene {query_name}")
            for record_index, prediction in zip(batch_indices, boxes):
                # Match author's test_epoch: clamp pixel GT to [0, img_size-1].
                target = np.clip(np.asarray(records[record_index][5], dtype=float), 0, 1023) / 1024
                objects.append({"record_index": record_index,
                                "click_xy": [float(v) for v in records[record_index][4]],
                                "prediction": prediction.tolist(), "target": target.tolist()})
        scenes.append({"query": query_name, "reference": reference_name, "objects": objects})
        if (scene_index + 1) % max(args.print_freq, 1) == 0:
            print(f"[{scene_index + 1}/{len(selected)}] scenes inferred", flush=True)
    summary, pair_rows = metrics(scenes, args.pair_order)
    summary.update({"num_scenes": len(scenes), "num_objects": sum(len(scene["objects"]) for scene in scenes),
                    "total_source_records": len(records), "total_source_scenes": len(groups),
                    "singleton_scenes_excluded": sum(len(ids) < 2 for ids in groups.values())})
    report = {"protocol": "CVOGL-MO, C1, equations 17-19", "data_name": args.data_name,
              "source_pth": str(args.source_pth), "checkpoint": str(args.checkpoint),
              "pair_order": args.pair_order, "partial_evaluation": len(selected) < len(eligible),
              "training": "Existing checkpoint only; no retraining or CVOGL-MO fine-tuning",
              "topk_override": args.topk, "batch_size": args.batch_size,
              "summary": summary, "scenes": scenes, "switch_pairs": pair_rows}
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("Method | Task | SelfIoU (%) | TSR (%) | PCS (%)")
    print(f"MCWNet | {args.data_name} | {summary['SelfIoU_percent']:.2f} | {summary['TSR_percent']:.2f} | {summary['PCS_percent']:.2f}")
    print(f"Saved results: {args.results}")
    return report


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(args.cpu_threads)
    print(f"CVOGL-MO device={device}", flush=True)
    evaluate(args, device)


if __name__ == "__main__":
    main()
