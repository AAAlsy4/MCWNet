"""Generate object clicks with Grounding DINO, or evaluate paired-prompt IoU."""
from __future__ import annotations

import argparse
import inspect
import json
import math
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
DETECTOR_ID = "IDEA-Research/grounding-dino-base"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=["generate", "evaluate"])
    parser.add_argument("--data_root", default="data")
    parser.add_argument("--data_name", default="CVOGL_DroneAerial", choices=["CVOGL_DroneAerial", "CVOGL_SVI"])
    parser.add_argument("--source_pth", help="Original test.pth; defaults to the dataset test split")
    parser.add_argument("--pairs_pth", help="Paired-click file written/read by the two modes")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max_samples", type=int, default=-1, help="First N source records/pairs; -1 means all")
    parser.add_argument("--print_freq", type=int, default=25)
    parser.add_argument("--detector", default=DETECTOR_ID, help="Official HF ID or local Grounding DINO directory")
    parser.add_argument("--text", default="building.", help="Period-separated categories: 'building. vehicle.'")
    parser.add_argument("--box_threshold", type=float, default=0.4)
    parser.add_argument("--text_threshold", type=float, default=0.3)
    parser.add_argument("--min_area", type=float, default=0.005, help="Minimum box area / query area")
    parser.add_argument("--min_distance", type=float, default=0.3, help="Minimum center distance / query diagonal")
    parser.add_argument("--max_overlap", type=float, default=0.1, help="Maximum intersection / smaller box area")
    parser.add_argument("--allow_mixed_classes", action="store_true")
    parser.add_argument("--preview_dir", help="Optional annotated query images for inspection")
    parser.add_argument("--checkpoint", help="PCWNet checkpoint, required for evaluate")
    parser.add_argument("--topk", type=int, default=None, help="Override candidate budget; default preserves checkpoint config")
    parser.add_argument("--results", help="Evaluation JSON path; default is beside pairs_pth")
    args = parser.parse_args(argv)
    if args.max_samples != -1 and args.max_samples < 1:
        parser.error("--max_samples must be -1 or positive")
    for name in ("box_threshold", "text_threshold", "min_area", "min_distance", "max_overlap"):
        if not 0 <= getattr(args, name) <= 1:
            parser.error(f"--{name} must be in [0, 1]")
    if args.topk is not None and args.topk < 1:
        parser.error("--topk must be positive")
    if args.mode == "evaluate" and not args.checkpoint:
        parser.error("--checkpoint is required for evaluate")
    if not args.text.strip(" ."):
        parser.error("--text must contain a category")
    directory = Path(args.data_root) / args.data_name
    args.source_pth = Path(args.source_pth or directory / f"{args.data_name}_test.pth")
    args.pairs_pth = Path(args.pairs_pth or directory / f"{args.data_name}_point_pairs.pth")
    args.results = Path(args.results or args.pairs_pth.with_suffix(".results.json"))
    if args.mode == "generate" and args.source_pth.resolve() == args.pairs_pth.resolve():
        parser.error("--pairs_pth must not overwrite --source_pth")
    if args.mode == "evaluate" and args.results.resolve() in {args.pairs_pth.resolve(), Path(args.checkpoint).resolve()}:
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


def build_prompt_map(point_xy, grid_h, grid_w, device):
    """Normalized XY to the integer-pixel Gaussian used by RSDataset."""
    x, y = point_xy
    center_x = min(int(x * grid_w), grid_w - 1)
    center_y = min(int(y * grid_h), grid_h - 1)
    ys = torch.arange(grid_h, device=device, dtype=torch.float32)
    xs = torch.arange(grid_w, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    sigma = 0.1 * math.hypot(grid_h, grid_w)
    return torch.exp(-((yy - center_y) ** 2 + (xx - center_x) ** 2) / (2 * sigma ** 2))


def iou_xyxy(first, second):
    a, b = np.asarray(first, dtype=np.float64), np.asarray(second, dtype=np.float64)
    intersection = np.maximum(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0).prod()
    union = np.maximum(a[2:] - a[:2], 0).prod() + np.maximum(b[2:] - b[:2], 0).prod() - intersection
    return float(intersection / max(float(union), 1e-12))


class GroundingDetector:
    """Official IDEA Grounding DINO Base, through Transformers."""

    def __init__(self, args, device):
        try:
            from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        except ImportError as error:
            raise RuntimeError("Generate requires: pip install -r requirements-point-sensitivity.txt") from error
        self.processor = AutoProcessor.from_pretrained(args.detector)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(args.detector).to(device).eval()
        self.device, self.args = device, args

    def detect(self, image):
        text = self.args.text.strip().lower().rstrip(".") + "."
        inputs = self.processor(images=image, text=text, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            outputs = self.model(**inputs)
        postprocess = self.processor.post_process_grounded_object_detection
        # Transformers renamed box_threshold to threshold; accept either API.
        key = "threshold" if "threshold" in inspect.signature(postprocess).parameters else "box_threshold"
        result = postprocess(outputs, inputs.input_ids, **{key: self.args.box_threshold},
                             text_threshold=self.args.text_threshold, target_sizes=[(image.height, image.width)])[0]
        labels = result.get("text_labels", result.get("labels"))
        if labels is None or any(not isinstance(label, str) for label in labels):
            raise RuntimeError("Detector did not return text labels; check Transformers version")
        return [{"box": box.tolist(), "score": float(score), "label": label.strip().lower()}
                for box, score, label in zip(result["boxes"].cpu(), result["scores"].cpu(), labels)]


def select_pair(detections, width, height, args):
    """Choose the farthest valid pair; overlapping/nested boxes are rejected."""
    candidates = []
    for item in detections:
        box = np.asarray(item["box"], dtype=np.float64).copy()
        if not np.isfinite(box).all() or not math.isfinite(item["score"]):
            continue
        box[0::2] = np.clip(box[0::2], 0, width)
        box[1::2] = np.clip(box[1::2], 0, height)
        size = box[2:] - box[:2]
        if (size <= 0).any() or size.prod() < args.min_area * width * height or item["score"] < args.box_threshold:
            continue
        candidates.append({**item, "box": box.tolist(), "center": ((box[:2] + box[2:]) / 2).tolist()})
    best, best_key = None, None
    for i, a in enumerate(candidates):
        for b in candidates[i + 1:]:
            if not args.allow_mixed_classes and a["label"] != b["label"]:
                continue
            ba, bb = np.asarray(a["box"]), np.asarray(b["box"])
            intersection = np.maximum(np.minimum(ba[2:], bb[2:]) - np.maximum(ba[:2], bb[:2]), 0).prod()
            smaller_area = min(np.prod(ba[2:] - ba[:2]), np.prod(bb[2:] - bb[:2]))
            if intersection / smaller_area > args.max_overlap:
                continue
            distance = float(np.linalg.norm(np.asarray(a["center"]) - b["center"]) / math.hypot(width, height))
            if distance < args.min_distance:
                continue
            key = (distance, min(a["score"], b["score"]))
            if best_key is None or key > best_key:
                best, best_key = (a, b), key
    return best


def preview(image, selected, path):
    image = image.copy()
    draw = ImageDraw.Draw(image)
    for index, (item, color) in enumerate(zip(selected, ("red", "cyan"))):
        draw.rectangle(item["box"], outline=color, width=2)
        x, y = item["center"]
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)
        draw.text((item["box"][0], item["box"][1]), f'{index + 1}: {item["label"]} {item["score"]:.2f}', fill=color)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def generate(args, device, detector=None):
    source = load_pth(args.source_pth)
    if not isinstance(source, (list, tuple)) or not source:
        raise ValueError("--source_pth must contain a nonempty list of original CVOGL records")
    detector = detector if detector is not None else GroundingDetector(args, device)
    records, pairs, skipped, cache = [], [], [], {}
    count = len(source) if args.max_samples == -1 else min(len(source), args.max_samples)
    for index, record in enumerate(source[:count]):
        if len(record) != 8:
            raise ValueError(f"Source record {index} has {len(record)} fields; expected 8")
        query_name, reference_name = str(record[1]), str(record[2])
        image = read_rgb(Path(args.data_root) / args.data_name / "query" / query_name)
        if query_name not in cache:
            cache[query_name] = select_pair(detector.detect(image), image.width, image.height, args)
        selected = cache[query_name]
        if selected is None:
            skipped.append({"source_index": index, "query": query_name, "reason": "no_valid_object_pair"})
        else:
            indices = []
            for item in selected:
                copied = list(record)
                # Original 8-field layout; inherited satellite box is not used as GT.
                copied[4] = [int(item["center"][0]), int(item["center"][1])]
                indices.append(len(records))
                records.append(copied)
            pairs.append({"source_index": index, "query": query_name, "reference": reference_name,
                          "record_indices": indices, "query_size": [image.width, image.height], "objects": list(selected)})
            if args.preview_dir:
                preview(image, selected, Path(args.preview_dir) / f"{index:05d}.jpg")
        if (index + 1) % max(args.print_freq, 1) == 0:
            print(f"[{index + 1}/{count}] pairs={len(pairs)} skipped={len(skipped)}", flush=True)
    payload = {
        "format": "pcwnet_point_pairs_v1", "data_name": args.data_name,
        "source_pth": str(args.source_pth), "detector": args.detector,
        "settings": {k: getattr(args, k) for k in ("text", "box_threshold", "text_threshold", "min_area", "min_distance", "max_overlap", "allow_mixed_classes")},
        "records": records, "pairs": pairs, "skipped": skipped, "processed": count,
        "note": "Satellite boxes are inherited placeholders, NOT ground truth for new clicks. Evaluate prompt response only.",
    }
    args.pairs_pth.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.pairs_pth)
    print(f"Saved {len(pairs)} pairs ({len(records)} records), skipped {len(skipped)}: {args.pairs_pth}")
    if not pairs:
        raise RuntimeError("No valid pairs found. File contains skip metadata; inspect detections and thresholds.")
    return payload


def load_model(args, device):
    from model.PCWNet import PCWNet, PCWNetConfig

    checkpoint = load_pth(args.checkpoint)
    saved = checkpoint.get("config", {})
    valid = {field.name for field in fields(PCWNetConfig)}
    values = {key: value for key, value in saved.items() if key in valid}
    if args.topk is not None:
        values["topk"] = args.topk
    if "query_patch_scales" not in values:
        values["query_patch_scales"] = (
            ((0.25, 0.25), (0.50, 0.30), (0.75, 0.40)) if args.data_name == "CVOGL_SVI" else ((0.25, 0.25),)
        )
    model = PCWNet(PCWNetConfig(**values)).to(device)
    model.load_state_dict(checkpoint.get("state_dict", checkpoint))
    return model.eval()


def evaluate(args, device, model=None):
    payload = load_pth(args.pairs_pth)
    if not isinstance(payload, dict) or payload.get("format") != "pcwnet_point_pairs_v1":
        raise ValueError("--pairs_pth must be created by --mode generate")
    if payload["data_name"] != args.data_name:
        raise ValueError("--data_name does not match the paired-click file")
    pairs = payload["pairs"] if args.max_samples == -1 else payload["pairs"][:args.max_samples]
    if not pairs:
        raise ValueError("No pairs to evaluate")
    model = model if model is not None else load_model(args, device)
    rows = []
    for index, pair in enumerate(pairs):
        query = read_rgb(Path(args.data_root) / args.data_name / "query" / pair["query"])
        reference = read_rgb(Path(args.data_root) / args.data_name / "satellite" / pair["reference"])
        if list(query.size) != pair["query_size"]:
            raise ValueError(f'Query dimensions changed since generation: {pair["query"]}')
        clicks = [payload["records"][i][4] for i in pair["record_indices"]]
        if len(clicks) != 2:
            raise ValueError("Each pair must contain exactly two clicks")
        prompts = torch.stack([build_prompt_map((x / query.width, y / query.height), query.height, query.width, device) for x, y in clicks])
        query_batch = image_tensor(query)[None].to(device).repeat(2, 1, 1, 1)
        reference_batch = image_tensor(reference)[None].to(device).repeat(2, 1, 1, 1)
        with torch.inference_mode():
            boxes = model(query_batch, reference_batch, prompts)["boxes"].detach().cpu().numpy()
        if boxes.shape != (2, 4) or not np.isfinite(boxes).all() or (boxes[:, 2:] <= boxes[:, :2]).any():
            raise ValueError(f"Invalid predicted boxes for source index {pair['source_index']}")
        rows.append({"source_index": pair["source_index"], "query": pair["query"], "reference": pair["reference"],
                     "clicks_xy": clicks, "predicted_boxes_xyxy_normalized": boxes.tolist(), "pair_iou": iou_xyxy(boxes[0], boxes[1])})
        if (index + 1) % max(args.print_freq, 1) == 0:
            print(f"[{index + 1}/{len(pairs)}] mean pair IoU={np.mean([r['pair_iou'] for r in rows]):.4f}", flush=True)
    ious = np.array([row["pair_iou"] for row in rows])
    summary = {"num_pairs": len(rows), "mean_pair_iou": float(ious.mean()), "median_pair_iou": float(np.median(ious)),
               "std_pair_iou": float(ious.std()), "min_pair_iou": float(ious.min()), "max_pair_iou": float(ious.max()),
               "fraction_iou_ge_0.5": float((ious >= 0.5).mean()), "fraction_iou_ge_0.9": float((ious >= 0.9).mean())}
    report = {"data_name": args.data_name, "pairs_pth": str(args.pairs_pth), "checkpoint": str(args.checkpoint),
              "topk_override": args.topk, "summary": summary, "samples": rows}
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved per-pair predictions and IoU: {args.results}")
    return report


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    print(f"mode={args.mode} device={device}", flush=True)
    generate(args, device) if args.mode == "generate" else evaluate(args, device)


if __name__ == "__main__":
    main()
