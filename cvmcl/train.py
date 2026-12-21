from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
import random
import sys
import time
from dataclasses import asdict
from typing import Dict, Iterable, List, Tuple
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cvmcl.loss import Criterion, LossConfig, aligned_iou, normalize_xyxy_boxes
from cvmcl.MCWNet import MCWNetConfig, MCWNet
from utils.data_loader import RSDataset, SUPPORTED_DATASETS, get_dataset_spec, load_pth_file


WARMUP_EPOCHS = 2


def parse_args() -> argparse.Namespace:
    """Parse command-line options for training or evaluation."""
    parser = argparse.ArgumentParser(description="Train MCWNet")
    parser.add_argument("--data_root", default="./data")
    parser.add_argument("--data_name", default="CVOGL_DroneAerial", choices=SUPPORTED_DATASETS)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=12)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--backbone_lr", type=float, default=1e-5)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--topk", type=int, default=7)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--checkpoint", default="saved_models/MCWNet_best.pth")
    parser.add_argument("--resume", default="")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--split", default="val", choices=["val", "test", "test_merged"])
    parser.add_argument("--print_freq", type=int, default=100)
    # CVMCL / SupCon contrastive learning options
    parser.add_argument(
        "--same_weight",
        type=float,
        default=0.0,
        help="Weight of contrastive loss (e.g., 0.2 or 0.5 for CVMCL)",
    )
    parser.add_argument(
        "--loss_type",
        default="same",
        choices=["same", "supcon"],
        help="Contrastive loss type: same (CVMCL) or supcon",
    )
    parser.add_argument(
        "--co_scene_k",
        type=int,
        default=2,
        help="Objects sampled per query image inside each batch when same_weight > 0",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def validate_args(args: argparse.Namespace) -> None:
    """Validate evaluation checkpoint and training schedule options."""
    if args.eval:
        if not args.resume:
            raise ValueError("--eval requires --resume")
        return
    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1")
    if args.lr <= 0 or args.backbone_lr <= 0 or args.min_lr < 0:
        raise ValueError("learning rates must be positive (--min_lr may be zero)")


def build_model(args: argparse.Namespace, enable_contrastive: bool | None = None) -> MCWNet:
    """Construct MCWNet with candidate reranking enabled for all datasets."""
    spec = get_dataset_spec(args.data_name)
    use_contrastive = (
        (args.same_weight != 0.0)
        if enable_contrastive is None
        else enable_contrastive
    )
    return MCWNet(MCWNetConfig(
        topk=args.topk,
        query_patch_scales=spec.query_patch_scales,
        enable_contrastive=use_contrastive,
    ))


def build_criterion(args: argparse.Namespace) -> Criterion:
    """Construct the training criterion with optional CVMCL / SupCon supervision."""
    return Criterion(LossConfig(
        same_weight=args.same_weight,
        loss_type=args.loss_type,
    ))


def build_optimizer(
    args: argparse.Namespace,
    model: MCWNet,
    lr: float | None = None,
    backbone_lr: float | None = None,
) -> torch.optim.Optimizer:
    """Create AdamW parameter groups with a separate fine-backbone learning rate."""
    head_lr = args.lr if lr is None else lr
    fine_backbone_lr = args.backbone_lr if backbone_lr is None else backbone_lr
    backbone_parameters = []
    head_parameters = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith(("query_fine_encoder.", "reference_fine_encoder.")):
            backbone_parameters.append(parameter)
        else:
            head_parameters.append(parameter)

    parameter_groups = [{"params": head_parameters, "lr": head_lr}]
    if backbone_parameters:
        parameter_groups.append(
            {"params": backbone_parameters, "lr": fine_backbone_lr}
        )
    return torch.optim.AdamW(
        parameter_groups,
        lr=head_lr,
    )


def build_scheduler(
    args: argparse.Namespace,
    optimizer: torch.optim.Optimizer,
    epochs: int | None = None,
    lr: float | None = None,
    warmup_epochs: int = WARMUP_EPOCHS,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Create a linear-warmup and cosine-decay learning-rate scheduler."""
    total_epochs = args.epochs if epochs is None else epochs
    base_lr = args.lr if lr is None else lr
    warmup = warmup_epochs
    warmup = min(max(warmup, 0), max(total_epochs - 1, 0))
    min_factor = min(max(args.min_lr / max(base_lr, 1e-12), 0.0), 1.0)

    def schedule(epoch: int) -> float:
        """Return the multiplicative learning-rate factor for one epoch."""
        if warmup and epoch < warmup:
            return (epoch + 1) / warmup
        decay_epochs = max(total_epochs - warmup - 1, 1)
        progress = min(max((epoch - warmup) / decay_epochs, 0.0), 1.0)
        cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
        return min_factor + (1.0 - min_factor) * float(cosine)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)


def extract_dataset_metadata(dataset: Dataset) -> Tuple[List[str], List[int]]:
    """Extract (query_name, scene_id) per dataset index for CVMCL / SupCon grouping."""
    n = len(dataset)
    raw_records = None
    for attr in ("images", "data_list", "samples", "annotations", "items", "records", "data"):
        if hasattr(dataset, attr):
            candidate = getattr(dataset, attr)
            if isinstance(candidate, (list, tuple)) and len(candidate) == n:
                raw_records = candidate
                break

    if raw_records is None:
        return [f"sample_{i}" for i in range(n)], list(range(n))

    query_names: List[str] = []
    scene_ids: List[int] = []
    qname_to_sid: Dict[str, int] = {}

    for idx, rec in enumerate(raw_records):
        qname = None
        sid = None
        if isinstance(rec, dict):
            qname = (
                rec.get("query_img")
                or rec.get("query_name")
                or rec.get("drone_img")
                or rec.get("image_name")
            )
            raw_sid = rec.get("idx") if "idx" in rec else rec.get("scene_id")
            if raw_sid is not None:
                try:
                    sid = int(raw_sid)
                except (TypeError, ValueError):
                    sid = None
        elif isinstance(rec, (list, tuple)) and len(rec) > 0:
            qname = str(rec[0])
            if len(rec) >= 6:
                try:
                    sid = int(rec[5])
                except (TypeError, ValueError):
                    sid = None

        if not qname:
            qname = f"sample_{idx}"
        qname = str(qname)
        if sid is None:
            if qname not in qname_to_sid:
                qname_to_sid[qname] = len(qname_to_sid)
            sid = qname_to_sid[qname]

        query_names.append(qname)
        scene_ids.append(sid)

    return query_names, scene_ids


def extract_click_xy_from_prompt(
    prompt: torch.Tensor, query_size: Tuple[int, int]
) -> torch.Tensor:
    """Recover pixel-space (x, y) click coordinates from the Gaussian prompt map."""
    prompt_2d = prompt[:, 0] if prompt.ndim == 4 else prompt
    b, hp, wp = prompt_2d.shape
    hq, wq = int(query_size[0]), int(query_size[1])
    flat_idx = prompt_2d.view(b, -1).argmax(dim=-1)
    py = (flat_idx // wp).float()
    px = (flat_idx % wp).float()
    cx = (px + 0.5) * (wq / max(wp, 1))
    cy = (py + 0.5) * (hq / max(hp, 1))
    return torch.stack((cx, cy), dim=-1)


class CoSceneBatchSampler(Sampler[List[int]]):
    def __init__(self, query_names: List[str], batch_size: int, co_scene_k: int = 2) -> None:
        self.batch_size = batch_size
        self.co_scene_k = max(1, co_scene_k)
        self.group_to_indices: Dict[str, List[int]] = defaultdict(list)
        for idx, qname in enumerate(query_names):
            self.group_to_indices[qname].append(idx)

    def __iter__(self):
        groups = list(self.group_to_indices.keys())
        random.shuffle(groups)
        ordered_indices: List[int] = []
        for qname in groups:
            objs = list(self.group_to_indices[qname])
            random.shuffle(objs)
            if len(objs) >= self.co_scene_k:
                for start in range(0, len(objs), self.co_scene_k):
                    ordered_indices.extend(objs[start : start + self.co_scene_k])
            else:
                ordered_indices.extend(objs)

        for i in range(0, len(ordered_indices), self.batch_size):
            yield ordered_indices[i : i + self.batch_size]

    def __len__(self) -> int:
        total = sum(len(v) for v in self.group_to_indices.values())
        return (total + self.batch_size - 1) // self.batch_size


def build_dataset(
    args: argparse.Namespace, split: str, augment: bool, data_name: str | None = None
) -> RSDataset:
    """Build one dataset split with the requested augmentation mode."""
    return RSDataset(
        data_root=args.data_root,
        data_name=args.data_name if data_name is None else data_name,
        split_name=split,
        transform=ImageNetTransform(),
        augment=augment,
    )


def build_data_loader(
    args: argparse.Namespace, dataset: Dataset, shuffle: bool
) -> DataLoader:
    """Wrap a dataset in the common loader configuration."""
    query_names, scene_ids = extract_dataset_metadata(dataset)
    dataset.query_names = query_names
    dataset.scene_ids = scene_ids

    if shuffle and args.same_weight != 0.0 and len(set(query_names)) < len(query_names):
        batch_sampler = CoSceneBatchSampler(
            query_names, batch_size=args.batch_size, co_scene_k=args.co_scene_k
        )
        return DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
        )

    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def build_loader(
    args: argparse.Namespace, split: str, augment: bool, data_name: str | None = None
) -> DataLoader:
    """Build a dataset loader for the requested split and augmentation mode."""
    return build_data_loader(
        args, build_dataset(args, split, augment, data_name), shuffle=augment
    )


class ImageNetTransform:
    """Convert RGB uint8 images to ImageNet-normalized CHW tensors."""

    def __init__(self) -> None:
        """Store ImageNet channel statistics as broadcastable tensors."""
        self.mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]

    def __call__(self, image: np.ndarray) -> torch.Tensor:
        """Normalize an ``[H, W, 3]`` RGB array into ``[3, H, W]``."""
        tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)
        tensor = tensor.float().div(255.0)
        return (tensor - self.mean) / self.std


def move_batch(batch: Tuple[object, ...], device: torch.device):
    """Move tensor fields of one dataset batch to the selected device."""
    query, reference, prompt, boxes, indices, classes = batch
    return (
        query.to(device, non_blocking=True),
        reference.to(device, non_blocking=True),
        prompt.to(device, non_blocking=True),
        boxes.to(device, non_blocking=True),
        indices,
        classes,
    )


def run_epoch(
    model: MCWNet,
    criterion: Criterion,
    loader: Iterable[Tuple[object, ...]],
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    epoch: int,
    print_freq: int,
) -> Dict[str, float]:
    """Run one training or evaluation epoch and aggregate localization metrics."""
    training = optimizer is not None
    model.train(training)
    totals = {
        "loss": 0.0,
        "loss_contrastive": 0.0,
        "iou": 0.0,
        "acc25": 0.0,
        "acc50": 0.0,
        "oracle_iou": 0.0,
        "oracle_acc25": 0.0,
        "oracle_acc50": 0.0,
        "selection_acc": 0.0,
        "selection_regret": 0.0,
        "count": 0.0,
    }
    dataset_qnames = getattr(loader.dataset, "query_names", None)
    dataset_sids = getattr(loader.dataset, "scene_ids", None)
    start = time.time()

    for batch_index, raw_batch in enumerate(loader):
        query, reference, prompt, boxes, indices, _ = move_batch(raw_batch, device)

        idx_list = indices.tolist() if torch.is_tensor(indices) else list(indices)
        batch_query_names = (
            [dataset_qnames[int(i)] for i in idx_list]
            if dataset_qnames is not None
            else [f"sample_{int(i)}" for i in idx_list]
        )
        batch_scene_ids = torch.tensor(
            [dataset_sids[int(i)] for i in idx_list]
            if dataset_sids is not None
            else [int(i) for i in idx_list],
            device=device,
            dtype=torch.long,
        )
        batch_click_xy = extract_click_xy_from_prompt(prompt, query.shape[-2:])

        with torch.set_grad_enabled(training):
            outputs = model(query, reference, prompt)
            losses = criterion(
                outputs,
                boxes,
                image_size=reference.shape[-2:],
                query_names=batch_query_names,
                scene_ids=batch_scene_ids,
                click_xy=batch_click_xy,
            )
            if training:
                optimizer.zero_grad(set_to_none=True)
                losses["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                optimizer.step()

        target = normalize_xyxy_boxes(boxes, reference.shape[-2:])
        ious = aligned_iou(outputs["boxes"].detach(), target)
        n = query.shape[0]
        totals["loss"] += float(losses["loss"].detach()) * n
        totals["loss_contrastive"] += float(losses["loss_contrastive"].detach()) * n
        totals["iou"] += float(ious.sum())
        totals["acc25"] += float((ious >= 0.25).sum())
        totals["acc50"] += float((ious >= 0.50).sum())
        candidate_boxes = outputs.get("candidate_boxes")
        if candidate_boxes is not None:
            candidate_targets = target[:, None].expand_as(candidate_boxes)
            candidate_ious = aligned_iou(candidate_boxes.detach(), candidate_targets)
            oracle_ious, oracle_indices = candidate_ious.max(dim=1)
            totals["oracle_iou"] += float(oracle_ious.sum())
            totals["oracle_acc25"] += float((oracle_ious >= 0.25).sum())
            totals["oracle_acc50"] += float((oracle_ious >= 0.50).sum())
            totals["selection_acc"] += float(
                (outputs["selected_indices"].detach() == oracle_indices).sum()
            )
            totals["selection_regret"] += float((oracle_ious - ious).sum())
        totals["count"] += n
        if batch_index % max(print_freq, 1) == 0:
            mode = "train" if training else "eval"
            print(
                f"[{mode}] epoch={epoch + 1} batch={batch_index}/{len(loader)} "
                f"loss={float(losses['loss'].detach()):.4f} "
                f"cvmcl={float(losses['loss_contrastive'].detach()):.4f} "
                f"iou={float(ious.mean()):.4f} "
                f"acc50={float((ious >= 0.50).float().mean()):.4f} "
                f"elapsed={time.time() - start:.1f}s",
                flush=True,
            )
    count = max(totals["count"], 1.0)
    return {
        key: totals[key] / count
        for key in (
            "loss",
            "loss_contrastive",
            "iou",
            "acc25",
            "acc50",
            "oracle_iou",
            "oracle_acc25",
            "oracle_acc50",
            "selection_acc",
            "selection_regret",
        )
    }


def checkpoint_score(metrics: Dict[str, float]) -> float:
    """Prioritize the stricter threshold while retaining acc25 as a guardrail."""
    return 0.25 * metrics["acc25"] + 0.75 * metrics["acc50"]


def save_checkpoint(
    path: str,
    model: MCWNet,
    epoch: int,
    metrics: Dict[str, float],
    training_state: Dict[str, object] | None = None,
) -> None:
    """Persist model weights, epoch metadata, configuration, and metrics."""
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    checkpoint = {
        "epoch": epoch,
        "state_dict": model.state_dict(),
        "metrics": metrics,
        "config": asdict(model.config),
    }
    if training_state is not None:
        checkpoint["training_state"] = training_state
    torch.save(checkpoint, path)


def load_checkpoint(path: str, model: torch.nn.Module) -> Dict[str, object]:
    """Load a checkpoint into ``model`` and return its stored metadata."""
    checkpoint = load_pth_file(path)
    model.load_state_dict(checkpoint.get("state_dict", checkpoint))
    return checkpoint


def main() -> None:
    """Run the configured training loop or one evaluation pass."""
    args = parse_args()
    validate_args(args)
    set_seed(args.seed)
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    print(json.dumps(vars(args), ensure_ascii=False, indent=2))
    print(f"device={device}")

    if args.eval:
        ckpt = load_pth_file(args.resume)
        ckpt_cfg = ckpt.get("config", {})
        enable_contrastive = bool(ckpt_cfg.get("enable_contrastive", False))
        model = build_model(args, enable_contrastive=enable_contrastive).to(device)
        model.load_state_dict(ckpt.get("state_dict", ckpt))
        criterion = build_criterion(args).to(device)
        print("loaded checkpoint")
        data_name, split = args.data_name, args.split
        eval_loader = build_loader(args, split, False, data_name)
        print(f"eval_pth={eval_loader.dataset.data_path} samples={len(eval_loader.dataset)}")
        metrics = run_epoch(
            model, criterion, eval_loader, None, device, 0,
            args.print_freq,
        )
        print(json.dumps(metrics, indent=2))
        return

    model = build_model(args).to(device)
    criterion = build_criterion(args).to(device)
    optimizer = build_optimizer(args, model)
    scheduler = build_scheduler(args, optimizer)
    train_loader = build_loader(args, "train", True)
    val_loader = build_loader(args, "val", False)
    print(f"train_pth={train_loader.dataset.data_path} samples={len(train_loader.dataset)}")
    print(f"val_pth={val_loader.dataset.data_path} samples={len(val_loader.dataset)}")
    best_score = float("-inf")
    best_epoch = -1
    for epoch in range(args.epochs):
        train_metrics = run_epoch(
            model, criterion, train_loader, optimizer, device, epoch, args.print_freq,
        )
        val_metrics = run_epoch(
            model, criterion, val_loader, None, device, epoch, args.print_freq,
        )
        score = checkpoint_score(val_metrics)
        val_metrics["selection_score"] = score
        current_lr = max(group["lr"] for group in optimizer.param_groups)
        print(
            f"epoch={epoch + 1}\ntrain={train_metrics}\nval={val_metrics}\n"
            f"lr={current_lr:.6g}",
            flush=True,
        )
        scheduler.step()
        if best_epoch < 0 or (
            np.isfinite(score)
            and (not np.isfinite(best_score) or score > best_score)
        ):
            best_score = score
            best_epoch = epoch
            save_checkpoint(args.checkpoint, model, epoch, val_metrics)
            print(f"saved {args.checkpoint}", flush=True)

    print(
        f"best validation checkpoint: epoch={best_epoch + 1} "
        f"score={best_score:.6f}",
        flush=True,
    )


if __name__ == "__main__":
    main()