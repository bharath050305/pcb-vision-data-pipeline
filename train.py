"""Phase 2b: custom CNN detector trained from scratch with a manual loop.

* ``PCBNet``          - residual encoder + FPN-style decoder, CenterNet-style
                        anchor-free heads (class heatmap, log-size, offset).
* ``DetectionLoss``   - penalty-reduced focal loss on the heatmap + L1 on
                        log box size + L1 on sub-pixel centre offset.
* Manual loop         - AdamW, linear-warmup + cosine LR (``LambdaLR``,
                        stepped per iteration), gradient clipping, early
                        stopping on validation loss, best-checkpointing.
* Tracking            - TensorBoard scalars, augmented training samples and
                        validation predictions logged as images every epoch,
                        plus ``metrics.jsonl`` consumed by the Phase 3 auditor.

    python train.py --epochs 60 --batch-size 8 --img-size 320
    tensorboard --logdir runs
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from collect_and_annotate import validate_coco
from dataset import (DEFAULT_COCO, DEFAULT_IMAGES, build_dataloaders,
                     compute_channel_stats, draw_sample)

LOGGER = logging.getLogger("train")
ROOT = Path(__file__).resolve().parent
STRIDE = 4


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class ConvBNAct(nn.Sequential):
    """Conv (no bias, BN follows) -> BatchNorm -> SiLU."""

    def __init__(self, cin: int, cout: int, k: int = 3, s: int = 1, d: int = 1):
        pad = d * (k - 1) // 2
        super().__init__(nn.Conv2d(cin, cout, k, s, pad, dilation=d, bias=False),
                         nn.BatchNorm2d(cout), nn.SiLU(inplace=True))


class ResidualBlock(nn.Module):
    """Two 3x3 convs with an identity skip (pre-sum BN, post-sum activation)."""

    def __init__(self, c: int, dilation: int = 1):
        super().__init__()
        self.conv1 = ConvBNAct(c, c, 3, 1, dilation)
        self.conv2 = nn.Sequential(nn.Conv2d(c, c, 3, 1, dilation, dilation=dilation,
                                             bias=False), nn.BatchNorm2d(c))
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.conv2(self.conv1(x)))


class Stage(nn.Sequential):
    """Strided 3x3 down-sampling conv followed by ``n`` residual blocks."""

    def __init__(self, cin: int, cout: int, n: int, dilation: int = 1):
        super().__init__(ConvBNAct(cin, cout, 3, 2),
                         *[ResidualBlock(cout, dilation) for _ in range(n)])


class PCBNet(nn.Module):
    """Custom anchor-free detector (no pre-built / pre-trained backbone).

    Encoder strides 2-4-8-16-32 with widths 24-32-64-128-192; a top-down
    FPN-style decoder merges /32, /16, /8 and /4 features through 1x1 lateral
    projections and additive skip connections, and three light heads predict
    at stride 4: class-centre heatmap (C), log-size (2) and offset (2).
    """

    def __init__(self, num_classes: int, width: int = 64, prior: float = 0.01):
        super().__init__()
        self.stem = nn.Sequential(ConvBNAct(3, 16, 3, 2), ConvBNAct(16, 24, 3, 1))  # /2
        self.s1 = Stage(24, 32, 1)                 # /4
        self.s2 = Stage(32, 64, 2)                 # /8
        self.s3 = Stage(64, 128, 2)                # /16
        self.s4 = Stage(128, 192, 1, dilation=2)   # /32, dilated for a larger RF
        self.lat = nn.ModuleList(nn.Conv2d(c, width, 1) for c in (32, 64, 128, 192))
        self.smooth = nn.ModuleList(ConvBNAct(width, width, 3) for _ in range(3))
        self.heatmap = self._head(width, num_classes)
        self.size = self._head(width, 2)
        self.offset = self._head(width, 2)
        self._init_weights(prior)

    @staticmethod
    def _head(cin: int, cout: int) -> nn.Sequential:
        return nn.Sequential(ConvBNAct(cin, cin, 3), nn.Conv2d(cin, cout, 1))

    def _init_weights(self, prior: float) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        # zero-init last BN of each residual branch -> blocks start as identity
        for m in self.modules():
            if isinstance(m, ResidualBlock):
                nn.init.zeros_(m.conv2[1].weight)
        # small-std output layers: Kaiming on a 1x1 projection would give
        # large initial logits and saturate the sigmoid heatmap.
        for head in (self.heatmap, self.size, self.offset):
            nn.init.normal_(head[-1].weight, std=0.01)
        # focal-loss prior: sigmoid(bias) = prior keeps early loss stable
        nn.init.constant_(self.heatmap[-1].bias, -math.log((1 - prior) / prior))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        c1 = self.s1(self.stem(x))
        c2 = self.s2(c1)
        c3 = self.s3(c2)
        c4 = self.s4(c3)
        p = self.lat[3](c4)
        for lat, smooth, skip in zip(self.lat[2::-1], self.smooth, (c3, c2, c1)):
            p = F.interpolate(p, size=skip.shape[-2:], mode="nearest")
            p = smooth(p + lat(skip))
        return {"heatmap": self.heatmap(p), "size": self.size(p), "offset": self.offset(p)}


# --------------------------------------------------------------------------- #
# Target encoding (CenterNet)
# --------------------------------------------------------------------------- #
def gaussian_radius(h: float, w: float, min_overlap: float = 0.7) -> float:
    """Largest radius r such that a box shifted by r keeps IoU >= min_overlap."""
    a1, b1 = 1, h + w
    c1 = w * h * (1 - min_overlap) / (1 + min_overlap)
    r1 = (b1 + math.sqrt(b1 ** 2 - 4 * a1 * c1)) / 2
    a2, b2 = 4, 2 * (h + w)
    c2 = (1 - min_overlap) * w * h
    r2 = (b2 + math.sqrt(b2 ** 2 - 4 * a2 * c2)) / 2
    a3, b3 = 4 * min_overlap, -2 * min_overlap * (h + w)
    c3 = (min_overlap - 1) * w * h
    r3 = (b3 + math.sqrt(b3 ** 2 - 4 * a3 * c3)) / 2
    return min(r1, r2, r3)


def draw_gaussian(hm: np.ndarray, cx: int, cy: int, radius: int) -> None:
    d = 2 * radius + 1
    sigma = d / 6.0
    ys, xs = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    g = np.exp(-(xs * xs + ys * ys) / (2 * sigma * sigma))
    h, w = hm.shape
    l, r = min(cx, radius), min(w - cx, radius + 1)
    t, b = min(cy, radius), min(h - cy, radius + 1)
    np.maximum(hm[cy - t:cy + b, cx - l:cx + r],
               g[radius - t:radius + b, radius - l:radius + r],
               out=hm[cy - t:cy + b, cx - l:cx + r])


def encode_targets(targets: list[dict], num_classes: int, out_hw: tuple[int, int],
                   max_objs: int = 128) -> dict[str, torch.Tensor]:
    """Boxes (input pixels) -> dense heatmap + sparse size/offset targets."""
    bsz, (oh, ow) = len(targets), out_hw
    hm = np.zeros((bsz, num_classes, oh, ow), np.float32)
    size = np.zeros((bsz, max_objs, 2), np.float32)
    off = np.zeros((bsz, max_objs, 2), np.float32)
    ind = np.zeros((bsz, max_objs), np.int64)
    mask = np.zeros((bsz, max_objs), np.float32)
    for b, t in enumerate(targets):
        boxes = t["boxes"].numpy() / STRIDE
        for k, (box, lab) in enumerate(zip(boxes[:max_objs], t["labels"].numpy())):
            w, h = box[2] - box[0], box[3] - box[1]
            if w <= 0 or h <= 0:
                continue
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            ix, iy = min(int(cx), ow - 1), min(int(cy), oh - 1)
            radius = max(0, int(gaussian_radius(math.ceil(h), math.ceil(w))))
            draw_gaussian(hm[b, lab], ix, iy, radius)
            size[b, k] = np.log([w, h])          # log-size in output-stride units
            off[b, k] = (cx - ix, cy - iy)
            ind[b, k] = iy * ow + ix
            mask[b, k] = 1.0
    return {k: torch.from_numpy(v) for k, v in
            dict(heatmap=hm, size=size, offset=off, ind=ind, mask=mask).items()}


# --------------------------------------------------------------------------- #
# Loss
# --------------------------------------------------------------------------- #
def _gather(feat: torch.Tensor, ind: torch.Tensor) -> torch.Tensor:
    """(B, C, H, W) features at flat indices (B, K) -> (B, K, C)."""
    b, c = feat.shape[:2]
    feat = feat.view(b, c, -1).permute(0, 2, 1)
    return feat.gather(1, ind.unsqueeze(-1).expand(-1, -1, c))


class DetectionLoss(nn.Module):
    """Penalty-reduced pixel-wise focal loss + masked L1 size/offset losses."""

    def __init__(self, alpha: float = 2.0, beta: float = 4.0,
                 w_size: float = 1.0, w_offset: float = 1.0):
        super().__init__()
        self.alpha, self.beta = alpha, beta
        self.w_size, self.w_offset = w_size, w_offset

    def focal(self, logits: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        # log-sigmoid formulation is numerically stable for extreme logits
        log_p = F.logsigmoid(logits)
        log_1mp = F.logsigmoid(-logits)
        p = log_p.exp()
        pos = gt.eq(1).float()
        neg_w = torch.pow(1 - gt, self.beta)
        pos_loss = -(torch.pow(1 - p, self.alpha) * log_p * pos).sum()
        neg_loss = -(torch.pow(p, self.alpha) * log_1mp * neg_w * (1 - pos)).sum()
        num_pos = pos.sum().clamp(min=1.0)
        return (pos_loss + neg_loss) / num_pos

    @staticmethod
    def masked_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1)
        return (F.l1_loss(pred * m, target * m, reduction="sum")
                / (m.sum() * pred.shape[-1]).clamp(min=1.0))

    def forward(self, out: dict, tgt: dict) -> dict[str, torch.Tensor]:
        l_hm = self.focal(out["heatmap"], tgt["heatmap"])
        l_size = self.masked_l1(_gather(out["size"], tgt["ind"]), tgt["size"], tgt["mask"])
        l_off = self.masked_l1(_gather(out["offset"], tgt["ind"]), tgt["offset"], tgt["mask"])
        total = l_hm + self.w_size * l_size + self.w_offset * l_off
        return {"loss": total, "heatmap": l_hm, "size": l_size, "offset": l_off}


# --------------------------------------------------------------------------- #
# Decoding + evaluation
# --------------------------------------------------------------------------- #
@torch.no_grad()
def decode(out: dict, k: int = 50, threshold: float = 0.1) -> list[dict]:
    """Heatmap peaks (3x3 max-pool NMS) -> boxes in input-pixel coordinates."""
    heat = out["heatmap"].sigmoid()
    peaks = heat * (F.max_pool2d(heat, 3, 1, 1) == heat).float()
    b, c, h, w = heat.shape
    scores, idx = peaks.view(b, -1).topk(min(k, c * h * w))
    cls = idx // (h * w)
    pix = idx % (h * w)
    ys, xs = (pix // w).float(), (pix % w).float()
    size = _gather(out["size"], pix).exp()
    off = _gather(out["offset"], pix)
    cx, cy = xs + off[..., 0], ys + off[..., 1]
    boxes = torch.stack([cx - size[..., 0] / 2, cy - size[..., 1] / 2,
                         cx + size[..., 0] / 2, cy + size[..., 1] / 2], -1) * STRIDE
    results = []
    for i in range(b):
        keep = scores[i] >= threshold
        results.append({"boxes": boxes[i][keep].cpu(), "scores": scores[i][keep].cpu(),
                        "labels": cls[i][keep].cpu()})
    return results


def box_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    lt = torch.max(a[:, None, :2], b[None, :, :2])
    rb = torch.min(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    return inter / (area_a[:, None] + area_b[None, :] - inter).clamp(min=1e-9)


def average_precision(preds: list[dict], gts: list[dict], num_classes: int,
                      iou_thr: float = 0.5) -> dict[str, float]:
    """VOC-style all-point-interpolated AP per class and their mean."""
    aps = {}
    for c in range(num_classes):
        records, n_gt = [], 0
        for p, g in zip(preds, gts):
            gt_c = g["boxes"][g["labels"] == c]
            n_gt += len(gt_c)
            pc = p["labels"] == c
            pb, ps = p["boxes"][pc], p["scores"][pc]
            order = ps.argsort(descending=True)
            matched = torch.zeros(len(gt_c), dtype=torch.bool)
            ious = box_iou(pb[order], gt_c) if len(gt_c) and len(pb) else None
            for j, oi in enumerate(order):
                tp = 0
                if ious is not None:
                    best, bi = ious[j].max(0)
                    if best >= iou_thr and not matched[bi]:
                        matched[bi], tp = True, 1
                records.append((float(ps[oi]), tp))
        if n_gt == 0:
            continue
        records.sort(key=lambda r: -r[0])
        tps = np.cumsum([r[1] for r in records]) if records else np.zeros(1)
        fps = np.cumsum([1 - r[1] for r in records]) if records else np.zeros(1)
        recall = tps / n_gt
        precision = tps / np.maximum(tps + fps, 1e-9)
        mrec = np.concatenate([[0.0], recall, [1.0]])
        mpre = np.concatenate([[0.0], precision, [0.0]])
        mpre = np.maximum.accumulate(mpre[::-1])[::-1]
        steps = np.where(mrec[1:] != mrec[:-1])[0]
        aps[c] = float(np.sum((mrec[steps + 1] - mrec[steps]) * mpre[steps + 1]))
    aps["mAP"] = float(np.mean(list(aps.values()))) if aps else 0.0
    return aps


# --------------------------------------------------------------------------- #
# Training utilities
# --------------------------------------------------------------------------- #
class EarlyStopping:
    """Stop when the monitored value has not improved by ``min_delta`` for
    ``patience`` consecutive epochs."""

    def __init__(self, patience: int = 10, min_delta: float = 1e-3):
        self.patience, self.min_delta = patience, min_delta
        self.best = float("inf")
        self.bad_epochs = 0

    def step(self, value: float) -> bool:
        """Return True if ``value`` is a new best."""
        if value < self.best - self.min_delta:
            self.best, self.bad_epochs = value, 0
            return True
        self.bad_epochs += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.bad_epochs >= self.patience


def warmup_cosine(total_steps: int, warmup_steps: int, final_frac: float = 0.02):
    def fn(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return final_frac + (1 - final_frac) * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))
    return fn


def to_device(tgt: dict, device: torch.device) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in tgt.items()}


@dataclass
class TrainConfig:
    coco: str = str(DEFAULT_COCO)
    images: str = str(DEFAULT_IMAGES)
    run_name: str = "pcbnet"
    epochs: int = 60
    batch_size: int = 8
    img_size: int = 320
    lr: float = 2e-3
    weight_decay: float = 5e-4
    warmup_epochs: int = 3
    grad_clip: float = 10.0
    patience: int = 12
    val_frac: float = 0.2
    seed: int = 42
    num_workers: int = 0   # in-process: decoded images are cached in the Dataset
    log_images: int = 4


def run_epoch(model, loader, criterion, num_classes, device, optimizer=None,
              scheduler=None, grad_clip=0.0, collect_preds=False):
    """One pass over ``loader``; trains iff ``optimizer`` is given."""
    training = optimizer is not None
    model.train(training)
    sums, n_batches, preds, gts = {}, 0, [], []
    grad_norms = []
    first_batch = None
    with torch.set_grad_enabled(training):
        for images, targets in loader:
            if first_batch is None:   # kept for TensorBoard image logging
                first_batch = (images, targets)
            images = images.to(device, non_blocking=True)
            out_hw = (images.shape[-2] // STRIDE, images.shape[-1] // STRIDE)
            enc = to_device(encode_targets(targets, num_classes, out_hw), device)
            out = model(images)
            losses = criterion(out, enc)
            if training:
                optimizer.zero_grad(set_to_none=True)
                losses["loss"].backward()
                grad_norms.append(float(nn.utils.clip_grad_norm_(
                    model.parameters(), grad_clip if grad_clip > 0 else float("inf"))))
                optimizer.step()
                scheduler.step()
            for k, v in losses.items():
                sums[k] = sums.get(k, 0.0) + float(v.detach())
            n_batches += 1
            if collect_preds:
                preds.extend(decode(out))
                gts.extend({"boxes": t["boxes"], "labels": t["labels"]} for t in targets)
    stats = {k: v / max(1, n_batches) for k, v in sums.items()}
    if grad_norms:
        stats["grad_norm"] = float(np.mean(grad_norms))
    return stats, preds, gts, first_batch


def log_sample_images(writer, tag, images, targets, preds, class_names, mean, std, step, n):
    """Log GT (augmented) and, if given, predictions side by side."""
    tiles = []
    for i in range(min(n, len(images))):
        t = targets[i]
        gt = draw_sample(images[i], t["boxes"], t["labels"], class_names, t.get("masks"),
                         mean=mean, std=std)
        if preds is not None:
            p = preds[i]
            pr = draw_sample(images[i], p["boxes"], p["labels"], class_names,
                             scores=p["scores"], mean=mean, std=std)
            gt = np.concatenate([gt, pr], axis=1)
        tiles.append(torch.from_numpy(gt).permute(2, 0, 1))
    writer.add_images(tag, torch.stack(tiles), step, dataformats="NCHW")


def train(cfg: TrainConfig) -> dict:
    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    errors = validate_coco(cfg.coco, Path(cfg.images))
    if errors:
        raise SystemExit("COCO file failed validation; fix Phase 1 output first:\n"
                         + "\n".join(errors[:10]))

    train_loader, val_loader, index = build_dataloaders(
        cfg.coco, cfg.images, cfg.img_size, cfg.batch_size, cfg.val_frac, cfg.seed,
        cfg.num_workers)
    # normalisation statistics from the training split only (no val leakage);
    # this pass also warms the training-set image cache.
    mean, std = compute_channel_stats(train_loader.dataset)
    for loader in (train_loader, val_loader):
        loader.dataset.transform.cfg.mean = mean
        loader.dataset.transform.cfg.std = std
    LOGGER.info("train-split channel mean=%s std=%s", mean, std)
    num_classes = len(index.class_names)
    LOGGER.info("device=%s train=%d val=%d classes=%s", device, len(train_loader.dataset),
                len(val_loader.dataset), index.class_names)

    model = PCBNet(num_classes).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    LOGGER.info("PCBNet parameters: %.2fM", n_params / 1e6)
    criterion = DetectionLoss()
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if p.ndim <= 1 else decay).append(p)   # no WD on BN / biases
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                                   {"params": no_decay, "weight_decay": 0.0}], lr=cfg.lr)
    steps_per_epoch = len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, warmup_cosine(cfg.epochs * steps_per_epoch,
                                 cfg.warmup_epochs * steps_per_epoch))
    stopper = EarlyStopping(cfg.patience)

    run_dir = ROOT / "runs" / cfg.run_name
    ckpt_dir = ROOT / "checkpoints"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(exist_ok=True)
    writer = SummaryWriter(str(run_dir))
    writer.add_text("config", json.dumps(asdict(cfg), indent=2))
    metrics_path = run_dir / "metrics.jsonl"
    metrics_path.unlink(missing_ok=True)
    best_path = ckpt_dir / f"{cfg.run_name}_best.pt"
    best_record: dict = {}

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        tr, _, _, train_batch = run_epoch(model, train_loader, criterion, num_classes, device,
                                          optimizer, scheduler, cfg.grad_clip)
        va, preds, gts, val_batch = run_epoch(model, val_loader, criterion, num_classes,
                                              device, collect_preds=True)
        aps = average_precision(preds, gts, num_classes)
        lr = optimizer.param_groups[0]["lr"]
        improved = stopper.step(va["loss"])

        for k, v in tr.items():
            writer.add_scalar(f"train/{k}", v, epoch)
        for k, v in va.items():
            writer.add_scalar(f"val/{k}", v, epoch)
        writer.add_scalar("val/mAP50", aps["mAP"], epoch)
        writer.add_scalar("lr", lr, epoch)

        # augmented training samples + validation predictions, every epoch
        # (reuses the first batch of each pass: no extra DataLoader iterators)
        log_sample_images(writer, "augmented_train_samples", *train_batch, None,
                          index.class_names, mean, std, epoch, cfg.log_images)
        model.eval()
        v_images, v_targets = val_batch
        with torch.no_grad():
            v_preds = decode(model(v_images.to(device)), threshold=0.2)
        log_sample_images(writer, "val_gt_vs_pred", v_images, v_targets, v_preds,
                          index.class_names, mean, std, epoch, cfg.log_images)

        record = {
            "epoch": epoch, "lr": lr, "time_s": round(time.time() - t0, 1),
            **{f"train_{k}": round(v, 5) for k, v in tr.items()},
            **{f"val_{k}": round(v, 5) for k, v in va.items()},
            "val_mAP50": round(aps["mAP"], 5),
            **{f"val_AP50_{index.class_names[c]}": round(v, 5)
               for c, v in aps.items() if c != "mAP"},
            "is_best": improved,
        }
        with metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        LOGGER.info("epoch %3d | train %.4f | val %.4f | mAP50 %.4f | lr %.2e | %.1fs%s",
                    epoch, tr["loss"], va["loss"], aps["mAP"], lr, record["time_s"],
                    "  *best*" if improved else "")
        if improved:
            best_record = record
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "epoch": epoch, "config": asdict(cfg), "class_names": index.class_names,
                        "mean": mean, "std": std, "val_loss": va["loss"]}, best_path)
        if stopper.should_stop:
            LOGGER.info("early stopping: no val improvement for %d epochs", cfg.patience)
            break

    writer.close()
    summary = {"best_epoch": best_record.get("epoch"), "best_val_loss": stopper.best,
               "best_val_mAP50": best_record.get("val_mAP50"), "epochs_run": epoch,
               "early_stopped": stopper.should_stop, "params_millions": round(n_params / 1e6, 3),
               "device": str(device), "class_names": index.class_names,
               "train_images": len(train_loader.dataset), "val_images": len(val_loader.dataset),
               "channel_mean": mean, "channel_std": std, "config": asdict(cfg)}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_training_curves(metrics_path, ROOT / "outputs" / f"{cfg.run_name}_curves.png")
    export_prediction_grid(best_path, val_loader, device,
                           ROOT / "outputs" / f"{cfg.run_name}_val_predictions.jpg")
    LOGGER.info("done. best epoch %s, val loss %.4f -> %s", summary["best_epoch"],
                stopper.best, best_path)
    return summary


@torch.no_grad()
def export_prediction_grid(ckpt_path: Path, loader, device, out_path: Path,
                           n: int = 6, threshold: float = 0.2) -> None:
    """Left: (pseudo) ground truth, right: predictions of the best checkpoint."""
    import cv2

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = PCBNet(len(ckpt["class_names"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    rows = []
    for images, targets in loader:
        preds = decode(model(images.to(device)), threshold=threshold)
        for img, t, p in zip(images, targets, preds):
            gt = draw_sample(img, t["boxes"], t["labels"], ckpt["class_names"],
                             mean=ckpt["mean"], std=ckpt["std"])
            pr = draw_sample(img, p["boxes"], p["labels"], ckpt["class_names"],
                             scores=p["scores"], mean=ckpt["mean"], std=ckpt["std"])
            rows.append(np.concatenate([gt, np.full((gt.shape[0], 4, 3), 255, np.uint8), pr], 1))
            if len(rows) == n:
                break
        if len(rows) == n:
            break
    grid = np.concatenate([np.concatenate(rows[i:i + 2], 1) for i in range(0, len(rows) - 1, 2)])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))


def plot_training_curves(metrics_path: Path, out_path: Path) -> None:
    """Static PNG of the loss / mAP / LR curves (mirrors the TensorBoard scalars)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [json.loads(x) for x in metrics_path.read_text(encoding="utf-8").splitlines() if x]
    ep = [r["epoch"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for key, label in (("train_loss", "train"), ("val_loss", "val")):
        axes[0].plot(ep, [r[key] for r in rows], label=label)
    axes[0].set(title="total loss", xlabel="epoch")
    axes[0].legend()
    for comp in ("heatmap", "size", "offset"):
        axes[1].plot(ep, [r[f"val_{comp}"] for r in rows], label=f"val {comp}")
    axes[1].plot(ep, [r["val_mAP50"] for r in rows], "k--", label="val mAP@0.5")
    axes[1].set(title="val loss components / mAP", xlabel="epoch")
    axes[1].legend()
    axes[2].plot(ep, [r["lr"] for r in rows])
    axes[2].set(title="learning rate", xlabel="epoch")
    best = [r["epoch"] for r in rows if r.get("is_best")]
    if best:
        for ax in axes[:2]:
            ax.axvline(best[-1], color="grey", ls=":", lw=1)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    for name, default in asdict(TrainConfig()).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=type(default), default=default)
    return TrainConfig(**vars(parser.parse_args()))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    train(parse_args())
