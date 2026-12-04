"""Phase 2a: COCO-JSON PyTorch dataset with an OpenCV preprocessing pipeline.

Geometry conventions (the part that is easy to get subtly wrong)
----------------------------------------------------------------
* COCO boxes/polygons live in *continuous* image coordinates: pixel ``i``
  covers ``[i, i + 1)``, so a full-width box is ``[0, W]``.
* OpenCV (``warpAffine``, ``findContours``) addresses *pixel centres*, i.e.
  the centre of pixel ``i`` is the integer ``i``.
* Polygons are rasterised with the "pixel centre inside polygon" rule, so a
  mask's pixel count equals the polygon area for axis-aligned shapes.
* Every geometric step (anti-alias pre-scale, letterbox resize, flips,
  rotation, scale, shear, translation) is expressed as a 3x3 matrix in
  continuous coordinates and composed into **one** matrix ``M``.  The image
  and masks are warped once with ``T(-0.5) @ M @ T(+0.5)`` (the pixel-centre
  version of the same map), boxes are taken from the warped masks (exact under
  rotation/shear) or from the four transformed corners when no mask exists.

Run ``python dataset.py --self-test`` for the numerical geometry checks and
``python dataset.py --visualize 8`` to dump augmented samples with boxes and
masks overlaid to ``outputs/aug_samples``.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent
DEFAULT_COCO = ROOT / "data" / "annotations" / "pcb_coco.json"
DEFAULT_IMAGES = ROOT / "data" / "raw" / "images"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------- #
# Affine algebra (continuous coordinates, homogeneous 3x3 matrices)
# --------------------------------------------------------------------------- #
def translation(tx: float, ty: float) -> np.ndarray:
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], dtype=np.float64)


def scaling(sx: float, sy: float | None = None) -> np.ndarray:
    sy = sx if sy is None else sy
    return np.array([[sx, 0, 0], [0, sy, 0], [0, 0, 1]], dtype=np.float64)


def rotation(deg: float) -> np.ndarray:
    """Counter-clockwise rotation in image coordinates (y points down)."""
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]], dtype=np.float64)


def shearing(shx_deg: float, shy_deg: float) -> np.ndarray:
    return np.array([[1, math.tan(math.radians(shx_deg)), 0],
                     [math.tan(math.radians(shy_deg)), 1, 0],
                     [0, 0, 1]], dtype=np.float64)


def about_center(m: np.ndarray, cx: float, cy: float) -> np.ndarray:
    """Apply ``m`` around the point ``(cx, cy)`` instead of the origin."""
    return translation(cx, cy) @ m @ translation(-cx, -cy)


def to_pixel_center(m: np.ndarray) -> np.ndarray:
    """Continuous-coordinate map -> equivalent map on OpenCV pixel indices."""
    return translation(-0.5, -0.5) @ m @ translation(0.5, 0.5)


def apply_to_points(m: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a 3x3 affine to an ``(N, 2)`` array of points."""
    return pts @ m[:2, :2].T + m[:2, 2]


def letterbox_matrix(w: float, h: float, out: int) -> np.ndarray:
    """Aspect-preserving resize of a ``w x h`` image into an ``out x out`` canvas."""
    s = min(out / w, out / h)
    return translation((out - s * w) / 2.0, (out - s * h) / 2.0) @ scaling(s)


# --------------------------------------------------------------------------- #
# Augmentation configuration and the transform itself
# --------------------------------------------------------------------------- #
@dataclass
class TransformConfig:
    out_size: int = 320
    train: bool = True
    hflip_p: float = 0.5
    vflip_p: float = 0.5          # PCBs have no canonical "up"
    max_rotate_deg: float = 15.0
    scale_range: tuple[float, float] = (0.8, 1.25)
    max_translate_frac: float = 0.08
    max_shear_deg: float = 4.0
    brightness: float = 0.2
    contrast: float = 0.2
    saturation: float = 0.25
    min_visibility: float = 0.35  # keep instance if >= 35% of its area survives
    min_box_px: float = 2.0
    mean: tuple[float, float, float] = IMAGENET_MEAN
    std: tuple[float, float, float] = IMAGENET_STD


class AffineTransform:
    """Resize + (optionally random) affine + photometric jitter + normalisation."""

    def __init__(self, cfg: TransformConfig, seed: int | None = None):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)

    # -- matrix construction ------------------------------------------------ #
    def sample_matrix(self, w: int, h: int) -> np.ndarray:
        """Full continuous-coordinate map from source pixels to output canvas."""
        cfg, rng, out = self.cfg, self.rng, self.cfg.out_size
        m = letterbox_matrix(w, h, out)
        if not cfg.train:
            return m
        c = out / 2.0
        aug = (rotation(rng.uniform(-cfg.max_rotate_deg, cfg.max_rotate_deg))
               @ shearing(*rng.uniform(-cfg.max_shear_deg, cfg.max_shear_deg, size=2))
               @ scaling(rng.uniform(*cfg.scale_range)))
        if rng.random() < cfg.hflip_p:
            aug = scaling(-1.0, 1.0) @ aug
        if rng.random() < cfg.vflip_p:
            aug = scaling(1.0, -1.0) @ aug
        tx, ty = rng.uniform(-cfg.max_translate_frac, cfg.max_translate_frac, size=2) * out
        return translation(tx, ty) @ about_center(aug, c, c) @ m

    # -- photometric -------------------------------------------------------- #
    def jitter(self, img: np.ndarray) -> np.ndarray:
        cfg, rng = self.cfg, self.rng
        img = img.astype(np.float32)
        alpha = 1.0 + rng.uniform(-cfg.contrast, cfg.contrast)
        beta = 255.0 * rng.uniform(-cfg.brightness, cfg.brightness)
        img = (img - img.mean()) * alpha + img.mean() + beta
        gray = img.mean(axis=2, keepdims=True)
        sat = 1.0 + rng.uniform(-cfg.saturation, cfg.saturation)
        img = gray + (img - gray) * sat
        return np.clip(img, 0, 255)

    def normalize(self, img: np.ndarray) -> np.ndarray:
        img = img.astype(np.float32) / 255.0
        img = (img - np.asarray(self.cfg.mean, np.float32)) / np.asarray(self.cfg.std, np.float32)
        return np.ascontiguousarray(img.transpose(2, 0, 1))  # HWC -> CHW

    # -- main entry --------------------------------------------------------- #
    def __call__(self, image: np.ndarray, boxes: np.ndarray, masks: np.ndarray | None,
                 labels: np.ndarray, matrix: np.ndarray | None = None) -> dict:
        """Transform one sample.

        Args:
            image:  ``(H, W, 3)`` uint8 RGB.
            boxes:  ``(N, 4)`` float xyxy, continuous source coordinates.
            masks:  ``(N, H, W)`` uint8 or ``None``.
            labels: ``(N,)`` int.
            matrix: optional fixed continuous map (used by the self-test).
        """
        h, w = image.shape[:2]
        out = self.cfg.out_size
        m = self.sample_matrix(w, h) if matrix is None else matrix
        m_pix = to_pixel_center(m)[:2]
        img = cv2.warpAffine(image, m_pix, (out, out), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114))
        if self.cfg.train and matrix is None:
            img = self.jitter(img)

        det = abs(np.linalg.det(m[:2, :2]))
        new_boxes, new_masks, keep = [], [], []
        for i in range(len(boxes)):
            if masks is not None:
                warped = cv2.warpAffine(masks[i], m_pix, (out, out), flags=cv2.INTER_NEAREST,
                                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                src_area = float(masks[i].sum()) * det
                vis_area = float(warped.sum())
                ys, xs = np.nonzero(warped)
                if len(xs) == 0:
                    continue
                box = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], np.float32)
            else:
                warped = None
                x0, y0, x1, y1 = boxes[i]
                corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64)
                tc = apply_to_points(m, corners)
                full = np.array([*tc.min(0), *tc.max(0)])
                src_area = (full[2] - full[0]) * (full[3] - full[1])
                box = np.clip(full, 0, out).astype(np.float32)
                vis_area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
            if src_area <= 0 or vis_area / src_area < self.cfg.min_visibility:
                continue
            if min(box[2] - box[0], box[3] - box[1]) < self.cfg.min_box_px:
                continue
            new_boxes.append(box)
            keep.append(i)
            if warped is not None:
                new_masks.append(warped)

        n = len(keep)
        result = {
            "image": torch.from_numpy(self.normalize(img)),
            "boxes": torch.from_numpy(np.stack(new_boxes) if n else np.zeros((0, 4), np.float32)),
            "labels": torch.as_tensor(labels[keep] if n else np.zeros(0), dtype=torch.long),
            "matrix": torch.from_numpy(m.astype(np.float32)),
        }
        if masks is not None:
            result["masks"] = torch.from_numpy(
                np.stack(new_masks) if n else np.zeros((0, out, out), np.uint8))
        return result


# --------------------------------------------------------------------------- #
# COCO parsing
# --------------------------------------------------------------------------- #
def polygons_to_mask(polygons: list[list[float]], h: int, w: int,
                     scale: float = 1.0) -> np.ndarray:
    """Rasterise COCO polygons given in continuous coordinates.

    A pixel is foreground iff its centre ``(i + 0.5, j + 0.5)`` lies inside the
    polygon, so the mask area equals the polygon area for axis-aligned shapes
    (``cv2.fillPoly`` also paints boundary pixels and over-counts by one row
    and one column). Only each polygon's bounding window is evaluated.
    """
    from matplotlib.path import Path as MplPath

    mask = np.zeros((h, w), np.uint8)
    for poly in polygons:
        if len(poly) < 6:
            continue
        pts = np.asarray(poly, np.float64).reshape(-1, 2) * scale
        x0, y0 = np.floor(np.maximum(pts.min(0), 0)).astype(int)
        x1 = int(np.ceil(min(pts[:, 0].max(), w)))
        y1 = int(np.ceil(min(pts[:, 1].max(), h)))
        if x1 <= x0 or y1 <= y0:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
        inside = MplPath(pts).contains_points(np.c_[xs.ravel(), ys.ravel()])
        mask[y0:y1, x0:x1] |= inside.reshape(ys.shape).astype(np.uint8)
    return mask


class CocoIndex:
    """Light-weight, dependency-free index over a COCO JSON file."""

    def __init__(self, coco_path: str | Path):
        self.path = Path(coco_path)
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.images = {im["id"]: im for im in data["images"]}
        self.categories = sorted(data["categories"], key=lambda c: c["id"])
        # contiguous 0..C-1 labels for the network
        self.cat_to_label = {c["id"]: i for i, c in enumerate(self.categories)}
        self.class_names = [c["name"] for c in self.categories]
        self.anns_by_image: dict[int, list[dict]] = {i: [] for i in self.images}
        for ann in data["annotations"]:
            if not ann.get("iscrowd", 0):
                self.anns_by_image[ann["image_id"]].append(ann)

    @property
    def image_ids(self) -> list[int]:
        return sorted(self.images)

    def split(self, val_frac: float = 0.2, seed: int = 0) -> tuple[list[int], list[int]]:
        """Deterministic image-level train/val split (no instance leakage)."""
        ids = np.array(self.image_ids)
        perm = np.random.default_rng(seed).permutation(len(ids))
        n_val = max(1, int(round(len(ids) * val_frac)))
        val = sorted(ids[perm[:n_val]].tolist())
        train = sorted(ids[perm[n_val:]].tolist())
        return train, val


class PCBDataset(Dataset):
    """Yields ``(image, target)`` pairs read from a COCO JSON file.

    ``target`` contains ``boxes`` (xyxy, output pixels), ``labels`` (0-based),
    ``masks`` (N, S, S uint8), ``image_id`` and the applied ``matrix``.
    """

    def __init__(self, index: CocoIndex, image_root: str | Path, image_ids: list[int],
                 transform: AffineTransform, load_masks: bool = True, cache: bool = True):
        self.index = index
        self.image_root = Path(image_root)
        self.image_ids = list(image_ids)
        self.transform = transform
        self.load_masks = load_masks
        # decoded + pre-scaled images and rasterised masks are deterministic,
        # so they are cached; only the random affine/jitter runs per epoch.
        self._cache: dict[int, tuple] | None = {} if cache else None

    def __len__(self) -> int:
        return len(self.image_ids)

    def load_raw(self, image_id: int):
        """Cached wrapper around :meth:`_load_raw`."""
        if self._cache is None:
            return self._load_raw(image_id)
        if image_id not in self._cache:
            self._cache[image_id] = self._load_raw(image_id)
        return self._cache[image_id]

    def _load_raw(self, image_id: int):
        """Read the image, pre-scaled (INTER_AREA) to ~1.25x the output size."""
        info = self.index.images[image_id]
        image = cv2.imread(str(self.image_root / info["file_name"]), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(self.image_root / info["file_name"])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h0, w0 = image.shape[:2]
        pre = min(1.0, 1.25 * self.transform.cfg.out_size / max(h0, w0))
        if pre < 1.0:  # anti-aliased downscale before the (bilinear) affine warp
            image = cv2.resize(image, (round(w0 * pre), round(h0 * pre)),
                               interpolation=cv2.INTER_AREA)
        h, w = image.shape[:2]
        sx, sy = w / w0, h / h0   # exact per-axis factors after rounding

        anns = self.index.anns_by_image[image_id]
        boxes = np.array([[a["bbox"][0] * sx, a["bbox"][1] * sy,
                           (a["bbox"][0] + a["bbox"][2]) * sx,
                           (a["bbox"][1] + a["bbox"][3]) * sy] for a in anns],
                         np.float32).reshape(-1, 4)
        labels = np.array([self.index.cat_to_label[a["category_id"]] for a in anns], np.int64)
        masks = None
        if self.load_masks:
            masks = np.zeros((len(anns), h, w), np.uint8)
            for i, a in enumerate(anns):
                seg = a.get("segmentation")
                if isinstance(seg, list) and seg:
                    polys = [(np.asarray(p, np.float64).reshape(-1, 2) * [sx, sy]).ravel()
                             for p in seg]
                    masks[i] = polygons_to_mask(polys, h, w)
                if masks[i].sum() == 0:  # degenerate polygon -> fall back to the box
                    x0, y0, x1, y1 = boxes[i]
                    masks[i, int(y0):int(math.ceil(y1)), int(x0):int(math.ceil(x1))] = 1
        return image, boxes, masks, labels

    def __getitem__(self, idx: int):
        image_id = self.image_ids[idx]
        image, boxes, masks, labels = self.load_raw(image_id)
        sample = self.transform(image, boxes, masks, labels)
        target = {k: v for k, v in sample.items() if k != "image"}
        target["image_id"] = torch.tensor(image_id)
        return sample["image"], target


def collate_fn(batch):
    """Stack images; keep variable-length targets as a list."""
    images, targets = zip(*batch)
    return torch.stack(images, 0), list(targets)


def compute_channel_stats(dataset: PCBDataset, max_images: int = 200) -> tuple[tuple, tuple]:
    """Per-channel RGB mean/std of the (letterboxed, un-augmented) training images."""
    total = np.zeros(3)
    total_sq = np.zeros(3)
    count = 0
    for image_id in dataset.image_ids[:max_images]:
        image, *_ = dataset.load_raw(image_id)
        px = image.reshape(-1, 3).astype(np.float64) / 255.0
        total += px.sum(0)
        total_sq += (px ** 2).sum(0)
        count += len(px)
    mean = total / count
    std = np.sqrt(np.maximum(total_sq / count - mean ** 2, 1e-12))
    return tuple(mean.round(4).tolist()), tuple(std.round(4).tolist())


def build_dataloaders(coco_path: str | Path = DEFAULT_COCO,
                      image_root: str | Path = DEFAULT_IMAGES, out_size: int = 320,
                      batch_size: int = 8, val_frac: float = 0.2, seed: int = 0,
                      num_workers: int = 0, mean=IMAGENET_MEAN, std=IMAGENET_STD,
                      load_masks: bool = True):
    """Return ``(train_loader, val_loader, index)`` with deterministic shuffling."""
    index = CocoIndex(coco_path)
    train_ids, val_ids = index.split(val_frac, seed)
    train_tf = AffineTransform(TransformConfig(out_size=out_size, train=True,
                                               mean=mean, std=std), seed=seed)
    val_tf = AffineTransform(TransformConfig(out_size=out_size, train=False,
                                             mean=mean, std=std))
    train_ds = PCBDataset(index, image_root, train_ids, train_tf, load_masks)
    val_ds = PCBDataset(index, image_root, val_ids, val_tf, load_masks)
    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              collate_fn=collate_fn, num_workers=num_workers,
                              generator=gen, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            collate_fn=collate_fn, num_workers=num_workers)
    return train_loader, val_loader, index


# --------------------------------------------------------------------------- #
# Visualisation helpers (also used for TensorBoard image logging)
# --------------------------------------------------------------------------- #
PALETTE = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48)]


def denormalize(image: torch.Tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD) -> np.ndarray:
    img = image.detach().cpu().numpy().transpose(1, 2, 0)
    img = img * np.asarray(std, np.float32) + np.asarray(mean, np.float32)
    return np.clip(img * 255.0, 0, 255).astype(np.uint8)


def draw_sample(image: torch.Tensor, boxes, labels, class_names, masks=None, scores=None,
                mean=IMAGENET_MEAN, std=IMAGENET_STD) -> np.ndarray:
    """Return an RGB uint8 image with masks (tinted) and boxes drawn on it."""
    canvas = denormalize(image, mean, std).copy()
    boxes = np.asarray(boxes.cpu() if torch.is_tensor(boxes) else boxes).reshape(-1, 4)
    labels = np.asarray(labels.cpu() if torch.is_tensor(labels) else labels).reshape(-1)
    if masks is not None and len(masks):
        overlay = canvas.copy()
        for m, lab in zip(np.asarray(masks.cpu() if torch.is_tensor(masks) else masks), labels):
            overlay[m.astype(bool)] = PALETTE[int(lab) % len(PALETTE)]
        canvas = cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0)
    for i, (box, lab) in enumerate(zip(boxes, labels)):
        color = PALETTE[int(lab) % len(PALETTE)]
        x0, y0, x1, y1 = [int(round(v)) for v in box]
        cv2.rectangle(canvas, (x0, y0), (x1 - 1, y1 - 1), color, 1)
        text = class_names[int(lab)][:4]
        if scores is not None:
            text += f" {float(scores[i]):.2f}"
        cv2.putText(canvas, text, (x0, max(8, y0 - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)
    return canvas


# --------------------------------------------------------------------------- #
# Self-test: numerical verification of the geometry
# --------------------------------------------------------------------------- #
def geometry_self_test(trials: int = 200, seed: int = 0) -> dict:
    """Random polygons under random affine maps: compare the pipeline's boxes
    and masks with analytically transformed polygons.

    Returns the worst box error (px) and the mean mask IoU observed.
    """
    rng = np.random.default_rng(seed)
    out = 256
    cfg = TransformConfig(out_size=out, train=True, min_visibility=0.0, min_box_px=0.0)
    tf = AffineTransform(cfg, seed=seed)
    worst, ious = 0.0, []
    for _ in range(trials):
        h, w = int(rng.integers(200, 600)), int(rng.integers(200, 600))
        cx, cy = rng.uniform(0.35, 0.65) * w, rng.uniform(0.35, 0.65) * h
        rw, rh = rng.uniform(20, 60), rng.uniform(20, 60)
        ang = rng.uniform(0, np.pi)
        corners = np.array([[-rw, -rh], [rw, -rh], [rw, rh], [-rw, rh]])
        rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        poly = corners @ rot.T + [cx, cy]
        mask = polygons_to_mask([poly.ravel().tolist()], h, w)
        box = np.array([[*poly.min(0), *poly.max(0)]], np.float32)
        image = np.zeros((h, w, 3), np.uint8)
        m = tf.sample_matrix(w, h)
        res = tf(image, box, mask[None], np.array([0]), matrix=m)
        expected_poly = apply_to_points(m, poly)
        if (expected_poly < 1).any() or (expected_poly > out - 1).any() or len(res["boxes"]) == 0:
            continue  # only score fully-visible instances (clipping tested separately)
        expected_box = np.array([*expected_poly.min(0), *expected_poly.max(0)])
        worst = max(worst, float(np.abs(res["boxes"][0].numpy() - expected_box).max()))
        ref = polygons_to_mask([expected_poly.ravel().tolist()], out, out)
        got = res["masks"][0].numpy()
        ious.append((ref & got).sum() / max(1, (ref | got).sum()))
    return {"max_box_err_px": round(worst, 3), "mean_mask_iou": round(float(np.mean(ious)), 4),
            "n_scored": len(ious)}


def _visualize(n: int, out_dir: Path, seed: int = 0) -> None:
    train_loader, _, index = build_dataloaders(batch_size=1, seed=seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, (images, targets) in enumerate(train_loader):
        if i >= n:
            break
        t = targets[0]
        vis = draw_sample(images[0], t["boxes"], t["labels"], index.class_names, t.get("masks"))
        cv2.imwrite(str(out_dir / f"aug_{i:02d}.jpg"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
    print(f"wrote {n} augmented samples to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--visualize", type=int, default=0)
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(geometry_self_test(), indent=2))
    if args.visualize:
        _visualize(args.visualize, ROOT / "outputs" / "aug_samples")
