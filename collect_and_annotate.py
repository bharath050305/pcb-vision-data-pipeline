"""Phase 1: automated image collection and zero-shot annotation.

Pipeline
--------
1. ``scrape``   - Playwright drives Wikimedia Commons search result pages for
                  printed-circuit-board imagery, keeps only high-resolution
                  raster files (>= 1024 px wide) and downloads a 1280 px
                  rendition of each one together with its provenance/licence.
2. ``annotate`` - Grounding DINO (open-vocabulary detector) proposes boxes for
                  PCB component classes from a text prompt; SAM turns every
                  box into an instance mask, which is stored as COCO polygons.
3. ``validate`` - JSON-schema + referential/geometric checks on the COCO file.
                  Phase 2 refuses to start on a file that fails validation.

Usage
-----
    python collect_and_annotate.py scrape   --target 170
    python collect_and_annotate.py annotate
    python collect_and_annotate.py validate
    python collect_and_annotate.py all      # the three steps in sequence
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable
from urllib.parse import quote_plus, urljoin, urlparse

import cv2
import jsonschema
import numpy as np

LOGGER = logging.getLogger("collect_and_annotate")

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
IMAGE_DIR = RAW_DIR / "images"
MANIFEST_PATH = RAW_DIR / "manifest.jsonl"
COCO_PATH = ROOT / "data" / "annotations" / "pcb_coco.json"
LABEL_CACHE_PATH = ROOT / "data" / "annotations" / "auto_labels_cache.jsonl"

COMMONS = "https://commons.wikimedia.org"
USER_AGENT = "EduDatasetBot/1.0 (educational computer-vision project; polite crawl)"
SEARCH_QUERIES = (
    "printed circuit board",
    "PCB components",
    "circuit board electronics",
    "motherboard",
    "electronic circuit board capacitor",
    "circuit board close-up",
    "PCB assembly",
    "SMD components PCB",
    "computer mainboard",
    "graphics card PCB",
    "electronics board integrated circuits",
)
ALLOWED_EXT = {".jpg", ".jpeg", ".png"}

# Open-vocabulary prompt -> COCO category. Order defines category ids (1-based).
CATEGORIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("integrated_circuit", ("integrated circuit", "chip")),
    ("capacitor", ("capacitor",)),
    ("connector", ("connector",)),
    ("resistor", ("resistor",)),
)
TEXT_PROMPTS = [["an integrated circuit chip", "a capacitor", "a connector", "a resistor"]]


# --------------------------------------------------------------------------- #
# 1. Scraping
# --------------------------------------------------------------------------- #
@dataclass
class ScrapeConfig:
    target: int = 170
    min_width: int = 1024
    render_width: int = 1280
    page_size: int = 100
    max_pages_per_query: int = 5
    delay_s: float = 1.5
    max_original_mb: float = 6.0   # size cap for the original-file fallback
    queries: tuple[str, ...] = SEARCH_QUERIES


@dataclass
class Candidate:
    title: str
    page_url: str
    thumb_url: str
    width: int
    height: int
    licence: str = "unknown"
    extra: dict = field(default_factory=dict)


def _search_url(query: str, offset: int, limit: int) -> str:
    return (
        f"{COMMONS}/w/index.php?search={quote_plus(query)}"
        f"&title=Special:Search&profile=advanced&fulltext=1&ns6=1"
        f"&limit={limit}&offset={offset}"
    )


def _rendition_url(thumb_src: str, width: int, render_width: int) -> str:
    """Turn a Commons thumbnail URL into a ``render_width`` px rendition.

    ``.../thumb/a/ab/Name.jpg/250px-Name.jpg`` -> ``.../1280px-Name.jpg``.
    If the original is narrower than ``render_width`` the original file is used
    (Commons refuses to up-scale thumbnails).
    """
    src = thumb_src.split("?", 1)[0]
    if width > render_width:
        return re.sub(r"/\d+px-", f"/{render_width}px-", src)
    # strip "/thumb" and the trailing "/<n>px-name" segment -> original file,
    # which is served from upload.wikimedia.org (the thumb host only renders).
    original = src.replace("/thumb/", "/").rsplit("/", 1)[0]
    return original.replace("://thumb.wikimedia.org/", "://upload.wikimedia.org/")


def _parse_size_mb(meta: str) -> float:
    """``'(6,983 x 4,675 (8.86 MB))'`` -> 8.86; unknown -> inf."""
    match = re.search(r"\(([\d.,]+)\s*(KB|MB|GB)\)", meta)
    if not match:
        return float("inf")
    value = float(match.group(1).replace(",", ""))
    return value * {"KB": 1 / 1024, "MB": 1.0, "GB": 1024.0}[match.group(2)]


def _parse_licence(snippet: str) -> str:
    match = re.search(r"(Creative Commons[^0-9]*[0-9.]+|Public domain|CC0)", snippet, re.I)
    return match.group(1).strip() if match else "see source page"


# Extract every result on the page in one browser round trip.
_EXTRACT_JS = """
() => Array.from(document.querySelectorAll('li.mw-search-result')).map(li => {
  const img = li.querySelector('img');
  const link = li.querySelector('.mw-search-result-heading a');
  const text = sel => (li.querySelector(sel) || {}).innerText || '';
  return img && link ? {
    title: link.getAttribute('title') || '', href: link.getAttribute('href') || '',
    src: img.getAttribute('src') || '',
    width: +(img.getAttribute('data-file-width') || 0),
    height: +(img.getAttribute('data-file-height') || 0),
    snippet: text('.searchresult'), meta: text('.mw-search-result-data')} : null;
}).filter(Boolean)
"""


def iter_candidates(page, cfg: ScrapeConfig) -> Iterable[Candidate]:
    """Yield image candidates from the Commons search result pages."""
    for query in cfg.queries:
        for page_idx in range(cfg.max_pages_per_query):
            url = _search_url(query, page_idx * cfg.page_size, cfg.page_size)
            page.goto(url, wait_until="domcontentloaded", timeout=60_000)
            results = page.evaluate(_EXTRACT_JS)
            LOGGER.info("query=%r page=%d -> %d results", query, page_idx, len(results))
            if not results:
                break
            for r in results:
                yield Candidate(
                    title=r["title"], page_url=urljoin(COMMONS, r["href"]),
                    thumb_url=r["src"], width=int(r["width"]), height=int(r["height"]),
                    licence=_parse_licence(r["snippet"]),
                    extra={"query": query, "size_mb": _parse_size_mb(r["meta"])},
                )
            time.sleep(cfg.delay_s)


class PoliteFetcher:
    """HTTP GET that honours per-host rate limits.

    A 429/503 puts the *host* into a cool-down for ``Retry-After`` seconds
    (exponential fallback when the header is missing).  Requests to a cooling
    host are not sent, so the scraper can keep using the other Wikimedia host
    (thumbnail renderer vs. original-file store) instead of hammering either.
    """

    def __init__(self, request_ctx, base_delay: float = 30.0, max_delay: float = 600.0):
        self.ctx = request_ctx
        self.base_delay, self.max_delay = base_delay, max_delay
        self.cooldown_until: dict[str, float] = {}
        self.strikes: dict[str, int] = {}

    @staticmethod
    def host(url: str) -> str:
        return urlparse(url).netloc

    def available(self, url: str) -> bool:
        return time.time() >= self.cooldown_until.get(self.host(url), 0.0)

    def all_cooling(self, n_hosts: int = 2) -> bool:
        """True when every one of the ``n_hosts`` hosts seen is rate-limited."""
        now = time.time()
        return (len(self.cooldown_until) >= n_hosts
                and all(t > now for t in self.cooldown_until.values()))

    def wait_time(self, hosts: Iterable[str]) -> float:
        """Seconds until the first of ``hosts`` is usable again."""
        return max(0.0, min(self.cooldown_until.get(h, 0.0) for h in hosts) - time.time())

    def get(self, url: str) -> bytes | None:
        if not self.available(url):
            return None
        host = self.host(url)
        resp = self.ctx.get(url, timeout=60_000)
        if resp.ok:
            self.strikes[host] = 0
            return resp.body()
        if resp.status in (429, 503):
            self.strikes[host] = self.strikes.get(host, 0) + 1
            retry_after = resp.headers.get("retry-after", "")
            wait = (float(retry_after) if retry_after.isdigit()
                    else self.base_delay * 2 ** (self.strikes[host] - 1))
            self.cooldown_until[host] = time.time() + min(wait, self.max_delay)
            LOGGER.info("HTTP %s from %s - cooling down %.0fs", resp.status, host, wait)
        else:
            LOGGER.warning("HTTP %s for %s", resp.status, url)
        return None


def _load_manifest() -> list[dict]:
    if not MANIFEST_PATH.exists():
        return []
    with MANIFEST_PATH.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def scrape(cfg: ScrapeConfig) -> list[dict]:
    """Collect ``cfg.target`` high-resolution PCB images with Playwright."""
    from playwright.sync_api import sync_playwright

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    manifest = _load_manifest()
    seen_titles = {m["title"] for m in manifest}
    seen_hashes = {m["sha1"] for m in manifest}
    LOGGER.info("resuming with %d images already in manifest", len(manifest))

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        context = browser.new_context(user_agent=USER_AGENT)
        page = context.new_page()
        fetcher = PoliteFetcher(context.request)
        with MANIFEST_PATH.open("a", encoding="utf-8") as out:
            for cand in iter_candidates(page, cfg):
                if len(manifest) >= cfg.target:
                    break
                ext = Path(cand.title).suffix.lower()
                if cand.title in seen_titles or ext not in ALLOWED_EXT:
                    continue
                if cand.width < cfg.min_width or not cand.thumb_url:
                    continue
                seen_titles.add(cand.title)
                # thumbnail renders and original files are rate-limited
                # separately: use whichever host is not cooling down, and
                # downscale originals locally.
                urls = [_rendition_url(cand.thumb_url, cand.width, cfg.render_width)]
                original = _rendition_url(cand.thumb_url, 0, cfg.render_width)
                if original != urls[0] and cand.extra["size_mb"] <= cfg.max_original_mb:
                    urls.append(original)
                if fetcher.all_cooling():
                    wait = fetcher.wait_time(fetcher.cooldown_until)
                    LOGGER.info("every host is cooling down - sleeping %.0fs", wait)
                    time.sleep(wait + 1)
                body, url = None, urls[0]
                for url in urls:
                    body = fetcher.get(url)
                    if body is not None:
                        break
                if body is None:
                    seen_titles.discard(cand.title)
                    continue
                sha1 = hashlib.sha1(body).hexdigest()
                image = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
                if sha1 in seen_hashes or image is None:
                    continue
                if image.shape[1] > cfg.render_width:
                    scale = cfg.render_width / image.shape[1]
                    image = cv2.resize(image, (cfg.render_width, round(image.shape[0] * scale)),
                                       interpolation=cv2.INTER_AREA)
                seen_hashes.add(sha1)
                file_name = f"pcb_{len(manifest):04d}.jpg"
                cv2.imwrite(str(IMAGE_DIR / file_name), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
                record = {
                    "file_name": file_name,
                    "title": cand.title,
                    "source_page": cand.page_url,
                    "download_url": url,
                    "licence": cand.licence,
                    "original_size": [cand.width, cand.height],
                    "saved_size": [int(image.shape[1]), int(image.shape[0])],
                    "sha1": sha1,
                    "query": cand.extra.get("query"),
                }
                out.write(json.dumps(record) + "\n")
                out.flush()
                manifest.append(record)
                LOGGER.info("[%d/%d] %s", len(manifest), cfg.target, cand.title)
                time.sleep(cfg.delay_s)
        browser.close()
    LOGGER.info("scrape finished: %d images in %s", len(manifest), IMAGE_DIR)
    return manifest


# --------------------------------------------------------------------------- #
# 2. Zero-shot annotation (Grounding DINO + SAM)
# --------------------------------------------------------------------------- #
@dataclass
class AnnotateConfig:
    detector_id: str = "IDEA-Research/grounding-dino-tiny"
    segmenter_id: str = "facebook/sam-vit-base"
    box_threshold: float = 0.25
    text_threshold: float = 0.20
    nms_iou: float = 0.5
    max_dets_per_image: int = 40
    max_box_frac: float = 0.6      # drop "whole board" boxes covering >60% of the image
    use_sam: bool = True
    polygon_eps_frac: float = 0.004  # Douglas-Peucker tolerance relative to mask perimeter


def label_to_category(label: str) -> int | None:
    """Map a free-text Grounding DINO phrase to a 1-based category id."""
    label = label.lower()
    for idx, (_, keywords) in enumerate(CATEGORIES, start=1):
        if any(k in label for k in keywords):
            return idx
    return None


def mask_to_polygons(mask: np.ndarray, eps_frac: float) -> list[list[float]]:
    """Binary mask -> list of COCO polygons ``[x1, y1, x2, y2, ...]``.

    ``findContours`` returns pixel-index (pixel-centre) coordinates; +0.5
    converts them to COCO's continuous coordinate frame.
    """
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for cnt in contours:
        if cv2.contourArea(cnt) < 4:
            continue
        eps = eps_frac * cv2.arcLength(cnt, closed=True)
        approx = cv2.approxPolyDP(cnt, eps, closed=True).reshape(-1, 2)
        if len(approx) >= 3:
            polygons.append([float(v) + 0.5 for v in approx.flatten()])
    return polygons


def box_polygon(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0, x1, y0, x1, y1, x0, y1]]


class ZeroShotAnnotator:
    """Grounding DINO detector + optional SAM mask refinement."""

    def __init__(self, cfg: AnnotateConfig):
        import torch
        from transformers import (AutoModelForZeroShotObjectDetection, AutoProcessor,
                                  SamModel, SamProcessor)

        self.cfg = cfg
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.det_proc = AutoProcessor.from_pretrained(cfg.detector_id)
        self.detector = AutoModelForZeroShotObjectDetection.from_pretrained(
            cfg.detector_id).to(self.device).eval()
        self.sam_proc = self.sam = None
        if cfg.use_sam:
            self.sam_proc = SamProcessor.from_pretrained(cfg.segmenter_id)
            self.sam = SamModel.from_pretrained(cfg.segmenter_id).to(self.device).eval()

    def detect(self, image_rgb: np.ndarray) -> list[dict]:
        torch = self.torch
        from torchvision.ops import batched_nms

        h, w = image_rgb.shape[:2]
        inputs = self.det_proc(images=image_rgb, text=TEXT_PROMPTS, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.inference_mode():
            outputs = self.detector(**inputs)
        result = self.det_proc.post_process_grounded_object_detection(
            outputs, inputs["input_ids"], threshold=self.cfg.box_threshold,
            text_threshold=self.cfg.text_threshold, target_sizes=[(h, w)])[0]

        labels = result.get("text_labels", result.get("labels"))
        boxes, scores, cats = [], [], []
        for box, score, label in zip(result["boxes"], result["scores"], labels):
            cat = label_to_category(str(label))
            x0, y0, x1, y1 = [float(v) for v in box]
            x0, x1 = max(0.0, x0), min(float(w), x1)
            y0, y1 = max(0.0, y0), min(float(h), y1)
            if cat is None or x1 - x0 < 1 or y1 - y0 < 1:
                continue
            if (x1 - x0) * (y1 - y0) > self.cfg.max_box_frac * w * h:
                continue
            boxes.append([x0, y0, x1, y1])
            scores.append(float(score))
            cats.append(cat)
        if not boxes:
            return []
        b = torch.tensor(boxes)
        s = torch.tensor(scores)
        c = torch.tensor(cats)
        keep = batched_nms(b, s, c, self.cfg.nms_iou)[: self.cfg.max_dets_per_image]
        return [{"box": boxes[i], "score": scores[i], "category_id": cats[i]}
                for i in keep.tolist()]

    def segment(self, image_rgb: np.ndarray, dets: list[dict]) -> list[np.ndarray]:
        torch = self.torch
        boxes = [[d["box"] for d in dets]]
        inputs = self.sam_proc(images=image_rgb, input_boxes=boxes, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.inference_mode():
            out = self.sam(**inputs, multimask_output=False)
        masks = self.sam_proc.image_processor.post_process_masks(
            out.pred_masks.cpu(), inputs["original_sizes"].cpu(),
            inputs["reshaped_input_sizes"].cpu())[0]          # (N, 1, H, W) bool
        return [m[0].numpy().astype(np.uint8) for m in masks]

    def annotate_image(self, image_bgr: np.ndarray) -> list[dict]:
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        dets = self.detect(image_rgb)
        if not dets:
            return []
        masks = self.segment(image_rgb, dets) if self.sam is not None else [None] * len(dets)
        anns = []
        for det, mask in zip(dets, masks):
            x0, y0, x1, y1 = det["box"]
            if mask is not None:
                # keep SAM pixels inside the detector box only
                clipped = np.zeros_like(mask)
                iy0, iy1 = int(np.floor(y0)), int(np.ceil(y1))
                ix0, ix1 = int(np.floor(x0)), int(np.ceil(x1))
                clipped[iy0:iy1, ix0:ix1] = mask[iy0:iy1, ix0:ix1]
                polygons = mask_to_polygons(clipped, self.cfg.polygon_eps_frac)
                area = float(clipped.sum())
            else:
                polygons, area = [], 0.0
            if not polygons or area <= 0:
                polygons, area = box_polygon(x0, y0, x1, y1), (x1 - x0) * (y1 - y0)
            anns.append({
                "category_id": det["category_id"],
                "bbox": [round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)],
                "area": round(area, 2),
                "segmentation": [[round(v, 2) for v in p] for p in polygons],
                "iscrowd": 0,
                "score": round(det["score"], 4),
            })
        return anns


def _config_key(cfg: AnnotateConfig) -> str:
    return hashlib.sha1(json.dumps(asdict(cfg), sort_keys=True).encode()).hexdigest()[:12]


def _load_label_cache(key: str) -> dict[str, dict]:
    """Per-image labels from earlier runs with the *same* annotation config."""
    if not LABEL_CACHE_PATH.exists():
        return {}
    cache = {}
    for line in LABEL_CACHE_PATH.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec.get("config_key") == key:
            cache[rec["file_name"]] = rec
    return cache


def label_images(cfg: AnnotateConfig) -> dict[str, dict]:
    """Annotate every manifest image not yet in the cache (resumable)."""
    manifest = _load_manifest()
    if not manifest:
        raise SystemExit("No images found - run the `scrape` step first.")
    key = _config_key(cfg)
    cache = _load_label_cache(key)
    todo = [r for r in manifest if r["file_name"] not in cache]
    LOGGER.info("%d images cached, %d to annotate", len(cache), len(todo))
    if todo:
        annotator = ZeroShotAnnotator(cfg)
        LABEL_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        with LABEL_CACHE_PATH.open("a", encoding="utf-8") as fh:
            for i, rec in enumerate(todo, start=1):
                image = cv2.imread(str(IMAGE_DIR / rec["file_name"]), cv2.IMREAD_COLOR)
                if image is None:
                    LOGGER.warning("unreadable image %s - skipped", rec["file_name"])
                    continue
                entry = {"file_name": rec["file_name"], "config_key": key,
                         "width": image.shape[1], "height": image.shape[0],
                         "annotations": annotator.annotate_image(image)}
                fh.write(json.dumps(entry) + "\n")
                fh.flush()
                cache[rec["file_name"]] = entry
                LOGGER.info("[%d/%d] %s -> %d anns (%.1fs elapsed)", i, len(todo),
                            rec["file_name"], len(entry["annotations"]), time.time() - t0)
    return cache


def annotate(cfg: AnnotateConfig, out_path: Path = COCO_PATH) -> dict:
    """Run zero-shot annotation over every scraped image and write COCO JSON."""
    cache = label_images(cfg)
    manifest = _load_manifest()

    licences, licence_ids = [], {}
    images, annotations = [], []
    for img_id, rec in enumerate(manifest, start=1):
        entry = cache.get(rec["file_name"])
        if entry is None:
            continue
        if rec["licence"] not in licence_ids:
            licence_ids[rec["licence"]] = len(licence_ids) + 1
            licences.append({"id": licence_ids[rec["licence"]], "name": rec["licence"], "url": ""})
        images.append({
            "id": img_id, "file_name": rec["file_name"],
            "width": entry["width"], "height": entry["height"],
            "license": licence_ids[rec["licence"]], "coco_url": rec["download_url"],
            "flickr_url": rec["source_page"], "date_captured": "",
        })
        for ann in entry["annotations"]:
            annotations.append({"id": len(annotations) + 1, "image_id": img_id, **ann})

    coco = {
        "info": {
            "description": "PCB components - zero-shot auto-labelled (Grounding DINO + SAM)",
            "version": "1.0",
            "year": datetime.now(timezone.utc).year,
            "contributor": "auto-labelling pipeline",
            "date_created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "detector": cfg.detector_id,
            "segmenter": cfg.segmenter_id if cfg.use_sam else None,
            "box_threshold": cfg.box_threshold,
            "text_threshold": cfg.text_threshold,
        },
        "licenses": licences,
        "images": images,
        "annotations": annotations,
        "categories": [{"id": i, "name": name, "supercategory": "pcb_component"}
                       for i, (name, _) in enumerate(CATEGORIES, start=1)],
    }
    errors = validate_coco(coco, IMAGE_DIR)
    if errors:
        raise ValueError("generated COCO failed validation:\n" + "\n".join(errors[:20]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(coco, indent=1), encoding="utf-8")
    LOGGER.info("wrote %s (%d images, %d annotations)", out_path, len(images), len(annotations))
    return coco


# --------------------------------------------------------------------------- #
# 3. COCO validation
# --------------------------------------------------------------------------- #
_NUM = {"type": "number"}
COCO_SCHEMA = {
    "type": "object",
    "required": ["images", "annotations", "categories"],
    "properties": {
        "info": {"type": "object"},
        "licenses": {"type": "array"},
        "images": {"type": "array", "minItems": 1, "items": {
            "type": "object",
            "required": ["id", "file_name", "width", "height"],
            "properties": {
                "id": {"type": "integer", "minimum": 1},
                "file_name": {"type": "string", "minLength": 1},
                "width": {"type": "integer", "minimum": 1},
                "height": {"type": "integer", "minimum": 1},
            }}},
        "annotations": {"type": "array", "items": {
            "type": "object",
            "required": ["id", "image_id", "category_id", "bbox", "area", "iscrowd"],
            "properties": {
                "id": {"type": "integer", "minimum": 1},
                "image_id": {"type": "integer", "minimum": 1},
                "category_id": {"type": "integer", "minimum": 1},
                "bbox": {"type": "array", "items": _NUM, "minItems": 4, "maxItems": 4},
                "area": {"type": "number", "exclusiveMinimum": 0},
                "iscrowd": {"enum": [0, 1]},
                "segmentation": {"oneOf": [
                    {"type": "array", "items": {"type": "array", "items": _NUM, "minItems": 6}},
                    {"type": "object", "required": ["counts", "size"]},
                ]},
            }}},
        "categories": {"type": "array", "minItems": 1, "items": {
            "type": "object",
            "required": ["id", "name"],
            "properties": {"id": {"type": "integer", "minimum": 1},
                           "name": {"type": "string", "minLength": 1}},
        }},
    },
}


def validate_coco(coco: dict | str | Path, image_root: Path | None = None,
                  tol: float = 1.0) -> list[str]:
    """Return a list of human-readable problems; an empty list means valid.

    Checks: JSON schema, id uniqueness, referential integrity, bbox inside the
    image (``tol`` px tolerance), positive box size, even-length polygons and,
    if ``image_root`` is given, that every referenced file exists.
    """
    if not isinstance(coco, dict):
        coco = json.loads(Path(coco).read_text(encoding="utf-8"))
    errors: list[str] = []
    validator = jsonschema.Draft202012Validator(COCO_SCHEMA)
    for err in validator.iter_errors(coco):
        errors.append(f"schema: {'/'.join(map(str, err.path))}: {err.message}")
    if errors:
        return errors

    def dupes(items):
        ids = [x["id"] for x in items]
        return {i for i in ids if ids.count(i) > 1} if len(ids) != len(set(ids)) else set()

    for key in ("images", "annotations", "categories"):
        if dup := dupes(coco[key]):
            errors.append(f"duplicate {key} ids: {sorted(dup)[:10]}")

    images = {im["id"]: im for im in coco["images"]}
    cat_ids = {c["id"] for c in coco["categories"]}
    for ann in coco["annotations"]:
        aid = ann["id"]
        img = images.get(ann["image_id"])
        if img is None:
            errors.append(f"ann {aid}: unknown image_id {ann['image_id']}")
            continue
        if ann["category_id"] not in cat_ids:
            errors.append(f"ann {aid}: unknown category_id {ann['category_id']}")
        x, y, w, h = ann["bbox"]
        if w <= 0 or h <= 0:
            errors.append(f"ann {aid}: non-positive bbox size {ann['bbox']}")
        if x < -tol or y < -tol or x + w > img["width"] + tol or y + h > img["height"] + tol:
            errors.append(f"ann {aid}: bbox {ann['bbox']} outside image "
                          f"{img['width']}x{img['height']}")
        seg = ann.get("segmentation")
        for poly in seg if isinstance(seg, list) else []:
            if len(poly) % 2:
                errors.append(f"ann {aid}: polygon with odd number of coordinates")
    if image_root is not None:
        for im in coco["images"]:
            if not (Path(image_root) / im["file_name"]).exists():
                errors.append(f"image {im['id']}: missing file {im['file_name']}")
    return errors


def validate(path: Path = COCO_PATH) -> None:
    errors = validate_coco(path, IMAGE_DIR)
    if errors:
        for e in errors[:50]:
            LOGGER.error(e)
        raise SystemExit(f"COCO validation FAILED with {len(errors)} problem(s)")
    coco = json.loads(path.read_text(encoding="utf-8"))
    LOGGER.info("COCO validation passed: %d images, %d annotations, %d categories",
                len(coco["images"]), len(coco["annotations"]), len(coco["categories"]))


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    commands = {name: sub.add_parser(name) for name in ("scrape", "annotate", "validate", "all")}
    for name in ("scrape", "all"):
        p = commands[name]
        p.add_argument("--target", type=int, default=ScrapeConfig.target)
        p.add_argument("--min-width", type=int, default=ScrapeConfig.min_width)
    for name in ("annotate", "all"):
        p = commands[name]
        p.add_argument("--box-threshold", type=float, default=AnnotateConfig.box_threshold)
        p.add_argument("--text-threshold", type=float, default=AnnotateConfig.text_threshold)
        p.add_argument("--no-sam", action="store_true", help="boxes only, skip SAM masks")
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args()
    if args.cmd in ("scrape", "all"):
        scrape(ScrapeConfig(target=args.target, min_width=args.min_width))
    if args.cmd in ("annotate", "all"):
        annotate(AnnotateConfig(box_threshold=args.box_threshold,
                                text_threshold=args.text_threshold,
                                use_sam=not args.no_sam))
    if args.cmd in ("validate", "all"):
        validate()


if __name__ == "__main__":
    main()
