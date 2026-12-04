"""Phase 3: agentic RAG auditor over the COCO annotations and training log.

Components
----------
* Ingestion   - the COCO JSON and ``metrics.jsonl`` are rendered into
                self-describing text documents (dataset overview, one document
                per category, one per image, epoch windows, run summary),
                chunked on line boundaries and embedded with
                ``all-MiniLM-L6-v2`` into a FAISS inner-product index
                (cosine similarity on L2-normalised vectors).
* Retrieval   - every question retrieves the top-k chunks; they are given to
                the LLM with ids so the answer can cite them.
* Tool calling- ``AuditTools`` exposes deterministic Python functions that
                parse the JSON and compute areas/statistics.  The LLM decides
                when to call them (OpenAI-style JSON-schema tool definitions).
* LLM backend - local ``Qwen2.5-1.5B-Instruct`` through transformers (default,
                no API key needed) or any OpenAI-compatible endpoint
                (``--backend openai``; set ``OPENAI_API_KEY`` and optionally
                ``OPENAI_BASE_URL`` / ``--model``).

    python llm_auditor.py --demo                     # scripted demo queries
    python llm_auditor.py --ask "Is the dataset class-balanced?"
    python llm_auditor.py --interactive
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

LOGGER = logging.getLogger("llm_auditor")
ROOT = Path(__file__).resolve().parent
DEFAULT_COCO = ROOT / "data" / "annotations" / "pcb_coco.json"
DEFAULT_RUN = ROOT / "runs" / "pcbnet"
DEFAULT_STORE = ROOT / "artifacts" / "vector_store"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LOCAL_LLM = "Qwen/Qwen2.5-1.5B-Instruct"

DEMO_QUERIES = (
    "Are there suspiciously small bounding boxes that could be annotation noise? "
    "Give the count and the worst offenders.",
    "Is the dataset class-balanced? Which class is under-represented and by how much?",
    "How did training go? Did the model overfit, and which epoch gave the best checkpoint?",
    "Are there annotation problems such as near-duplicate boxes, out-of-bounds boxes or "
    "low-confidence pseudo-labels? How many?",
)


# --------------------------------------------------------------------------- #
# Loading helpers
# --------------------------------------------------------------------------- #
def load_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_metrics(run_dir: str | Path) -> tuple[list[dict], dict]:
    run_dir = Path(run_dir)
    metrics_file = run_dir / "metrics.jsonl"
    metrics = []
    if metrics_file.exists():
        metrics = [json.loads(line) for line in metrics_file.read_text(encoding="utf-8")
                   .splitlines() if line.strip()]
    summary_file = run_dir / "summary.json"
    summary = load_json(summary_file) if summary_file.exists() else {}
    return metrics, summary


def _pct(values: np.ndarray, q: float) -> float:
    return float(np.percentile(values, q)) if len(values) else 0.0


# --------------------------------------------------------------------------- #
# Tools: deterministic computations over the COCO JSON / metrics
# --------------------------------------------------------------------------- #
class AuditTools:
    """Python functions the LLM can call.  Every method returns JSON-safe data."""

    def __init__(self, coco: dict, metrics: list[dict], summary: dict):
        self.coco, self.metrics, self.summary = coco, metrics, summary
        self.images = {im["id"]: im for im in coco["images"]}
        self.cat_name = {c["id"]: c["name"] for c in coco["categories"]}
        self.name_to_cat = {v: k for k, v in self.cat_name.items()}

    # -- helpers ------------------------------------------------------------ #
    def _rows(self, category: str | None = None) -> list[dict]:
        rows = []
        for a in self.coco["annotations"]:
            if category and self.cat_name[a["category_id"]] != category:
                continue
            im = self.images[a["image_id"]]
            x, y, w, h = a["bbox"]
            rows.append({
                "ann_id": a["id"], "image": im["file_name"],
                "category": self.cat_name[a["category_id"]],
                "bbox": [round(v, 1) for v in a["bbox"]],
                "box_area_px": round(w * h, 1), "mask_area_px": round(a["area"], 1),
                "relative_area": w * h / (im["width"] * im["height"]),
                "min_side_px": round(min(w, h), 1), "score": a.get("score"),
            })
        return rows

    # -- tools -------------------------------------------------------------- #
    def compute_box_area_stats(self, category: str | None = None) -> dict:
        """Area statistics (px and fraction of image) overall or for one category."""
        if category and category not in self.name_to_cat:
            return {"error": f"unknown category {category!r}",
                    "valid": sorted(self.name_to_cat)}
        rows = self._rows(category)
        if not rows:
            return {"category": category or "all", "count": 0}
        box = np.array([r["box_area_px"] for r in rows])
        rel = np.array([r["relative_area"] for r in rows])
        mask = np.array([r["mask_area_px"] for r in rows])
        return {
            "category": category or "all", "count": len(rows),
            "box_area_px": {"min": float(box.min()), "p10": _pct(box, 10),
                            "median": _pct(box, 50), "mean": float(box.mean()),
                            "p90": _pct(box, 90), "max": float(box.max())},
            "relative_area": {"min": float(rel.min()), "median": _pct(rel, 50),
                              "max": float(rel.max())},
            "mask_to_box_ratio_median": _pct(mask / np.maximum(box, 1e-9), 50),
            "coco_size_buckets": {
                "small(<32^2)": int((mask < 32 ** 2).sum()),
                "medium": int(((mask >= 32 ** 2) & (mask < 96 ** 2)).sum()),
                "large(>=96^2)": int((mask >= 96 ** 2).sum())},
        }

    def find_small_boxes(self, max_relative_area: float = 0.0005, min_side_px: float = 8.0,
                         limit: int = 5) -> dict:
        """Boxes smaller than ``max_relative_area`` of the image or with a side
        shorter than ``min_side_px`` - typical signatures of label noise."""
        rows = self._rows()
        flagged = [r for r in rows
                   if r["relative_area"] < max_relative_area or r["min_side_px"] < min_side_px]
        flagged.sort(key=lambda r: r["relative_area"])
        by_cat: dict[str, int] = {}
        for r in flagged:
            by_cat[r["category"]] = by_cat.get(r["category"], 0) + 1
        for r in flagged:
            r["relative_area"] = float(f"{r['relative_area']:.2e}")
        return {"criteria": {"max_relative_area": max_relative_area,
                             "min_side_px": min_side_px},
                "total_annotations": len(rows), "flagged": len(flagged),
                "flagged_pct": round(100 * len(flagged) / max(1, len(rows)), 2),
                "flagged_by_category": by_cat, "worst": flagged[:limit]}

    def class_balance(self) -> dict:
        """Instance and image counts per class, imbalance ratio and entropy."""
        counts = {n: 0 for n in self.name_to_cat}
        images_with = {n: set() for n in self.name_to_cat}
        for a in self.coco["annotations"]:
            n = self.cat_name[a["category_id"]]
            counts[n] += 1
            images_with[n].add(a["image_id"])
        total = sum(counts.values())
        vals = np.array([c for c in counts.values()], dtype=float)
        nonzero = vals[vals > 0]
        p = nonzero / max(1.0, nonzero.sum())
        entropy = float(-(p * np.log(p)).sum() / np.log(len(vals))) if len(vals) > 1 else 1.0
        ratio = float(vals.max() / max(1.0, vals.min()))
        return {
            "instances": counts,
            "share_pct": {n: round(100 * c / max(1, total), 2) for n, c in counts.items()},
            "images_containing": {n: len(s) for n, s in images_with.items()},
            "images_without_annotations": sum(
                1 for i in self.images if not any(i in s for s in images_with.values())),
            "imbalance_ratio_max_over_min": round(ratio, 2),
            "normalized_entropy": round(entropy, 3),
            "verdict": ("severely imbalanced" if ratio > 10 else
                        "moderately imbalanced" if ratio > 3 else "roughly balanced"),
        }

    def find_annotation_anomalies(self, duplicate_iou: float = 0.9,
                                  low_score: float = 0.3, limit: int = 8) -> dict:
        """Out-of-bounds or degenerate boxes, same-class near-duplicates,
        masks larger than their box, and low-confidence pseudo-labels."""
        out_of_bounds, degenerate, mask_gt_box, low_conf, dups = [], [], [], [], []
        by_image: dict[int, list[dict]] = {}
        for a in self.coco["annotations"]:
            im = self.images[a["image_id"]]
            x, y, w, h = a["bbox"]
            ref = {"ann_id": a["id"], "image": im["file_name"],
                   "category": self.cat_name[a["category_id"]]}
            if w <= 0 or h <= 0 or a["area"] <= 0:
                degenerate.append(ref)
            if x < 0 or y < 0 or x + w > im["width"] + 1 or y + h > im["height"] + 1:
                out_of_bounds.append(ref)
            if a["area"] > w * h * 1.01:
                mask_gt_box.append({**ref, "mask_area": a["area"], "box_area": w * h})
            if a.get("score") is not None and a["score"] < low_score:
                low_conf.append({**ref, "score": a["score"]})
            by_image.setdefault(a["image_id"], []).append(a)
        for anns in by_image.values():
            for i in range(len(anns)):
                for j in range(i + 1, len(anns)):
                    a, b = anns[i], anns[j]
                    if a["category_id"] == b["category_id"]:
                        iou = _iou_xywh(a["bbox"], b["bbox"])
                        if iou >= duplicate_iou:
                            dups.append({"ann_ids": [a["id"], b["id"]], "iou": round(iou, 3),
                                         "image": self.images[a["image_id"]]["file_name"]})
        return {"out_of_bounds": len(out_of_bounds), "degenerate": len(degenerate),
                "mask_larger_than_box": len(mask_gt_box),
                "near_duplicates": len(dups), "duplicate_examples": dups[:limit],
                "low_confidence": len(low_conf), "low_confidence_threshold": low_score,
                "low_confidence_examples": sorted(low_conf, key=lambda r: r["score"])[:limit]}

    def training_metrics_summary(self) -> dict:
        """Best epoch, loss trajectory, generalisation gap and early stopping."""
        if not self.metrics:
            return {"error": "no metrics.jsonl found - run train.py first"}
        m = self.metrics
        best = min(m, key=lambda r: r["val_loss"])
        last = m[-1]
        third = max(1, len(m) // 3)
        return {
            "epochs_run": len(m), "best_epoch": best["epoch"],
            "best_val_loss": best["val_loss"], "best_val_mAP50": best.get("val_mAP50"),
            "max_val_mAP50": max(r.get("val_mAP50", 0.0) for r in m),
            "first_epoch": {k: m[0][k] for k in ("train_loss", "val_loss")},
            "last_epoch": {k: last[k] for k in ("epoch", "train_loss", "val_loss", "lr")},
            "generalization_gap_last": round(last["val_loss"] - last["train_loss"], 4),
            "val_loss_change_after_best": round(last["val_loss"] - best["val_loss"], 4),
            "train_loss_trend_last_third": round(
                m[-1]["train_loss"] - m[-third]["train_loss"], 4),
            "early_stopped": self.summary.get("early_stopped"),
            "overfitting_signal": bool(last["val_loss"] > best["val_loss"] * 1.05
                                       and last["train_loss"] < best["train_loss"]),
        }

    # -- registry ----------------------------------------------------------- #
    def registry(self) -> dict[str, Callable[..., dict]]:
        return {"compute_box_area_stats": self.compute_box_area_stats,
                "find_small_boxes": self.find_small_boxes,
                "class_balance": self.class_balance,
                "find_annotation_anomalies": self.find_annotation_anomalies,
                "training_metrics_summary": self.training_metrics_summary}

    def schemas(self) -> list[dict]:
        cats = sorted(self.name_to_cat)

        def fn(name, desc, props=None):
            return {"type": "function", "function": {
                "name": name, "description": desc,
                "parameters": {"type": "object", "properties": props or {}, "required": []}}}
        return [
            fn("compute_box_area_stats",
               "Compute bounding-box area statistics (pixels and fraction of image), "
               "mask/box ratio and COCO size buckets, for all annotations or one category.",
               {"category": {"type": "string", "enum": cats,
                             "description": "Optional category name; omit for all."}}),
            fn("find_small_boxes",
               "Find suspiciously small bounding boxes (likely label noise) by relative "
               "area and minimum side length. Returns counts and the worst offenders.",
               {"max_relative_area": {"type": "number",
                                      "description": "Box area / image area threshold."},
                "min_side_px": {"type": "number", "description": "Minimum box side in px."},
                "limit": {"type": "integer", "description": "How many examples to return."}}),
            fn("class_balance",
               "Count instances and images per class and compute the class-imbalance "
               "ratio and normalized entropy."),
            fn("find_annotation_anomalies",
               "Detect out-of-bounds or degenerate boxes, same-class near-duplicates, "
               "masks larger than boxes and low-confidence pseudo-labels.",
               {"duplicate_iou": {"type": "number"}, "low_score": {"type": "number"}}),
            fn("training_metrics_summary",
               "Summarize the training log: best epoch, losses, mAP, generalization gap, "
               "overfitting signal and early stopping."),
        ]

    def call(self, name: str, arguments: dict | str | None) -> dict:
        if isinstance(arguments, str):
            arguments = json.loads(arguments or "{}")
        func = self.registry().get(name)
        if func is None:
            return {"error": f"unknown tool {name}"}
        try:
            return func(**(arguments or {}))
        except TypeError as exc:   # hallucinated argument names
            return {"error": f"bad arguments for {name}: {exc}"}


def _iou_xywh(a: list[float], b: list[float]) -> float:
    ax1, ay1, bx1, by1 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax1, bx1) - max(a[0], b[0]))
    ih = max(0.0, min(ay1, by1) - max(a[1], b[1]))
    inter = iw * ih
    return inter / max(1e-9, a[2] * a[3] + b[2] * b[3] - inter)


# --------------------------------------------------------------------------- #
# Ingestion: documents -> chunks -> vector store
# --------------------------------------------------------------------------- #
@dataclass
class Chunk:
    chunk_id: str
    source: str
    text: str


def build_documents(coco: dict, metrics: list[dict], summary: dict) -> list[tuple[str, str]]:
    """Render JSON into ``(source, text)`` documents that read well when retrieved."""
    tools = AuditTools(coco, metrics, summary)
    docs = []
    balance = tools.class_balance()
    docs.append(("dataset_overview", "\n".join([
        "Dataset overview (COCO JSON).",
        f"Description: {coco.get('info', {}).get('description', '')}",
        f"Images: {len(coco['images'])}; annotations: {len(coco['annotations'])}; "
        f"categories: {', '.join(c['name'] for c in coco['categories'])}.",
        f"Labels produced by detector {coco.get('info', {}).get('detector')} with box "
        f"threshold {coco.get('info', {}).get('box_threshold')} and segmenter "
        f"{coco.get('info', {}).get('segmenter')}.",
        f"Instances per class: {balance['instances']}.",
        f"Images containing each class: {balance['images_containing']}.",
        f"Images without any annotation: {balance['images_without_annotations']}.",
    ])))
    for cat in coco["categories"]:
        s = tools.compute_box_area_stats(cat["name"])
        if not s.get("count"):
            docs.append((f"category:{cat['name']}", f"Category {cat['name']}: no annotations."))
            continue
        docs.append((f"category:{cat['name']}", "\n".join([
            f"Category {cat['name']} (id {cat['id']}): {s['count']} instances.",
            f"Box area px: min {s['box_area_px']['min']:.0f}, median "
            f"{s['box_area_px']['median']:.0f}, mean {s['box_area_px']['mean']:.0f}, max "
            f"{s['box_area_px']['max']:.0f}.",
            f"Relative area: median {s['relative_area']['median']:.2e}, min "
            f"{s['relative_area']['min']:.2e}.",
            f"COCO size buckets: {s['coco_size_buckets']}.",
        ])))
    anns_by_img: dict[int, list[dict]] = {}
    for a in coco["annotations"]:
        anns_by_img.setdefault(a["image_id"], []).append(a)
    names = {c["id"]: c["name"] for c in coco["categories"]}
    for im in coco["images"]:
        anns = anns_by_img.get(im["id"], [])
        counts: dict[str, int] = {}
        for a in anns:
            counts[names[a["category_id"]]] = counts.get(names[a["category_id"]], 0) + 1
        lines = [f"Image {im['file_name']} (id {im['id']}, {im['width']}x{im['height']} px): "
                 f"{len(anns)} annotations {counts if counts else '(none)'}."]
        for a in anns:
            rel = a["bbox"][2] * a["bbox"][3] / (im["width"] * im["height"])
            lines.append(f"- ann {a['id']} {names[a['category_id']]} bbox "
                         f"{[round(v) for v in a['bbox']]} mask_area {a['area']:.0f} "
                         f"rel_area {rel:.1e} score {a.get('score')}")
        docs.append((f"image:{im['file_name']}", "\n".join(lines)))
    window = 5
    for i in range(0, len(metrics), window):
        rows = metrics[i:i + window]
        lines = [f"Training log epochs {rows[0]['epoch']}-{rows[-1]['epoch']}:"]
        for r in rows:
            lines.append(f"epoch {r['epoch']}: train_loss {r['train_loss']:.4f} val_loss "
                         f"{r['val_loss']:.4f} val_mAP50 {r.get('val_mAP50', 0):.4f} lr "
                         f"{r['lr']:.2e}{' (best checkpoint)' if r.get('is_best') else ''}")
        docs.append((f"metrics:epochs_{rows[0]['epoch']}-{rows[-1]['epoch']}", "\n".join(lines)))
    if summary:
        docs.append(("training_summary", "Training run summary: " + json.dumps(
            {k: v for k, v in summary.items() if k != "config"})
            + "\nConfig: " + json.dumps(summary.get("config", {}))))
    return docs


def chunk_document(source: str, text: str, max_chars: int = 500,
                   overlap_lines: int = 1) -> list[Chunk]:
    """Split on line boundaries; repeat the header line + ``overlap_lines``
    previous lines in every chunk so each chunk stays self-describing."""
    lines = text.splitlines()
    header, body = lines[0], lines[1:]
    chunks, current = [], []
    for line in body:
        if current and len(header) + sum(len(x) + 1 for x in current) + len(line) > max_chars:
            chunks.append(current)
            current = current[-overlap_lines:] if overlap_lines else []
        current.append(line)
    chunks.append(current)
    return [Chunk(f"{source}#{i}", source, "\n".join([header, *c]).strip())
            for i, c in enumerate(chunks)]


class VectorStore:
    """FAISS inner-product index over L2-normalised sentence embeddings."""

    def __init__(self, model_name: str = EMBED_MODEL):
        from sentence_transformers import SentenceTransformer
        self.encoder = SentenceTransformer(model_name, device="cpu")
        self.index = None
        self.chunks: list[Chunk] = []

    def _embed(self, texts: list[str]) -> np.ndarray:
        return self.encoder.encode(texts, batch_size=64, normalize_embeddings=True,
                                   convert_to_numpy=True).astype(np.float32)

    def build(self, chunks: list[Chunk]) -> None:
        import faiss
        self.chunks = chunks
        vecs = self._embed([c.text for c in chunks])
        self.index = faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(vecs)

    def save(self, directory: Path) -> None:
        import faiss
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "index.faiss"))
        with (directory / "chunks.jsonl").open("w", encoding="utf-8") as fh:
            for c in self.chunks:
                fh.write(json.dumps(asdict(c)) + "\n")

    def load(self, directory: Path) -> None:
        import faiss
        self.index = faiss.read_index(str(directory / "index.faiss"))
        self.chunks = [Chunk(**json.loads(line)) for line in
                       (directory / "chunks.jsonl").read_text(encoding="utf-8").splitlines()]

    def search(self, query: str, k: int = 6) -> list[tuple[Chunk, float]]:
        scores, idx = self.index.search(self._embed([query]), k)
        return [(self.chunks[i], float(s)) for i, s in zip(idx[0], scores[0]) if i >= 0]


def ingest(coco_path: Path, run_dir: Path, store_dir: Path, rebuild: bool = False):
    coco = load_json(coco_path)
    metrics, summary = load_metrics(run_dir)
    store = VectorStore()
    fingerprint = {"coco_mtime": coco_path.stat().st_mtime,
                   "metrics_epochs": len(metrics)}
    fp_file = store_dir / "fingerprint.json"
    if (not rebuild and fp_file.exists() and load_json(fp_file) == fingerprint):
        store.load(store_dir)
        LOGGER.info("loaded vector store with %d chunks", len(store.chunks))
    else:
        docs = build_documents(coco, metrics, summary)
        chunks = [c for src, text in docs for c in chunk_document(src, text)]
        store.build(chunks)
        store.save(store_dir)
        fp_file.write_text(json.dumps(fingerprint), encoding="utf-8")
        LOGGER.info("ingested %d documents -> %d chunks", len(docs), len(chunks))
    return coco, metrics, summary, store


# --------------------------------------------------------------------------- #
# LLM backends (common interface: chat(messages, tools) -> assistant message)
# --------------------------------------------------------------------------- #
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


class LocalHFBackend:
    """Qwen2.5-Instruct via transformers; tools are rendered by the model's
    chat template and calls are parsed from ``<tool_call>`` JSON blocks."""

    def __init__(self, model_id: str = LOCAL_LLM, max_new_tokens: int = 300,
                 dtype: str = "auto"):
        # transformers' threaded weight materialisation segfaults on Windows
        # once faiss/sentence-transformers are loaded; load synchronously.
        os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_id)
        if dtype == "auto":
            dtype = self._pick_dtype(torch)
        LOGGER.info("loading %s in %s", model_id, dtype)
        self.model = AutoModelForCausalLM.from_pretrained(model_id,
                                                          dtype=getattr(torch, dtype))
        self.model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
        self.max_new_tokens = max_new_tokens
        self.name = model_id

    @staticmethod
    def _pick_dtype(torch) -> str:
        """bf16 on GPU; on CPU fp32 is ~3x faster than emulated bf16 matmuls
        but needs ~6.2 GB for 1.5B params, so fall back to bf16 when RAM is short."""
        if torch.cuda.is_available():
            return "bfloat16"
        import psutil
        return "float32" if psutil.virtual_memory().available > 8e9 else "bfloat16"

    @staticmethod
    def _to_template(messages: list[dict]) -> list[dict]:
        out = []
        for m in messages:
            if m["role"] == "assistant" and m.get("tool_calls"):
                out.append({"role": "assistant", "content": m.get("content") or "",
                            "tool_calls": [{"type": "function", "function": {
                                "name": c["function"]["name"],
                                "arguments": json.loads(c["function"]["arguments"])}}
                                for c in m["tool_calls"]]})
            elif m["role"] == "tool":
                out.append({"role": "tool", "content": m["content"]})
            else:
                out.append({"role": m["role"], "content": m["content"]})
        return out

    def chat(self, messages: list[dict], tools: list[dict]) -> dict:
        torch = self.torch
        prompt = self.tok.apply_chat_template(self._to_template(messages), tools=tools,
                                              add_generation_prompt=True, tokenize=False)
        inputs = self.tok(prompt, return_tensors="pt").to(self.model.device)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                      do_sample=False, pad_token_id=self.tok.eos_token_id)
        text = self.tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        calls = []
        for raw in _TOOL_CALL_RE.findall(text):
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                continue
            calls.append({"id": f"call_{uuid.uuid4().hex[:8]}", "type": "function",
                          "function": {"name": obj.get("name"),
                                       "arguments": json.dumps(obj.get("arguments", {}))}})
        content = _TOOL_CALL_RE.sub("", text).strip()
        return {"role": "assistant", "content": content, "tool_calls": calls}


class OpenAIBackend:
    """Any OpenAI-compatible chat-completions endpoint with native tool calling."""

    def __init__(self, model: str = "gpt-4o-mini"):
        from openai import OpenAI
        self.client = OpenAI()
        self.model = model
        self.name = model

    def chat(self, messages: list[dict], tools: list[dict]) -> dict:
        resp = self.client.chat.completions.create(model=self.model, messages=messages,
                                                   tools=tools, temperature=0)
        msg = resp.choices[0].message
        calls = [{"id": c.id, "type": "function",
                  "function": {"name": c.function.name, "arguments": c.function.arguments}}
                 for c in (msg.tool_calls or [])]
        return {"role": "assistant", "content": msg.content or "", "tool_calls": calls}


# --------------------------------------------------------------------------- #
# Agent
# --------------------------------------------------------------------------- #
SYSTEM_PROMPT = """You are a data-quality auditor for a computer-vision dataset of printed \
circuit boards stored in COCO JSON format, and for the training log of a detector trained on it.
Rules:
1. For any count, area, ratio, imbalance, duplicate or training-metric question, call the \
appropriate tool - never estimate numbers yourself. Tool guide:
   - small / tiny / noisy boxes -> find_small_boxes
   - class balance / imbalance / class counts -> class_balance
   - box areas / sizes for a class -> compute_box_area_stats
   - duplicates, low-confidence or invalid labels -> find_annotation_anomalies
   - training, loss, overfitting, best epoch -> training_metrics_summary
2. Use the retrieved context chunks to ground and enrich the answer, citing chunk ids in \
square brackets, e.g. [image:pcb_0003.jpg#0].
3. After the tool results arrive, answer in at most 8 short sentences or bullets, quote the \
key numbers from the tool output, and end with one concrete recommendation."""

VERIFY_NUDGE = ("Before answering, call the most relevant audit tool to verify the numbers, "
                "then answer using its output.")


@dataclass
class AuditAnswer:
    question: str
    answer: str
    tool_calls: list[dict] = field(default_factory=list)
    retrieved: list[dict] = field(default_factory=list)
    seconds: float = 0.0


class DataAuditor:
    def __init__(self, store: VectorStore, tools: AuditTools, llm, top_k: int = 4,
                 max_steps: int = 4, max_tool_chars: int = 2000, verify_first: bool = True):
        self.store, self.tools, self.llm = store, tools, llm
        self.top_k, self.max_steps, self.max_tool_chars = top_k, max_steps, max_tool_chars
        # guardrail: a small model sometimes answers from retrieved text alone;
        # if it does so before using any tool, ask it once to verify with a tool.
        self.verify_first = verify_first

    def ask(self, question: str) -> AuditAnswer:
        t0 = time.time()
        hits = self.store.search(question, self.top_k)
        context = "\n\n".join(f"[{c.chunk_id}] (similarity {s:.2f})\n{c.text}" for c, s in hits)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Retrieved context:\n{context}\n\nQuestion: {question}"},
        ]
        trace, answer, nudges = [], "", 0
        for step in range(self.max_steps):
            reply = self.llm.chat(messages, self.tools.schemas())
            if not reply["tool_calls"]:
                executed = any(t["tool"] != "(guardrail)" for t in trace)
                if self.verify_first and not executed and nudges < 2:
                    # also catches "pseudo tool calls" written as plain text
                    nudges += 1
                    LOGGER.info("answered without a tool - asking the model to verify")
                    trace.append({"step": step, "tool": "(guardrail)",
                                  "arguments": {}, "result_preview": VERIFY_NUDGE})
                    messages.append({"role": "assistant", "content": reply["content"]})
                    messages.append({"role": "user", "content": VERIFY_NUDGE})
                    continue
                answer = reply["content"]
                break
            messages.append({"role": "assistant", "content": reply["content"] or None,
                             "tool_calls": reply["tool_calls"]})
            for call in reply["tool_calls"]:
                name = call["function"]["name"]
                args = call["function"]["arguments"]
                result = self.tools.call(name, args)
                payload = json.dumps(result, default=str)[: self.max_tool_chars]
                trace.append({"step": step, "tool": name, "arguments": json.loads(args or "{}"),
                              "result_preview": payload[:600]})
                LOGGER.info("tool call -> %s(%s)", name, args)
                messages.append({"role": "tool", "tool_call_id": call["id"], "name": name,
                                 "content": payload})
        else:
            answer = "(stopped: tool-call budget exhausted)"
        return AuditAnswer(question, answer, trace,
                           [{"chunk_id": c.chunk_id, "score": round(s, 3)} for c, s in hits],
                           round(time.time() - t0, 1))


def render_markdown(answers: list[AuditAnswer], backend: str) -> str:
    parts = [f"# LLM data-auditor demo\n\nBackend: `{backend}`\n"]
    for i, a in enumerate(answers, 1):
        parts.append(f"## Q{i}. {a.question}\n")
        parts.append("**Retrieved chunks:** " + ", ".join(
            f"`{r['chunk_id']}` ({r['score']})" for r in a.retrieved) + "\n")
        if a.tool_calls:
            parts.append("**Tool calls:**\n")
            for t in a.tool_calls:
                if t["tool"] == "(guardrail)":
                    parts.append("- *guardrail: the model answered without a tool and was "
                                 "asked to verify with one*")
                    continue
                parts.append(f"- `{t['tool']}({json.dumps(t['arguments'])})` -> "
                             f"`{t['result_preview'][:300]}...`")
            parts.append("")
        else:
            parts.append("**Tool calls:** none (answered from retrieved context)\n")
        parts.append(f"**Answer** ({a.seconds}s):\n\n{a.answer}\n")
    return "\n".join(parts)


def build_backend(kind: str, model: str | None):
    if kind == "openai":
        return OpenAIBackend(model or "gpt-4o-mini")
    return LocalHFBackend(model or LOCAL_LLM)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--coco", type=Path, default=DEFAULT_COCO)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--store", type=Path, default=DEFAULT_STORE)
    parser.add_argument("--backend", choices=("local", "openai"), default="local")
    parser.add_argument("--model", default=None)
    parser.add_argument("--rebuild-index", action="store_true")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--ask", default=None)
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "audit_demo.md")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    llm = build_backend(args.backend, args.model)   # load the LLM before faiss
    coco, metrics, summary, store = ingest(args.coco, args.run_dir, args.store,
                                           args.rebuild_index)
    tools = AuditTools(coco, metrics, summary)
    auditor = DataAuditor(store, tools, llm)

    questions = list(DEMO_QUERIES) if args.demo else ([args.ask] if args.ask else [])
    answers = []
    for q in questions:
        LOGGER.info("QUESTION: %s", q)
        ans = auditor.ask(q)
        LOGGER.info("ANSWER (%.1fs): %s", ans.seconds, ans.answer)
        answers.append(ans)
    if answers:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(render_markdown(answers, llm.name), encoding="utf-8")
        args.out.with_suffix(".json").write_text(
            json.dumps([asdict(a) for a in answers], indent=2), encoding="utf-8")
        LOGGER.info("wrote %s", args.out)
    if args.interactive:
        while True:
            try:
                q = input("\naudit> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if q.lower() in {"", "exit", "quit"}:
                break
            ans = auditor.ask(q)
            print(f"\n{ans.answer}\n\ntools: {[t['tool'] for t in ans.tool_calls]}")


if __name__ == "__main__":
    main()
