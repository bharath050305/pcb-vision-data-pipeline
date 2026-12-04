# PCB Vision Pipeline: Auto-Curation, Custom Detector & LLM Data Auditor

An end-to-end pipeline that **scrapes** high-resolution printed-circuit-board
images with Playwright, **auto-labels** them with foundation models
(Grounding DINO + SAM) into **COCO JSON**, trains a **custom CNN detector from
scratch** in PyTorch, and audits the dataset and training log with an
**agentic RAG system** that uses tool calling.

```
 Wikimedia Commons ──Playwright──► data/raw/images (+ manifest w/ licences)
        │
        ▼  Grounding DINO (boxes) ─► SAM (masks) ─► COCO polygons
 data/annotations/pcb_coco.json ──► schema + geometry validation
        │
        ▼  dataset.py (COCO parser, single-matrix OpenCV affine pipeline)
 train.py: PCBNet (residual encoder + FPN decoder, CenterNet heads)
        │       focal + L1 loss, warmup-cosine LR, early stopping, TensorBoard
        ▼
 runs/pcbnet/metrics.jsonl ─┐
 pcb_coco.json ─────────────┴─► llm_auditor.py: chunks → MiniLM → FAISS
                                 Qwen2.5-1.5B-Instruct + 5 Python tools
```

### End-to-end run at a glance (CPU only, logs in [`logs/`](logs))

| Stage | Result |
|-------|--------|
| Scraping | **155** high-resolution PCB images (original width ≥ 1024 px, median 3409 px; saved at 1024–1280 px), deduplicated by SHA-1 |
| Zero-shot labelling | **480** instances in 4 classes, boxes plus SAM polygon masks, about 16 s per image on CPU |
| COCO validation | schema, referential and geometric checks **passed** (0 errors) |
| Geometry self-test | max box error **1.14 px** (mask pixel quantisation), mean mask IoU **0.987** against the analytic transform |
| Unit tests | **19 passed** (`python -m pytest -q`), flake8 clean (max line 100) |
| Training | 60 epochs × about 15 s on CPU; val loss 7.57 → **3.60** (best epoch 54); val mAP@0.5 peaks at **0.040** |
| LLM auditor | 208 chunks in FAISS; Qwen2.5-1.5B picks and calls the audit tools itself (transcript in [`outputs/audit_demo.md`](outputs/audit_demo.md)) |

---

## 1. Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                          # exact pinned versions
python -m playwright install chromium
# optional: keep the ~5 GB of model weights on another drive
export HF_HOME=/path/with/space/hf_cache                 # PowerShell: $env:HF_HOME="D:\hf_cache"
```

Tested on Windows 11, Python 3.13.9, CPU only (no GPU required). Everything
runs offline after the first model download, and **no API key is needed**: the
LLM runs locally. Any OpenAI-compatible endpoint can be swapped in with
`--backend openai`.

## 2. Reproducing the full run

```bash
python collect_and_annotate.py scrape --target 155     # Playwright -> data/raw
python collect_and_annotate.py annotate                # Grounding DINO + SAM -> COCO
python collect_and_annotate.py validate                # schema + geometry checks
python dataset.py --self-test                          # numerical geometry check
python dataset.py --visualize 8                        # augmented samples -> outputs/aug_samples
python train.py --epochs 60                            # -> runs/pcbnet, checkpoints/
tensorboard --logdir runs                              # curves + per-epoch sample images
python llm_auditor.py --demo                           # RAG + tool-calling demo
python -m pytest -q                                    # unit tests
```

All randomness (split, augmentation, weight init, data order) comes from
`--seed` (default 42). Scraping and annotation are **resumable**: the manifest
and a per-image label cache (keyed by a hash of the annotation config) mean an
interrupted run picks up where it stopped.

## 3. Repository layout

| File | Purpose |
|------|---------|
| `collect_and_annotate.py` | Playwright scraper, Grounding DINO + SAM auto-labeller, COCO writer and validator |
| `dataset.py` | COCO parser, PyTorch `Dataset`/`DataLoader`, OpenCV affine and photometric pipeline, geometry self-test |
| `train.py` | `PCBNet`, target encoding, `DetectionLoss`, manual train loop, LR schedule, early stopping, AP evaluation, TensorBoard |
| `llm_auditor.py` | ingestion → chunking → embeddings → FAISS, audit tools, local/OpenAI LLM backends, agent loop, demo |
| `tests/test_pipeline.py` | 19 unit tests: geometry, validation, model and loss, decoding, AP, audit tools, chunker, agent loop |
| `data/annotations/pcb_coco.json` | generated dataset (images are git-ignored; `data/raw/manifest.jsonl` lists source and licence for each) |
| `runs/pcbnet/` | `metrics.jsonl`, `summary.json` (TensorBoard event files are git-ignored) |
| `outputs/` | training curves, augmented samples, prediction grid, auditor demo transcript |
| `logs/` | raw console logs of the end-to-end run |

---

## 4. Phase 1: collection and zero-shot annotation

**Scraping (Playwright).** Headless Chromium walks Wikimedia Commons
full-text search result pages for 11 PCB-related queries. All result
metadata is pulled in one `page.evaluate` call per page. A candidate is kept
only if it is a raster file with an original width ≥ 1024 px. The scraper
downloads a 1280 px rendition through Playwright's request context and
deduplicates by SHA-1 of the bytes. Licence and source page are recorded in
`manifest.jsonl` and carried into the COCO `licenses` / `images[].flickr_url`
fields.

The crawl is deliberately polite. It sends a descriptive User-Agent and a
delay between requests. A `PoliteFetcher` puts a host into cool-down for the
server's `Retry-After` on HTTP 429. Because Commons rate-limits its
thumbnail renderer and its original-file store separately, the scraper falls
back to the original file (≤ 6 MB) and downscales it locally with
`INTER_AREA` when the renderer is throttled.

**Auto-labelling.** Grounding DINO (`IDEA-Research/grounding-dino-tiny`) is
prompted with four PCB component classes (`integrated_circuit`, `capacitor`,
`connector`, `resistor`):

* box threshold 0.25, text threshold 0.20
* phrases mapped to categories by keyword
* per-class NMS at IoU 0.5, at most 40 detections per image
* boxes covering > 60 % of the image are dropped (these are "the whole board",
  not a component)

Each surviving box then prompts **SAM ViT-B**. The mask is clipped to its box
and converted to COCO polygons:

* `cv2.findContours`, then Douglas-Peucker simplification
* +0.5 px shift from OpenCV pixel-centre to COCO continuous coordinates

`area` is the exact mask pixel count, and the detector confidence is kept as
an extra `score` field (the auditor uses it).

**Validation.** `validate_coco` combines:

* a JSON-Schema (Draft 2020-12) for COCO
* referential checks: unique ids; every `image_id`/`category_id` resolves
* geometric checks: positive box size; box inside the image (1 px tolerance);
  even-length polygons; image file exists

`annotate` refuses to write an invalid file, and `train.py` re-validates
before it starts.

**Results** (`logs/phase1_scrape.log`, `logs/phase1_annotate.log`):

| Class | Instances | Share | Images containing |
|-------|-----------|-------|-------------------|
| capacitor | 203 | 42.3 % | 129 |
| integrated_circuit | 128 | 26.7 % | 90 |
| connector | 116 | 24.2 % | 83 |
| resistor | 33 | 6.9 % | 29 |

* 3.1 labels per image on average (max 7); 11 of 155 images received no
  label.
* Boxes cover 0.2 %–59 % of the image (median 3.4 %).
* The median mask fills 68 % of its box, which is reasonable for rotated or
  cylindrical parts.
* 204 of 480 labels have detector confidence < 0.3.

![auto-label examples](outputs/auto_label_examples.jpg)

*Grounding DINO boxes and SAM masks on scraped images, with the label noise
you get from zero-shot labelling: LEDs called capacitors, a capacitor called
a resistor. Surfacing exactly this is the job of the Phase 3 auditor.*

## 5. Phase 2: custom PyTorch training

### Data pipeline and geometry (`dataset.py`)

The usual source of silent bugs is mixing coordinate conventions, so the
pipeline fixes one:

* **COCO** coordinates are *continuous*: pixel `i` spans `[i, i+1)`.
  **OpenCV** addresses pixel *centres* at integers.
* Every geometric step is a 3×3 matrix in continuous coordinates, composed
  into **one** matrix `M`:
  `M = T(translate) · C(rotate · shear · scale · flips) · letterbox`,
  where `C(·)` means "about the canvas centre".
* The image and masks are warped once with `T(−½) · M · T(+½)`. That is the
  same map expressed on pixel centres, so there is no half-pixel drift and no
  cumulative interpolation loss.
* Before the warp, an anti-aliasing `INTER_AREA` pre-scale is folded in with
  exact per-axis factors.
* Masks use `INTER_NEAREST`.
* **Boxes come from the warped masks**, which stays exact under rotation and
  shear. Transforming the four corners would inflate the box. Corner
  transform is used only when an annotation has no mask.
* Instances keeping < 35 % of their area (`|det M|`-corrected) after
  cropping are dropped, as are boxes thinner than 2 px.
* Polygons are rasterised with the *pixel-centre-inside* rule, so the mask
  area equals the polygon area. `cv2.fillPoly` paints boundary pixels and
  over-counts; this is covered by a unit test.
* Normalisation uses per-channel mean and std computed on the **training
  split only**, so validation statistics never leak into training.

`python dataset.py --self-test` warps 200 random rotated rectangles with random
affine maps and compares the pipeline with the analytic transform of the
polygon. Result: worst box error **1.14 px**, which is the pixel quantisation
of a mask-derived box, and mean mask IoU **0.987**
([`logs/geometry_self_test.json`](logs/geometry_self_test.json)). The unit
tests also cover:

* exact letterbox mapping
* flip involution
* exact rasterised area
* mask → polygon → mask round trip
* dropping instances pushed off the canvas

![augmented samples](outputs/augmented_samples_grid.jpg)

*`python dataset.py --visualize 8`: rotation, shear, scale, flips, translation
and colour jitter. Masks (tinted) and boxes are re-derived after the warp and
stay attached to their components.*

### Model: `PCBNet` (2.0 M parameters, no pre-built or pre-trained backbone)

| Stage | Output stride | Width | Blocks |
|-------|---------------|-------|--------|
| stem: 3×3 s2 + 3×3 | /2 | 24 | – |
| stage 1 | /4 | 32 | 1 residual |
| stage 2 | /8 | 64 | 2 residual |
| stage 3 | /16 | 128 | 2 residual |
| stage 4 (dilation 2) | /32 | 192 | 1 residual |
| FPN decoder (1×1 laterals, nearest upsample, add, 3×3 smooth) | /4 | 64 | 3 merges |
| heads: heatmap (C), log-size (2), offset (2) | /4 | – | 3×3 + 1×1 |

Design rationale:

* **Anchor-free, CenterNet-style heads.** PCB components vary from a few
  pixels (resistors) to large connectors. Centre heatmaps avoid hand-tuned
  anchors and need no NMS beyond a 3×3 max-pool at inference.
* **Output stride 4 with an FPN-style decoder.** Small parts need
  high-resolution features. The top-down path with additive skip connections
  injects /32 context into /4 detail at low cost, using 1×1 laterals with
  64 channels.
* **3×3 kernels everywhere.** Two stacked 3×3 convolutions cover a 5×5
  receptive field with fewer parameters and an extra non-linearity. The
  strided 3×3 convolutions downsample in a learnable way, instead of pooling.
* **Residual blocks and depth.** Identity skips keep gradients healthy when
  training from scratch on about 150 images. The network is deliberately
  shallow and narrow (2 M parameters) because the dataset is small. Each
  block's last BatchNorm is zero-initialised, so every block starts as the
  identity.
* **Dilated last stage.** Receptive field grows without another downsample,
  which helps with whole-connector context.
* **BN + SiLU, bias-free convolutions before BN.**
* **Head initialisation.** Output layers start with std 0.01. The heatmap bias
  is set to `−log((1−π)/π)` with π = 0.01, which keeps the initial focal loss
  near its expected value. With Kaiming init on the 1×1 projection the first
  loss was about 650 instead of about 7; this was caught in the smoke test.

### Loss, optimisation and training loop

* **`DetectionLoss`** (custom):
  * penalty-reduced pixel-wise focal loss (α = 2, β = 4) on Gaussian-splatted
    centre heatmaps, using an IoU-0.7 radius and computed with `logsigmoid`
    for numerical stability
  * masked L1 on **log** box size, for scale invariance
  * masked L1 on the sub-pixel centre offset
  * normalised by the number of objects
* **Manual loop:**
  * `model.train()` / `model.eval()` and `torch.set_grad_enabled` switch
    explicitly between phases
  * `zero_grad(set_to_none=True)`, then backward, then gradient-norm clipping
    (10), which is logged
  * `optimizer.step()`, then `scheduler.step()` per iteration
  * tensors move with `.to(device, non_blocking=True)`; targets are encoded
    on the CPU and moved once per batch
* **Optimiser and schedule:**
  * AdamW (lr 2e-3), with weight decay 5e-4 on conv weights only (not on BN or
    biases)
  * `LambdaLR` with linear warm-up for 3 epochs, then cosine decay to 2 % of
    the base LR
* **Early stopping:** patience 12 on validation loss with `min_delta` 1e-3.
  The best checkpoint stores weights, optimiser state, config, class names
  and normalisation statistics.
* **Evaluation:** VOC-style all-point AP@0.5 per class and the mean, computed
  every epoch.
* **Reproducibility:** seeded Python, NumPy, torch and the DataLoader
  generator, `cudnn.deterministic`, and a deterministic image-level split.

### Experiment tracking (TensorBoard)

Every epoch logs:

* scalars: train and val total loss and loss components, val mAP@0.5, LR,
  mean gradient norm
* **augmented training samples** with GT boxes and masks drawn
  (`augmented_train_samples`)
* a validation GT-vs-prediction grid (`val_gt_vs_pred`)
* `metrics.jsonl` mirrors the scalars for the auditor

### Training results (`logs/phase2_train.log`, `runs/pcbnet/metrics.jsonl`)

`python train.py --epochs 60` on 124 training and 31 validation images
(image-level split, seed 42), CPU, about 15 s per epoch:

| | epoch 1 | best (epoch 54) | epoch 60 |
|-|---------|-----------------|----------|
| train loss | 7.38 | 2.70 | 2.69 |
| val loss | 7.57 | **3.60** | 3.66 |
| val mAP@0.5 | 0.000 | 0.030 | 0.040 (max) |

Per-class AP@0.5 at the best epoch: integrated_circuit 0.072, capacitor
0.042, connector 0.007, resistor 0.000. Early stopping (patience 12) did not
trigger: validation loss kept improving slowly until the cosine schedule
reached its floor. The one-epoch validation spike at epoch 3 comes from
BatchNorm running statistics at the LR warm-up peak, and it recovers the next
epoch.

![training curves](outputs/pcbnet_curves.png)

![val predictions](outputs/pcbnet_val_predictions.jpg)

*Validation images. Left of each pair: auto-generated pseudo ground truth;
right: `PCBNet` predictions (score ≥ 0.2) from the best checkpoint.*

**How to read the low mAP honestly.** The detector is trained from scratch
(no ImageNet weights, as the brief requires) on 124 images with about 3
**noisy pseudo-labels** each, and it is evaluated against the same noisy
pseudo-labels. The pseudo-labels miss many real components: dense boards
often carry only 2–4 labels. As a result, correct detections of unlabelled
parts count as false positives, which caps the achievable AP. The pipeline
itself is verified independently of the data:

* the encode → decode round trip recovers boxes exactly (unit test)
* a perfect-prediction AP check returns 1.0
* the loss decreases monotonically on the training set

The levers that would move the number are listed in section 7.

## 6. Phase 3: agentic RAG data auditor

* **Ingestion.** The COCO JSON and `metrics.jsonl` become self-describing
  documents: a dataset overview, one per category with area statistics, one
  per image with every annotation's class, box, mask area, relative area and
  score, five-epoch training windows, and the run summary.
  * Documents are chunked on line boundaries (≤ 500 characters). The header
    line is repeated in each chunk, with a 1-line overlap.
  * Chunks are embedded with `all-MiniLM-L6-v2` into a FAISS `IndexFlatIP`
    (cosine similarity on L2-normalised vectors).
  * The index is persisted and rebuilt only when the inputs change, using a
    fingerprint.
* **Retrieval grounding.** Each question retrieves the top 4 chunks. They go
  to the LLM with their ids, and the system prompt requires citations such as
  `[image:pcb_0042.jpg#0]`.
* **Tool calling.** `AuditTools` exposes five deterministic Python functions
  over the JSON, with OpenAI-style JSON-schema definitions:

  | Tool | What it computes |
  |------|------------------|
  | `compute_box_area_stats(category?)` | box area percentiles (px and fraction of image), mask-to-box ratio, COCO size buckets |
  | `find_small_boxes(max_relative_area, min_side_px, limit)` | suspiciously small boxes, worst first, counts per class |
  | `class_balance()` | instances and images per class, max/min imbalance ratio, normalised entropy |
  | `find_annotation_anomalies()` | out-of-bounds or degenerate boxes, same-class near-duplicates (IoU ≥ 0.9), mask > box, low-confidence pseudo-labels |
  | `training_metrics_summary()` | best epoch, generalisation gap, overfitting signal, early stopping |

* **Agent loop.** retrieve → LLM → (tool calls → execute → feed results back)
  for up to 4 steps → grounded answer. Unknown tools and hallucinated
  arguments return structured errors instead of crashing.
* **Verify-before-answer guardrail.** A 1.5B model sometimes answers a
  quantitative question from retrieved text alone. Worse, it sometimes writes
  a made-up "tool result" as plain text. In the first demo run it called the
  dataset "balanced" without checking. If no tool has actually been executed,
  the loop now asks the model, up to twice, to call the relevant tool before
  answering. Each nudge is recorded in the trace. A unit test with a scripted
  fake backend covers this.
* **LLM backends.**
  * `LocalHFBackend` (default) runs **Qwen2.5-1.5B-Instruct**. Tools are
    rendered through the model's chat template, and `<tool_call>` JSON blocks
    are parsed from the output. It uses fp32 when there is enough RAM, else
    bf16.
  * `OpenAIBackend` targets any OpenAI-compatible endpoint with native
    function calling.

### Demo run (`python llm_auditor.py --demo`, full transcript in [`outputs/audit_demo.md`](outputs/audit_demo.md), log in [`logs/phase3_audit_demo.log`](logs/phase3_audit_demo.log))

208 chunks were indexed. Answers took 4–8 minutes each on a laptop CPU with
the 1.5B model in bf16. Excerpts:

**Tool-call scenario 1: suspiciously small boxes.** The model chose
`find_small_boxes({"max_relative_area": 0.01, "min_side_px": 10})`:

> Total number of suspiciously small boxes: **74** (15.42 % of 480).
> By category: capacitor 40, connector 29, integrated circuit 4, resistor 1.
> Worst offenders: pcb_0022.jpg connector [647.1, 182.4, 45.2, 39.8], ...

**Tool-call scenario 2: class imbalance.** The model first answered from
retrieved text without a tool; the guardrail then forced
`class_balance({})`:

> The dataset is moderately imbalanced. The least represented class is the
> **resistor**, with only 33 instances compared to capacitors (203),
> connectors (116) and integrated circuits (128), an imbalance factor of
> about 6.15.

**Tool-call scenario 3: training health.** The model called
`training_metrics_summary({})`:

> 60 epochs; best checkpoint at epoch 54 (val mAP@50 0.030, max 0.040);
> no sign of overfitting; early stopping did not trigger.

**Tool-call scenario 4: annotation anomalies.** This uses
`find_annotation_anomalies`. The deterministic tool output for this dataset
is:
* 0 out-of-bounds or degenerate boxes
* 0 same-class near-duplicates
* **204 low-confidence (< 0.3) pseudo-labels**

**Observed failure modes of a 1.5B model.** Numbers quoted straight from tool
output are reliable. Free-text interpretation is weaker: in scenario 3 it
misread one field ("first-epoch mAP"), and before the guardrail existed it
once fabricated a tool result as plain text. The tool outputs are therefore
printed next to every answer in the transcript, so a reviewer can check them.
`--backend openai --model <model>` switches to a stronger hosted model with
no code change.

## 7. Limitations and next steps

* **Label quality dominates.** Zero-shot labels are low-recall and
  low-precision for small SMD parts. Next steps:
  * run Grounding DINO on 2×2 tiles of each image to raise recall for small
    parts
  * use class-specific prompt ensembles
  * add a human-in-the-loop review pass seeded by the auditor's
    low-confidence list
* **Model capacity versus data.** With about 500 instances, a 2 M-parameter
  network trained from scratch is data-bound. Things to try:
  * mosaic or copy-paste augmentation, which the single-matrix affine design
    makes easy to add
  * longer schedules
  * self-supervised pre-training on the unlabelled scraped images
* **Evaluation.** Proper evaluation needs a small hand-labelled test split;
  measuring against pseudo-labels understates true performance.
* **Compute.** Everything was run on a laptop CPU. A GPU is detected
  automatically (`cuda`).
* **Licences.** Images are not redistributed in this repository. Each one's
  source page (with its Creative Commons licence) is recorded in
  `data/raw/manifest.jsonl`, and `collect_and_annotate.py scrape` re-downloads
  them.
