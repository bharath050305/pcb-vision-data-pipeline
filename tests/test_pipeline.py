"""Unit tests for geometry, COCO validation, the detector and the audit tools.

Run with:  python -m pytest -q
"""

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from collect_and_annotate import mask_to_polygons, validate_coco  # noqa: E402
from dataset import (AffineTransform, TransformConfig, apply_to_points,  # noqa: E402
                     geometry_self_test, letterbox_matrix, polygons_to_mask, scaling,
                     about_center)
from llm_auditor import AuditTools, chunk_document  # noqa: E402
from train import (DetectionLoss, PCBNet, STRIDE, average_precision, decode,  # noqa: E402
                   encode_targets)


def make_coco():
    return {
        "images": [{"id": 1, "file_name": "a.jpg", "width": 100, "height": 80},
                   {"id": 2, "file_name": "b.jpg", "width": 200, "height": 100}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 30, 20], "area": 600,
             "iscrowd": 0, "segmentation": [[10, 10, 40, 10, 40, 30, 10, 30]], "score": 0.9},
            {"id": 2, "image_id": 1, "category_id": 1, "bbox": [11, 10, 30, 20], "area": 600,
             "iscrowd": 0, "segmentation": [[11, 10, 41, 10, 41, 30, 11, 30]], "score": 0.2},
            {"id": 3, "image_id": 2, "category_id": 2, "bbox": [5, 5, 2, 2], "area": 4,
             "iscrowd": 0, "segmentation": [[5, 5, 7, 5, 7, 7, 5, 7]], "score": 0.5},
        ],
        "categories": [{"id": 1, "name": "capacitor"}, {"id": 2, "name": "resistor"}],
    }


# ----------------------------------------------------------------- geometry
def test_letterbox_maps_corners_into_canvas():
    m = letterbox_matrix(400, 200, 100)
    pts = apply_to_points(m, np.array([[0, 0], [400, 200]], float))
    np.testing.assert_allclose(pts, [[0, 25], [100, 75]])


def test_flip_about_center_is_involution():
    f = about_center(scaling(-1, 1), 50, 50)
    np.testing.assert_allclose(f @ f, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(apply_to_points(f, np.array([[0.0, 3.0]])), [[100.0, 3.0]])


def test_polygon_rasterisation_area_is_exact_for_axis_aligned_box():
    mask = polygons_to_mask([[10, 10, 40, 10, 40, 30, 10, 30]], 50, 50)
    assert mask.sum() == 30 * 20


def test_mask_polygon_roundtrip():
    # contours pass through boundary-pixel centres -> at most 1 px shrink overall
    mask = np.zeros((120, 120), np.uint8)
    mask[10:70, 20:100] = 1
    polys = mask_to_polygons(mask, 0.004)
    back = polygons_to_mask(polys, 120, 120)
    iou = (mask & back).sum() / (mask | back).sum()
    assert iou > 0.95
    xs, ys = np.asarray(polys[0][0::2]), np.asarray(polys[0][1::2])
    np.testing.assert_allclose([xs.min(), ys.min(), xs.max(), ys.max()],
                               [20, 10, 100, 70], atol=0.5)


def test_eval_transform_keeps_box_exact():
    tf = AffineTransform(TransformConfig(out_size=128, train=False))
    img = np.zeros((64, 128, 3), np.uint8)
    boxes = np.array([[32, 16, 96, 48]], np.float32)
    res = tf(img, boxes, None, np.array([0]))
    # scale 1.0, vertical padding 32
    np.testing.assert_allclose(res["boxes"].numpy(), [[32, 48, 96, 80]], atol=1e-4)


def test_random_affine_geometry_matches_analytic_transform():
    stats = geometry_self_test(trials=80, seed=3)
    assert stats["max_box_err_px"] <= 1.5          # pixel quantisation of the mask
    assert stats["mean_mask_iou"] > 0.95


def test_boxes_outside_canvas_are_dropped():
    cfg = TransformConfig(out_size=64, train=False, min_visibility=0.5)
    tf = AffineTransform(cfg)
    img = np.zeros((64, 64, 3), np.uint8)
    shift = np.array([[1, 0, 60], [0, 1, 0], [0, 0, 1]], float)
    res = tf(img, np.array([[0, 0, 20, 20]], np.float32), None, np.array([1]), matrix=shift)
    assert len(res["boxes"]) == 0


# -------------------------------------------------------------- validation
def test_valid_coco_passes():
    assert validate_coco(make_coco()) == []


@pytest.mark.parametrize("mutate, needle", [
    (lambda c: c["annotations"][0].update(image_id=99), "unknown image_id"),
    (lambda c: c["annotations"][0].update(category_id=7), "unknown category_id"),
    (lambda c: c["annotations"][0].update(bbox=[90, 10, 30, 20]), "outside image"),
    (lambda c: c["annotations"][1].update(id=1), "duplicate annotations"),
    (lambda c: c["annotations"][0].pop("bbox"), "schema"),
])
def test_invalid_coco_is_rejected(mutate, needle):
    coco = copy.deepcopy(make_coco())
    mutate(coco)
    errors = validate_coco(coco)
    assert any(needle in e for e in errors), errors


# ------------------------------------------------------------------- model
def test_model_forward_shapes_and_backward():
    model = PCBNet(num_classes=4)
    x = torch.randn(2, 3, 128, 128)
    out = model(x)
    assert out["heatmap"].shape == (2, 4, 32, 32)
    assert out["size"].shape == out["offset"].shape == (2, 2, 32, 32)
    targets = [{"boxes": torch.tensor([[10.0, 10.0, 50.0, 40.0]]), "labels": torch.tensor([1])},
               {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.long)}]
    enc = encode_targets(targets, 4, (32, 32))
    losses = DetectionLoss()(out, enc)
    losses["loss"].backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


def test_encode_decode_roundtrip():
    boxes = torch.tensor([[12.0, 20.0, 60.0, 44.0], [70.0, 70.0, 110.0, 120.0]])
    labels = torch.tensor([0, 2])
    enc = encode_targets([{"boxes": boxes, "labels": labels}], 3, (32, 32))
    # build "perfect" network outputs from the encoded targets
    logits = torch.logit(enc["heatmap"].clamp(1e-6, 1 - 1e-6))
    size = torch.zeros(1, 2, 32, 32)
    off = torch.zeros(1, 2, 32, 32)
    for k in range(2):
        i = enc["ind"][0, k]
        size[0, :, i // 32, i % 32] = enc["size"][0, k]
        off[0, :, i // 32, i % 32] = enc["offset"][0, k]
    det = decode({"heatmap": logits, "size": size, "offset": off}, threshold=0.9)[0]
    order = det["labels"].argsort()
    torch.testing.assert_close(det["boxes"][order], boxes, atol=1e-3, rtol=0)
    assert STRIDE == 4


def test_average_precision_perfect_and_empty():
    gt = [{"boxes": torch.tensor([[0.0, 0, 10, 10]]), "labels": torch.tensor([0])}]
    perfect = [{"boxes": torch.tensor([[0.0, 0, 10, 10]]), "scores": torch.tensor([0.9]),
                "labels": torch.tensor([0])}]
    none = [{"boxes": torch.zeros(0, 4), "scores": torch.zeros(0),
             "labels": torch.zeros(0, dtype=torch.long)}]
    assert average_precision(perfect, gt, 1)["mAP"] == pytest.approx(1.0)
    assert average_precision(none, gt, 1)["mAP"] == 0.0


# --------------------------------------------------------------- auditor
def test_audit_tools():
    tools = AuditTools(make_coco(), [], {})
    small = tools.find_small_boxes(max_relative_area=0.001, min_side_px=4)
    assert small["flagged"] == 1 and small["worst"][0]["ann_id"] == 3
    bal = tools.class_balance()
    assert bal["instances"] == {"capacitor": 2, "resistor": 1}
    assert bal["imbalance_ratio_max_over_min"] == 2.0
    anomalies = tools.find_annotation_anomalies()
    assert anomalies["near_duplicates"] == 1 and anomalies["low_confidence"] == 1
    stats = tools.compute_box_area_stats("capacitor")
    assert stats["count"] == 2 and stats["box_area_px"]["median"] == 600
    assert "error" in tools.call("does_not_exist", {})
    assert "error" in tools.call("class_balance", json.dumps({"bogus": 1}))


class _ScriptedLLM:
    """Fake backend: answers without a tool, then calls one, then answers."""

    def __init__(self):
        self.calls = 0

    def chat(self, messages, tools):
        self.calls += 1
        if self.calls == 1:
            return {"role": "assistant", "content": "Looks balanced.", "tool_calls": []}
        if self.calls == 2:
            return {"role": "assistant", "content": "", "tool_calls": [{
                "id": "c1", "type": "function",
                "function": {"name": "class_balance", "arguments": "{}"}}]}
        assert messages[-1]["role"] == "tool" and "resistor" in messages[-1]["content"]
        return {"role": "assistant", "content": "resistor is under-represented",
                "tool_calls": []}


class _NoStore:
    def search(self, query, k):
        return []


def test_agent_loop_guardrail_forces_tool_use():
    from llm_auditor import DataAuditor
    auditor = DataAuditor(_NoStore(), AuditTools(make_coco(), [], {}), _ScriptedLLM())
    ans = auditor.ask("Is the dataset balanced?")
    assert [t["tool"] for t in ans.tool_calls] == ["(guardrail)", "class_balance"]
    assert "resistor" in ans.answer


def test_chunker_repeats_header_and_respects_size():
    text = "HEADER line\n" + "\n".join(f"row {i} " + "x" * 50 for i in range(40))
    chunks = chunk_document("doc", text, max_chars=300)
    assert len(chunks) > 1
    assert all(c.text.startswith("HEADER line") for c in chunks)
    assert all(len(c.text) <= 300 + 70 for c in chunks)
