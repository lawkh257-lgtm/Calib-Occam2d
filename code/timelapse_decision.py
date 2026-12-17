"""Post-hoc t1→t2 decision layer: pixel CVA → anomaly bodies → pluggable labels.

Independent of CalibratedAntisymmetricChangeNet / CalibProductNet. No training,
no Occam in a backward pass. Two-epoch outputs are trends, not a time series.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

DET_THR = 0.03
WEAK_HI = 0.1
DEFAULT_PLUGINS = ("polarity", "intensity", "migrate", "grow", "appear", "confidence")
DEPTH_BINS = ("shallow", "mid", "deep")

LABEL_ZH = {
    "conductive_increase": "导电增强",
    "resistive_increase": "电阻增强",
    "weak_change": "弱变化",
    "strong_change": "强变化",
    "amplify_vs_explicit": "相对 Occam 放大",
    "attenuate_vs_explicit": "相对 Occam 收缩",
    "similar_vs_explicit": "相对 Occam 相当",
    "expand": "扩展",
    "shrink": "收缩",
    "stable_area": "面积稳定",
    "change_locus": "变化斑块",
    "appear": "新生",
    "disappear": "消失",
    "migrate_right": "右移",
    "migrate_left": "左移",
    "deepen": "加深",
    "shallow": "变浅",
    "stable_location": "位置稳定",
    "uncertain": "不确定",
    "intensify": "异常增强",
    "weaken": "异常减弱",
}

DUAL_LABEL = {
    "conductive_increase": "resistive_increase",
    "resistive_increase": "conductive_increase",
    "amplify_vs_explicit": "attenuate_vs_explicit",
    "attenuate_vs_explicit": "amplify_vs_explicit",
    "expand": "shrink",
    "shrink": "expand",
    "appear": "disappear",
    "disappear": "appear",
    "migrate_right": "migrate_left",
    "migrate_left": "migrate_right",
    "deepen": "shallow",
    "shallow": "deepen",
    "intensify": "weaken",
    "weaken": "intensify",
}


def _to_2d(arr) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 3:
        a = a[0]
    if a.ndim != 2:
        raise ValueError(f"expected 2-D map, got shape {a.shape}")
    return a


def _optional_2d(arr) -> Optional[np.ndarray]:
    if arr is None:
        return None
    return _to_2d(arr)


def _label_components(mask: np.ndarray) -> Tuple[np.ndarray, int]:
    mask = np.asarray(mask, dtype=bool)
    try:
        from scipy import ndimage

        labeled, n = ndimage.label(mask)
        return labeled.astype(np.int32), int(n)
    except Exception:
        h, w = mask.shape
        labeled = np.zeros((h, w), dtype=np.int32)
        n = 0
        for i in range(h):
            for j in range(w):
                if not mask[i, j] or labeled[i, j]:
                    continue
                n += 1
                stack = [(i, j)]
                labeled[i, j] = n
                while stack:
                    y, x = stack.pop()
                    for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                        if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and labeled[ny, nx] == 0:
                            labeled[ny, nx] = n
                            stack.append((ny, nx))
        return labeled, n


def _depth_bin(row: float, height: int) -> str:
    if height <= 1:
        return "mid"
    frac = float(row) / float(height - 1)
    if frac < 1.0 / 3.0:
        return "shallow"
    if frac < 2.0 / 3.0:
        return "mid"
    return "deep"


def _principal_axis(rows: np.ndarray, cols: np.ndarray) -> Tuple[float, float]:
    if rows.size < 3:
        return 0.0, 1.0
    pts = np.stack([rows.astype(np.float64), cols.astype(np.float64)], axis=1)
    pts = pts - pts.mean(axis=0, keepdims=True)
    cov = np.cov(pts, rowvar=False)
    if not np.all(np.isfinite(cov)):
        return 0.0, 1.0
    evals, evecs = np.linalg.eigh(cov)
    axis = evecs[:, int(np.argmax(evals))]
    return float(axis[0]), float(axis[1])


def _body_from_mask(
    body_id: int,
    mask: np.ndarray,
    *,
    kind: str,
    value_map: np.ndarray,
    polarity_from: str,
    support: Optional[np.ndarray] = None,
    uncertainty: Optional[np.ndarray] = None,
    background: Optional[float] = None,
) -> dict:
    rows, cols = np.nonzero(mask)
    n = int(rows.size)
    weights = np.abs(value_map[mask]).astype(np.float64)
    wsum = float(weights.sum())
    if wsum <= 1e-12:
        weights = np.ones(n, dtype=np.float64)
        wsum = float(n)
    cy = float((rows * weights).sum() / wsum)
    cx = float((cols * weights).sum() / wsum)
    mean_val = float(value_map[mask].mean()) if n else 0.0
    peak = float(value_map[mask][np.argmax(np.abs(value_map[mask]))]) if n else 0.0
    if polarity_from == "delta":
        polarity = "conductive" if mean_val < 0 else "resistive"
    else:
        bg = 0.0 if background is None else float(background)
        polarity = "conductive" if mean_val < bg else "resistive"
    axis_row, axis_col = _principal_axis(rows, cols)
    h = int(mask.shape[0])
    body = {
        "id": int(body_id),
        "kind": kind,
        "area": n,
        "centroid_row": cy,
        "centroid_col": cx,
        "mean_value": mean_val,
        "peak_value": peak,
        "polarity": polarity,
        "axis_row": axis_row,
        "axis_col": axis_col,
        "depth_bin": _depth_bin(cy, h),
        "mean_s": None if support is None else float(support[mask].mean()),
        "mean_sigma": None if uncertainty is None else float(uncertainty[mask].mean()),
    }
    return body


def extract_pixel_cva(
    delta: np.ndarray,
    *,
    support: Optional[np.ndarray] = None,
    uncertainty: Optional[np.ndarray] = None,
    threshold: float = DET_THR,
    s_min: Optional[float] = 0.5,
) -> dict:
    d = _to_2d(delta)
    s = _optional_2d(support)
    sig = _optional_2d(uncertainty)
    mag = np.abs(d)
    mask = mag >= float(threshold)
    if s is not None and s_min is not None:
        mask = mask & (s >= float(s_min))
    inv_sig = None if sig is None else (1.0 / np.clip(sig, 1e-6, None)).astype(np.float32)
    return {
        "delta": d,
        "magnitude": mag.astype(np.float32),
        "polarity": np.sign(d).astype(np.float32),
        "support": s,
        "uncertainty": sig,
        "inv_sigma": inv_sig,
        "mask": mask,
        "threshold": float(threshold),
        "s_min": None if s_min is None else float(s_min),
    }


def extract_change_bodies(
    cva: dict,
    *,
    min_area: int = 4,
) -> Tuple[List[dict], np.ndarray]:
    mask = np.asarray(cva["mask"], dtype=bool)
    labeled, n = _label_components(mask)
    bodies: List[dict] = []
    keep = np.zeros_like(labeled)
    next_id = 1
    for lab in range(1, n + 1):
        m = labeled == lab
        if int(m.sum()) < int(min_area):
            continue
        bodies.append(
            _body_from_mask(
                next_id,
                m,
                kind="change_locus",
                value_map=cva["delta"],
                polarity_from="delta",
                support=cva.get("support"),
                uncertainty=cva.get("uncertainty"),
            )
        )
        keep[m] = next_id
        next_id += 1
    return bodies, keep


def extract_epoch_bodies(
    field: np.ndarray,
    *,
    min_area: int = 4,
    body_abs_thr: float = 0.15,
    support: Optional[np.ndarray] = None,
    uncertainty: Optional[np.ndarray] = None,
    kind: str = "epoch",
) -> Tuple[List[dict], np.ndarray]:
    f = _to_2d(field)
    bg = float(np.median(f))
    mask = np.abs(f - bg) >= float(body_abs_thr)
    labeled, n = _label_components(mask)
    bodies: List[dict] = []
    keep = np.zeros_like(labeled)
    next_id = 1
    for lab in range(1, n + 1):
        m = labeled == lab
        if int(m.sum()) < int(min_area):
            continue
        bodies.append(
            _body_from_mask(
                next_id,
                m,
                kind=kind,
                value_map=f,
                polarity_from="field",
                support=support,
                uncertainty=uncertainty,
                background=bg,
            )
        )
        keep[m] = next_id
        next_id += 1
    return bodies, keep


def _iou(lab_a: np.ndarray, id_a: int, lab_b: np.ndarray, id_b: int) -> float:
    a = lab_a == id_a
    b = lab_b == id_b
    inter = float(np.logical_and(a, b).sum())
    union = float(np.logical_or(a, b).sum())
    return 0.0 if union <= 0 else inter / union


def match_epoch_bodies(
    bodies_t1: Sequence[dict],
    bodies_t2: Sequence[dict],
    labels_t1: np.ndarray,
    labels_t2: np.ndarray,
    *,
    max_dist_frac: float = 0.45,
    min_iou: float = 0.02,
) -> List[dict]:
    if not bodies_t1 or not bodies_t2:
        return []
    h, w = labels_t1.shape
    diag = float(np.hypot(h, w))
    max_dist = max_dist_frac * diag
    pairs: List[Tuple[float, int, int]] = []
    for a in bodies_t1:
        for b in bodies_t2:
            dist = float(
                np.hypot(
                    a["centroid_row"] - b["centroid_row"],
                    a["centroid_col"] - b["centroid_col"],
                )
            )
            iou = _iou(labels_t1, a["id"], labels_t2, b["id"])
            if dist > max_dist and iou < min_iou:
                continue
            cost = dist / max(diag, 1.0) + (1.0 - iou)
            pairs.append((cost, a["id"], b["id"]))
    pairs.sort()
    used_t1: set[int] = set()
    used_t2: set[int] = set()
    by1 = {b["id"]: b for b in bodies_t1}
    by2 = {b["id"]: b for b in bodies_t2}
    matches: List[dict] = []
    for _cost, i1, i2 in pairs:
        if i1 in used_t1 or i2 in used_t2:
            continue
        used_t1.add(i1)
        used_t2.add(i2)
        a = by1[i1]
        b = by2[i2]
        area_t1 = max(int(a["area"]), 1)
        matches.append(
            {
                "t1_id": i1,
                "t2_id": i2,
                "iou": _iou(labels_t1, i1, labels_t2, i2),
                "d_row": float(b["centroid_row"] - a["centroid_row"]),
                "d_col": float(b["centroid_col"] - a["centroid_col"]),
                "area_ratio": float(b["area"]) / float(area_t1),
                "mean_value_t1": float(a["mean_value"]),
                "mean_value_t2": float(b["mean_value"]),
                "polarity_t1": a["polarity"],
                "polarity_t2": b["polarity"],
            }
        )
    return matches


def _anomaly_strength(mean_value: float, background: float) -> float:
    return abs(float(mean_value) - float(background))


@dataclass
class DecisionContext:
    cva: dict
    change_bodies: List[dict]
    change_labels: np.ndarray
    t1: Optional[np.ndarray] = None
    t2: Optional[np.ndarray] = None
    delta_explicit: Optional[np.ndarray] = None
    bodies_t1: List[dict] = field(default_factory=list)
    bodies_t2: List[dict] = field(default_factory=list)
    labels_t1: Optional[np.ndarray] = None
    labels_t2: Optional[np.ndarray] = None
    matches: List[dict] = field(default_factory=list)
    bg_t1: Optional[float] = None
    bg_t2: Optional[float] = None
    grow_ratio: float = 1.15
    migrate_min_px: float = 1.0
    intensity_ratio: float = 1.15


def _card(
    plugin: str,
    label: str,
    body_id,
    vector: Sequence[float],
    score: float,
    evidence: dict,
) -> dict:
    return {
        "plugin": plugin,
        "label": label,
        "body_id": body_id,
        "vector": [float(vector[0]), float(vector[1])],
        "score": float(np.clip(score, 0.0, 1.0)),
        "evidence": evidence,
    }


def _score_from_area_amp(area: int, amp: float, cap_area: float = 80.0) -> float:
    return float(np.clip(0.35 * (area / cap_area) + 0.65 * (abs(amp) / WEAK_HI), 0.0, 1.0))


def plugin_polarity(ctx: DecisionContext) -> List[dict]:
    out = []
    for b in ctx.change_bodies:
        label = "conductive_increase" if b["polarity"] == "conductive" else "resistive_increase"
        out.append(
            _card(
                "polarity",
                label,
                b["id"],
                [0.0, 0.0],
                _score_from_area_amp(b["area"], b["mean_value"]),
                {"mean_delta": b["mean_value"], "peak": b["peak_value"], "depth_bin": b["depth_bin"]},
            )
        )
    return out


def plugin_intensity(ctx: DecisionContext) -> List[dict]:
    out = []
    d = ctx.cva["delta"]
    exp = ctx.delta_explicit
    bg1 = ctx.bg_t1
    bg2 = ctx.bg_t2
    for m in ctx.matches:
        if bg1 is None or bg2 is None:
            continue
        s1 = _anomaly_strength(m["mean_value_t1"], bg1)
        s2 = _anomaly_strength(m["mean_value_t2"], bg2)
        if s2 > s1 * ctx.intensity_ratio:
            lab = "intensify"
        elif s1 > s2 * ctx.intensity_ratio:
            lab = "weaken"
        else:
            continue
        out.append(
            _card(
                "intensity",
                lab,
                {"t1": m["t1_id"], "t2": m["t2_id"]},
                [0.0, float(s2 - s1)],
                float(np.clip(abs(s2 - s1) / max(WEAK_HI, 1e-6), 0, 1)),
                {"strength_t1": s1, "strength_t2": s2},
            )
        )
    for b in ctx.change_bodies:
        amp = abs(float(b["mean_value"]))
        band = "strong_change" if amp >= WEAK_HI else "weak_change"
        out.append(
            _card(
                "intensity",
                band,
                b["id"],
                [0.0, 0.0],
                _score_from_area_amp(b["area"], amp),
                {"mean_abs_delta": amp, "band": band},
            )
        )
        if exp is None:
            continue
        msk = ctx.change_labels == b["id"]
        pred_m = float(np.mean(np.abs(d[msk])))
        exp_m = float(np.mean(np.abs(exp[msk])))
        if exp_m < 1e-8 and pred_m < 1e-8:
            continue
        if pred_m > exp_m * ctx.intensity_ratio:
            vs = "amplify_vs_explicit"
        elif exp_m > pred_m * ctx.intensity_ratio:
            vs = "attenuate_vs_explicit"
        else:
            vs = "similar_vs_explicit"
        out.append(
            _card(
                "intensity",
                vs,
                b["id"],
                [0.0, 0.0],
                float(np.clip(abs(pred_m - exp_m) / max(exp_m, WEAK_HI), 0, 1)),
                {"mean_abs_pred": pred_m, "mean_abs_explicit": exp_m},
            )
        )
    return out


def plugin_migrate(ctx: DecisionContext) -> List[dict]:
    out = []
    for m in ctx.matches:
        dcol = float(m["d_col"])
        drow = float(m["d_row"])
        dist = float(np.hypot(dcol, drow))
        body_id = {"t1": m["t1_id"], "t2": m["t2_id"]}
        if dist < ctx.migrate_min_px:
            out.append(
                _card(
                    "migrate",
                    "stable_location",
                    body_id,
                    [dcol, drow],
                    0.4,
                    {"distance_px": dist},
                )
            )
            continue
        if abs(drow) > abs(dcol):
            lab = "deepen" if drow > 0 else "shallow"
        else:
            lab = "migrate_right" if dcol > 0 else "migrate_left"
        out.append(
            _card(
                "migrate",
                lab,
                body_id,
                [dcol, drow],
                float(np.clip(dist / 16.0, 0, 1)),
                {"distance_px": dist, "d_row": drow, "d_col": dcol},
            )
        )
    return out


def plugin_grow(ctx: DecisionContext) -> List[dict]:
    out = []
    if ctx.matches:
        for m in ctx.matches:
            ratio = float(m["area_ratio"])
            if ratio >= ctx.grow_ratio:
                lab = "expand"
            elif ratio <= 1.0 / ctx.grow_ratio:
                lab = "shrink"
            else:
                lab = "stable_area"
            out.append(
                _card(
                    "grow",
                    lab,
                    {"t1": m["t1_id"], "t2": m["t2_id"]},
                    [ratio, 0.0],
                    float(np.clip(abs(np.log(max(ratio, 1e-6))), 0, 1)),
                    {"area_ratio": ratio, "iou": m["iou"]},
                )
            )
        return out
    for b in ctx.change_bodies:
        out.append(
            _card(
                "grow",
                "change_locus",
                b["id"],
                [0.0, 0.0],
                _score_from_area_amp(b["area"], b["mean_value"]),
                {"note": "no t1/t2 match; not a volume change"},
            )
        )
    return out


def plugin_appear(ctx: DecisionContext) -> List[dict]:
    if ctx.labels_t1 is None or ctx.labels_t2 is None:
        return []
    matched_t1 = {m["t1_id"] for m in ctx.matches}
    matched_t2 = {m["t2_id"] for m in ctx.matches}
    out = []
    for b in ctx.bodies_t2:
        if b["id"] in matched_t2:
            continue
        out.append(
            _card(
                "appear",
                "appear",
                {"t2": b["id"]},
                [b["centroid_col"], b["centroid_row"]],
                _score_from_area_amp(b["area"], b["mean_value"] - (ctx.bg_t2 or 0.0)),
                {"centroid": [b["centroid_col"], b["centroid_row"]], "area": b["area"]},
            )
        )
    for b in ctx.bodies_t1:
        if b["id"] in matched_t1:
            continue
        out.append(
            _card(
                "appear",
                "disappear",
                {"t1": b["id"]},
                [b["centroid_col"], b["centroid_row"]],
                _score_from_area_amp(b["area"], b["mean_value"] - (ctx.bg_t1 or 0.0)),
                {"centroid": [b["centroid_col"], b["centroid_row"]], "area": b["area"]},
            )
        )
    return out


def plugin_confidence(ctx: DecisionContext) -> List[dict]:
    out = []
    for b in ctx.change_bodies:
        reasons = []
        factor = 1.0
        ms = b.get("mean_s")
        sig = b.get("mean_sigma")
        if ms is not None and ms < 0.35:
            reasons.append("low_support")
            factor *= 0.5
        if sig is not None and sig > 0.12:
            reasons.append("high_sigma")
            factor *= 0.5
        if not reasons:
            continue
        out.append(
            _card(
                "confidence",
                "uncertain",
                b["id"],
                [0.0, 0.0],
                float(1.0 - factor),
                {"reasons": reasons, "mean_s": ms, "mean_sigma": sig, "score_factor": factor},
            )
        )
    return out


PLUGIN_FNS: Dict[str, Callable[[DecisionContext], List[dict]]] = {
    "polarity": plugin_polarity,
    "intensity": plugin_intensity,
    "migrate": plugin_migrate,
    "grow": plugin_grow,
    "appear": plugin_appear,
    "confidence": plugin_confidence,
}


def parse_plugins(names: Optional[Iterable[str] | str]) -> Tuple[str, ...]:
    if names is None:
        return DEFAULT_PLUGINS
    if isinstance(names, str):
        parts = [p.strip() for p in names.replace(";", ",").split(",") if p.strip()]
    else:
        parts = [str(p).strip() for p in names if str(p).strip()]
    if not parts:
        return DEFAULT_PLUGINS
    unknown = [p for p in parts if p not in PLUGIN_FNS]
    if unknown:
        raise ValueError(f"unknown decision plugins: {unknown}")
    return tuple(parts)


def dualize_decisions(decisions: Sequence[dict]) -> List[dict]:
    out = []
    for d in decisions:
        item = dict(d)
        item["label"] = DUAL_LABEL.get(d["label"], d["label"])
        vec = d.get("vector") or [0.0, 0.0]
        item["vector"] = [-float(vec[0]), -float(vec[1])]
        if isinstance(item.get("body_id"), dict):
            bid = dict(item["body_id"])
            if "t1" in bid and "t2" in bid:
                bid["t1"], bid["t2"] = bid["t2"], bid["t1"]
            elif "t1" in bid:
                bid = {"t2": bid["t1"]}
            elif "t2" in bid:
                bid = {"t1": bid["t2"]}
            item["body_id"] = bid
        out.append(item)
    return out


def decide(
    delta,
    *,
    support=None,
    uncertainty=None,
    t1=None,
    t2=None,
    delta_explicit=None,
    plugins: Optional[Iterable[str] | str] = None,
    threshold: float = DET_THR,
    s_min: Optional[float] = 0.5,
    min_area: int = 4,
    body_abs_thr: float = 0.15,
    grow_ratio: float = 1.15,
    migrate_min_px: float = 1.0,
) -> dict:
    plugin_names = parse_plugins(plugins)
    cva = extract_pixel_cva(
        delta, support=support, uncertainty=uncertainty, threshold=threshold, s_min=s_min
    )
    change_bodies, change_labels = extract_change_bodies(cva, min_area=min_area)
    t1_m = _optional_2d(t1)
    t2_m = _optional_2d(t2)
    exp = _optional_2d(delta_explicit)
    bodies_t1: List[dict] = []
    bodies_t2: List[dict] = []
    labels_t1 = labels_t2 = None
    matches: List[dict] = []
    bg_t1 = bg_t2 = None
    if t1_m is not None and t2_m is not None:
        bg_t1 = float(np.median(t1_m))
        bg_t2 = float(np.median(t2_m))
        bodies_t1, labels_t1 = extract_epoch_bodies(
            t1_m,
            min_area=min_area,
            body_abs_thr=body_abs_thr,
            support=cva.get("support"),
            uncertainty=cva.get("uncertainty"),
            kind="epoch_t1",
        )
        bodies_t2, labels_t2 = extract_epoch_bodies(
            t2_m,
            min_area=min_area,
            body_abs_thr=body_abs_thr,
            support=cva.get("support"),
            uncertainty=cva.get("uncertainty"),
            kind="epoch_t2",
        )
        matches = match_epoch_bodies(bodies_t1, bodies_t2, labels_t1, labels_t2)

    ctx = DecisionContext(
        cva=cva,
        change_bodies=change_bodies,
        change_labels=change_labels,
        t1=t1_m,
        t2=t2_m,
        delta_explicit=exp,
        bodies_t1=bodies_t1,
        bodies_t2=bodies_t2,
        labels_t1=labels_t1,
        labels_t2=labels_t2,
        matches=matches,
        bg_t1=bg_t1,
        bg_t2=bg_t2,
        grow_ratio=grow_ratio,
        migrate_min_px=migrate_min_px,
    )
    decisions: List[dict] = []
    for name in plugin_names:
        decisions.extend(PLUGIN_FNS[name](ctx))

    conf_factor = {b["id"]: 1.0 for b in change_bodies}
    for d in decisions:
        if d["plugin"] != "confidence":
            continue
        bid = d["body_id"]
        if isinstance(bid, int):
            conf_factor[bid] = float(d["evidence"].get("score_factor", 0.5))
    for d in decisions:
        if d["plugin"] == "confidence":
            continue
        bid = d["body_id"]
        if isinstance(bid, int) and bid in conf_factor:
            d["score"] = float(np.clip(d["score"] * conf_factor[bid], 0.0, 1.0))

    summary_labels = [d["label"] for d in decisions if d["plugin"] != "confidence"]
    for d in decisions:
        d["narrative_zh"] = narrative_for(d, True)
        d["narrative_en"] = narrative_for(d, False)
    return {
        "threshold": float(threshold),
        "s_min": None if s_min is None else float(s_min),
        "plugins": list(plugin_names),
        "n_change_bodies": len(change_bodies),
        "n_epoch_t1": len(bodies_t1),
        "n_epoch_t2": len(bodies_t2),
        "n_matched": len(matches),
        "n_decisions": len(decisions),
        "bodies": change_bodies,
        "bodies_t1": bodies_t1,
        "bodies_t2": bodies_t2,
        "matches": matches,
        "decisions": decisions,
        "summary_labels": summary_labels,
        "change_labels": change_labels,
        "labels_t1": labels_t1,
        "labels_t2": labels_t2,
        "delta": cva["delta"],
    }


def _body_tag(body_id) -> str:
    if isinstance(body_id, dict):
        if "t1" in body_id and "t2" in body_id:
            return f"t1#{body_id['t1']}→t2#{body_id['t2']}"
        if "t2" in body_id:
            return f"t2#{body_id['t2']}"
        if "t1" in body_id:
            return f"t1#{body_id['t1']}"
    return f"#{body_id}"


def narrative_for(decision: dict, chinese: bool = True) -> str:
    lab = str(decision.get("label") or "")
    bid = _body_tag(decision.get("body_id"))
    vec = decision.get("vector") or [0.0, 0.0]
    ev = decision.get("evidence") or {}
    dx, dy = float(vec[0]), float(vec[1])
    if chinese:
        table = {
            "conductive_increase": f"{bid} 以导电增强为主，电阻率下降。",
            "resistive_increase": f"{bid} 以电阻增强为主，电阻率上升。",
            "weak_change": f"{bid} 落在弱变化带（|Δ| < 0.1）。",
            "strong_change": f"{bid} 为强变化体（|Δ| ≥ 0.1）。",
            "amplify_vs_explicit": f"{bid} 的预测幅度强于 Occam 直接差分。",
            "attenuate_vs_explicit": f"{bid} 的预测幅度弱于 Occam 直接差分。",
            "similar_vs_explicit": f"{bid} 的预测幅度与 Occam 直接差分相当。",
            "expand": f"匹配异常体面积扩大到原来的 {abs(dx) if abs(dx) > 0.05 else float(ev.get('area_ratio') or 1):.1f} 倍。",
            "shrink": f"匹配异常体面积收缩到原来的 {abs(dx) if abs(dx) > 0.05 else float(ev.get('area_ratio') or 1):.1f} 倍。",
            "stable_area": "匹配异常体面积基本稳定。",
            "change_locus": f"{bid} 只是变化斑块，还不能判断地质体体积增减。",
            "appear": f"{bid} 在 t2 新出现，t1 没有对上的前身。",
            "disappear": f"{bid} 在 t2 消失。",
            "migrate_right": f"异常体向右迁移约 {dx:.1f} 列" + (f"，并变浅 {abs(dy):.1f} 行。" if dy < -0.3 else (f"，并加深 {dy:.1f} 行。" if dy > 0.3 else "。")),
            "migrate_left": f"异常体向左迁移约 {abs(dx):.1f} 列" + (f"，并变浅 {abs(dy):.1f} 行。" if dy < -0.3 else (f"，并加深 {dy:.1f} 行。" if dy > 0.3 else "。")),
            "deepen": f"异常体加深约 {dy:.1f} 行（水平位移 {dx:.1f} 列）。",
            "shallow": f"异常体变浅约 {abs(dy):.1f} 行（水平位移 {dx:.1f} 列）。",
            "stable_location": "匹配异常体位置基本稳定。",
            "intensify": "匹配异常体的异常幅度增强。",
            "weaken": "匹配异常体的异常幅度减弱。",
            "uncertain": f"{bid} 门控偏低或不确定度偏高，结论已降权。",
        }
        return table.get(lab, f"{bid}：{LABEL_ZH.get(lab, lab)}。")
    table = {
        "conductive_increase": f"{bid} is a conductive increase (resistivity down).",
        "resistive_increase": f"{bid} is a resistive increase (resistivity up).",
        "weak_change": f"{bid} sits in the weak-change band (|Δ|<0.1).",
        "strong_change": f"{bid} is a strong change body (|Δ|≥0.1).",
        "amplify_vs_explicit": f"{bid} is stronger than the explicit Occam difference.",
        "attenuate_vs_explicit": f"{bid} is weaker than the explicit Occam difference.",
        "similar_vs_explicit": f"{bid} matches the explicit Occam difference in amplitude.",
        "expand": f"The matched body expanded to {abs(dx) if abs(dx) > 0.05 else float(ev.get('area_ratio') or 1):.1f}× its t1 area.",
        "shrink": f"The matched body shrank to {abs(dx) if abs(dx) > 0.05 else float(ev.get('area_ratio') or 1):.1f}× its t1 area.",
        "stable_area": "Matched body area is stable.",
        "change_locus": f"{bid} is a change locus, not a volume change.",
        "appear": f"{bid} appears at t2 with no t1 counterpart.",
        "disappear": f"{bid} disappears at t2.",
        "migrate_right": f"The body migrates right by {dx:.1f} cells" + (f" and shallows by {abs(dy):.1f}." if dy < -0.3 else (f" and deepens by {dy:.1f}." if dy > 0.3 else ".")),
        "migrate_left": f"The body migrates left by {abs(dx):.1f} cells" + (f" and shallows by {abs(dy):.1f}." if dy < -0.3 else (f" and deepens by {dy:.1f}." if dy > 0.3 else ".")),
        "deepen": f"The body deepens by {dy:.1f} cells (horizontal {dx:.1f}).",
        "shallow": f"The body shallows by {abs(dy):.1f} cells (horizontal {dx:.1f}).",
        "stable_location": "Matched body location is stable.",
        "intensify": "Matched anomaly amplitude intensified.",
        "weaken": "Matched anomaly amplitude weakened.",
        "uncertain": f"{bid} is down-weighted (low s or high σ).",
    }
    return table.get(lab, f"{bid}: {lab}.")


_STORY_SKIP = {"similar_vs_explicit", "weak_change", "stable_location", "stable_area"}
_STORY_PLUGIN_ORDER = ("migrate", "grow", "appear", "intensity", "polarity", "confidence")


def primary_narratives(report: dict, chinese: bool = True, limit: int = 6) -> List[str]:
    key = "narrative_zh" if chinese else "narrative_en"
    ranked: List[dict] = []
    for d in report.get("decisions") or []:
        if d.get("label") in _STORY_SKIP:
            continue
        ranked.append(d)
    ranked.sort(
        key=lambda d: (
            _STORY_PLUGIN_ORDER.index(d["plugin"]) if d.get("plugin") in _STORY_PLUGIN_ORDER else 9,
            -float(d.get("score") or 0.0),
        )
    )
    out = []
    seen = set()
    for d in ranked:
        text = d.get(key) or narrative_for(d, chinese)
        if text in seen:
            continue
        seen.add(text)
        out.append(text)
        if len(out) >= int(limit):
            break
    if not out:
        out.append("未识别到可叙述的变化斑块。" if chinese else "No narratable change bodies.")
    return out


def draw_decision_overlay(ax, report: dict, *, show_epoch_contours: bool = True) -> int:
    """Draw contours, centroids, and migration arrows onto an imshow axes. Returns arrow count."""
    from matplotlib.patches import FancyArrowPatch

    labels = report.get("change_labels")
    if labels is not None:
        lab = np.asarray(labels)
        if lab.size and lab.max() > 0:
            ax.contour(lab > 0, levels=[0.5], colors="#111111", linewidths=1.15, zorder=4)
    for b in report.get("bodies") or []:
        ax.plot(b["centroid_col"], b["centroid_row"], "o", color="#111", markersize=5, zorder=6)
        ax.text(
            float(b["centroid_col"]) + 0.7,
            float(b["centroid_row"]),
            f"#{b['id']}",
            color="#111",
            fontsize=8,
            zorder=7,
            clip_on=False,
        )
    if show_epoch_contours:
        lt1 = report.get("labels_t1")
        lt2 = report.get("labels_t2")
        if lt1 is not None:
            ax.contour(np.asarray(lt1) > 0, levels=[0.5], colors="#74add1", linewidths=0.8, linestyles="--", zorder=3)
        if lt2 is not None:
            ax.contour(np.asarray(lt2) > 0, levels=[0.5], colors="#0f8b83", linewidths=0.8, linestyles="--", zorder=3)

    n_arrows = 0
    by1 = {b["id"]: b for b in report.get("bodies_t1") or []}
    by2 = {b["id"]: b for b in report.get("bodies_t2") or []}
    for m in report.get("matches") or []:
        a = by1.get(m["t1_id"])
        b = by2.get(m["t2_id"])
        if a is None or b is None:
            continue
        x0, y0 = float(a["centroid_col"]), float(a["centroid_row"])
        x1, y1 = float(b["centroid_col"]), float(b["centroid_row"])
        if np.hypot(x1 - x0, y1 - y0) < 0.4:
            continue
        ax.plot(x0, y0, "o", color="#74add1", markersize=8, zorder=8, markeredgecolor="white", markeredgewidth=0.6)
        ax.plot(x1, y1, "o", color="#0f8b83", markersize=8, zorder=8, markeredgecolor="white", markeredgewidth=0.6)
        ax.add_patch(
            FancyArrowPatch(
                (x0, y0),
                (x1, y1),
                arrowstyle="-|>",
                mutation_scale=18,
                linewidth=2.4,
                color="#e8751a",
                zorder=9,
                clip_on=False,
                shrinkA=3.0,
                shrinkB=3.0,
            )
        )
        n_arrows += 1
    if n_arrows == 0:
        # fallback: draw migrate vectors from change-locus centroids
        bodies = {b["id"]: b for b in report.get("bodies") or []}
        for d in report.get("decisions") or []:
            if d.get("plugin") != "migrate" or d.get("label") in ("stable_location",):
                continue
            vec = d.get("vector") or [0.0, 0.0]
            dx, dy = float(vec[0]), float(vec[1])
            if np.hypot(dx, dy) < 0.8:
                continue
            bid = d.get("body_id")
            if isinstance(bid, dict) and bid.get("t2") in by2:
                origin = by2[bid["t2"]]
                x1, y1 = float(origin["centroid_col"]), float(origin["centroid_row"])
                x0, y0 = x1 - dx, y1 - dy
            elif isinstance(bid, int) and bid in bodies:
                origin = bodies[bid]
                x0, y0 = float(origin["centroid_col"]), float(origin["centroid_row"])
                x1, y1 = x0 + dx, y0 + dy
            else:
                continue
            ax.add_patch(
                FancyArrowPatch(
                    (x0, y0),
                    (x1, y1),
                    arrowstyle="-|>",
                    mutation_scale=16,
                    linewidth=2.2,
                    color="#e8751a",
                    zorder=9,
                    clip_on=False,
                    shrinkA=2.0,
                    shrinkB=2.0,
                )
            )
            n_arrows += 1
    return n_arrows


def headline(report: dict, chinese: bool = False) -> str:
    n_body = int(report.get("n_change_bodies", 0))
    n_dec = int(report.get("n_decisions", 0))
    labels = list(report.get("summary_labels") or [])
    uniq = []
    for lab in labels:
        if lab not in uniq:
            uniq.append(lab)
    shown = uniq[:6]
    if chinese:
        shown = [LABEL_ZH.get(x, x) for x in shown]
        head = f"{n_body} 个变化斑块 · {n_dec} 条决策"
    else:
        head = f"{n_body} change bodies · {n_dec} decisions"
    if shown:
        head += " · " + " / ".join(shown)
    return head


def _jsonify(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonify(v) for v in obj]
    return obj


def report_for_json(report: dict) -> dict:
    skip = {"change_labels", "labels_t1", "labels_t2", "delta"}
    return {k: _jsonify(v) for k, v in report.items() if k not in skip}


def write_decision_json(path, report: dict) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report_for_json(report), ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def save_decision_figure(
    out_png,
    report: dict,
    *,
    chinese: bool = False,
    dpi: int = 140,
    title: Optional[str] = None,
) -> Path:
    import matplotlib
    import matplotlib as mpl

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
        }
    )

    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    delta = np.asarray(report["delta"], dtype=np.float32)
    lim = max(float(np.nanpercentile(np.abs(delta), 99.0)), 1e-6)
    fig = plt.figure(figsize=(11.6, 5.0), dpi=140)
    gs = fig.add_gridspec(
        1, 2, width_ratios=[1.28, 1.05], wspace=0.16, left=0.05, right=0.98, top=0.84, bottom=0.08
    )
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(delta, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, shrink=0.88)
    n_arrows = draw_decision_overlay(ax, report)
    ax.set_xticks([])
    ax.set_yticks([])
    sub = f"  ·  {n_arrows} 支迁移箭" if chinese else f"  ·  {n_arrows} migration arrows"
    ax.set_title(
        ("A  预测 ΔR（t1→t2）" if chinese else "A  Predicted ΔR  t1→t2") + sub,
        loc="left",
    )

    ax = fig.add_subplot(gs[0, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("B  " + ("决策结果（自然语言）" if chinese else "Decision story"), loc="left")
    lines = [headline(report, chinese=chinese)]
    lines.extend(primary_narratives(report, chinese=chinese, limit=7))
    ax.text(0.0, 0.97, "\n\n".join(lines), va="top", ha="left", fontsize=9.0, transform=ax.transAxes, linespacing=1.35)
    fig.suptitle(
        title
        or (
            "t1→t2 异常体趋势（像素矢量化决策）"
            if chinese
            else "t1→t2 anomaly trend from pixel change vectors"
        ),
        fontsize=12,
    )
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    return out


def run_decision_outputs(
    delta,
    out_json,
    out_png=None,
    *,
    chinese: bool = False,
    dpi: int = 140,
    **kwargs,
) -> dict:
    report = decide(delta, **kwargs)
    write_decision_json(out_json, report)
    if out_png is not None:
        save_decision_figure(out_png, report, chinese=chinese, dpi=dpi)
    return report
