"""
论文实验共用工具：样本划分、指标、显式差分基线、权重加载。

与 train_timelapse_npz.py 使用相同的 val_split / seed 逻辑，保证评测集与训练一致。
"""

from __future__ import annotations

import glob
import json
import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from timelapse_net import build_timelapse_model, infer_calib_gate_mode
from timelapse_inversion_denoise import DEFAULT_DENOISE_SIGMA, prepare_input_channels
from predict_timelapse_npz import _load_meta, _resolve_samples_dir, run_one

TARGET_KEY_CANDIDATES = (
    "delta_model_log10rho",
    "target_log10rho_delta",
    "delta_inversion_log10rho",
)

DEFAULT_INPUT_KEYS = ("t1_inversion_log10rho", "t2_inversion_log10rho")
DEFAULT_TARGET_KEY = "delta_model_log10rho"


def occam_root() -> str:
    return os.path.dirname(os.path.abspath(__file__))


def default_data_dir(root: Optional[str] = None) -> str:
    """优先使用当前训练数据目录（用户主目录下的 r31x64 数据集）。"""
    root = root or occam_root()
    candidates = [
        os.path.join(os.path.expanduser("~"), "timelapse_output_v3_numpy_v2__r31x64"),
        os.path.join(root, "timelapse_output_v3_numpy_v2__r31x64"),
        os.path.join(root, "timelapse_output_v3_numpy_v2"),
    ]
    for c in candidates:
        if os.path.isdir(c):
            return c
    return candidates[0]


def default_siamese_ckpt(root: Optional[str] = None) -> str:
    root = root or occam_root()
    candidates = [
        os.path.join(root, "runs_experiments", "siamese_mix_w2s1", "timelapse_unet_best.pt"),
        os.path.join(root, "runs_experiments", "siamese_plain_weak_inv", "timelapse_unet_best.pt"),
        os.path.join(root, "runs_experiments", "siamese_inversion", "timelapse_unet_best.pt"),
        os.path.join(root, "runs_experiments", "siamese_residual", "timelapse_unet_best.pt"),
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    return candidates[0]


def default_unet_ckpt(root: Optional[str] = None) -> str:
    root = root or occam_root()
    candidates = [
        os.path.join(root, "runs_experiments", "unet_mix_w2s1", "timelapse_unet_best.pt"),
        os.path.join(root, "runs_experiments", "unet_plain_weak_inv", "timelapse_unet_best.pt"),
        os.path.join(root, "runs_experiments", "unet", "timelapse_unet_best.pt"),
        os.path.join(root, "runs_experiments", "unet_residual", "timelapse_unet_best.pt"),
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    return candidates[0]


def default_split_manifest(root: Optional[str] = None) -> str:
    root = root or occam_root()
    candidates = [
        os.path.join(root, "runs_experiments", "unet", "split_manifest.json"),
        os.path.join(root, "runs_experiments", "siamese_residual", "split_manifest.json"),
        os.path.join(root, "runs_experiments", "siamese_inversion", "split_manifest.json"),
        os.path.join(root, "experiments", "paper_benchmark", "split_manifest.json"),
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    return candidates[0]


def list_sample_npz(data_dir: str) -> List[str]:
    d = _resolve_samples_dir(data_dir)
    paths = sorted(glob.glob(os.path.join(d, "sample_*.npz")))
    if not paths:
        paths = sorted(glob.glob(os.path.join(os.path.abspath(data_dir), "*.npz")))
    return paths


def split_train_val(
    paths: List[str],
    val_split: float = 0.2,
    seed: int = 42,
) -> Tuple[List[str], List[str]]:
    """与 train_timelapse_npz.main 中划分逻辑一致。"""
    if not paths:
        return [], []
    if len(paths) <= 1:
        return list(paths), list(paths)
    perm = np.random.RandomState(seed).permutation(len(paths))
    n_val = max(1, int(len(paths) * val_split))
    n_val = min(n_val, len(paths) - 1)
    val_ix = perm[:n_val]
    train_ix = perm[n_val:]
    val_paths = [paths[i] for i in val_ix]
    train_paths = [paths[i] for i in train_ix]
    return train_paths, val_paths


def save_split_manifest(
    train_paths: List[str],
    val_paths: List[str],
    out_dir: str,
    *,
    val_split: float,
    seed: int,
    data_dir: str,
    input_keys: List[str],
    target_key: str,
) -> str:
    os.makedirs(out_dir, exist_ok=True)
    manifest = {
        "data_dir": os.path.abspath(data_dir),
        "val_split": val_split,
        "seed": seed,
        "input_keys": input_keys,
        "target_key": target_key,
        "n_train": len(train_paths),
        "n_val": len(val_paths),
        "train_paths": [os.path.abspath(p) for p in train_paths],
        "val_paths": [os.path.abspath(p) for p in val_paths],
    }
    path = os.path.join(out_dir, "split_manifest.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    return path


def load_split_manifest(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_target_key(z: np.lib.npyio.NpzFile, preferred: str = DEFAULT_TARGET_KEY) -> Optional[str]:
    if "target_is_placeholder" in z.files and bool(np.asarray(z["target_is_placeholder"]).item()):
        return None
    if "field_has_ground_truth" in z.files and not bool(np.asarray(z["field_has_ground_truth"]).item()):
        return None
    for k in (preferred, *TARGET_KEY_CANDIDATES):
        if k in z.files:
            return k
    return None


def to_2d(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 2:
        return a
    if a.ndim == 3 and a.shape[0] == 1:
        return a[0]
    return np.squeeze(a)


def compute_ssim_2d(pred: np.ndarray, gt: np.ndarray) -> float:
    x = to_2d(pred).ravel()
    y = to_2d(gt).ravel()
    if x.size != y.size or x.size == 0:
        return float("nan")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        return float("nan")
    mu_x = float(np.mean(x))
    mu_y = float(np.mean(y))
    var_x = float(np.var(x))
    var_y = float(np.var(y))
    cov = float(np.mean((x - mu_x) * (y - mu_y)))
    l = max(float(np.max(x) - np.min(x)), float(np.max(y) - np.min(y)), 1e-9)
    c1 = (0.01 * l) ** 2
    c2 = (0.03 * l) ** 2
    num = (2.0 * mu_x * mu_y + c1) * (2.0 * cov + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (var_x + var_y + c2)
    if den < 1e-18:
        return 1.0 if np.allclose(x, y) else 0.0
    return float(np.clip(num / den, -1.0, 1.0))


def masked_stats(
    pred: np.ndarray,
    gt: np.ndarray,
    mask: Optional[np.ndarray],
) -> Tuple[float, float, int]:
    d = (to_2d(pred) - to_2d(gt)) ** 2
    ad = np.abs(to_2d(pred) - to_2d(gt))
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if not np.any(m):
            return float("nan"), float("nan"), 0
        return float(np.mean(d[m])), float(np.mean(ad[m])), int(np.count_nonzero(m))
    return float(np.mean(d)), float(np.mean(ad)), int(d.size)


def evaluate_prediction(
    pred: np.ndarray,
    gt: np.ndarray,
    *,
    weak_abs_threshold: float = 0.1,
    deep_row_start: Optional[int] = 20,
    background_epsilon: float = 1e-6,
    detection_threshold: float = 0.03,
) -> Dict[str, float]:
    gt2 = to_2d(gt)
    pred2 = to_2d(pred)
    mse_full, mae_full, n_pix = masked_stats(pred2, gt2, None)
    weak_mask = np.abs(gt2) < weak_abs_threshold
    mse_weak, mae_weak, n_weak = masked_stats(pred2, gt2, weak_mask)
    if not (0 <= background_epsilon < weak_abs_threshold and detection_threshold > background_epsilon):
        raise ValueError("Invalid region or detection thresholds")
    background = np.abs(gt2) <= background_epsilon
    true_weak = (np.abs(gt2) > background_epsilon) & weak_mask
    strong = np.abs(gt2) >= weak_abs_threshold
    bg_mse, bg_mae, n_bg = masked_stats(pred2, gt2, background)
    tw_mse, tw_mae, n_tw = masked_stats(pred2, gt2, true_weak)
    st_mse, st_mae, n_st = masked_stats(pred2, gt2, strong)
    detectable_weak = true_weak & (np.abs(gt2) >= detection_threshold)
    detected = np.abs(pred2) >= detection_threshold
    n_detectable = int(detectable_weak.sum())
    weak_hits = int((detectable_weak & detected).sum())
    bg_false = int((background & detected).sum())
    if deep_row_start is not None and deep_row_start > 0:
        deep_mask = np.zeros_like(gt2, dtype=bool)
        deep_mask[deep_row_start:, :] = True
        mse_deep, mae_deep, n_deep = masked_stats(pred2, gt2, deep_mask)
    else:
        mse_deep, mae_deep, n_deep = float("nan"), float("nan"), 0
    return {
        "H": float(gt2.shape[0]),
        "W": float(gt2.shape[1]),
        "mse": mse_full,
        "mae": mae_full,
        "ssim": compute_ssim_2d(pred2, gt2),
        "n_pix": float(n_pix),
        "mse_weak": mse_weak,
        "mae_weak": mae_weak,
        "n_weak": float(n_weak),
        "mse_deep": mse_deep,
        "mae_deep": mae_deep,
        "n_deep": float(n_deep),
        "mse_background": bg_mse,
        "mae_background": bg_mae,
        "n_background": n_bg,
        "mse_true_weak": tw_mse,
        "mae_true_weak": tw_mae,
        "n_true_weak": n_tw,
        "mse_strong": st_mse,
        "mae_strong": st_mae,
        "n_strong": n_st,
        "background_false_pixels": bg_false,
        "background_false_rate": bg_false / n_bg if n_bg else float("nan"),
        "n_detectable_weak": n_detectable,
        "weak_detected_pixels": weak_hits,
        "weak_recall": weak_hits / n_detectable if n_detectable else float("nan"),
        "background_epsilon": background_epsilon,
        "detection_threshold": detection_threshold,
    }


def explicit_diff_prediction(
    z: np.lib.npyio.NpzFile,
    input_keys: List[str],
    *,
    denoise_inputs: bool = False,
    denoise_method: str = "gaussian",
    denoise_sigma: float = DEFAULT_DENOISE_SIGMA,
) -> np.ndarray:
    """显式差分基线：M2 - M1（反演域或 model 域，由 input_keys 决定）。"""
    if len(input_keys) != 2:
        raise ValueError("explicit diff 需要两个 input_keys (t1, t2)")
    stack = prepare_input_channels(
        z,
        input_keys,
        denoise=denoise_inputs,
        denoise_method=denoise_method,
        denoise_sigma=denoise_sigma,
    )
    m1 = to_2d(stack[0])
    m2 = to_2d(stack[1])
    if m1.shape != m2.shape:
        raise ValueError(f"shape mismatch: {m1.shape} vs {m2.shape}")
    return (m2 - m1).astype(np.float32)


def load_checkpoint(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    (
        architecture,
        input_keys,
        target_key,
        normalize,
        mean_in,
        std_in,
        mean_t,
        std_t,
        base,
        in_ch,
        denoise_inputs,
        denoise_method,
        denoise_sigma,
        residual,
    ) = _load_meta(ckpt)
    meta_raw = ckpt.get("meta") or {}
    domain_transfer = bool(meta_raw.get("domain_transfer", architecture in ("timc", "timc_net", "timcnet", "fac_timc", "factimc", "fac-timc", "cd_timc", "fac_timc_v2", "factimc_v2", "fac-timc-v2", "stable_fac_timc")))
    _arch_l = str(architecture or "").lower()
    _fac = _arch_l in ("fac_timc", "factimc", "fac-timc", "cd_timc", "fac_timc_v2", "factimc_v2", "fac-timc-v2", "stable_fac_timc")
    use_cross_attn = bool(meta_raw.get("use_cross_attn", False if _fac else True))
    attn_heads = int(meta_raw.get("attn_heads", 4))
    calib_gate_mode = infer_calib_gate_mode(meta_raw, ckpt.get("model_state_dict"))
    if mean_in is not None:
        mean_in = np.asarray(mean_in, dtype=np.float32)
    if std_in is not None:
        std_in = np.asarray(std_in, dtype=np.float32)
    model = build_timelapse_model(
        architecture,
        in_ch=in_ch,
        out_ch=1,
        base=base,
        residual=residual,
        domain_transfer=domain_transfer,
        use_cross_attn=use_cross_attn,
        attn_heads=attn_heads,
        phi_gate_init=float(meta_raw.get("phi_gate_init", -6.0)),
        calib_gate_mode=calib_gate_mode,
        calib_gate_bias=float(meta_raw.get("calib_gate_bias", 5.0) or 5.0),
        leak_head_base=int(meta_raw.get("leak_head_base", 16) or 16),
        use_change_exchange=bool(meta_raw.get("use_change_exchange", False)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    meta = {
        "architecture": architecture,
        "input_keys": list(input_keys),
        "target_key": target_key,
        "normalize": normalize,
        "mean_in": mean_in,
        "std_in": std_in,
        "mean_t": mean_t,
        "std_t": std_t,
        "base": base,
        "in_ch": in_ch,
        "denoise_inputs": denoise_inputs,
        "denoise_method": denoise_method,
        "denoise_sigma": denoise_sigma,
        "residual": residual,
        "siamese_residual": residual and architecture == "siamese",
        "domain_transfer": domain_transfer,
        "use_cross_attn": use_cross_attn,
        "attn_heads": attn_heads,
    }
    return model, meta, ckpt


def predict_with_model(
    z: np.lib.npyio.NpzFile,
    model: torch.nn.Module,
    device: torch.device,
    meta: dict,
) -> np.ndarray:
    return to_2d(
        run_one(
            z,
            model,
            device,
            meta["input_keys"],
            meta["normalize"],
            meta["mean_in"],
            meta["std_in"],
            meta["mean_t"],
            meta["std_t"],
            denoise_inputs=meta.get("denoise_inputs", True),
            denoise_method=meta.get("denoise_method", "gaussian"),
            denoise_sigma=float(meta.get("denoise_sigma", DEFAULT_DENOISE_SIGMA)),
        ).astype(np.float32)
    )


def aggregate_metrics(rows: List[Dict[str, float]]) -> Dict[str, float]:
    if not rows:
        return {}
    out: Dict[str, float] = {}
    for key in ("mse", "mae", "ssim", "mse_weak", "mae_weak", "mse_deep", "mae_deep"):
        vals = [r[key] for r in rows if key in r and not math.isnan(float(r[key]))]
        out[key] = float(np.mean(vals)) if vals else float("nan")
    out["n_samples"] = float(len(rows))
    # Region statistics use pooled pixel counts, avoiding zero-change / empty-mask bias.
    for region in ("background", "true_weak", "strong"):
        count_key = "n_" + region
        count = sum(int(row.get(count_key, 0)) for row in rows)
        out[count_key] = count
        for metric in ("mse", "mae"):
            key = metric + "_" + region
            total = sum(float(row[key]) * int(row[count_key]) for row in rows
                        if row.get(count_key, 0) and np.isfinite(row.get(key, float("nan"))))
            out[key] = total / count if count else float("nan")
    for metric, hits_key, count_key in (
        ("background_false_rate", "background_false_pixels", "n_background"),
        ("weak_recall", "weak_detected_pixels", "n_detectable_weak"),
    ):
        count = sum(int(row.get(count_key, 0)) for row in rows)
        out[metric] = sum(int(row.get(hits_key, 0)) for row in rows) / count if count else float("nan")
    return out
