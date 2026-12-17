# -*- coding: utf-8 -*-
"""Recheck contest Calib weights on bundled demo NPZ samples (CPU by default)."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from eval_timelapse_benchmark import compute_ssim_2d
from predict_timelapse_npz import _load_meta, run_one
from timelapse_net import build_timelapse_model, infer_calib_gate_mode

ROOT = Path(__file__).resolve().parent
KEEP_ATOL = 1e-6
METRIC_RTOL = 1e-5
METRIC_ATOL = 1e-8


def _load_model(ckpt_path: Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    meta_tuple = _load_meta(ckpt)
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
    ) = meta_tuple
    meta_raw = ckpt.get("meta") or {}
    calib_gate_mode = infer_calib_gate_mode(meta_raw, ckpt.get("model_state_dict"))
    model = build_timelapse_model(
        architecture,
        in_ch=in_ch,
        out_ch=1,
        base=base,
        residual=residual,
        domain_transfer=bool(meta_raw.get("domain_transfer", False)),
        use_cross_attn=bool(meta_raw.get("use_cross_attn", False)),
        attn_heads=int(meta_raw.get("attn_heads", 4)),
        calib_gate_mode=calib_gate_mode,
        calib_gate_bias=float(meta_raw.get("calib_gate_bias", 5.0) or 5.0),
        use_change_exchange=bool(meta_raw.get("use_change_exchange", False)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    bundle = {
        "architecture": architecture,
        "input_keys": input_keys,
        "target_key": target_key,
        "normalize": normalize,
        "mean_in": None if mean_in is None else np.asarray(mean_in, dtype=np.float32),
        "std_in": None if std_in is None else np.asarray(std_in, dtype=np.float32),
        "mean_t": mean_t,
        "std_t": std_t,
        "denoise_inputs": denoise_inputs,
        "denoise_method": denoise_method,
        "denoise_sigma": denoise_sigma,
        "calib_gate_mode": calib_gate_mode,
    }
    return model, bundle, meta_raw, ckpt


def _predict(z, model, device, bundle):
    pred, _aux = run_one(
        z,
        model,
        device,
        bundle["input_keys"],
        bundle["normalize"],
        bundle["mean_in"],
        bundle["std_in"],
        bundle["mean_t"],
        bundle["std_t"],
        denoise_inputs=bundle["denoise_inputs"],
        denoise_method=bundle["denoise_method"],
        denoise_sigma=bundle["denoise_sigma"],
        return_aux=True,
    )
    return np.asarray(pred, dtype=np.float32)


def _metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    pred = np.asarray(pred, dtype=np.float64).squeeze()
    gt = np.asarray(gt, dtype=np.float64).squeeze()
    err = pred - gt
    mse = float(np.mean(err * err))
    mae = float(np.mean(np.abs(err)))
    ssim = float(compute_ssim_2d(pred.astype(np.float32), gt.astype(np.float32)))
    weak = np.abs(gt) < 0.1
    mse_weak = float(np.mean(err[weak] ** 2)) if np.any(weak) else float("nan")
    return {"mse": mse, "mae": mae, "ssim": ssim, "mse_weak": mse_weak, "n_pix": int(gt.size)}


def _check_time_order(model, x: torch.Tensor) -> dict:
    model.eval()
    with torch.no_grad():
        y = model(x)
        y_swap = model(torch.flip(x, dims=[1]))
        y_id = model(torch.cat([x[:, :1], x[:, :1]], dim=1))
    swap_mean = float((y + y_swap).abs().mean())
    id_mean = float(y_id.abs().mean())
    return {
        "swap_abs_mean": swap_mean,
        "identity_abs_mean": id_mean,
        "ok": swap_mean < KEEP_ATOL and id_mean < KEEP_ATOL,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--expected", type=str, default=None)
    parser.add_argument("--write-expected", action="store_true")
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()

    ckpt_path = Path(args.ckpt or (ROOT / "weights" / "calib_change_fieldshape_refine_v2.pt"))
    data_dir = Path(args.data_dir or (ROOT / "data" / "demo"))
    expected_path = Path(args.expected or (ROOT / "data" / "demo" / "expected_metrics.json"))
    device = torch.device("cuda" if args.cuda and torch.cuda.is_available() else "cpu")

    model, bundle, meta, ckpt = _load_model(ckpt_path, device)
    print(f"device={device}")
    print(f"arch={bundle['architecture']} base={meta.get('base')} gate={bundle['calib_gate_mode']}")
    print(f"use_cross_attn={bool(meta.get('use_cross_attn', False))} denoise={bundle['denoise_method']}:{bundle['denoise_sigma']}")
    print(f"ckpt_val_mse={ckpt.get('val_mse')} ckpt_metric={ckpt.get('ckpt_metric')}")

    torch.manual_seed(0)
    rand = torch.randn(2, 2, 20, 64, device=device)
    order_rand = _check_time_order(model, rand)
    print(f"random identity/swap ok={order_rand['ok']} id={order_rand['identity_abs_mean']:.3e} swap={order_rand['swap_abs_mean']:.3e}")
    if not order_rand["ok"]:
        raise SystemExit("time-order check failed on random input")

    samples = sorted(data_dir.glob("*.npz"))
    if not samples:
        raise SystemExit(f"no demo npz in {data_dir}")

    report = {
        "ckpt": ckpt_path.name,
        "architecture": bundle["architecture"],
        "calib_gate_mode": bundle["calib_gate_mode"],
        "time_order_random": order_rand,
        "samples": [],
    }
    for path in samples:
        z = np.load(path)
        gt = np.asarray(z["delta_model_log10rho"], dtype=np.float32)
        pred = _predict(z, model, device, bundle)
        mets = _metrics(pred, gt)
        x1 = np.asarray(z["t1_inversion_log10rho"], dtype=np.float32)
        x2 = np.asarray(z["t2_inversion_log10rho"], dtype=np.float32)
        x = torch.from_numpy(np.stack([x1, x2], 0)).unsqueeze(0).to(device)
        order = _check_time_order(model, x)
        row = {
            "file": path.name,
            "shape": list(gt.shape),
            "gt_abs_max": float(np.max(np.abs(gt))),
            **mets,
            "time_order": order,
        }
        report["samples"].append(row)
        print(
            f"{path.name} mse={mets['mse']:.6f} mae={mets['mae']:.6f} "
            f"ssim={mets['ssim']:.4f} |gt|_max={row['gt_abs_max']:.3f} "
            f"time-order={order['ok']}"
        )
        if not order["ok"]:
            raise SystemExit(f"time-order check failed on {path.name}")

    if args.write_expected:
        expected_path.parent.mkdir(parents=True, exist_ok=True)
        expected_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print("wrote", expected_path)
        return

    if not expected_path.is_file():
        print("no expected_metrics.json; skip numeric lock (structure checks passed)")
        return

    expected = json.loads(expected_path.read_text(encoding="utf-8"))
    got = {r["file"]: r for r in report["samples"]}
    for row in expected.get("samples", []):
        cur = got.get(row["file"])
        if cur is None:
            raise SystemExit(f"missing sample {row['file']}")
        for key in ("mse", "mae", "ssim"):
            if not math.isclose(float(cur[key]), float(row[key]), rel_tol=METRIC_RTOL, abs_tol=METRIC_ATOL):
                raise SystemExit(f"{row['file']} {key} {cur[key]} != {row[key]}")
    print("demo metrics match expected_metrics.json")
    print("Note: demo NPZ are not the frozen 73-val table; do not equate these MSE values with 0.005118.")


if __name__ == "__main__":
    main()
