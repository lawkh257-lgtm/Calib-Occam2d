"""
加载 train_timelapse_npz 保存的 checkpoint，对 numpy_samples 或单个 .npz 做推理，
输出预测的 log10 差分场（与训练时 target 同尺度；若训练用了标准化，会自动反标准化）。
可保存四联对比图：t1 反演 | t2 反演 | 真实差分 | 预测差分。
"""

import argparse
import glob
import os
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from timelapse_net import build_timelapse_model, infer_calib_gate_mode
from timelapse_inversion_denoise import DEFAULT_DENOISE_SIGMA, default_denoise_from_ckpt, prepare_input_channels


def _occam_root() -> str:
    return os.path.dirname(os.path.abspath(__file__))


def _resolve_ckpt_path(user_path: Optional[str]) -> str:
    if user_path:
        p = os.path.abspath(os.path.expanduser(user_path))
        if os.path.isfile(p):
            return p
        raise SystemExit(f"找不到权重文件: {p}")
    best = os.path.join(_occam_root(), "runs_timelapse_npz", "timelapse_unet_best.pt")
    if os.path.isfile(best):
        print(f"使用默认权重: {best}")
        return best
    last_pt = os.path.join(os.path.dirname(best), "timelapse_unet_last.pt")
    if os.path.isfile(last_pt):
        print(f"未找到 timelapse_unet_best.pt，改用: {last_pt}")
        return last_pt
    raise SystemExit(
        "未找到默认权重（runs_timelapse_npz/timelapse_unet_best.pt）。\n"
        "请先完成训练，或显式指定: --ckpt D:\\Occam\\runs_timelapse_npz\\timelapse_unet_best.pt"
    )


def _resolve_samples_dir(data_dir: str) -> str:
    data_dir = os.path.abspath(data_dir)
    if os.path.basename(data_dir.rstrip(os.sep)).lower() == "numpy_samples":
        return data_dir
    nested = os.path.join(data_dir, "numpy_samples")
    if os.path.isdir(nested):
        return nested
    if glob.glob(os.path.join(data_dir, "sample_*.npz")):
        return data_dir
    return nested


def _load_meta(ckpt: dict):
    meta = ckpt.get("meta") or {}
    input_keys: List[str] = meta.get("input_keys") or [
        "t1_inversion_log10rho",
        "t2_inversion_log10rho",
    ]
    target_key: str = meta.get("target_key", "target_log10rho_delta")
    architecture = meta.get("architecture", "unet")
    normalize = meta.get("normalize", True)
    mean_in = meta.get("mean_in")
    std_in = meta.get("std_in")
    mean_t = meta.get("mean_t")
    std_t = meta.get("std_t")
    base = int(meta.get("base", 32))
    in_ch = int(meta.get("in_ch", len(input_keys)))
    denoise_inputs, denoise_method, denoise_sigma = default_denoise_from_ckpt(meta)
    # residual: prefer new key; fall back to siamese_residual for older ckpts
    residual = bool(meta.get("residual", meta.get("siamese_residual", False)))
    return (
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
    )


def run_one(
    z,
    model,
    device: torch.device,
    input_keys: List[str],
    normalize: bool,
    mean_in,
    std_in,
    mean_t,
    std_t,
    denoise_inputs: bool = True,
    denoise_method: str = "gaussian",
    denoise_sigma: float = DEFAULT_DENOISE_SIGMA,
    return_aux: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, np.ndarray]]]:
    x = prepare_input_channels(
        z,
        input_keys,
        denoise=denoise_inputs,
        denoise_method=denoise_method,
        denoise_sigma=denoise_sigma,
    )
    if normalize and mean_in is not None:
        x = (x - mean_in[:, np.newaxis, np.newaxis]) / std_in[:, np.newaxis, np.newaxis]
    t = torch.from_numpy(x).unsqueeze(0).to(device)
    with torch.no_grad():
        if return_aux and bool(getattr(model, "supports_aux", False)):
            pred_t, aux_t = model(t, return_aux=True)
        else:
            pred_t = model(t)
            aux_t = {}
        pred = pred_t.squeeze(0).cpu().numpy()
    if normalize and mean_t is not None and std_t is not None:
        pred = pred * std_t + mean_t
    pred = pred.astype(np.float32)
    if not return_aux:
        return pred

    aux: Dict[str, np.ndarray] = {}
    scale_keys = {
        "delta_inv",
        "change_residual",
        "uncertainty",
        "delta_shape",
        "delta_occam",
        "delta_scaled",
    }
    for key in (
        "delta_inv",
        "change_residual",
        "change_probability",
        "uncertainty",
        "log_variance",
        "amplitude",
        "delta_shape",
        "delta_occam",
        "delta_scaled",
    ):
        value = aux_t.get(key)
        if value is None or not torch.is_tensor(value):
            continue
        arr = value.squeeze(0).detach().cpu().numpy().astype(np.float32)
        if normalize and std_t is not None:
            if key in scale_keys:
                arr = arr * abs(float(std_t))
            elif key == "log_variance":
                arr = arr + 2.0 * np.log(max(abs(float(std_t)), 1e-8))
        aux[key] = arr.astype(np.float32)
    return pred, aux


def _to_2d(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    if a.ndim == 3 and a.shape[0] == 1:
        return a[0]
    return a.squeeze()


def _get_t1_t2_inversion(z) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    k1, k2 = "t1_inversion_log10rho", "t2_inversion_log10rho"
    if k1 in z.files and k2 in z.files:
        return _to_2d(z[k1]), _to_2d(z[k2])
    return None, None


def _get_gt_delta(z, target_key: str) -> Optional[np.ndarray]:
    if "target_is_placeholder" in z.files and bool(np.asarray(z["target_is_placeholder"]).item()):
        return None
    if "field_has_ground_truth" in z.files and not bool(np.asarray(z["field_has_ground_truth"]).item()):
        return None
    for k in (target_key, "target_log10rho_delta", "delta_inversion_log10rho", "delta_model_log10rho"):
        if k in z.files:
            return _to_2d(z[k])
    return None


def save_compare_figure(
    out_png: str,
    t1_inv: np.ndarray,
    t2_inv: np.ndarray,
    true_delta: np.ndarray,
    pred_delta: np.ndarray,
    dpi: int = 120,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t1_inv = _to_2d(t1_inv)
    t2_inv = _to_2d(t2_inv)
    true_delta = _to_2d(true_delta)
    pred_delta = _to_2d(pred_delta)

    # 反演图使用联合分位数范围，既保持两幅图可比，又避免0~4固定范围导致对比度不足。
    inv_stack = np.concatenate([t1_inv.ravel(), t2_inv.ravel()])
    inv_vmin = float(np.nanpercentile(inv_stack, 1.0))
    inv_vmax = float(np.nanpercentile(inv_stack, 99.0))
    if inv_vmax <= inv_vmin:
        inv_vmin = float(min(np.nanmin(t1_inv), np.nanmin(t2_inv)))
        inv_vmax = float(max(np.nanmax(t1_inv), np.nanmax(t2_inv)))
    if inv_vmax <= inv_vmin:
        inv_vmax = inv_vmin + 1e-6
    # 差分图需要突出正负，使用以0为中心的对称色标。
    lim_d = float(
        np.nanmax(
            np.abs(
                np.concatenate(
                    [true_delta.ravel(), pred_delta.ravel()]
                )
            )
        )
    )
    lim_d = max(lim_d, 1e-9)

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), constrained_layout=True)
    titles = (
        r"t1 inversion $\log_{10}\rho$",
        r"t2 inversion $\log_{10}\rho$",
        r"true $\Delta\log_{10}\rho$",
        r"predicted $\Delta\log_{10}\rho$",
    )
    im0 = axes[0].imshow(
        t1_inv,
        aspect="auto",
        cmap="jet_r",
        vmin=inv_vmin,
        vmax=inv_vmax,
        interpolation="nearest",
    )
    im1 = axes[1].imshow(
        t2_inv,
        aspect="auto",
        cmap="jet_r",
        vmin=inv_vmin,
        vmax=inv_vmax,
        interpolation="nearest",
    )
    im2 = axes[2].imshow(
        true_delta,
        aspect="auto",
        cmap="RdBu_r",
        vmin=-lim_d,
        vmax=lim_d,
        interpolation="nearest",
    )
    im3 = axes[3].imshow(
        pred_delta,
        aspect="auto",
        cmap="RdBu_r",
        vmin=-lim_d,
        vmax=lim_d,
        interpolation="nearest",
    )

    for ax, title in zip(axes, titles):
        ax.set_title(title, fontsize=10)

    # 每一对子图共享同一根colorbar，明确“真值/预测”在同一数值范围下对比。
    fig.colorbar(im0, ax=[axes[0], axes[1]], fraction=0.046, pad=0.02)
    fig.colorbar(im2, ax=[axes[2], axes[3]], fraction=0.046, pad=0.02)

    fig.savefig(out_png, dpi=dpi)
    plt.close(fig)


def save_prediction_figure(
    out_png: str,
    t1_inv: np.ndarray,
    t2_inv: np.ndarray,
    pred_delta: np.ndarray,
    *,
    true_delta: Optional[np.ndarray] = None,
    change_probability: Optional[np.ndarray] = None,
    uncertainty: Optional[np.ndarray] = None,
    dpi: int = 120,
) -> None:
    """Save a synthetic-or-field figure with explicit semantic separation."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t1 = _to_2d(t1_inv)
    t2 = _to_2d(t2_inv)
    explicit = t2 - t1
    pred = _to_2d(pred_delta)
    gt = None if true_delta is None else _to_2d(true_delta)
    prob = None if change_probability is None else _to_2d(change_probability)
    unc = None if uncertainty is None else _to_2d(uncertainty)

    panels = [
        ("T1 Occam inversion", t1, "turbo_r", "inversion"),
        ("T2 Occam inversion", t2, "turbo_r", "inversion"),
        ("Inversion change T2-T1", explicit, "RdBu_r", "change"),
        ("Predicted model change", pred, "RdBu_r", "change"),
    ]
    if gt is not None:
        panels.append(("True model change", gt, "RdBu_r", "change"))
    if prob is not None:
        panels.append(("Change probability", prob, "viridis", "probability"))
    if unc is not None:
        panels.append(("Prediction uncertainty", unc, "magma", "uncertainty"))

    inv_values = np.concatenate([t1.ravel(), t2.ravel()])
    inv_min = float(np.nanpercentile(inv_values, 1.0))
    inv_max = float(np.nanpercentile(inv_values, 99.0))
    change_arrays = [explicit.ravel(), pred.ravel()]
    if gt is not None:
        change_arrays.append(gt.ravel())
    change_lim = float(
        np.nanpercentile(np.abs(np.concatenate(change_arrays)), 99.0)
    )
    change_lim = max(change_lim, 1e-6)
    unc_max = (
        max(float(np.nanpercentile(unc, 99.0)), 1e-6)
        if unc is not None
        else 1.0
    )

    fig, axes = plt.subplots(
        1,
        len(panels),
        figsize=(3.25 * len(panels), 3.7),
        constrained_layout=True,
        squeeze=False,
    )
    for ax, (title, image, cmap, kind) in zip(axes[0], panels):
        if kind == "inversion":
            im = ax.imshow(image, cmap=cmap, vmin=inv_min, vmax=inv_max, aspect="auto")
        elif kind == "change":
            im = ax.imshow(image, cmap=cmap, vmin=-change_lim, vmax=change_lim, aspect="auto")
        elif kind == "probability":
            im = ax.imshow(image, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
        else:
            im = ax.imshow(image, cmap=cmap, vmin=0.0, vmax=unc_max, aspect="auto")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Profile cell")
        ax.set_ylabel("Depth cell")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    if gt is None:
        fig.suptitle(
            "Field inference: predicted model change is an estimate, not underground ground truth",
            fontsize=12,
        )
    else:
        fig.suptitle("Synthetic validation against true model change", fontsize=12)
    fig.savefig(out_png, dpi=dpi)
    plt.close(fig)


def save_product_triple_figure(
    out_png: str,
    pred_delta: np.ndarray,
    change_probability: Optional[np.ndarray],
    uncertainty: Optional[np.ndarray],
    *,
    dpi: int = 120,
) -> None:
    """Standalone product triple: model-change ΔR, support s, uncertainty σ."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pred = _to_2d(pred_delta)
    s_map = None if change_probability is None else _to_2d(change_probability)
    if s_map is None:
        s_map = np.ones_like(pred, dtype=np.float32)
    unc = None if uncertainty is None else _to_2d(uncertainty)
    if unc is None:
        unc = np.zeros_like(pred, dtype=np.float32)

    change_lim = max(float(np.nanpercentile(np.abs(pred), 99.0)), 1e-6)
    unc_max = max(float(np.nanpercentile(unc, 99.0)), 1e-6)

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.6), constrained_layout=True)
    im0 = axes[0].imshow(
        pred, aspect="auto", cmap="RdBu_r", vmin=-change_lim, vmax=change_lim, interpolation="nearest"
    )
    axes[0].set_title(r"Predicted $\Delta\log_{10}\rho$")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.03)

    im1 = axes[1].imshow(s_map, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0, interpolation="nearest")
    axes[1].set_title("Support $s$  (calib vs Occam)")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.03)

    im2 = axes[2].imshow(unc, aspect="auto", cmap="magma", vmin=0.0, vmax=unc_max, interpolation="nearest")
    axes[2].set_title(r"Uncertainty $\sigma$")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.03)

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Product maps · same grid", fontsize=12)
    fig.savefig(out_png, dpi=dpi)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="默认同目录下 runs_timelapse_npz/timelapse_unet_best.pt 与 timelapse_output_v3_numpy_v2。"
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default=None,
        help="权重 .pt；省略则用 Occam/runs_timelapse_npz/timelapse_unet_best.pt（无则试 last）",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="数据目录；省略则用 Occam/timelapse_output_v3_numpy。与 --npz 二选一",
    )
    parser.add_argument("--npz", type=str, default=None, help="单个 sample_xxxx.npz")
    parser.add_argument("--out-dir", type=str, default="pred_timelapse_npz")
    parser.add_argument(
        "--no-figure",
        action="store_true",
        help="不保存四联对比 PNG（仍写出 npz 预测）",
    )
    parser.add_argument("--figure-dpi", type=int, default=120)
    parser.add_argument(
        "--denoise-inputs",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="推理前对输入去噪；默认跟随 checkpoint meta",
    )
    parser.add_argument(
        "--denoise-method",
        type=str,
        default=None,
        choices=["gaussian", "median", "none"],
        help="去噪方法；默认跟随 checkpoint",
    )
    parser.add_argument("--denoise-sigma", type=float, default=None, help="去噪强度；默认跟随 checkpoint")
    parser.add_argument(
        "--decision",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="对预测 ΔR 做像素矢量化决策（默认开；--no-decision 关闭）",
    )
    parser.add_argument(
        "--decision-plugins",
        type=str,
        default=None,
        help="逗号分隔插件名：polarity,intensity,migrate,grow,appear,confidence",
    )
    parser.add_argument(
        "--decision-s-min",
        type=float,
        default=0.5,
        help="门控 s 下限；<0 表示不用 s 过滤",
    )
    args = parser.parse_args()

    ckpt_path = _resolve_ckpt_path(args.ckpt)
    if not args.npz and args.data_dir is None:
        args.data_dir = os.path.join(_occam_root(), "timelapse_output_v3_numpy_v2")
        print(f"使用默认数据目录: {args.data_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location=device)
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

    if args.denoise_inputs is not None:
        denoise_inputs = bool(args.denoise_inputs)
    if args.denoise_method is not None:
        denoise_method = args.denoise_method
        if denoise_method == "none":
            denoise_inputs = False
    if args.denoise_sigma is not None:
        denoise_sigma = float(args.denoise_sigma)

    if mean_in is not None:
        mean_in = np.asarray(mean_in, dtype=np.float32)
    if std_in is not None:
        std_in = np.asarray(std_in, dtype=np.float32)

    meta_raw = ckpt.get("meta") or {}
    domain_transfer = bool(meta_raw.get("domain_transfer", architecture in ("timc", "timc_net", "timcnet", "fac_timc", "factimc", "fac-timc", "cd_timc", "fac_timc_v2", "factimc_v2", "fac-timc-v2", "stable_fac_timc")))
    _arch_l = str(architecture or "").lower()
    _fac = _arch_l in ("fac_timc", "factimc", "fac-timc", "cd_timc", "fac_timc_v2", "factimc_v2", "fac-timc-v2", "stable_fac_timc")
    use_cross_attn = bool(meta_raw.get("use_cross_attn", False if _fac else True))
    attn_heads = int(meta_raw.get("attn_heads", 4))
    calib_gate_mode = infer_calib_gate_mode(meta_raw, ckpt.get("model_state_dict"))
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
        use_change_exchange=bool(meta_raw.get("use_change_exchange", False)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    paths = []
    if args.npz:
        paths = [args.npz]
    elif args.data_dir:
        d = _resolve_samples_dir(args.data_dir)
        paths = sorted(glob.glob(os.path.join(d, "sample_*.npz")))
        if not paths:
            paths = sorted(glob.glob(os.path.join(os.path.abspath(args.data_dir), "*.npz")))
    else:
        raise SystemExit("请指定 --npz 或 --data-dir")

    if not paths:
        raise SystemExit(f"未找到可推理的 NPZ，请检查数据目录: {_resolve_samples_dir(args.data_dir) if args.data_dir else args.npz}")

    print(f"待推理样本数: {len(paths)}")

    os.makedirs(args.out_dir, exist_ok=True)
    for p in paths:
        z = np.load(p)
        pred, pred_aux = run_one(
            z,
            model,
            device,
            input_keys,
            normalize,
            mean_in,
            std_in,
            mean_t,
            std_t,
            denoise_inputs=denoise_inputs,
            denoise_method=denoise_method,
            denoise_sigma=denoise_sigma,
            return_aux=True,
        )
        name = os.path.splitext(os.path.basename(p))[0]
        out_path = os.path.join(args.out_dir, f"{name}_pred_delta.npz")
        payload = {
            "pred_log10rho_delta": pred,
            "source_npz": np.asarray(os.path.basename(p)),
            "prediction_semantics": np.asarray(
                meta_raw.get(
                    "prediction_semantics",
                    "network_inferred_model_change_log10rho",
                )
            ),
            "field_output_is_ground_truth": np.asarray(False),
        }
        if "change_probability" in pred_aux:
            payload["pred_change_probability"] = pred_aux["change_probability"]
        if "uncertainty" in pred_aux:
            payload["pred_log10rho_uncertainty"] = pred_aux["uncertainty"]
        if "amplitude" in pred_aux:
            payload["pred_amplitude"] = pred_aux["amplitude"]
        if "delta_shape" in pred_aux:
            payload["pred_delta_shape"] = pred_aux["delta_shape"]
        if "delta_inv" in pred_aux:
            payload["explicit_inversion_change"] = pred_aux["delta_inv"]
        if "change_residual" in pred_aux:
            payload["learned_model_change_correction"] = pred_aux["change_residual"]
        np.savez_compressed(out_path, **payload)
        print("written", out_path)

        t1_inv, t2_inv = _get_t1_t2_inversion(z)
        if args.decision:
            from timelapse_decision import run_decision_outputs

            explicit = None
            if t1_inv is not None and t2_inv is not None:
                explicit = (t2_inv - t1_inv).astype(np.float32)
            s_min = None if args.decision_s_min is None or args.decision_s_min < 0 else float(args.decision_s_min)
            json_path = os.path.join(args.out_dir, f"{name}_decision.json")
            png_path = None if args.no_figure else os.path.join(args.out_dir, f"{name}_decision.png")
            run_decision_outputs(
                pred,
                json_path,
                png_path,
                chinese=True,
                dpi=args.figure_dpi,
                support=pred_aux.get("change_probability"),
                uncertainty=pred_aux.get("uncertainty"),
                t1=t1_inv,
                t2=t2_inv,
                delta_explicit=explicit,
                plugins=args.decision_plugins,
                s_min=s_min,
            )
            print("written", json_path)
            if png_path:
                print("written", png_path)

        if not args.no_figure:
            gt_delta = _get_gt_delta(z, target_key)
            if t1_inv is not None and t2_inv is not None:
                png_path = os.path.join(args.out_dir, f"{name}_compare.png")
                save_prediction_figure(
                    png_path,
                    t1_inv,
                    t2_inv,
                    pred,
                    true_delta=gt_delta,
                    change_probability=pred_aux.get("change_probability"),
                    uncertainty=pred_aux.get("uncertainty"),
                    dpi=args.figure_dpi,
                )
                print("written", png_path)
            else:
                print("跳过预测联图：NPZ 中缺少 t1/t2 inversion 字段")
            if "change_probability" in pred_aux or "uncertainty" in pred_aux:
                product_png = os.path.join(args.out_dir, f"{name}_product.png")
                save_product_triple_figure(
                    product_png,
                    pred,
                    pred_aux.get("change_probability"),
                    pred_aux.get("uncertainty"),
                    dpi=args.figure_dpi,
                )
                print("written", product_png)


if __name__ == "__main__":
    main()
