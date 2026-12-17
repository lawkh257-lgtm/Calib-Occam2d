"""
快速评测脚本：用于对比实验收集 MSE / MAE / SSIM / 推理耗时 / 弱异常区域误差 / 深部区域误差，
并按样本网格形状 (H,W) 分组汇总。

已有训练权重是否可用
--------------------
可直接使用 train_timelapse_npz 生成的 timelapse_unet_best.pt（或 last），前提是：
1. 样本 .npz 中包含 checkpoint['meta']['input_keys'] 所列键（如 t1_model_log10rho、t2_model_log10rho）；
2. target_key 与训练一致（默认 delta_model_log10rho）；
3. 推理时会自动按 meta 中的均值方差做标准化/反标准化。
若更换了输入键或重新统计了标准化参数，需用相同数据分布重新训练或更新 meta。

用法示例
--------
  python eval_timelapse_benchmark.py --data-dir D:\\Occam\\xxx\\numpy_samples
  python eval_timelapse_benchmark.py --data-dir D:\\run_a --data-dir D:\\run_b\\numpy_samples
  python eval_timelapse_benchmark.py --ckpt runs_timelapse_npz/timelapse_unet_best.pt --limit 100 --output-csv bench.csv
  python eval_timelapse_benchmark.py --deep-row-start 20 --weak-abs-threshold 0.1

多目录：可多次传入 ``--data-dir``。会自动在 npz 内匹配 ``t1/t2`` 的 **model 或 inversion**
键名及常见 target 别名；SSIM 为纯 numpy 全局指标，无需 scikit-image。
指定 ``--limit N`` 时会随机打乱后再校验，凑够 N 个有效样本即停止扫描（大数据集必用）。
默认将结果写入脚本目录 ``eval_timelapse_benchmark.csv``（可用 ``--no-output-csv`` 关闭）。
"""

from __future__ import annotations

import argparse
import csv
import glob
import math
import os
import sys
import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

# 尽早给用户反馈：import torch 在部分机器上可能要数十秒，看起来像「卡住」或「无输出」
print("[eval] 正在导入 numpy / torch …", flush=True)

import numpy as np
import torch

from predict_timelapse_npz import (
    _load_meta,
    _resolve_ckpt_path,
    _resolve_samples_dir,
    run_one,
)
from timelapse_inversion_denoise import DEFAULT_DENOISE_SIGMA
from timelapse_net import build_timelapse_model, infer_calib_gate_mode

try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass


def _load_model(ckpt_path: str, device: torch.device):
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
    if mean_in is not None:
        mean_in = np.asarray(mean_in, dtype=np.float32)
    if std_in is not None:
        std_in = np.asarray(std_in, dtype=np.float32)

    meta_raw = ckpt.get("meta") or {}
    domain_transfer = bool(
        meta_raw.get(
            "domain_transfer",
            architecture in ("timc", "timc_net", "timcnet", "fac_timc", "factimc", "fac-timc", "cd_timc", "fac_timc_v2", "factimc_v2", "fac-timc-v2", "stable_fac_timc"),
        )
    )
    _fac = str(architecture or "").lower() in ("fac_timc", "factimc", "fac-timc", "cd_timc", "fac_timc_v2", "factimc_v2", "fac-timc-v2", "stable_fac_timc")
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
        leak_head_base=int(meta_raw.get("leak_head_base", 16) or 16),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, {
        "input_keys": input_keys,
        "target_key": target_key,
        "normalize": normalize,
        "mean_in": mean_in,
        "std_in": std_in,
        "mean_t": mean_t,
        "std_t": std_t,
        "architecture": architecture,
        "denoise_inputs": denoise_inputs,
        "denoise_method": denoise_method,
        "denoise_sigma": denoise_sigma,
        "residual": residual,
        "siamese_residual": residual and architecture == "siamese",
    }


def _to_2d(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 3 and a.shape[0] == 1:
        return a[0]
    return np.squeeze(a)


# 与训练/生成脚本中常见键名一致，用于在 meta 与 npz 不完全一致时仍能评测
_TARGET_KEY_CANDIDATES = (
    "target_log10rho_delta",
    "delta_model_log10rho",
    "delta_inversion_log10rho",
)


def _candidate_input_key_groups(meta: dict) -> List[List[str]]:
    """按优先级尝试的输入通道组合（与 run_one 堆叠顺序一致）。"""
    out: List[List[str]] = []
    mk = meta.get("input_keys")
    if mk:
        out.append(list(mk))
    out.extend(
        [
            ["t1_inversion_log10rho", "t2_inversion_log10rho"],
            ["t1_model_log10rho", "t2_model_log10rho"],
        ]
    )
    seen = set()
    uniq: List[List[str]] = []
    for g in out:
        t = tuple(g)
        if not g or t in seen:
            continue
        seen.add(t)
        uniq.append(g)
    return uniq


def resolve_npz_eval_bundle(z: np.lib.npyio.NpzFile, meta: dict) -> Optional[Dict[str, object]]:
    """
    在 npz 中解析一对 input_keys + target_key，使与当前权重前向兼容。
    若均失败则返回 None。
    """
    target_key: Optional[str] = None
    t_order = [meta.get("target_key", "target_log10rho_delta")]
    for t in _TARGET_KEY_CANDIDATES:
        if t not in t_order:
            t_order.append(t)
    for t in t_order:
        if t and t in z.files:
            target_key = t
            break
    if target_key is None:
        return None

    mean_in = meta.get("mean_in")
    want_ch: Optional[int] = None
    if mean_in is not None:
        want_ch = int(np.asarray(mean_in).shape[0])

    groups = _candidate_input_key_groups(meta)
    if want_ch is not None:
        groups = sorted(groups, key=lambda g: (0 if len(g) == want_ch else 1, tuple(g)))

    ref = _to_2d(z[target_key].astype(np.float32)).shape
    for keys in groups:
        if not all(k in z.files for k in keys):
            continue
        ok_shape = True
        stack_parts = []
        for k in keys:
            a = _to_2d(z[k].astype(np.float32))
            if a.shape != ref:
                ok_shape = False
                break
            stack_parts.append(a)
        if not ok_shape:
            continue
        stack = np.stack(stack_parts, axis=0)
        tgt = _to_2d(z[target_key].astype(np.float32))
        if not np.isfinite(stack).all() or not np.isfinite(tgt).all():
            continue
        return {"input_keys": keys, "target_key": target_key}
    return None


def effective_meta(meta: dict, bundle: Optional[Dict[str, object]]) -> dict:
    m = dict(meta)
    if bundle:
        m["input_keys"] = bundle["input_keys"]  # type: ignore[assignment]
        m["target_key"] = bundle["target_key"]  # type: ignore[assignment]
    return m


def compute_ssim_2d(pred: np.ndarray, gt: np.ndarray) -> float:
    """
    与 skimage 接近的全局 SSIM（单通道、无滑窗），仅依赖 numpy，无额外包。
    """
    x = np.asarray(pred, dtype=np.float64).ravel()
    y = np.asarray(gt, dtype=np.float64).ravel()
    if x.size != y.size or x.size == 0:
        return float("nan")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        return float("nan")
    mu_x = float(np.mean(x))
    mu_y = float(np.mean(y))
    var_x = float(np.var(x))
    var_y = float(np.var(y))
    cov = float(np.mean((x - mu_x) * (y - mu_y)))
    l_x = float(np.max(x) - np.min(x))
    l_y = float(np.max(y) - np.min(y))
    l = max(l_x, l_y, 1e-9)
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
    """返回 (mse, mae, 像素数)。mask 为 True 处参与统计。"""
    d = (pred.astype(np.float64) - gt.astype(np.float64)) ** 2
    ad = np.abs(pred.astype(np.float64) - gt.astype(np.float64))
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if not np.any(m):
            return float("nan"), float("nan"), 0
        return float(np.mean(d[m])), float(np.mean(ad[m])), int(np.count_nonzero(m))
    return float(np.mean(d)), float(np.mean(ad)), int(d.size)


def benchmark_one_sample(
    z: np.lib.npyio.NpzFile,
    model: torch.nn.Module,
    device: torch.device,
    meta: dict,
    *,
    bundle: Optional[Dict[str, object]] = None,
    deep_row_start: Optional[int],
    weak_abs_threshold: float,
) -> Dict[str, float]:
    """返回该样本的各项指标（均在物理尺度：反标准化后的 pred vs 原始 y）。"""
    m = effective_meta(meta, bundle)
    target_key = str(m["target_key"])
    gt = _to_2d(z[target_key].astype(np.float32))
    pred = _to_2d(
        run_one(
            z,
            model,
            device,
            m["input_keys"],
            m["normalize"],
            m["mean_in"],
            m["std_in"],
            m["mean_t"],
            m["std_t"],
            denoise_inputs=m.get("denoise_inputs", True),
            denoise_method=m.get("denoise_method", "gaussian"),
            denoise_sigma=float(m.get("denoise_sigma", DEFAULT_DENOISE_SIGMA)),
        )
    )

    h, w = gt.shape
    mse_full, mae_full, n_pix = masked_stats(pred, gt, None)
    ssim_v = compute_ssim_2d(pred, gt)

    # 弱异常：|gt| < 阈值
    weak_mask = np.abs(gt) < weak_abs_threshold
    mse_weak, mae_weak, n_weak = masked_stats(pred, gt, weak_mask)

    # 深部：深度维索引 >= deep_row_start（默认不做裁剪）
    if deep_row_start is not None and deep_row_start > 0:
        deep_mask = np.zeros_like(gt, dtype=bool)
        deep_mask[deep_row_start:, :] = True
        mse_deep, mae_deep, n_deep = masked_stats(pred, gt, deep_mask)
    else:
        mse_deep, mae_deep, n_deep = float("nan"), float("nan"), 0

    return {
        "H": float(h),
        "W": float(w),
        "mse": mse_full,
        "mae": mae_full,
        "ssim": ssim_v,
        "n_pix": float(n_pix),
        "mse_weak": mse_weak,
        "mae_weak": mae_weak,
        "n_weak": float(n_weak),
        "mse_deep": mse_deep,
        "mae_deep": mae_deep,
        "n_deep": float(n_deep),
    }


def collect_sample_paths(data_roots: List[str]) -> List[Tuple[str, str]]:
    """
    收集多个根目录下的 NPZ。返回 (绝对路径, source_tag)，其中 source_tag 为用户传入根路径的
    最后一级目录名，便于区分不同预设/批次。
    """
    rows: List[Tuple[str, str]] = []
    for raw in data_roots:
        raw = os.path.abspath(os.path.expanduser(raw))
        sd = _resolve_samples_dir(raw)
        tag = os.path.basename(raw.rstrip(os.sep))
        if not os.path.isdir(sd):
            print(f"[跳过] 无效样本目录: {raw} -> {sd}", flush=True)
            continue
        paths = sorted(glob.glob(os.path.join(sd, "sample_*.npz")))
        if not paths:
            paths = sorted(glob.glob(os.path.join(sd, "*.npz")))
        if not paths:
            print(f"[跳过] 目录内无 npz: {sd}", flush=True)
            continue
        for p in paths:
            base = os.path.basename(p)
            if "_pred_delta" in base or base.startswith("pred_"):
                continue
            rows.append((os.path.abspath(p), tag))
    return rows


def validate_npz_for_eval(z: np.lib.npyio.NpzFile, meta: dict) -> Tuple[bool, str, Optional[Dict[str, object]]]:
    """解析可用的输入/target 键；成功则返回 bundle 供 run_one 使用。"""
    if "target_is_placeholder" in z.files and bool(np.asarray(z["target_is_placeholder"]).item()):
        return False, "placeholder_target", None
    if "field_has_ground_truth" in z.files and not bool(np.asarray(z["field_has_ground_truth"]).item()):
        return False, "no_ground_truth", None
    b = resolve_npz_eval_bundle(z, meta)
    if b is None:
        return False, "no_matching_keys_or_shapes", None
    return True, "", b


def time_inference(
    z: np.lib.npyio.NpzFile,
    model: torch.nn.Module,
    device: torch.device,
    meta: dict,
    warmup: int,
    repeat: int,
    bundle: Optional[Dict[str, object]] = None,
) -> float:
    """返回单次前向中位数耗时（毫秒）。CPU/GPU 均适用。"""
    m = effective_meta(meta, bundle)
    for _ in range(max(warmup, 0)):
        _ = run_one(
            z,
            model,
            device,
            m["input_keys"],
            m["normalize"],
            m["mean_in"],
            m["std_in"],
            m["mean_t"],
            m["std_t"],
            denoise_inputs=m.get("denoise_inputs", True),
            denoise_method=m.get("denoise_method", "gaussian"),
            denoise_sigma=float(m.get("denoise_sigma", DEFAULT_DENOISE_SIGMA)),
        )
    if device.type == "cuda":
        torch.cuda.synchronize()
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        _ = run_one(
            z,
            model,
            device,
            m["input_keys"],
            m["normalize"],
            m["mean_in"],
            m["std_in"],
            m["mean_t"],
            m["std_t"],
            denoise_inputs=m.get("denoise_inputs", True),
            denoise_method=m.get("denoise_method", "gaussian"),
            denoise_sigma=float(m.get("denoise_sigma", DEFAULT_DENOISE_SIGMA)),
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


def main():
    parser = argparse.ArgumentParser(description="时移差分模型快速评测（指标+耗时+按形状/数据源分组）")
    parser.add_argument("--ckpt", type=str, default=None, help="权重路径，默认 runs_timelapse_npz/timelapse_unet_best.pt")
    parser.add_argument(
        "--data-dir",
        action="append",
        dest="data_dirs",
        default=None,
        metavar="PATH",
        help="样本根目录（可重复指定多个：各自含 numpy_samples 或即为 numpy_samples）。省略则用默认单目录。",
    )
    parser.add_argument(
        "--no-skip-invalid",
        action="store_true",
        help="不跳过不完整样本（缺键/形状不一致/非有限值）；默认跳过并在汇总中报告数量",
    )
    parser.add_argument("--limit", type=int, default=0, help="最多评测多少个样本，0 表示全部")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weak-abs-threshold", type=float, default=0.1, help="弱异常掩膜 |gt| < 该值")
    parser.add_argument(
        "--deep-row-start",
        type=int,
        default=None,
        help="若设置，仅 depth 维索引>=该值的区域统计 mse_deep（第 0 维为深度方向）",
    )
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=10, help="计时重复次数，取中位数")
    parser.add_argument("--no-time", action="store_true", help="不测耗时")
    parser.add_argument(
        "--per-sample-time",
        action="store_true",
        help="对每个样本单独测耗时（很慢；默认仅用首个样本估时）",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default=None,
        help="导出逐样本 CSV；省略则写入脚本目录下 eval_timelapse_benchmark.csv",
    )
    parser.add_argument("--no-output-csv", action="store_true", help="不写 CSV")
    parser.add_argument("--list-shapes", action="store_true", help="仅列出数据集中出现的 (H,W) 及数量后退出")
    args = parser.parse_args()

    root = os.path.dirname(os.path.abspath(__file__))
    if not args.data_dirs:
        args.data_dirs = [os.path.join(root, "timelapse_output_v3_numpy_v2", "numpy_samples")]

    ckpt_path = _resolve_ckpt_path(args.ckpt)
    print(f"[eval] 加载权重: {ckpt_path}", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = _load_model(ckpt_path, device)
    print(f"[eval] 权重已载入，设备={device}", flush=True)

    all_entries = collect_sample_paths(args.data_dirs)
    if not all_entries:
        raise SystemExit("未找到任何 sample_*.npz / *.npz，请检查 --data-dir 路径。")
    print(f"[eval] 扫描到 {len(all_entries)} 个 npz 文件", flush=True)

    if args.list_shapes:
        shape_total: Dict[Tuple[int, int], int] = defaultdict(int)
        shape_by_tag: Dict[str, Dict[Tuple[int, int], int]] = defaultdict(lambda: defaultdict(int))
        for p, tag in all_entries:
            with np.load(p) as z:
                arr = None
                for tk in [meta.get("target_key"), *_TARGET_KEY_CANDIDATES]:
                    if tk and tk in z.files:
                        arr = _to_2d(z[tk])
                        break
                if arr is None:
                    continue
                sh = (int(arr.shape[0]), int(arr.shape[1]))
                shape_total[sh] += 1
                shape_by_tag[tag][sh] += 1

        print(f"数据源目录数: {len(args.data_dirs)}  npz 总数: {len(all_entries)}")
        for tag in sorted(shape_by_tag.keys()):
            sc = shape_by_tag[tag]
            print(f"  [{tag}]")
            for sh, c in sorted(sc.items(), key=lambda x: (-x[1], x[0])):
                print(f"    H×W = {sh[0]}×{sh[1]} : {c}")
        print("  --- 合计 ---")
        for sh, c in sorted(shape_total.items(), key=lambda x: (-x[1], x[0])):
            print(f"    H×W = {sh[0]}×{sh[1]} : {c}")
        return

    skip_invalid = not args.no_skip_invalid
    # --limit>0：随机打乱后校验到凑够有效样本即停，避免数万 npz 全量打开卡死
    scan_pool = list(all_entries)
    if args.limit and args.limit > 0:
        rng_pg = np.random.RandomState(args.seed)
        order = rng_pg.permutation(len(scan_pool))
        scan_pool = [scan_pool[i] for i in order]

    valid_entries: List[Tuple[str, str, Dict[str, object]]] = []
    skipped: List[str] = []
    n_all = len(scan_pool)
    step = max(50, min(500, n_all // 20)) if n_all else 1
    print(
        f"[eval] 正在解析样本键名与形状（共 {n_all} 个"
        + ("；凑够即停" if args.limit else "")
        + "）…",
        flush=True,
    )
    for i, (p, tag) in enumerate(scan_pool):
        if i > 0 and i % step == 0:
            print(f"  …已检查 {i}/{n_all}，当前有效 {len(valid_entries)}", flush=True)
        with np.load(p) as z:
            ok, reason, bundle = validate_npz_for_eval(z, meta)
        if ok and bundle is not None:
            valid_entries.append((p, tag, bundle))
            if args.limit and args.limit > 0 and len(valid_entries) >= args.limit:
                break
        else:
            skipped.append(f"{os.path.basename(p)} ({tag}): {reason}")
            if not skip_invalid:
                raise SystemExit(f"样本未通过校验: {p} — {reason}")

    if skip_invalid and skipped:
        show = skipped[:12]
        more = len(skipped) - len(show)
        print(f"[校验] 跳过 {len(skipped)} 个不完整或与 meta 不兼容的样本。")
        for line in show:
            print(f"  - {line}")
        if more > 0:
            print(f"  ... 另有 {more} 条，略")
    elif skip_invalid:
        print(f"[校验] 全部 {len(valid_entries)} 个样本通过完整性检查。")

    if not valid_entries:
        raise SystemExit(
            "无可用样本：请确认 npz 内含 target_log10rho_delta / delta_* 及 t1/t2 的 model 或 inversion 场，"
            "且与 --ckpt 的输入通道数一致。"
        )

    paths_tags = list(valid_entries)

    rows_out: List[Dict[str, object]] = []
    by_shape: Dict[Tuple[int, int], List[Dict[str, float]]] = defaultdict(list)
    by_folder: Dict[str, List[Dict[str, float]]] = defaultdict(list)

    ex0 = paths_tags[0][2]
    print(f"权重: {ckpt_path}")
    print(f"设备: {device}")
    print(
        f"checkpoint 声明 input: {meta['input_keys']}  target: {meta['target_key']}  "
        f"normalize={meta['normalize']}",
        flush=True,
    )
    print(
        f"首样本实际使用 input: {ex0['input_keys']}  target: {ex0['target_key']}",
        flush=True,
    )
    print(f"评测样本数: {len(paths_tags)}  （数据源: {len(args.data_dirs)} 个根目录）", flush=True)
    if len(all_entries) > 3000 and not args.limit:
        print("[提示] 样本数量很大，可加 --limit N 随机抽 N 个有效样本以缩短校验时间。", flush=True)

    print("[eval] 首个样本计时 / 开始逐样本推理…", flush=True)
    first_z = np.load(paths_tags[0][0])
    first_bundle = paths_tags[0][2]
    median_ms = 0.0
    if not args.no_time:
        median_ms = time_inference(
            first_z, model, device, meta, args.warmup, args.repeat, bundle=first_bundle
        )
        print(f"计时参考（首个有效样本，repeat={args.repeat}）中位数: {median_ms:.3f} ms")

    for i, (p, source_tag, bundle) in enumerate(paths_tags):
        try:
            z = np.load(p)
            stats = benchmark_one_sample(
                z,
                model,
                device,
                meta,
                bundle=bundle,
                deep_row_start=args.deep_row_start,
                weak_abs_threshold=args.weak_abs_threshold,
            )
        except Exception as e:
            print(f"[跳过] 推理失败 {os.path.basename(p)}: {e}", flush=True)
            continue
        sh = (int(stats["H"]), int(stats["W"]))
        by_shape[sh].append(stats)
        by_folder[source_tag].append(stats)

        row: Dict[str, object] = {
            "source_tag": source_tag,
            "npz_path": p,
            "npz_basename": os.path.basename(p),
            **{k: stats[k] for k in stats},
        }
        if not args.no_time and args.per_sample_time:
            row["infer_ms"] = time_inference(
                z, model, device, meta, 0, max(3, args.repeat // 2), bundle=bundle
            )
        rows_out.append(row)

        if (i + 1) % max(1, len(paths_tags) // 10) == 0 or i == 0:
            print(
                f"  [{i+1}/{len(paths_tags)}] [{source_tag}] {row['npz_basename']} "
                f"mse={stats['mse']:.6f} mae={stats['mae']:.6f} ssim={stats['ssim']:.4f}",
                flush=True,
            )

    # 全局均值
    def mean_key(key: str) -> float:
        vals = [r[key] for r in rows_out if not math.isnan(float(r[key]))]
        return float(np.mean(vals)) if vals else float("nan")

    print("\n=== 全局平均 ===")
    if not rows_out:
        print("（无成功推理的样本）")
    else:
        print(f"MSE: {mean_key('mse'):.6f}  MAE: {mean_key('mae'):.6f}  SSIM: {mean_key('ssim'):.4f}")
        if any(not math.isnan(float(r["mse_weak"])) for r in rows_out):
            print(
                f"弱区(|gt|<{args.weak_abs_threshold}) MSE: {mean_key('mse_weak'):.6f}  "
                f"MAE: {mean_key('mae_weak'):.6f}"
            )
        if args.deep_row_start is not None:
            print(f"深部(rows>={args.deep_row_start}) MSE: {mean_key('mse_deep'):.6f}")

    print("\n=== 按网格形状 (H×W) ===")
    for sh in sorted(by_shape.keys(), key=lambda x: (-len(by_shape[x]), x)):
        blk = by_shape[sh]
        m_mse = float(np.mean([x["mse"] for x in blk]))
        m_mae = float(np.mean([x["mae"] for x in blk]))
        m_ssim = np.nanmean([x["ssim"] for x in blk])
        print(f"  {sh[0]}×{sh[1]}  n={len(blk)}  MSE={m_mse:.6f}  MAE={m_mae:.6f}  SSIM={m_ssim:.4f}")

    print("\n=== 按数据源目录 (source_tag) ===")
    for tag in sorted(by_folder.keys(), key=lambda t: (-len(by_folder[t]), t)):
        blk = by_folder[tag]
        m_mse = float(np.mean([x["mse"] for x in blk]))
        m_mae = float(np.mean([x["mae"] for x in blk]))
        m_ssim = np.nanmean([x["ssim"] for x in blk])
        shapes_here = sorted({(int(x["H"]), int(x["W"])) for x in blk})
        sh_str = ", ".join(f"{a}×{b}" for a, b in shapes_here)
        print(f"  [{tag}]  n={len(blk)}  H×W=[{sh_str}]  MSE={m_mse:.6f}  MAE={m_mae:.6f}  SSIM={m_ssim:.4f}")

    out_csv = args.output_csv
    if out_csv is None:
        out_csv = os.path.join(root, "eval_timelapse_benchmark.csv")
    if not args.no_output_csv and rows_out:
        fieldnames = list(rows_out[0].keys())
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in rows_out:
                w.writerow(r)
        print(f"\n已写入 CSV: {os.path.abspath(out_csv)}")
    elif not rows_out:
        print("\n无逐样本结果可写入（可能在推理阶段全部失败）。", flush=True)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        print("[eval] 未捕获异常:", flush=True)
        import traceback

        traceback.print_exc()
        sys.exit(1)
