"""
使用 autotimelaspe3 生成的 numpy_samples/*.npz 训练 time-lapse 差分回归模型。

默认：孪生网络，输入 t1/t2 两期真值模型场（model log10ρ），监督 delta_model_log10rho（真值差分）。
可选 --arch unet：退化为单塔多通道（与旧版兼容）。
"""

import argparse
import csv
import glob
import os
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from timelapse_net import (
    CalibratedAntisymmetricChangeNet,
    build_timelapse_model,
)
from timelapse_inversion_denoise import (
    DEFAULT_DENOISE_SIGMA,
    DEFAULT_DENOISE_METHOD,
    prepare_input_channels,
    validate_noise_denoise_settings,
)


def _arch_is_fac(arch: str) -> bool:
    a = (arch or "").lower().strip()
    return a in (
        "fac_timc",
        "factimc",
        "fac-timc",
        "cd_timc",
        "fac_timc_v2",
        "factimc_v2",
        "fac-timc-v2",
        "stable_fac_timc",
    )


def _arch_is_fac_v2(arch: str) -> bool:
    a = (arch or "").lower().strip()
    return a in ("fac_timc_v2", "factimc_v2", "fac-timc-v2", "stable_fac_timc")


def _arch_is_calib_change(arch: str) -> bool:
    a = (arch or "").lower().strip()
    return a in ("calib_change", "calibrated_change", "accn", "antisym_calib")


def _arch_is_calib_product(arch: str) -> bool:
    a = (arch or "").lower().strip()
    return a in ("calib_product", "calib_product_net", "product_net")


def _arch_is_change_net(arch: str) -> bool:
    a = (arch or "").lower().strip()
    return a in (
        "change_net",
        "model_change",
        "antisym_residual",
        "direct_change",
        "pcp_2d",
    )


def _arch_is_timc_family(arch: str) -> bool:
    a = (arch or "").lower().strip()
    return a in ("timc", "timc_net", "timcnet") or _arch_is_fac(a)


def _is_gated_timc(model) -> bool:
    return False


def _supports_aux(model) -> bool:
    return bool(getattr(model, "supports_aux", False)) or _is_gated_timc(model)


def explicit_anchor_lambda(
    epoch: int,
    epochs: int,
    lam0: float,
    lam1: float,
    warmup_frac: float = 0.3,
) -> float:
    """前 warmup_frac 保持 λ0，其后线性退火到 λ1。"""
    if lam0 <= 0 and lam1 <= 0:
        return 0.0
    if epochs <= 1:
        return float(lam1)
    t = (int(epoch) - 1) / max(int(epochs) - 1, 1)
    wf = float(max(0.0, min(1.0, warmup_frac)))
    if t <= wf:
        return float(lam0)
    u = (t - wf) / max(1e-8, 1.0 - wf)
    return float(lam0 + u * (lam1 - lam0))


try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None


def _resolve_samples_dir(data_dir: str) -> str:
    """接受 autotimelaspe3 的 output-dir，或直接指向 numpy_samples 文件夹。"""
    data_dir = os.path.abspath(data_dir)
    if os.path.basename(data_dir.rstrip(os.sep)).lower() == "numpy_samples":
        return data_dir
    nested = os.path.join(data_dir, "numpy_samples")
    if os.path.isdir(nested):
        return nested
    if glob.glob(os.path.join(data_dir, "sample_*.npz")):
        return data_dir
    return nested


def _list_sample_npz(data_dir: str) -> List[str]:
    d = _resolve_samples_dir(data_dir)
    paths = sorted(glob.glob(os.path.join(d, "sample_*.npz")))
    if not paths:
        paths = sorted(glob.glob(os.path.join(os.path.abspath(data_dir), "*.npz")))
    return paths


def _compute_stats(
    paths: List[str],
    input_keys: List[str],
    target_key: str,
    *,
    denoise_inputs: bool = False,
    denoise_method: str = DEFAULT_DENOISE_METHOD,
    denoise_sigma: float = DEFAULT_DENOISE_SIGMA,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """训练集上全局均值/方差（按通道与 target 标量统计）。"""
    sums_in = None
    sumsq_in = None
    n_in = 0
    sum_t = 0.0
    sumsq_t = 0.0
    n_t = 0
    for p in paths:
        z = np.load(p)
        stack = prepare_input_channels(
            z,
            input_keys,
            denoise=denoise_inputs,
            denoise_method=denoise_method,
            denoise_sigma=denoise_sigma,
        ).astype(np.float64)
        if sums_in is None:
            sums_in = stack.sum(axis=(1, 2))
            sumsq_in = (stack ** 2).sum(axis=(1, 2))
        else:
            sums_in += stack.sum(axis=(1, 2))
            sumsq_in += (stack ** 2).sum(axis=(1, 2))
        n_pix = stack.shape[1] * stack.shape[2]
        n_in += n_pix
        t = z[target_key].astype(np.float64)
        sum_t += t.sum()
        sumsq_t += (t ** 2).sum()
        n_t += t.size
    mean_in = (sums_in / n_in).astype(np.float32)
    var_in = (sumsq_in / n_in - (sums_in / n_in) ** 2).astype(np.float32)
    std_in = np.sqrt(np.maximum(var_in, 1e-12)).astype(np.float32)
    mean_t = float(sum_t / n_t)
    std_t = float(np.sqrt(max(sumsq_t / n_t - mean_t ** 2, 1e-12)))
    return mean_in, std_in, mean_t, std_t


class TimelapseNpzDataset(Dataset):
    def __init__(
        self,
        paths: List[str],
        input_keys: List[str],
        target_key: str,
        normalize: bool,
        mean_in: Optional[np.ndarray] = None,
        std_in: Optional[np.ndarray] = None,
        mean_t: Optional[float] = None,
        std_t: Optional[float] = None,
        denoise_inputs: bool = False,
        denoise_method: str = DEFAULT_DENOISE_METHOD,
        denoise_sigma: float = DEFAULT_DENOISE_SIGMA,
        return_model_targets: bool = False,
    ):
        self.paths = paths
        self.input_keys = input_keys
        self.target_key = target_key
        self.normalize = normalize
        self.mean_in = mean_in
        self.std_in = std_in
        self.mean_t = mean_t
        self.std_t = std_t
        self.denoise_inputs = denoise_inputs
        self.denoise_method = denoise_method
        self.denoise_sigma = denoise_sigma
        self.return_model_targets = bool(return_model_targets)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx: int):
        z = np.load(self.paths[idx])
        x = prepare_input_channels(
            z,
            self.input_keys,
            denoise=self.denoise_inputs,
            denoise_method=self.denoise_method,
            denoise_sigma=self.denoise_sigma,
        )
        y = z[self.target_key].astype(np.float32)[np.newaxis, ...]

        if self.normalize and self.mean_in is not None:
            x = (x - self.mean_in[:, np.newaxis, np.newaxis]) / self.std_in[:, np.newaxis, np.newaxis]
            y = (y - self.mean_t) / self.std_t

        xi = torch.from_numpy(x)
        yi = torch.from_numpy(y)
        if self.return_model_targets:
            if "t1_model_log10rho" not in z.files or "t2_model_log10rho" not in z.files:
                raise KeyError("return_model_targets=True needs t1_model_log10rho and t2_model_log10rho")
            m1 = z["t1_model_log10rho"].astype(np.float32)[np.newaxis, ...]
            m2 = z["t2_model_log10rho"].astype(np.float32)[np.newaxis, ...]
            return xi, yi, torch.from_numpy(m1), torch.from_numpy(m2)
        return xi, yi


def combined_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mse = nn.functional.mse_loss(pred, target)
    l1 = nn.functional.l1_loss(pred, target)
    return mse + 0.5 * l1


def _ssim_map(pred: torch.Tensor, target: torch.Tensor, C1: float = 1e-4, C2: float = 9e-4) -> torch.Tensor:
    """Lightweight per-sample SSIM in [0,1] (global stats over H×W). pred/target: [B,1,H,W]."""
    eps = 1e-8
    b = pred.shape[0]
    x = pred.reshape(b, -1)
    y = target.reshape(b, -1)
    mu_x = x.mean(dim=1, keepdim=True)
    mu_y = y.mean(dim=1, keepdim=True)
    var_x = ((x - mu_x) ** 2).mean(dim=1, keepdim=True)
    var_y = ((y - mu_y) ** 2).mean(dim=1, keepdim=True)
    cov = ((x - mu_x) * (y - mu_y)).mean(dim=1, keepdim=True)
    num = (2.0 * mu_x * mu_y + C1) * (2.0 * cov + C2)
    den = (mu_x**2 + mu_y**2 + C1) * (var_x + var_y + C2) + eps
    return (num / den).squeeze(1).clamp(-1.0, 1.0)


def soft_change_mask_dice_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    threshold: float = 0.1,
    sharpness: float = 20.0,
) -> torch.Tensor:
    """Soft Dice on |Δ| change masks (works for calib without a mask head)."""
    thr = float(threshold)
    sharp = float(sharpness)
    prob = torch.sigmoid(sharp * (pred.abs() - thr))
    support = (target.abs() >= thr).to(pred.dtype)
    dims = (1, 2, 3)
    intersection = (prob * support).sum(dim=dims)
    dice = 1.0 - (
        (2.0 * intersection + 1.0)
        / (prob.sum(dim=dims) + support.sum(dim=dims) + 1.0)
    )
    return dice.mean()


def thresholded_weak_mae_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    strong_thr: float = 0.1,
) -> torch.Tensor:
    """MAE restricted to weak / background pixels (|gt| < thr)."""
    weak = target.abs() < float(strong_thr)
    if not bool(weak.any()):
        return pred.new_zeros(())
    return (pred - target).abs()[weak].mean()


def change_learning_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    strong_thr: float = 0.1,
    w_strong: float = 2.5,
    w_weak: float = 1.0,
    w_ssim: float = 0.15,
    huber_beta: float = 0.05,
    w_edge: float = 0.0,
    depth_decay: float = 0.0,
    w_weak_mae: float = 0.0,
    w_dice_mask: float = 0.0,
    dice_sharpness: float = 20.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Huber (pixel, region-weighted) + SSIM + optional edge/depth/weak-aware terms.
    Returns: total, mse(for log), l1(for log), ssim_loss
    """
    pix = nn.functional.smooth_l1_loss(pred, target, beta=huber_beta, reduction="none")
    strong = target.abs() >= strong_thr
    weight = torch.where(strong, torch.full_like(pix, w_strong), torch.full_like(pix, w_weak))
    if depth_decay > 0:
        h = pred.shape[-2]
        row = torch.linspace(0.0, 1.0, h, device=pred.device, dtype=pred.dtype).view(1, 1, h, 1)
        # 浅部权重大：1 → (1-depth_decay)
        depth_w = 1.0 - float(depth_decay) * row
        weight = weight * depth_w
    pix_loss = (pix * weight).mean()
    ssim_vals = _ssim_map(pred, target)
    ssim_loss = (1.0 - ssim_vals).mean()
    total = pix_loss + w_ssim * ssim_loss
    if w_edge > 0:
        total = total + float(w_edge) * edge_gradient_loss(pred, target)
    if w_weak_mae > 0:
        total = total + float(w_weak_mae) * thresholded_weak_mae_loss(
            pred, target, strong_thr=strong_thr
        )
    if w_dice_mask > 0:
        total = total + float(w_dice_mask) * soft_change_mask_dice_loss(
            pred,
            target,
            threshold=strong_thr,
            sharpness=dice_sharpness,
        )
    mse = nn.functional.mse_loss(pred, target)
    l1 = nn.functional.l1_loss(pred, target)
    return total, mse, l1, ssim_loss


def edge_gradient_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """匹配 |∇Δ| 结构，强化走向边界。"""
    def _grad(t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        dy = t[:, :, 1:, :] - t[:, :, :-1, :]
        dx = t[:, :, :, 1:] - t[:, :, :, :-1]
        return dy, dx

    py, px = _grad(pred)
    ty, tx = _grad(target)
    return nn.functional.l1_loss(py, ty) + nn.functional.l1_loss(px, tx)


def contrastive_mid_loss(
    f1: torch.Tensor,
    f2: torch.Tensor,
    target: torch.Tensor,
    *,
    strong_thr: float = 0.1,
    margin: float = 0.5,
) -> torch.Tensor:
    """
    编码器 mid 特征对比：不变区拉近 ||f1−f2||，变化区铰链推远（STANet/DASNet 思路）。
    target 插值到 mid 分辨率。
    """
    b, _, h, w = f1.shape
    tgt = nn.functional.interpolate(target, size=(h, w), mode="bilinear", align_corners=False)
    dist = (f1 - f2).pow(2).sum(dim=1, keepdim=True).clamp_min(1e-8).sqrt()
    changed = (tgt.abs() >= strong_thr).float()
    unchanged = 1.0 - changed
    n_u = unchanged.sum().clamp_min(1.0)
    n_c = changed.sum().clamp_min(1.0)
    loss_u = (dist * unchanged).sum() / n_u
    loss_c = (nn.functional.relu(margin - dist) * changed).sum() / n_c
    return loss_u + loss_c


def _batch_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    use_change_loss: bool,
    strong_thr: float,
    w_strong: float,
    w_weak: float,
    w_ssim: float,
    huber_beta: float,
    w_edge: float = 0.0,
    depth_decay: float = 0.0,
    w_weak_mae: float = 0.0,
    w_dice_mask: float = 0.0,
    dice_sharpness: float = 20.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if use_change_loss:
        return change_learning_loss(
            pred,
            target,
            strong_thr=strong_thr,
            w_strong=w_strong,
            w_weak=w_weak,
            w_ssim=w_ssim,
            huber_beta=huber_beta,
            w_edge=w_edge,
            depth_decay=depth_decay,
            w_weak_mae=w_weak_mae,
            w_dice_mask=w_dice_mask,
            dice_sharpness=dice_sharpness,
        )
    mse = nn.functional.mse_loss(pred, target)
    l1 = nn.functional.l1_loss(pred, target)
    total = mse + 0.5 * l1
    if w_edge > 0:
        total = total + float(w_edge) * edge_gradient_loss(pred, target)
    zero = pred.new_zeros(())
    return total, mse, l1, zero


def _forward_train(model, x: torch.Tensor, need_aux: bool):
    if need_aux and _supports_aux(model):
        return model(x, return_aux=True)
    return model(x), None


def _unpack_batch(batch):
    if isinstance(batch, (tuple, list)) and len(batch) == 4:
        return batch[0], batch[1], (batch[2], batch[3])
    return batch[0], batch[1], None


def _as_tensor(value, device, dtype) -> torch.Tensor:
    return torch.as_tensor(value, device=device, dtype=dtype)


def explicit_anchor_target_from_batch(x: torch.Tensor, loss_cfg: dict) -> torch.Tensor:
    """Map explicit t2-t1 into the same training target space as the network output."""
    if x.shape[1] < 2:
        raise ValueError("explicit anchor needs at least two input channels")
    normalize = bool(loss_cfg.get("normalize", False))
    mean_in = loss_cfg.get("mean_in")
    std_in = loss_cfg.get("std_in")
    mean_t = loss_cfg.get("mean_t")
    std_t = loss_cfg.get("std_t")
    if normalize and mean_in is not None and std_in is not None and mean_t is not None and std_t is not None:
        mi = _as_tensor(mean_in, x.device, x.dtype).view(1, -1, 1, 1)
        si = _as_tensor(std_in, x.device, x.dtype).view(1, -1, 1, 1).clamp_min(1e-8)
        x_raw = x * si + mi
        delta = x_raw[:, 1:2] - x_raw[:, 0:1]
        mt = _as_tensor(mean_t, x.device, x.dtype)
        st = _as_tensor(std_t, x.device, x.dtype).clamp_min(1e-8)
        delta = (delta - mt) / st
    else:
        delta = x[:, 1:2] - x[:, 0:1]

    k = int(loss_cfg.get("explicit_anchor_lowpass", 1) or 1)
    if k > 1:
        if k % 2 == 0:
            k += 1
        delta = nn.functional.avg_pool2d(delta, kernel_size=k, stride=1, padding=k // 2)
    return delta


def _call_model_plain(model, x: torch.Tensor) -> torch.Tensor:
    out = model(x)
    if isinstance(out, tuple):
        return out[0]
    return out


def change_support_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    threshold: float,
) -> torch.Tensor:
    """Sparse support supervision for the region that truly changed."""
    support = (target.abs() >= float(threshold)).to(logits.dtype)
    positives = support.sum()
    negatives = support.numel() - positives
    pos_weight = (negatives / positives.clamp_min(1.0)).clamp(1.0, 8.0)
    bce = nn.functional.binary_cross_entropy_with_logits(
        logits,
        support,
        pos_weight=pos_weight.detach(),
    )
    prob = torch.sigmoid(logits)
    dims = (1, 2, 3)
    intersection = (prob * support).sum(dim=dims)
    dice = 1.0 - (
        (2.0 * intersection + 1.0)
        / (prob.sum(dim=dims) + support.sum(dim=dims) + 1.0)
    )
    return bce + 0.5 * dice.mean()


def single_anomaly_geometry_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    threshold: float,
) -> torch.Tensor:
    """Match soft area and centroid of the single changed anomaly."""
    prob = torch.sigmoid(logits)
    support = (target.abs() >= float(threshold)).to(prob.dtype)
    b, _, h, w = prob.shape
    yy = torch.linspace(0.0, 1.0, h, device=prob.device, dtype=prob.dtype).view(1, 1, h, 1)
    xx = torch.linspace(0.0, 1.0, w, device=prob.device, dtype=prob.dtype).view(1, 1, 1, w)

    p_mass = prob.sum(dim=(2, 3)).clamp_min(1e-6)
    t_mass = support.sum(dim=(2, 3)).clamp_min(1e-6)
    p_area = prob.mean(dim=(2, 3))
    t_area = support.mean(dim=(2, 3))
    area_loss = nn.functional.smooth_l1_loss(p_area, t_area)

    p_cx = (prob * xx).sum(dim=(2, 3)) / p_mass
    p_cy = (prob * yy).sum(dim=(2, 3)) / p_mass
    t_cx = (support * xx).sum(dim=(2, 3)) / t_mass
    t_cy = (support * yy).sum(dim=(2, 3)) / t_mass
    valid = (support.sum(dim=(2, 3)) > 0).to(prob.dtype)
    valid_count = valid.sum().clamp_min(1.0)
    centroid = (
        (p_cx - t_cx).abs() + (p_cy - t_cy).abs()
    ) * valid
    return area_loss + centroid.sum() / valid_count


def uncertainty_calibration_loss(
    log_variance: torch.Tensor,
    pred: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Teach predicted standard deviation to track absolute model-change error."""
    predicted_std = torch.exp(0.5 * log_variance)
    error_scale = (pred.detach() - target).abs().clamp_min(1e-4)
    return nn.functional.smooth_l1_loss(
        predicted_std,
        error_scale,
        beta=0.02,
    )


def _add_aux_losses(
    loss: torch.Tensor,
    model,
    x: torch.Tensor,
    out: torch.Tensor,
    target: torch.Tensor,
    aux: Optional[dict],
    model_targets,
    loss_cfg: dict,
) -> torch.Tensor:
    w_model = float(loss_cfg.get("w_model_recon", 0.0) or 0.0)
    if w_model > 0 and aux is not None and model_targets is not None:
        m1, m2 = model_targets
        if "m1_pred" in aux and "m2_pred" in aux:
            rec = nn.functional.smooth_l1_loss(aux["m1_pred"], m1, beta=0.05)
            rec = rec + nn.functional.smooth_l1_loss(aux["m2_pred"], m2, beta=0.05)
            loss = loss + w_model * rec

    w_swap = float(loss_cfg.get("w_swap", 0.0) or 0.0)
    if w_swap > 0 and x.shape[1] == 2:
        out_swap = _call_model_plain(model, torch.flip(x, dims=[1]))
        loss = loss + w_swap * (out_swap + out).abs().mean()

    w_identity = float(loss_cfg.get("w_identity", 0.0) or 0.0)
    if w_identity > 0 and x.shape[1] == 2:
        same = torch.cat([x[:, 0:1], x[:, 0:1]], dim=1)
        out_same = _call_model_plain(model, same)
        loss = loss + w_identity * out_same.abs().mean()

    if aux is not None and "change_logits" in aux:
        threshold = float(loss_cfg.get("mask_threshold", loss_cfg.get("strong_thr", 0.1)))
        w_mask = float(loss_cfg.get("w_mask", 0.0) or 0.0)
        if w_mask > 0:
            loss = loss + w_mask * change_support_loss(
                aux["change_logits"],
                target,
                threshold,
            )
        w_geometry = float(loss_cfg.get("w_geometry", 0.0) or 0.0)
        if w_geometry > 0:
            loss = loss + w_geometry * single_anomaly_geometry_loss(
                aux["change_logits"],
                target,
                threshold,
            )
    if aux is not None and "log_variance" in aux:
        w_uncertainty = float(loss_cfg.get("w_uncertainty", 0.0) or 0.0)
        if w_uncertainty > 0:
            loss = loss + w_uncertainty * uncertainty_calibration_loss(
                aux["log_variance"],
                out,
                target,
            )
    return loss


def _set_product_trainable(model, heads_only: bool = False) -> None:
    """Freeze calibrator/encoder; train change decoder + amplitude/mask/uncertainty heads."""
    if type(model).__name__ != "CalibProductNet":
        return
    for name, p in model.named_parameters():
        if heads_only:
            train = (
                name.startswith("amp_")
                or name.startswith("ch_mask")
                or name.startswith("log_variance")
            )
        else:
            train = (
                name.startswith("ch_")
                or name.startswith("amp_")
                or name.startswith("log_variance")
            )
        p.requires_grad_(train)


def _set_calib_trainable(model, stage: str, args=None) -> None:
    """Freeze/unfreeze CalibratedAntisymmetricChangeNet parts for staged training."""
    if not isinstance(model, CalibratedAntisymmetricChangeNet):
        return
    s = (stage or "joint").lower()
    finetune_change_only = bool(getattr(args, "calib_finetune_change_only", False))
    finetune_mask_only = bool(getattr(args, "calib_finetune_mask_only", False))
    for name, p in model.named_parameters():
        if s == "calib_pretrain":
            p.requires_grad_(not name.startswith("ch_"))
        elif s == "finetune" and finetune_mask_only:
            p.requires_grad_(name.startswith("ch_mask"))
        elif s == "finetune" and finetune_change_only:
            p.requires_grad_(name.startswith("ch_"))
        else:
            p.requires_grad_(True)
    if getattr(model, "change_exchange_fixed", False):
        for name, p in model.named_parameters():
            if name.endswith(".alpha") and "ch_ex" in name:
                p.requires_grad_(False)


def _calib_stage_for_epoch(args, epoch: int) -> str:
    if not bool(getattr(args, "calib_three_stage", False)):
        return "joint"
    a = max(0, int(getattr(args, "calib_pretrain_epochs", 0)))
    b = max(0, int(getattr(args, "calib_change_epochs", 0)))
    if epoch <= a:
        return "calib_pretrain"
    if epoch <= a + b:
        return "change_train"
    return "finetune"


def _stage_weight(args, attr: str, fallback: float) -> float:
    v = getattr(args, attr, None)
    if v is None:
        return float(fallback)
    return float(v)


def _apply_calib_stage(loss_cfg: dict, args, stage: str, optimizer=None) -> None:
    global_w_distill = float(loss_cfg.get("_global_w_distill", loss_cfg.get("w_distill", 0.0)) or 0.0)
    if stage == "calib_pretrain":
        loss_cfg["w_delta"] = 0.0
        loss_cfg["w_model_recon"] = float(args.calib_pretrain_w_model)
        loss_cfg["w_swap"] = 0.0
        loss_cfg["w_identity"] = 0.0
        loss_cfg["w_distill"] = _stage_weight(args, "calib_pretrain_w_distill", global_w_distill)
    elif stage == "finetune":
        loss_cfg["w_delta"] = 1.0
        loss_cfg["w_model_recon"] = float(args.calib_finetune_w_model)
        loss_cfg["w_swap"] = float(args.calib_finetune_w_swap)
        loss_cfg["w_identity"] = float(args.calib_finetune_w_identity)
        loss_cfg["w_distill"] = _stage_weight(args, "calib_finetune_w_distill", global_w_distill)
        if optimizer is not None and float(args.calib_finetune_lr) > 0:
            for group in optimizer.param_groups:
                group["lr"] = min(float(group["lr"]), float(args.calib_finetune_lr))
    else:
        loss_cfg["w_delta"] = 1.0
        loss_cfg["w_model_recon"] = float(args.calib_change_w_model)
        loss_cfg["w_swap"] = float(args.calib_change_w_swap)
        loss_cfg["w_identity"] = float(args.calib_change_w_identity)
        loss_cfg["w_distill"] = _stage_weight(args, "calib_change_w_distill", global_w_distill)


def _accumulate_aux_stats(aux: Optional[dict], sums: dict) -> None:
    if aux is None:
        return
    alpha = aux.get("alpha_map")
    if alpha is not None:
        sums["alpha_mean"] += float(alpha.mean().item())
        sums["alpha_min"] += float(alpha.min().item())
        sums["alpha_max"] += float(alpha.max().item())
        sums["alpha_n"] += 1
    corr = aux.get("corr")
    psi = aux.get("psi")
    if corr is not None and psi is not None:
        corr_rms = torch.sqrt(torch.mean(corr.float() ** 2)).item()
        psi_rms = torch.sqrt(torch.mean(psi.float() ** 2)).item()
        sums["corr_ratio"] += float(corr_rms / max(psi_rms, 1e-8))
        sums["corr_n"] += 1
    support = aux.get("change_probability")
    if support is not None:
        sums["support_mean"] = sums.get("support_mean", 0.0) + float(support.mean().item())
        sums["support_n"] = sums.get("support_n", 0) + 1
    amp = aux.get("amplitude")
    if amp is not None:
        sums["amp_mean"] = sums.get("amp_mean", 0.0) + float(amp.mean().item())
        sums["amp_n"] = sums.get("amp_n", 0) + 1
    unc = aux.get("uncertainty")
    if unc is not None:
        sums["unc_mean"] = sums.get("unc_mean", 0.0) + float(unc.mean().item())
        sums["unc_n"] = sums.get("unc_n", 0) + 1


def _finalize_aux_stats(out: dict, sums: dict) -> dict:
    if sums.get("alpha_n", 0) > 0:
        n = float(sums["alpha_n"])
        out["alpha_mean"] = sums["alpha_mean"] / n
        out["alpha_min"] = sums["alpha_min"] / n
        out["alpha_max"] = sums["alpha_max"] / n
    if sums.get("corr_n", 0) > 0:
        out["corr_ratio"] = sums["corr_ratio"] / float(sums["corr_n"])
    if sums.get("support_n", 0) > 0:
        out["support_mean"] = sums["support_mean"] / float(sums["support_n"])
    if sums.get("amp_n", 0) > 0:
        out["amp_mean"] = sums["amp_mean"] / float(sums["amp_n"])
    if sums.get("unc_n", 0) > 0:
        out["unc_mean"] = sums["unc_mean"] / float(sums["unc_n"])
    return out


def train_epoch(model, loader, optimizer, device, loss_cfg: dict, teacher=None):
    model.train()
    total_loss = 0.0
    total_mse = 0.0
    total_l1 = 0.0
    total_ssim_l = 0.0
    n = 0
    w_contrast = float(loss_cfg.get("w_contrast", 0.0) or 0.0)
    w_distill = float(loss_cfg.get("w_distill", 0.0) or 0.0)
    need_aux = _supports_aux(model) and (
        w_contrast > 0
        or float(loss_cfg.get("w_model_recon", 0.0) or 0.0) > 0
        or float(loss_cfg.get("w_mask", 0.0) or 0.0) > 0
        or float(loss_cfg.get("w_geometry", 0.0) or 0.0) > 0
        or float(loss_cfg.get("w_uncertainty", 0.0) or 0.0) > 0
        or bool(loss_cfg.get("collect_aux_stats", False))
    )
    aux_sums = {"alpha_mean": 0.0, "alpha_min": 0.0, "alpha_max": 0.0, "alpha_n": 0, "corr_ratio": 0.0, "corr_n": 0}
    metric_keys = {
        k: loss_cfg[k]
        for k in (
            "use_change_loss",
            "strong_thr",
            "w_strong",
            "w_weak",
            "w_ssim",
            "huber_beta",
            "w_edge",
            "depth_decay",
            "w_weak_mae",
            "w_dice_mask",
            "dice_sharpness",
        )
        if k in loss_cfg
    }
    for batch in loader:
        x, y, model_targets = _unpack_batch(batch)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if model_targets is not None:
            model_targets = tuple(t.to(device, non_blocking=True) for t in model_targets)
        optimizer.zero_grad(set_to_none=True)
        out, aux = _forward_train(model, x, need_aux)
        loss, mse, l1, ssim_l = _batch_metrics(out, y, **metric_keys)
        loss = loss * float(loss_cfg.get("w_delta", 1.0))
        _accumulate_aux_stats(aux, aux_sums)
        if w_contrast > 0 and need_aux and aux is not None:
            loss = loss + w_contrast * contrastive_mid_loss(
                aux["f1_mid"],
                aux["f2_mid"],
                y,
                strong_thr=float(loss_cfg.get("strong_thr", 0.1)),
                margin=float(loss_cfg.get("contrast_margin", 0.5)),
            )
        if teacher is not None and w_distill > 0:
            with torch.no_grad():
                t_out = teacher(x)
            loss = loss + w_distill * nn.functional.mse_loss(out, t_out)
        w_explicit = float(loss_cfg.get("w_explicit", 0.0) or 0.0)
        if w_explicit > 0 and x.shape[1] >= 2:
            delta_inv = explicit_anchor_target_from_batch(x, loss_cfg)
            loss = loss + w_explicit * nn.functional.l1_loss(out, delta_inv)
        loss = _add_aux_losses(loss, model, x, out, y, aux, model_targets, loss_cfg)
        w_band = float(loss_cfg.get("w_band", 0.0) or 0.0)
        band_term = None
        if w_band > 0.0:
            band_mse, _band_n = _masked_mean_sq(
                out, y,
                float(loss_cfg.get("band_lo", 0.03)),
                float(loss_cfg.get("band_hi", 0.1)),
            )
            if _band_n > 0:
                band_term = w_band * band_mse
        _backward_band_term(
            loss,
            band_term,
            model,
            attn_only=bool(loss_cfg.get("band_attn_only", False)),
        )
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
        total_mse += mse.item()
        total_l1 += l1.item()
        total_ssim_l += float(ssim_l.item()) if torch.is_tensor(ssim_l) else float(ssim_l)
        n += 1
    denom = max(n, 1)
    out = {
        "loss": total_loss / denom,
        "mse": total_mse / denom,
        "l1": total_l1 / denom,
        "ssim_loss": total_ssim_l / denom,
    }
    return _finalize_aux_stats(out, aux_sums)


def _backward_band_term(loss, band_term, model, attn_only: bool) -> None:
    """Backprop the main loss everywhere. The band term reaches only ch_cross when attn_only is set."""
    if band_term is None or not attn_only:
        if band_term is not None:
            loss = loss + band_term
        loss.backward()
        return
    loss.backward(retain_graph=True)
    saved = {}
    for name, param in model.named_parameters():
        if (not param.requires_grad) or ("ch_cross" in name) or param.grad is None:
            continue
        saved[name] = param.grad.detach().clone()
    band_term.backward()
    for name, param in model.named_parameters():
        if (not param.requires_grad) or ("ch_cross" in name):
            continue
        if name in saved:
            param.grad = saved[name]
        elif param.grad is not None:
            param.grad = None


def _masked_mean_sq(pred: torch.Tensor, target: torch.Tensor, lo: float, hi: float):
    """Mean squared error on lo <= |target| < hi. Returns (mse, count)."""
    mask = (target.abs() >= float(lo)) & (target.abs() < float(hi))
    count = int(mask.sum().item())
    if count == 0:
        return pred.new_zeros(()), 0
    return (pred - target).pow(2)[mask].mean(), count


def _masked_sse(pred: torch.Tensor, target: torch.Tensor, lo: float, hi: float):
    mask = (target.abs() >= float(lo)) & (target.abs() < float(hi))
    count = int(mask.sum().item())
    if count == 0:
        return 0.0, 0
    return float((pred - target).pow(2)[mask].sum().item()), count


@torch.no_grad()
def validate(model, loader, device, loss_cfg: dict, teacher=None):
    model.eval()
    total_loss = 0.0
    total_mse = 0.0
    total_l1 = 0.0
    total_ssim_l = 0.0
    weak_sq_sum = 0.0
    weak_n = 0
    band_sq_sum = 0.0
    band_n = 0
    strong_sq_sum = 0.0
    strong_n = 0
    n = 0
    weak_thr = float(loss_cfg.get("strong_thr", 0.1))
    band_lo = float(loss_cfg.get("band_lo", 0.03))
    band_hi = float(loss_cfg.get("band_hi", 0.1))
    w_contrast = float(loss_cfg.get("w_contrast", 0.0) or 0.0)
    w_distill = float(loss_cfg.get("w_distill", 0.0) or 0.0)
    need_aux = _supports_aux(model) and (
        w_contrast > 0
        or float(loss_cfg.get("w_model_recon", 0.0) or 0.0) > 0
        or float(loss_cfg.get("w_mask", 0.0) or 0.0) > 0
        or float(loss_cfg.get("w_geometry", 0.0) or 0.0) > 0
        or float(loss_cfg.get("w_uncertainty", 0.0) or 0.0) > 0
        or bool(loss_cfg.get("collect_aux_stats", False))
    )
    aux_sums = {"alpha_mean": 0.0, "alpha_min": 0.0, "alpha_max": 0.0, "alpha_n": 0, "corr_ratio": 0.0, "corr_n": 0}
    metric_keys = {
        k: loss_cfg[k]
        for k in (
            "use_change_loss",
            "strong_thr",
            "w_strong",
            "w_weak",
            "w_ssim",
            "huber_beta",
            "w_edge",
            "depth_decay",
            "w_weak_mae",
            "w_dice_mask",
            "dice_sharpness",
        )
        if k in loss_cfg
    }
    for batch in loader:
        x, y, model_targets = _unpack_batch(batch)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if model_targets is not None:
            model_targets = tuple(t.to(device, non_blocking=True) for t in model_targets)
        out, aux = _forward_train(model, x, need_aux)
        loss, mse, l1, ssim_l = _batch_metrics(out, y, **metric_keys)
        loss = loss * float(loss_cfg.get("w_delta", 1.0))
        _accumulate_aux_stats(aux, aux_sums)
        if w_contrast > 0 and need_aux and aux is not None:
            loss = loss + w_contrast * contrastive_mid_loss(
                aux["f1_mid"],
                aux["f2_mid"],
                y,
                strong_thr=float(loss_cfg.get("strong_thr", 0.1)),
                margin=float(loss_cfg.get("contrast_margin", 0.5)),
            )
        if teacher is not None and w_distill > 0:
            t_out = teacher(x)
            loss = loss + w_distill * nn.functional.mse_loss(out, t_out)
        w_explicit = float(loss_cfg.get("w_explicit", 0.0) or 0.0)
        if w_explicit > 0 and x.shape[1] >= 2:
            delta_inv = explicit_anchor_target_from_batch(x, loss_cfg)
            loss = loss + w_explicit * nn.functional.l1_loss(out, delta_inv)
        loss = _add_aux_losses(loss, model, x, out, y, aux, model_targets, loss_cfg)
        weak = y.abs() < weak_thr
        if bool(weak.any()):
            diff = (out - y)[weak]
            weak_sq_sum += float(diff.pow(2).sum().item())
            weak_n += int(weak.sum().item())
        band_sq, band_count = _masked_sse(out, y, band_lo, band_hi)
        strong_sq, strong_count = _masked_sse(out, y, band_hi, float("inf"))
        band_sq_sum += band_sq
        band_n += band_count
        strong_sq_sum += strong_sq
        strong_n += strong_count
        total_loss += loss.item()
        total_mse += mse.item()
        total_l1 += l1.item()
        total_ssim_l += float(ssim_l.item()) if torch.is_tensor(ssim_l) else float(ssim_l)
        n += 1
    denom = max(n, 1)
    mse_weak = weak_sq_sum / max(weak_n, 1)
    out = {
        "loss": total_loss / denom,
        "mse": total_mse / denom,
        "l1": total_l1 / denom,
        "ssim_loss": total_ssim_l / denom,
        "mse_weak": mse_weak,
        "mse_band": (band_sq_sum / band_n) if band_n else float("nan"),
        "mse_strong": (strong_sq_sum / strong_n) if strong_n else float("nan"),
        "n_band": band_n,
        "n_strong": strong_n,
    }
    return _finalize_aux_stats(out, aux_sums)


def save_training_history(save_dir: str, history: List[dict]) -> None:
    csv_path = os.path.join(save_dir, "training_history.csv")
    fieldnames = [
        "epoch",
        "lr",
        "train_loss",
        "val_loss",
        "train_mse",
        "val_mse",
        "train_l1",
        "val_l1",
        "val_mse_weak",
        "val_mse_band",
        "val_mse_strong",
        "train_alpha_mean",
        "val_alpha_mean",
        "train_corr_ratio",
        "val_corr_ratio",
        "stage",
        "w_delta",
        "w_model_recon",
        "w_distill",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in history:
            writer.writerow(row)
    print(f"训练日志已保存: {csv_path}")


def plot_training_history(save_dir: str, history: List[dict]) -> None:
    if not history:
        return
    if plt is None:
        print("未检测到 matplotlib，跳过曲线图保存（已保存 CSV 日志）。")
        return

    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    train_mse = [h["train_mse"] for h in history]
    val_mse = [h["val_mse"] for h in history]
    train_l1 = [h["train_l1"] for h in history]
    val_l1 = [h["val_l1"] for h in history]
    lrs = [h["lr"] for h in history]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    axes[0].plot(epochs, train_loss, label="train_loss")
    axes[0].plot(epochs, val_loss, label="val_loss")
    axes[0].set_title("Combined Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, train_mse, label="train_mse")
    axes[1].plot(epochs, val_mse, label="val_mse")
    axes[1].plot(epochs, train_l1, label="train_l1")
    axes[1].plot(epochs, val_l1, label="val_l1")
    axes[1].set_title("MSE / L1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Metric")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    axes[2].plot(epochs, lrs, color="tab:green", label="learning_rate")
    axes[2].set_title("Learning Rate")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("LR")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    fig.tight_layout()
    fig_path = os.path.join(save_dir, "training_curves.png")
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"训练曲线图已保存: {fig_path}")


def main():
    parser = argparse.ArgumentParser(description="训练 time-lapse NPZ 回归（autotimelaspe3）")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=r"D:\Occam\timelapse_output_v3_numpy_v2\numpy_samples",
        help="autotimelaspe3 的 --output-dir，或 numpy_samples 文件夹本身",
    )
    parser.add_argument(
        "--split-manifest",
        type=str,
        default="",
        help="若指定则直接使用其中 train_paths/val_paths（用于弱+强混训/固定弱 val）",
    )
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=None, help="AdamW 权重衰减；TIMC 默认 1e-4")
    parser.add_argument(
        "--ckpt-metric",
        type=str,
        default=None,
        choices=["loss", "mse", "mae", "mse_weak", "mse_plus_weak", "band"],
        help="选 best.pt 的验证指标；TIMC 默认 mse；weak-aware 可用 mse_weak / mse_plus_weak",
    )
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=None,
        help="验证指标无提升则早停；TIMC 默认 25，其它默认 0=不早停",
    )
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base", type=int, default=32, help="U-Net 基础通道数；TIMC 小样本建议 16")
    parser.add_argument(
        "--arch",
        type=str,
        default="siamese",
        choices=["siamese", "unet", "timc", "fac_timc", "fac_timc_v2", "calib_change", "calib_product", "change_net"],
        help="siamese=拼接融合孪生；unet=单塔；timc=TIMC-Net；fac_timc=最优 FAC-TIMC；calib_product=独立幅度/门控/不确定度产品网",
    )
    parser.add_argument("--no-normalize", action="store_true", help="不做全局标准化")
    parser.add_argument(
        "--input-keys",
        type=str,
        default="t1_model_log10rho,t2_model_log10rho",
        help="逗号分隔：孪生/TIMC 须恰好 2 个键（t1、t2 同模态）；unet 可为多通道",
    )
    parser.add_argument(
        "--target-key",
        type=str,
        default="delta_model_log10rho",
        help="监督目标 npz 键名",
    )
    parser.add_argument("--save-dir", type=str, default="runs_timelapse_npz")
    parser.add_argument(
        "--denoise-inputs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="训练/验证时对输入场做轻量去噪（默认开启，与含噪反演数据配套）",
    )
    parser.add_argument(
        "--denoise-method",
        type=str,
        default="gaussian",
        choices=["gaussian", "median", "none"],
        help="输入去噪方法",
    )
    parser.add_argument(
        "--denoise-sigma",
        type=float,
        default=DEFAULT_DENOISE_SIGMA,
        help="去噪强度（默认 %.1f，推荐 ≤0.6，过大会模糊 change 边界）" % DEFAULT_DENOISE_SIGMA,
    )
    parser.add_argument(
        "--residual",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="恒等残差 ŷ=(Mt2−Mt1)+fθ（siamese/unet；timc 在关闭 domain-transfer 时作消融）。"
        "未指定时：siamese/timc 跟随 --siamese-residual（默认开），unet 默认关",
    )
    parser.add_argument(
        "--siamese-residual",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="兼容开关：仅当未显式传 --residual/--no-residual 且 arch 为 siamese/timc 时生效（默认开）",
    )
    parser.add_argument(
        "--domain-transfer",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="TIMC 专用：ŷ=Φ(Δ_inv)+Ψ（可学习域迁移；默认开）。关闭则退化为恒等 residual/Ψ",
    )
    parser.add_argument(
        "--cross-attn",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="TIMC/FAC-TIMC：瓶颈跨时注意力（TIMC 默认开；fac_timc 默认关）",
    )
    parser.add_argument("--attn-heads", type=int, default=4, help="TIMC 跨时注意力头数")
    parser.add_argument(
        "--change-exchange",
        action="store_true",
        help="calib_change：在变化支路 d4/d3 跳连上做固定通道交换，系数从 0 起步。与 --cross-attn 分开使用",
    )
    parser.add_argument(
        "--change-exchange-fixed",
        action="store_true",
        help="calib_change：通道交换从第 0 步就完全打开，系数固定为 1，不学习。用于从头训练",
    )
    parser.add_argument(
        "--change-loss",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Huber+强区加权+SSIM 结构损失（默认开启；可用 --no-change-loss 回退 MSE+L1）",
    )
    parser.add_argument("--strong-thr", type=float, default=0.1, help="强变化区 |gt| 阈值")
    parser.add_argument("--w-strong", type=float, default=2.5, help="强变化区损失权重")
    parser.add_argument("--w-weak", type=float, default=1.0, help="弱/背景区损失权重")
    parser.add_argument(
        "--w-weak-mae",
        type=float,
        default=0.0,
        help="额外阈值化弱区 MAE 权重（|gt|<strong-thr）；抑制弱区过冲",
    )
    parser.add_argument("--w-band", type=float, default=0.0, help="extra MSE on band_lo <= |gt| < band_hi")
    parser.add_argument(
        "--band-attn-only",
        action="store_true",
        help="band loss updates only ch_cross; best.pt must also keep val MSE at or below epoch 0",
    )
    parser.add_argument("--band-lo", type=float, default=0.03)
    parser.add_argument("--band-hi", type=float, default=0.1)
    parser.add_argument("--attn-lr", type=float, default=0.0, help="calib cross-time attention lr; 0 uses --lr")
    parser.add_argument("--strong-abort", type=float, default=0.0, help="stop if strong MSE exceeds this multiple of epoch 0")
    parser.add_argument(
        "--w-dice-mask",
        type=float,
        default=0.0,
        help="软 Dice/F1 change-mask 权重（对 |Δ| 阈值化，calib 可用）",
    )
    parser.add_argument(
        "--dice-sharpness",
        type=float,
        default=20.0,
        help="软 change-mask 的 sigmoid 锐度（越大越接近硬阈值）",
    )
    parser.add_argument("--w-ssim", type=float, default=0.15, help="(1-SSIM) 权重")
    parser.add_argument("--huber-beta", type=float, default=0.05, help="SmoothL1 beta")
    parser.add_argument("--w-edge", type=float, default=None, help="边界梯度损失权重（TIMC 默认 0.05）")
    parser.add_argument(
        "--depth-decay",
        type=float,
        default=None,
        help="深度衰减：浅部权重大，深部→(1-depth_decay)；TIMC 默认 0.15",
    )
    parser.add_argument("--w-contrast", type=float, default=None, help="TIMC mid 对比损失权重（默认 0）")
    parser.add_argument("--contrast-margin", type=float, default=0.5, help="对比损失变化区 margin")
    parser.add_argument("--w-model-recon", type=float, default=None, help="calib_change: t1/t2 model reconstruction loss weight")
    parser.add_argument("--w-swap", type=float, default=None, help="calib_change: enforce f(t2,t1)=-f(t1,t2)")
    parser.add_argument("--w-identity", type=float, default=None, help="calib_change: enforce f(t,t)=0")
    parser.add_argument("--w-mask", type=float, default=None, help="change_net: change-support BCE/Dice loss weight")
    parser.add_argument("--w-geometry", type=float, default=None, help="change_net: single-anomaly area/centroid loss weight")
    parser.add_argument("--w-uncertainty", type=float, default=None, help="change_net: uncertainty calibration loss weight")
    parser.add_argument("--mask-threshold", type=float, default=None, help="change_net: |model change| threshold for support supervision")
    parser.add_argument("--calib-three-stage", action="store_true", help="calib_change: pretrain calibrator, train change, then low-lr finetune")
    parser.add_argument("--calib-pretrain-epochs", type=int, default=20)
    parser.add_argument("--calib-change-epochs", type=int, default=45)
    parser.add_argument("--calib-pretrain-w-model", type=float, default=1.0)
    parser.add_argument("--calib-change-w-model", type=float, default=0.2)
    parser.add_argument("--calib-change-w-swap", type=float, default=0.0)
    parser.add_argument("--calib-change-w-identity", type=float, default=0.0)
    parser.add_argument("--calib-finetune-w-model", type=float, default=0.05)
    parser.add_argument("--calib-finetune-w-swap", type=float, default=0.0)
    parser.add_argument("--calib-finetune-w-identity", type=float, default=0.0)
    parser.add_argument("--calib-finetune-lr", type=float, default=2e-5)
    parser.add_argument("--calib-finetune-change-only", action="store_true", help="calib_change: during final finetune, only train the antisymmetric change head")
    parser.add_argument(
        "--calib-finetune-mask-only",
        action="store_true",
        help="calib_change: during final finetune, only train ch_mask_head",
    )
    parser.add_argument(
        "--calib-gate-mode",
        type=str,
        default="off",
        choices=["off", "residual", "full", "blend"],
        help="calib_change: residual=s⊙R, full=s⊙(m2-m1+R), blend=(1-s)⊙ΔOccam+s⊙(m2-m1+R)",
    )
    parser.add_argument(
        "--calib-gate-bias",
        type=float,
        default=5.0,
        help="initial mask logit bias so sigmoid≈1 and a pretrained residual is preserved",
    )
    parser.add_argument("--calib-pretrain-w-distill", type=float, default=None, help="calib_change: optional distill weight during calibrator pretrain")
    parser.add_argument("--calib-change-w-distill", type=float, default=None, help="calib_change: optional distill weight during change-stage training")
    parser.add_argument("--calib-finetune-w-distill", type=float, default=None, help="calib_change: optional distill weight during final low-lr finetune")
    parser.add_argument(
        "--init-siamese-ckpt",
        type=str,
        default="",
        help="TIMC/FAC-TIMC：用已训 plain Siamese 权重热启动编码器/解码器（base 须一致）",
    )
    parser.add_argument("--init-ckpt", type=str, default="", help="load matching model_state_dict before training")
    parser.add_argument(
        "--product-heads-only",
        action="store_true",
        help="calib_product: freeze encoder/calibrator/change decoder; train amp/mask/uncertainty heads only",
    )
    parser.add_argument(
        "--distill-ckpt",
        type=str,
        default="",
        help="TIMC：蒸馏教师（建议同 plain Siamese best.pt）",
    )
    parser.add_argument(
        "--w-distill",
        type=float,
        default=None,
        help="蒸馏损失权重；指定 --distill-ckpt 时默认 1.0",
    )
    parser.add_argument(
        "--phi-gate-init",
        type=float,
        default=-6.0,
        help="TIMC/FAC-TIMC Φ 门控 logit 初值（σ(-6)≈0，初期≈plain Siamese）",
    )
    parser.add_argument(
        "--w-explicit-anchor",
        type=float,
        default=None,
        help="Explicit 锚定 λ 初值：L += λ·||ŷ-Δ_inv||1；fac_timc 默认 0.5，其它默认 0",
    )
    parser.add_argument(
        "--w-explicit-anchor-end",
        type=float,
        default=None,
        help="Explicit 锚定退火终点 λ；fac_timc 默认 0.05",
    )
    parser.add_argument(
        "--explicit-anchor-warmup-frac",
        type=float,
        default=0.3,
        help="前若干比例 epoch 保持 λ0，其后线性退火到 λ_end（默认 0.3）",
    )
    parser.add_argument("--explicit-anchor-lowpass", type=int, default=1, help="optional avg-pool kernel for explicit anchor; 1 disables")
    args = parser.parse_args()

    input_keys = [k.strip() for k in args.input_keys.split(",") if k.strip()]
    if len(input_keys) < 1:
        raise SystemExit("至少指定一个 --input-keys")
    if args.arch in ("siamese", "timc", "fac_timc", "fac_timc_v2", "calib_change", "calib_product", "change_net") and len(input_keys) != 2:
        raise SystemExit(f"--arch {args.arch} 需要恰好 2 个 --input-keys，例如 t1/t2 反演")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    data_dir = os.path.abspath(args.data_dir)
    split_manifest_arg = str(args.split_manifest).strip()
    if split_manifest_arg:
        from timelapse_experiment_utils import load_split_manifest

        if not os.path.isfile(split_manifest_arg):
            raise SystemExit(f"--split-manifest 不存在: {split_manifest_arg}")
        man = load_split_manifest(split_manifest_arg)
        train_paths = [os.path.abspath(p) for p in man["train_paths"]]
        val_paths = [os.path.abspath(p) for p in man["val_paths"]]
        missing = [p for p in train_paths + val_paths if not os.path.isfile(p)]
        if missing:
            raise SystemExit(f"manifest 中有 {len(missing)} 个路径不存在，例: {missing[0]}")
        print(
            f"使用划分清单: {os.path.abspath(split_manifest_arg)}  "
            f"train={len(train_paths)} val={len(val_paths)}"
        )
        # 标准化统计只用 train；data_dir 仅作记录
        if man.get("data_dir"):
            data_dir = str(man["data_dir"])
    else:
        all_paths = _list_sample_npz(data_dir)
        if not all_paths:
            raise SystemExit(f"未找到样本 NPZ，请检查: {_resolve_samples_dir(data_dir)}")

        perm = np.random.RandomState(args.seed).permutation(len(all_paths))
        n_val = max(1, int(len(all_paths) * args.val_split))
        n_val = min(n_val, len(all_paths) - 1) if len(all_paths) > 1 else 0
        if len(all_paths) <= 1:
            train_paths = list(all_paths)
            val_paths = list(all_paths)
        else:
            val_ix = perm[:n_val]
            train_ix = perm[n_val:]
            val_paths = [all_paths[i] for i in val_ix]
            train_paths = [all_paths[i] for i in train_ix]
    print(f"样本数: 训练 {len(train_paths)} | 验证 {len(val_paths)} | 设备 {device} | 结构 {args.arch}")

    os.makedirs(args.save_dir, exist_ok=True)
    try:
        from timelapse_experiment_utils import save_split_manifest

        split_path = save_split_manifest(
            train_paths,
            val_paths,
            args.save_dir,
            val_split=args.val_split,
            seed=args.seed,
            data_dir=data_dir,
            input_keys=input_keys,
            target_key=args.target_key,
        )
        print(f"划分清单: {split_path}")
    except Exception as e:
        print(f"警告: 未写入 split_manifest.json ({e})")

    if args.residual is not None:
        residual = bool(args.residual)
    else:
        residual = bool(args.siamese_residual) and args.arch in ("siamese", "timc", "fac_timc", "fac_timc_v2")

    is_timc_family = _arch_is_timc_family(args.arch)
    is_fac = _arch_is_fac(args.arch)
    is_fac_v2 = _arch_is_fac_v2(args.arch)
    is_calib_change = _arch_is_calib_change(args.arch)
    is_calib_product = _arch_is_calib_product(args.arch)
    is_change_net = _arch_is_change_net(args.arch)
    if is_change_net:
        residual = True
    domain_transfer = bool(args.domain_transfer) and is_timc_family
    # fac_timc：未显式传 --cross-attn/--no-cross-attn 时默认关
    _argv = " ".join(__import__("sys").argv)
    if (is_fac_v2 or is_calib_change or is_change_net) and "--base" not in _argv:
        args.base = 24
    if is_fac_v2 and "--phi-gate-init" not in _argv:
        args.phi_gate_init = -2.2
    explicit_cross = ("--cross-attn" in _argv) and ("--no-cross-attn" not in _argv)
    if is_calib_change and explicit_cross:
        use_cross_attn = True
    elif is_fac and ("--cross-attn" not in _argv) and ("--no-cross-attn" not in _argv):
        use_cross_attn = False
    else:
        use_cross_attn = bool(args.cross_attn) and is_timc_family
    change_exchange_fixed = bool(getattr(args, "change_exchange_fixed", False)) and is_calib_change
    use_change_exchange = (bool(getattr(args, "change_exchange", False)) or change_exchange_fixed) and is_calib_change
    if use_change_exchange and use_cross_attn:
        raise SystemExit("通道交换与三层注意力分开训练，不要同时打开 --change-exchange 和 --cross-attn")
    # 门控 Φ 与恒等 residual 互斥
    if is_timc_family and domain_transfer:
        residual = False

    if (residual or domain_transfer) and len(input_keys) < 2:
        raise SystemExit("残差/域迁移头需要至少 2 个 --input-keys（t1, t2）")

    normalize = not args.no_normalize
    if is_calib_change and normalize:
        print("提示: calib_change 使用物理 log10rho 尺度监督单期校准，自动关闭 normalize")
        normalize = False
    if is_calib_product and normalize:
        print("提示: calib_product 使用物理 log10rho 尺度，自动关闭 normalize")
        normalize = False
    if is_change_net and normalize:
        print("提示: change_net 在物理 log10rho 尺度上校正显式差分，自动关闭 normalize")
        normalize = False
    # 仅恒等 residual 必须关 normalize；门控 Φ 初期≈0，应与 plain Siamese 一样可 normalize
    if residual and normalize:
        print("提示: identity residual 已开启，自动关闭 normalize（保证 y=(Mt2-Mt1)+f 尺度一致）")
        normalize = False

    # TIMC 能力优先默认：对齐 plain Siamese（MSE+L1），扩展损失默认关
    import sys as _sys

    argv = " ".join(_sys.argv)
    if is_timc_family:
        if "--change-loss" not in argv and "--no-change-loss" not in argv:
            args.change_loss = False
        if args.w_edge is None:
            args.w_edge = 0.0
        if args.depth_decay is None:
            args.depth_decay = 0.0
        if args.w_contrast is None:
            args.w_contrast = 0.0
        if args.weight_decay is None:
            args.weight_decay = 1e-5
        if args.ckpt_metric is None:
            args.ckpt_metric = "mse"
        if args.early_stop_patience is None:
            args.early_stop_patience = 40
        if is_fac and not is_fac_v2:
            if args.w_explicit_anchor is None:
                args.w_explicit_anchor = 0.5
            if args.w_explicit_anchor_end is None:
                args.w_explicit_anchor_end = 0.05
        if is_fac_v2:
            if args.w_explicit_anchor is None:
                args.w_explicit_anchor = 0.0
            if args.w_explicit_anchor_end is None:
                args.w_explicit_anchor_end = args.w_explicit_anchor
    if is_calib_change:
        if args.weight_decay is None:
            args.weight_decay = 1e-5
        if args.ckpt_metric is None:
            args.ckpt_metric = "mse"
        if args.early_stop_patience is None:
            args.early_stop_patience = 40
        if args.w_model_recon is None:
            args.w_model_recon = 0.2
        if args.w_swap is None:
            args.w_swap = 0.0
        if args.w_identity is None:
            args.w_identity = 0.0
        if args.calib_three_stage and args.epochs < (args.calib_pretrain_epochs + args.calib_change_epochs + 1):
            args.epochs = int(args.calib_pretrain_epochs + args.calib_change_epochs + 15)
        if bool(args.calib_finetune_mask_only) and str(args.calib_gate_mode) == "off":
            raise SystemExit("--calib-finetune-mask-only requires --calib-gate-mode residual, full, or blend")
    if is_calib_product:
        if args.weight_decay is None:
            args.weight_decay = 1e-5
        if args.ckpt_metric is None:
            args.ckpt_metric = "mse_plus_weak"
        if args.early_stop_patience is None:
            args.early_stop_patience = 15
        if args.w_mask is None:
            args.w_mask = 0.15
        if args.w_uncertainty is None:
            args.w_uncertainty = 0.05
        if args.w_model_recon is None:
            args.w_model_recon = 0.0
        if args.w_swap is None:
            args.w_swap = 0.0
        if args.w_identity is None:
            args.w_identity = 0.0
        if args.mask_threshold is None:
            args.mask_threshold = float(args.strong_thr)
        if "--w-weak-mae" not in argv:
            args.w_weak_mae = 1.0
        args.calib_gate_mode = "blend"
    if is_change_net:
        if args.weight_decay is None:
            args.weight_decay = 1e-5
        if args.ckpt_metric is None:
            args.ckpt_metric = "mse"
        if args.early_stop_patience is None:
            args.early_stop_patience = 30
        if args.w_edge is None:
            args.w_edge = 0.03
        if args.w_mask is None:
            args.w_mask = 0.15
        if args.w_geometry is None:
            args.w_geometry = 0.05
        if args.w_uncertainty is None:
            args.w_uncertainty = 0.05
        if args.mask_threshold is None:
            args.mask_threshold = float(args.strong_thr)

    if args.w_edge is None:
        w_edge = 0.0
    else:
        w_edge = float(args.w_edge)
    if args.depth_decay is None:
        depth_decay = 0.0
    else:
        depth_decay = float(args.depth_decay)
    if args.w_contrast is None:
        w_contrast = 0.0
    else:
        w_contrast = float(args.w_contrast)
    w_model_recon = float(args.w_model_recon) if args.w_model_recon is not None else 0.0
    w_swap = float(args.w_swap) if args.w_swap is not None else 0.0
    w_identity = float(args.w_identity) if args.w_identity is not None else 0.0
    w_mask = float(args.w_mask) if args.w_mask is not None else 0.0
    w_geometry = float(args.w_geometry) if args.w_geometry is not None else 0.0
    w_uncertainty = float(args.w_uncertainty) if args.w_uncertainty is not None else 0.0
    mask_threshold = (
        float(args.mask_threshold)
        if args.mask_threshold is not None
        else float(args.strong_thr)
    )

    w_strong = float(args.w_strong)
    w_weak = float(args.w_weak)

    weight_decay = float(args.weight_decay) if args.weight_decay is not None else 0.0
    ckpt_metric = (args.ckpt_metric or "loss").lower()
    early_stop_patience = int(args.early_stop_patience) if args.early_stop_patience is not None else 0

    w_distill = 0.0
    if str(args.distill_ckpt).strip():
        w_distill = float(args.w_distill) if args.w_distill is not None else 1.0
    elif args.w_distill is not None:
        w_distill = float(args.w_distill)

    denoise_inputs = bool(args.denoise_inputs) and args.denoise_method != "none"
    denoise_method = args.denoise_method
    denoise_sigma = float(args.denoise_sigma)
    _, denoise_sigma, nd_msgs = validate_noise_denoise_settings(0.0, denoise_sigma)
    for msg in nd_msgs:
        print("警告:", msg)
    mean_in = std_in = None
    mean_t = std_t = None
    if normalize:
        mean_in, std_in, mean_t, std_t = _compute_stats(
            train_paths,
            input_keys,
            args.target_key,
            denoise_inputs=denoise_inputs,
            denoise_method=denoise_method,
            denoise_sigma=denoise_sigma,
        )
        print(f"标准化: input mean {mean_in} std {std_in}; target mean {mean_t:.6f} std {std_t:.6f}")
    if denoise_inputs:
        print(f"输入去噪: {denoise_method}, sigma={denoise_sigma}")
    if is_timc_family:
        tag = "FAC-TIMC v2" if is_fac_v2 else ("FAC-TIMC" if is_fac else "TIMC")
        _ex0 = float(args.w_explicit_anchor) if args.w_explicit_anchor is not None else 0.0
        _ex1 = (
            float(args.w_explicit_anchor_end)
            if args.w_explicit_anchor_end is not None
            else (0.05 if is_fac and _ex0 > 0 else _ex0)
        )
        print(
            f"{tag}: domain_transfer={'ON' if domain_transfer else 'OFF'}  "
            f"cross_attn={'ON' if use_cross_attn else 'OFF'}  "
            f"identity_residual={'ON' if residual else 'OFF'}  "
            f"phi_gate_init={args.phi_gate_init}"
        )
        print(
            f"{tag} loss extras: w_edge={w_edge} depth_decay={depth_decay} w_contrast={w_contrast}  "
            f"w_distill={w_distill}  explicit_anchor λ={_ex0}→{_ex1} "
            f"(warmup={float(args.explicit_anchor_warmup_frac):.2f})"
        )
        print(
            f"{tag} train: normalize={normalize} weight_decay={weight_decay} "
            f"ckpt_metric={ckpt_metric} early_stop_patience={early_stop_patience}"
        )
    elif is_change_net:
        print(
            f"change_net: direct model-change residual learning, normalize={normalize}, "
            f"base={args.base}, w_mask={w_mask}, w_geometry={w_geometry}, "
            f"w_uncertainty={w_uncertainty}, mask_threshold={mask_threshold}"
        )
        print(
            "change_net guarantees identity=0 and exact swap antisymmetry by construction"
        )
    elif is_calib_change:
        print(
            f"calib_change: normalize={normalize} base={args.base} "
            f"w_model_recon={w_model_recon} w_swap={w_swap} w_identity={w_identity} "
            f"weight_decay={weight_decay} ckpt_metric={ckpt_metric} "
            f"gate={args.calib_gate_mode} gate_bias={args.calib_gate_bias} "
            f"w_mask={w_mask} change_exchange={'FIXED' if change_exchange_fixed else ('ON' if use_change_exchange else 'OFF')}"
        )
        if any(v is not None for v in (args.calib_pretrain_w_distill, args.calib_change_w_distill, args.calib_finetune_w_distill)):
            print(
                "calib_change distill by stage: "
                f"pretrain={_stage_weight(args, 'calib_pretrain_w_distill', w_distill):.3f} "
                f"change={_stage_weight(args, 'calib_change_w_distill', w_distill):.3f} "
                f"finetune={_stage_weight(args, 'calib_finetune_w_distill', w_distill):.3f}"
            )
    elif is_calib_product:
        print(
            f"calib_product: independent amp/gate/unc heads  normalize={normalize} "
            f"base={args.base} freeze=cal+encoder  w_mask={w_mask} "
            f"w_uncertainty={w_uncertainty} w_weak_mae={float(args.w_weak_mae)} "
            f"ckpt_metric={ckpt_metric}"
        )
    elif residual:
        print(f"{args.arch} residual: ON  (y = (Mt2-Mt1) + f)")
    else:
        print(f"{args.arch} residual: OFF")
    use_change_loss = bool(args.change_loss)
    w_weak_mae = float(args.w_weak_mae)
    w_dice_mask_term = float(args.w_dice_mask)
    dice_sharpness = float(args.dice_sharpness)
    if use_change_loss:
        print(
            f"change-loss: ON  Huberβ={args.huber_beta}  "
            f"w_strong={w_strong} w_weak={w_weak} thr={args.strong_thr}  w_ssim={args.w_ssim}  "
            f"w_weak_mae={w_weak_mae} w_band={float(args.w_band)} "
            f"band=[{float(args.band_lo):.3f},{float(args.band_hi):.3f}) "
            f"band_attn_only={bool(args.band_attn_only)} "
            f"w_dice_mask={w_dice_mask_term}"
        )
    else:
        print("change-loss: OFF  (MSE + 0.5·L1)")

    w_explicit0 = float(args.w_explicit_anchor) if args.w_explicit_anchor is not None else 0.0
    w_explicit1 = (
        float(args.w_explicit_anchor_end)
        if args.w_explicit_anchor_end is not None
        else (0.05 if is_fac and w_explicit0 > 0 else w_explicit0)
    )
    explicit_warmup = float(args.explicit_anchor_warmup_frac)

    loss_cfg = {
        "use_change_loss": use_change_loss,
        "strong_thr": float(args.strong_thr),
        "w_strong": w_strong,
        "w_weak": w_weak,
        "w_ssim": float(args.w_ssim),
        "huber_beta": float(args.huber_beta),
        "w_edge": w_edge,
        "depth_decay": depth_decay,
        "w_contrast": w_contrast,
        "contrast_margin": float(args.contrast_margin),
        "w_distill": w_distill,
        "_global_w_distill": w_distill,
        "w_explicit": w_explicit0,
        "explicit_anchor_lowpass": int(args.explicit_anchor_lowpass),
        "normalize": normalize,
        "mean_in": mean_in,
        "std_in": std_in,
        "mean_t": mean_t,
        "std_t": std_t,
        "w_model_recon": w_model_recon,
        "w_swap": w_swap,
        "w_identity": w_identity,
        "w_mask": w_mask,
        "w_geometry": w_geometry,
        "w_uncertainty": w_uncertainty,
        "mask_threshold": mask_threshold,
        "w_weak_mae": w_weak_mae,
        "w_band": float(args.w_band),
        "band_lo": float(args.band_lo),
        "band_hi": float(args.band_hi),
        "band_attn_only": bool(args.band_attn_only),
        "w_dice_mask": w_dice_mask_term,
        "dice_sharpness": dice_sharpness,
        "collect_aux_stats": is_timc_family or is_calib_change or is_calib_product or is_change_net,
    }

    train_ds = TimelapseNpzDataset(
        train_paths,
        input_keys,
        args.target_key,
        normalize,
        mean_in,
        std_in,
        mean_t,
        std_t,
        denoise_inputs=denoise_inputs,
        denoise_method=denoise_method,
        denoise_sigma=denoise_sigma,
        return_model_targets=is_calib_change or is_calib_product,
    )
    val_ds = TimelapseNpzDataset(
        val_paths,
        input_keys,
        args.target_key,
        normalize,
        mean_in,
        std_in,
        mean_t,
        std_t,
        denoise_inputs=denoise_inputs,
        denoise_method=denoise_method,
        denoise_sigma=denoise_sigma,
        return_model_targets=is_calib_change or is_calib_product,
    )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda")
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda")
    )

    model = build_timelapse_model(
        args.arch,
        in_ch=len(input_keys),
        out_ch=1,
        base=args.base,
        residual=residual,
        domain_transfer=domain_transfer,
        use_cross_attn=use_cross_attn,
        attn_heads=int(args.attn_heads),
        phi_gate_init=float(args.phi_gate_init),
        calib_gate_mode=str(args.calib_gate_mode),
        calib_gate_bias=float(args.calib_gate_bias),
        use_change_exchange=use_change_exchange,
        change_exchange_fixed=change_exchange_fixed,
    ).to(device)

    teacher = None
    generic_init_ckpt = str(args.init_ckpt).strip()
    init_ckpt = str(args.init_siamese_ckpt).strip()
    distill_ckpt = str(args.distill_ckpt).strip()
    if generic_init_ckpt:
        if not os.path.isfile(generic_init_ckpt):
            raise SystemExit(f"--init-ckpt 不存在: {generic_init_ckpt}")
        ck_init = torch.load(generic_init_ckpt, map_location=device, weights_only=False)
        state = ck_init.get("model_state_dict", ck_init)
        own = model.state_dict()
        load = {k: v for k, v in state.items() if k in own and hasattr(v, "shape") and own[k].shape == v.shape}
        model.load_state_dict(load, strict=False)
        print(f"{args.arch} 初始化自 checkpoint: {generic_init_ckpt}  加载 {len(load)} 个张量")
    if is_timc_family and init_ckpt:
        if not os.path.isfile(init_ckpt):
            raise SystemExit(f"--init-siamese-ckpt 不存在: {init_ckpt}")
        ck_init = torch.load(init_ckpt, map_location=device, weights_only=False)
        n_load = warmstart_timc_from_siamese(model, ck_init["model_state_dict"])
        print(f"{args.arch} 热启动自 Siamese: {init_ckpt}  载入 {n_load} 个张量")
    if distill_ckpt:
        if not os.path.isfile(distill_ckpt):
            raise SystemExit(f"--distill-ckpt 不存在: {distill_ckpt}")
        from timelapse_experiment_utils import load_checkpoint as _load_ckpt

        teacher, tmeta, _ = _load_ckpt(distill_ckpt, device)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        print(f"蒸馏教师: {distill_ckpt}  arch={tmeta.get('architecture')}  w_distill={w_distill}")

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"可训练参数: {n_params / 1e6:.2f}M")
    if is_timc_family and _is_gated_timc(model):
        print(f"{args.arch} phi_gate(0)={float(model.phi_gate()):.4f}  (≈0 则初期行为≈Siamese)")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=8, min_lr=1e-6
    )

    os.makedirs(args.save_dir, exist_ok=True)
    best_score = float("inf")
    best_path = os.path.join(args.save_dir, "timelapse_unet_best.pt")
    history: List[dict] = []
    epochs_no_improve = 0

    meta = {
        "architecture": args.arch,
        "input_keys": input_keys,
        "target_key": args.target_key,
        "normalize": normalize,
        "mean_in": mean_in,
        "std_in": std_in,
        "mean_t": mean_t,
        "std_t": std_t,
        "base": args.base,
        "in_ch": len(input_keys),
        "denoise_inputs": denoise_inputs,
        "denoise_method": denoise_method,
        "denoise_sigma": denoise_sigma,
        "siamese_residual": residual and args.arch == "siamese",
        "residual": residual,
        "domain_transfer": domain_transfer,
        "use_cross_attn": use_cross_attn,
        "use_change_exchange": use_change_exchange,
        "change_exchange_fixed": change_exchange_fixed,
        "attn_heads": int(args.attn_heads),
        "change_loss": use_change_loss,
        "strong_thr": float(args.strong_thr),
        "w_strong": w_strong,
        "w_weak": w_weak,
        "w_weak_mae": w_weak_mae,
        "w_dice_mask": w_dice_mask_term,
        "dice_sharpness": dice_sharpness,
        "w_ssim": float(args.w_ssim),
        "huber_beta": float(args.huber_beta),
        "w_edge": w_edge,
        "depth_decay": depth_decay,
        "w_contrast": w_contrast,
        "contrast_margin": float(args.contrast_margin),
        "w_model_recon": w_model_recon,
        "w_swap": w_swap,
        "w_identity": w_identity,
        "w_mask": w_mask,
        "w_geometry": w_geometry,
        "w_uncertainty": w_uncertainty,
        "mask_threshold": mask_threshold,
        "prediction_semantics": "latent_true_model_change_log10rho",
        "field_output_semantics": "network_inferred_model_change_not_ground_truth",
        "aux_outputs": (
            ["change_probability", "amplitude", "uncertainty"]
            if is_calib_product
            else (
                ["change_probability", "uncertainty"]
                if is_change_net
                else (["change_probability"] if is_calib_change and str(args.calib_gate_mode) != "off" else [])
            )
        ),
        "calib_gate_mode": (
            "blend" if is_calib_product else (str(args.calib_gate_mode) if is_calib_change else "off")
        ),
        "calib_gate_bias": float(args.calib_gate_bias) if (is_calib_change or is_calib_product) else None,
        "calib_three_stage": bool(args.calib_three_stage),
        "calib_pretrain_epochs": int(args.calib_pretrain_epochs),
        "calib_change_epochs": int(args.calib_change_epochs),
        "calib_pretrain_w_model": float(args.calib_pretrain_w_model),
        "calib_change_w_model": float(args.calib_change_w_model),
        "calib_change_w_swap": float(args.calib_change_w_swap),
        "calib_change_w_identity": float(args.calib_change_w_identity),
        "calib_finetune_w_model": float(args.calib_finetune_w_model),
        "calib_finetune_w_swap": float(args.calib_finetune_w_swap),
        "calib_finetune_w_identity": float(args.calib_finetune_w_identity),
        "calib_finetune_lr": float(args.calib_finetune_lr),
        "calib_finetune_change_only": bool(args.calib_finetune_change_only),
        "calib_finetune_mask_only": bool(args.calib_finetune_mask_only),
        "calib_pretrain_w_distill": None if args.calib_pretrain_w_distill is None else float(args.calib_pretrain_w_distill),
        "calib_change_w_distill": None if args.calib_change_w_distill is None else float(args.calib_change_w_distill),
        "calib_finetune_w_distill": None if args.calib_finetune_w_distill is None else float(args.calib_finetune_w_distill),
        "weight_decay": weight_decay,
        "ckpt_metric": ckpt_metric,
        "early_stop_patience": early_stop_patience,
        "w_distill": w_distill,
        "init_ckpt": generic_init_ckpt or None,
        "product_heads_only": bool(getattr(args, "product_heads_only", False)),
        "init_siamese_ckpt": init_ckpt or None,
        "distill_ckpt": distill_ckpt or None,
        "phi_gate_init": float(args.phi_gate_init),
        "w_explicit_anchor": w_explicit0,
        "w_explicit_anchor_end": w_explicit1,
        "explicit_anchor_warmup_frac": explicit_warmup,
        "explicit_anchor_lowpass": int(args.explicit_anchor_lowpass),
    }

    def _val_score(va: dict) -> float:
        if ckpt_metric == "mse":
            return float(va["mse"])
        if ckpt_metric == "mae":
            return float(va["l1"])
        if ckpt_metric in ("mse_weak", "weak"):
            return float(va.get("mse_weak", va["mse"]))
        if ckpt_metric in ("mse_plus_weak", "mse+weak"):
            # Prefer improving weak-region error while keeping global MSE in check.
            return float(va["mse"]) + float(va.get("mse_weak", va["mse"]))
        if ckpt_metric == "band":
            return float(va.get("mse_band", va["mse"]))
        return float(va["loss"])

    baseline_stage = _calib_stage_for_epoch(args, 1) if is_calib_change else "joint"
    if is_calib_change:
        _set_calib_trainable(model, baseline_stage, args=args)
        trainable = [p for p in model.parameters() if p.requires_grad]
        if not trainable:
            raise SystemExit("no trainable parameters after calib freeze")
        attn_lr = float(args.attn_lr)
        attn_params = [p for name, p in model.named_parameters() if p.requires_grad and "ch_cross" in name]
        base_params = [p for name, p in model.named_parameters() if p.requires_grad and "ch_cross" not in name]
        groups = [{"params": base_params, "lr": float(args.lr)}]
        if attn_params and attn_lr > 0.0:
            groups.append({"params": attn_params, "lr": attn_lr})
        optimizer = torch.optim.AdamW(
            groups, betas=(0.9, 0.999), weight_decay=weight_decay
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=8, min_lr=1e-6
        )
        print(
            f"可训练参数(stage={baseline_stage}): "
            f"{sum(p.numel() for p in trainable) / 1e6:.4f}M  "
            f"attn={sum(p.numel() for p in attn_params) / 1e6:.4f}M  "
            f"attn_lr={(attn_lr if attn_params and attn_lr > 0.0 else float(args.lr)):.2e}  "
            f"cross_attn={'ON' if use_cross_attn else 'OFF'}  "
            f"mask_only={bool(args.calib_finetune_mask_only)} "
            f"change_only={bool(args.calib_finetune_change_only)}"
        )
        _apply_calib_stage(loss_cfg, args, baseline_stage, optimizer=optimizer)
    if is_calib_product:
        heads_only = bool(getattr(args, "product_heads_only", False))
        _set_product_trainable(model, heads_only=heads_only)
        trainable = [p for p in model.parameters() if p.requires_grad]
        if not trainable:
            raise SystemExit("no trainable parameters after calib_product freeze")
        optimizer = torch.optim.AdamW(
            trainable, lr=args.lr, betas=(0.9, 0.999), weight_decay=weight_decay
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=8, min_lr=1e-6
        )
        print(
            f"可训练参数(calib_product freeze cal/encoder"
            f"{', heads-only' if heads_only else ''}): "
            f"{sum(p.numel() for p in trainable) / 1e6:.4f}M"
        )
    loss_cfg["w_explicit"] = explicit_anchor_lambda(
        1, args.epochs, w_explicit0, w_explicit1, explicit_warmup
    )
    baseline_va = validate(model, val_loader, device, loss_cfg, teacher=teacher)
    best_score = _val_score(baseline_va)
    torch.save(
        {
            "epoch": 0,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": baseline_va["loss"],
            "val_mse": baseline_va["mse"],
            "val_l1": baseline_va["l1"],
            "ckpt_metric": ckpt_metric,
            "ckpt_score": best_score,
            "train_loss": float("nan"),
            "meta": meta,
        },
        best_path,
    )
    history.append(
        {
            "epoch": 0,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": float("nan"),
            "val_loss": baseline_va["loss"],
            "train_mse": float("nan"),
            "val_mse": baseline_va["mse"],
            "train_l1": float("nan"),
            "val_l1": baseline_va["l1"],
            "train_alpha_mean": None,
            "val_alpha_mean": baseline_va.get("alpha_mean"),
            "train_corr_ratio": None,
            "val_corr_ratio": baseline_va.get("corr_ratio"),
            "stage": baseline_stage,
            "w_delta": loss_cfg.get("w_delta", 1.0),
            "w_model_recon": loss_cfg.get("w_model_recon", 0.0),
            "w_distill": loss_cfg.get("w_distill", 0.0),
            "val_mse_weak": baseline_va.get("mse_weak"),
            "val_mse_band": baseline_va.get("mse_band"),
            "val_mse_strong": baseline_va.get("mse_strong"),
        }
    )
    hold_global = bool(args.band_attn_only)
    global_cap = float(baseline_va["mse"])
    print(
        f"Init baseline  val loss/mse/l1 {baseline_va['loss']:.6f}/{baseline_va['mse']:.6f}/{baseline_va['l1']:.6f}  "
        f"mse_weak={float(baseline_va.get('mse_weak', float('nan'))):.6f}  "
        f"mse_band={float(baseline_va.get('mse_band', float('nan'))):.6f}  "
        f"mse_strong={float(baseline_va.get('mse_strong', float('nan'))):.6f}  "
        f"score({ckpt_metric})={best_score:.6f}  stage={baseline_stage}"
    )

    for epoch in range(1, args.epochs + 1):
        stage = _calib_stage_for_epoch(args, epoch) if is_calib_change else "joint"
        if is_calib_change:
            _set_calib_trainable(model, stage, args=args)
            _apply_calib_stage(loss_cfg, args, stage, optimizer=optimizer)
        lam_ex = explicit_anchor_lambda(
            epoch, args.epochs, w_explicit0, w_explicit1, explicit_warmup
        )
        loss_cfg["w_explicit"] = lam_ex
        tr = train_epoch(model, train_loader, optimizer, device, loss_cfg, teacher=teacher)
        va = validate(model, val_loader, device, loss_cfg, teacher=teacher)
        score = _val_score(va)
        eligible_for_best = not (is_calib_change and stage == "calib_pretrain")
        global_held = (not hold_global) or (float(va["mse"]) <= global_cap + 1e-8)
        if eligible_for_best:
            scheduler.step(float(va["mse"]) if hold_global else score)
        lr = optimizer.param_groups[0]["lr"]
        gate_s = ""
        if _is_gated_timc(model) and getattr(model, "domain_transfer", False):
            gate_s = f"  phi_gate={float(model.phi_gate()):.3f}"
            if "alpha_mean" in va:
                gate_s += f"  alpha={va['alpha_mean']:.3f}"
            if "corr_ratio" in va:
                gate_s += f"  corr/psi={va['corr_ratio']:.3f}"
        if lam_ex > 0:
            gate_s += f"  λ_exp={lam_ex:.3f}"
        if is_calib_change:
            gate_s += (
                f"  stage={stage}  w_delta={loss_cfg.get('w_delta', 1.0):.2f}  "
                f"w_model={loss_cfg.get('w_model_recon', 0.0):.2f}  "
                f"w_distill={loss_cfg.get('w_distill', 0.0):.2f}"
            )
            if va.get("support_mean") is not None:
                gate_s += f"  s_mean={float(va['support_mean']):.3f}"
        if is_calib_product:
            if va.get("support_mean") is not None:
                gate_s += f"  s_mean={float(va['support_mean']):.3f}"
            if va.get("amp_mean") is not None:
                gate_s += f"  amp={float(va['amp_mean']):.3f}"
            if va.get("unc_mean") is not None:
                gate_s += f"  sigma={float(va['unc_mean']):.4f}"
        exchange_alpha = [
            f"{name.split('.')[0]}={float(param.detach()):.4f}"
            for name, param in model.named_parameters()
            if name.endswith(".alpha") and ".ch_ex" in f".{name}"
        ]
        if exchange_alpha:
            gate_s += "  " + " ".join(exchange_alpha)
        history.append(
            {
                "epoch": epoch,
                "lr": lr,
                "train_loss": tr["loss"],
                "val_loss": va["loss"],
                "train_mse": tr["mse"],
                "val_mse": va["mse"],
                "train_l1": tr["l1"],
                "val_l1": va["l1"],
                "val_mse_weak": va.get("mse_weak"),
                "val_mse_band": va.get("mse_band"),
                "val_mse_strong": va.get("mse_strong"),
                "train_alpha_mean": tr.get("alpha_mean"),
                "val_alpha_mean": va.get("alpha_mean"),
                "train_corr_ratio": tr.get("corr_ratio"),
                "val_corr_ratio": va.get("corr_ratio"),
                "stage": stage,
                "w_delta": loss_cfg.get("w_delta", 1.0),
                "w_model_recon": loss_cfg.get("w_model_recon", 0.0),
                "w_distill": loss_cfg.get("w_distill", 0.0),
            }
        )
        print(
            f"Epoch {epoch:03d}  "
            f"train loss/mse/l1 {tr['loss']:.6f}/{tr['mse']:.6f}/{tr['l1']:.6f}  "
            f"val loss/mse/l1 {va['loss']:.6f}/{va['mse']:.6f}/{va['l1']:.6f}  "
            f"mse_weak={float(va.get('mse_weak', float('nan'))):.6f}  "
            f"mse_band={float(va.get('mse_band', float('nan'))):.6f}  "
            f"mse_strong={float(va.get('mse_strong', float('nan'))):.6f}  "
            f"ssim_l {va['ssim_loss']:.4f}  "
            f"score({ckpt_metric})={score:.6f}  "
            f"lr {lr:.2e}{gate_s}"
        )
        strong_abort = float(args.strong_abort)
        strong0 = float(baseline_va.get("mse_strong", float("nan")))
        strong_now = float(va.get("mse_strong", float("nan")))
        if strong_abort > 0.0 and strong0 == strong0 and strong0 > 0.0 and strong_now > strong_abort * strong0:
            print(
                f"强区中止: mse_strong {strong_now:.6f} > {strong_abort:.2f}x epoch0 {strong0:.6f}"
            )
            break
        if hold_global and not global_held:
            print(
                f"  -> 整体未保住: val_mse {float(va['mse']):.6f} > epoch0 {global_cap:.6f}"
            )
        if normalize and mean_t is not None and std_t is not None and float(std_t) > 0:
            # 训练中 mse 在标准化空间；换算到物理尺度便于与 eval_all_methods 对照
            phys = float(va["mse"]) * (float(std_t) ** 2)
            print(f"         val_mse_physical≈{phys:.6f}  (std_t={float(std_t):.4f})")
        if eligible_for_best and global_held and score < best_score - 1e-8:
            best_score = score
            epochs_no_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": va["loss"],
                    "val_mse": va["mse"],
                    "val_l1": va["l1"],
                    "ckpt_metric": ckpt_metric,
                    "ckpt_score": score,
                    "train_loss": tr["loss"],
                    "meta": meta,
                },
                best_path,
            )
            print(f"  -> 保存最佳 {best_path}  ({ckpt_metric}={score:.6f})")
        elif eligible_for_best:
            epochs_no_improve += 1
            if early_stop_patience > 0 and epochs_no_improve >= early_stop_patience:
                print(
                    f"早停: {early_stop_patience} epoch 内验证 {ckpt_metric} 无提升 "
                    f"(best={best_score:.6f} @ 已保存 best.pt)"
                )
                break

    final_path = os.path.join(args.save_dir, "timelapse_unet_last.pt")
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "meta": meta,
        },
        final_path,
    )
    save_training_history(args.save_dir, history)
    plot_training_history(args.save_dir, history)
    print(f"完成。最佳验证 {ckpt_metric}={best_score:.6f}，元数据已写入 checkpoint['meta']。")
    if normalize and mean_t is not None and std_t is not None and float(std_t) > 0 and ckpt_metric == "mse":
        print(f"换算物理尺度 val_mse≈{best_score * (float(std_t) ** 2):.6f}（与 eval_all_methods 同量纲）")


if __name__ == "__main__":
    main()
