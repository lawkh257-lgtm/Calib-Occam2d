"""Calib network for paired Occam2D inversion fields.

Final model: CalibratedAntisymmetricChangeNet.
    delta = (m2 - m1) + 0.5 * [R(t1,t2) - R(t2,t1)]
Other historical networks are not included in this repository.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


def resize_to_internal_resolution(x: torch.Tensor, internal_hw: Tuple[int, int]) -> torch.Tensor:
    """输入适配：任意 H×W → 固定内部 H_in×W_in（双线性）。"""
    h, w = int(internal_hw[0]), int(internal_hw[1])
    return F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)


def resize_to_original_resolution(y: torch.Tensor, orig_hw: Tuple[int, int]) -> torch.Tensor:
    """输出适配：内部尺度 → 与输入一致的 H×W（双线性）。"""
    oh, ow = int(orig_hw[0]), int(orig_hw[1])
    return F.interpolate(y, size=(oh, ow), mode="bilinear", align_corners=False)


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


def _gn_groups(channels: int, max_groups: int = 8) -> int:
    c = int(channels)
    g = min(int(max_groups), c)
    while g > 1 and c % g != 0:
        g -= 1
    return max(g, 1)


class GroupDoubleConv(nn.Module):
    """Small-batch friendly DoubleConv variant used by new experimental heads."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        g = _gn_groups(out_ch)
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(g, out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(g, out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class CrossTimeAttention(nn.Module):
    """瓶颈跨时注意力：fused = concat(f1,f2) + residual（末层零初始化，初期≈纯 concat）。"""

    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        c = int(channels)
        heads = max(1, int(num_heads))
        while c % heads != 0 and heads > 1:
            heads //= 2
        self.channels = c
        self.norm1 = nn.GroupNorm(min(8, c), c)
        self.norm2 = nn.GroupNorm(min(8, c), c)
        self.attn = nn.MultiheadAttention(c, heads, batch_first=True)
        self.proj = nn.Conv2d(2 * c, 2 * c, 1, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def _attend(self, q_map: torch.Tensor, kv_map: torch.Tensor) -> torch.Tensor:
        b, c, h, w = q_map.shape
        q = q_map.flatten(2).transpose(1, 2)
        kv = kv_map.flatten(2).transpose(1, 2)
        out, _ = self.attn(q, kv, kv, need_weights=False)
        return out.transpose(1, 2).reshape(b, c, h, w)

    def forward(self, f1: torch.Tensor, f2: torch.Tensor) -> torch.Tensor:
        cat = torch.cat([f1, f2], dim=1)
        a1 = self.norm1(f1)
        a2 = self.norm2(f2)
        o1 = self._attend(a1, a2)
        o2 = self._attend(a2, a1)
        return cat + self.proj(torch.cat([o1, o2], dim=1))


def normalize_calib_gate_mode(mode: str) -> str:
    raw = str(mode or "off").lower().strip()
    if raw in ("output", "on", "true", "1"):
        return "full"
    if raw in ("none", "", "false", "0", "off"):
        return "off"
    if raw in ("blend", "occam", "occam_blend", "hybrid"):
        return "blend"
    if raw in ("residual", "full"):
        return raw
    raise ValueError(f"unknown calib gate mode: {mode}")


def infer_calib_gate_mode(
    meta: Optional[Dict[str, Any]] = None,
    state_dict: Optional[Dict[str, Any]] = None,
) -> str:
    """Resolve calib support-gate mode from checkpoint meta and/or weights."""
    raw = normalize_calib_gate_mode((meta or {}).get("calib_gate_mode") or "off")
    has_head = state_dict is not None and any(
        str(k).startswith("ch_mask_head") for k in state_dict
    )
    if raw in ("residual", "full", "blend"):
        return raw
    return "full" if has_head else "off"


class ChannelSkipExchange(nn.Module):
    """Fixed every-other-channel swap of a change-decoder skip.

    Output is concat(left, right) plus a residual toward the exchanged pair.
    The scale starts at 0, so a warm-started Calib is unchanged at step 0.
    Channels copied from the other time are detached, as in ChangerEx.
    """

    def __init__(self, stride: int = 2, alpha: float = 0.0, freeze: bool = False):
        super().__init__()
        self.stride = max(2, int(stride))
        self.alpha = nn.Parameter(torch.tensor(float(alpha)))
        if freeze:
            self.alpha.requires_grad_(False)

    def forward(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        if left.shape != right.shape:
            raise ValueError(f"exchange pair shapes differ: {tuple(left.shape)} vs {tuple(right.shape)}")
        channels = int(left.shape[1])
        exchange = (torch.arange(channels, device=left.device) % self.stride) == 0
        mask = exchange.view(1, -1, 1, 1)
        swapped_left = torch.where(mask, right.detach(), left)
        swapped_right = torch.where(mask, left.detach(), right)
        paired = torch.cat([left, right], dim=1)
        swapped = torch.cat([swapped_left, swapped_right], dim=1)
        return paired + self.alpha * (swapped - paired)


class CalibratedAntisymmetricChangeNet(nn.Module):
    """
    Shared inversion calibrator + antisymmetric change head.

    The network predicts per-epoch calibrated model fields with one shared U-Net
    decoder, then predicts change as:
        delta = (m2_hat - m1_hat) + 0.5 * (R(t1,t2) - R(t2,t1))
    Therefore f(t,t)=0 exactly and swapping the two epochs flips the sign.

    Optional swap-invariant support gate (ch_mask_head):
        residual: y = (m2-m1) + s * residual
        full:     y = s * [(m2-m1) + residual]
        blend:    y = (1-s) * (x2-x1) + s * [(m2-m1) + residual]
    s(t1,t2)=s(t2,t1). Identity remains 0 because both increments vanish.
    """

    supports_aux = True

    def __init__(
        self,
        out_ch: int = 1,
        base: int = 24,
        internal_hw: Tuple[int, int] = (64, 128),
        residual: bool = False,
        domain_transfer: bool = True,
        use_cross_attn: bool = False,
        attn_heads: int = 4,
        phi_gate_init: float = -2.2,
        gate_mode: str = "off",
        gate_bias: float = 5.0,
        use_change_exchange: bool = False,
        change_exchange_fixed: bool = False,
    ):
        super().__init__()
        del out_ch, residual, domain_transfer, phi_gate_init
        self.gate_mode = normalize_calib_gate_mode(gate_mode)
        self.use_cross_attn = bool(use_cross_attn)
        self.use_change_exchange = bool(use_change_exchange)
        self.change_exchange_fixed = bool(change_exchange_fixed)
        if self.use_cross_attn and self.use_change_exchange:
            raise ValueError("change exchange and cross attention are separate trials")
        self.internal_h, self.internal_w = internal_hw
        b = int(base)

        self.down1 = GroupDoubleConv(1, b)
        self.pool1 = nn.MaxPool2d(2)
        self.down2 = GroupDoubleConv(b, b * 2)
        self.pool2 = nn.MaxPool2d(2)
        self.down3 = GroupDoubleConv(b * 2, b * 4)
        self.pool3 = nn.MaxPool2d(2)
        self.down4 = GroupDoubleConv(b * 4, b * 8)
        self.pool4 = nn.MaxPool2d(2)
        self.mid = GroupDoubleConv(b * 8, b * 16)

        self.cal_up4 = nn.ConvTranspose2d(b * 16, b * 8, 2, stride=2)
        self.cal_conv4 = GroupDoubleConv(b * 16, b * 8)
        self.cal_up3 = nn.ConvTranspose2d(b * 8, b * 4, 2, stride=2)
        self.cal_conv3 = GroupDoubleConv(b * 8, b * 4)
        self.cal_up2 = nn.ConvTranspose2d(b * 4, b * 2, 2, stride=2)
        self.cal_conv2 = GroupDoubleConv(b * 4, b * 2)
        self.cal_up1 = nn.ConvTranspose2d(b * 2, b, 2, stride=2)
        self.cal_conv1 = GroupDoubleConv(b * 2, b)
        self.cal_out = nn.Conv2d(b, 1, 1)

        self.ch_up4 = nn.ConvTranspose2d(b * 32, b * 8, 2, stride=2)
        self.ch_conv4 = GroupDoubleConv(b * 8 + b * 16, b * 8)
        self.ch_up3 = nn.ConvTranspose2d(b * 8, b * 4, 2, stride=2)
        self.ch_conv3 = GroupDoubleConv(b * 4 + b * 8, b * 4)
        self.ch_up2 = nn.ConvTranspose2d(b * 4, b * 2, 2, stride=2)
        self.ch_conv2 = GroupDoubleConv(b * 2 + b * 4, b * 2)
        self.ch_up1 = nn.ConvTranspose2d(b * 2, b, 2, stride=2)
        self.ch_conv1 = GroupDoubleConv(b + b * 2, b)
        self.ch_out = nn.Conv2d(b, 1, 1, bias=False)
        nn.init.zeros_(self.ch_out.weight)
        # Created last so a seeded backbone matches the no-attention network.
        # Zero-initialized projections make these skips equal to concat at step 0.
        if self.use_cross_attn:
            heads = int(attn_heads)
            self.ch_cross4 = CrossTimeAttention(b * 8, num_heads=heads)
            self.ch_cross3 = CrossTimeAttention(b * 4, num_heads=heads)
            self.ch_cross2 = CrossTimeAttention(b * 2, num_heads=heads)
        if self.gate_mode != "off":
            self.ch_mask_head = nn.Conv2d(b, 1, 1, bias=True)
            nn.init.zeros_(self.ch_mask_head.weight)
            nn.init.constant_(self.ch_mask_head.bias, float(gate_bias))
        # After the backbone so a seeded init still matches the plain Calib.
        if self.use_change_exchange:
            scale = 1.0 if self.change_exchange_fixed else 0.0
            self.ch_ex4 = ChannelSkipExchange(alpha=scale, freeze=self.change_exchange_fixed)
            self.ch_ex3 = ChannelSkipExchange(alpha=scale, freeze=self.change_exchange_fixed)

    @property
    def internal_resolution(self) -> Tuple[int, int]:
        return (self.internal_h, self.internal_w)

    def _encode(self, x: torch.Tensor):
        d1 = self.down1(x)
        d2 = self.down2(self.pool1(d1))
        d3 = self.down3(self.pool2(d2))
        d4 = self.down4(self.pool3(d3))
        m = self.mid(self.pool4(d4))
        return d1, d2, d3, d4, m

    def _decode_calibrated(self, feats) -> torch.Tensor:
        d1, d2, d3, d4, m = feats
        u4 = self.cal_up4(m)
        u4 = self.cal_conv4(torch.cat([u4, d4], dim=1))
        u3 = self.cal_up3(u4)
        u3 = self.cal_conv3(torch.cat([u3, d3], dim=1))
        u2 = self.cal_up2(u3)
        u2 = self.cal_conv2(torch.cat([u2, d2], dim=1))
        u1 = self.cal_up1(u2)
        u1 = self.cal_conv1(torch.cat([u1, d1], dim=1))
        return self.cal_out(u1)

    def _skip_pair(self, module: Optional[nn.Module], left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        if module is None:
            return torch.cat([left, right], dim=1)
        return module(left, right)

    def _change_skip(self, cross: Optional[nn.Module], exchange: Optional[nn.Module], left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        if exchange is not None:
            return exchange(left, right)
        return self._skip_pair(cross, left, right)

    def _decode_change_feat(self, fa, fb) -> torch.Tensor:
        d1a, d2a, d3a, d4a, ma = fa
        d1b, d2b, d3b, d4b, mb = fb
        u4 = self.ch_up4(torch.cat([ma, mb], dim=1))
        u4 = self.ch_conv4(torch.cat([u4, self._change_skip(getattr(self, "ch_cross4", None), getattr(self, "ch_ex4", None), d4a, d4b)], dim=1))
        u3 = self.ch_up3(u4)
        u3 = self.ch_conv3(torch.cat([u3, self._change_skip(getattr(self, "ch_cross3", None), getattr(self, "ch_ex3", None), d3a, d3b)], dim=1))
        u2 = self.ch_up2(u3)
        u2 = self.ch_conv2(torch.cat([u2, self._skip_pair(getattr(self, "ch_cross2", None), d2a, d2b)], dim=1))
        u1 = self.ch_up1(u2)
        return self.ch_conv1(torch.cat([u1, d1a, d1b], dim=1))

    def _decode_change(self, fa, fb) -> torch.Tensor:
        return self.ch_out(self._decode_change_feat(fa, fb))

    def forward(
        self, x: torch.Tensor, return_aux: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
        if x.shape[1] != 2:
            raise ValueError(f"CalibratedAntisymmetricChangeNet needs [B,2,H,W], got {tuple(x.shape)}")
        orig_hw = (x.shape[-2], x.shape[-1])
        internal = self.internal_resolution
        x1 = resize_to_internal_resolution(x[:, 0:1], internal)
        x2 = resize_to_internal_resolution(x[:, 1:2], internal)

        f1 = self._encode(x1)
        f2 = self._encode(x2)
        m1_int = self._decode_calibrated(f1)
        m2_int = self._decode_calibrated(f2)
        base_int = m2_int - m1_int
        feat_ab = self._decode_change_feat(f1, f2)
        feat_ba = self._decode_change_feat(f2, f1)
        residual_int = 0.5 * (self.ch_out(feat_ab) - self.ch_out(feat_ba))
        ungated_int = base_int + residual_int
        logits_int = None
        support_int = None
        if self.gate_mode != "off":
            logits_int = self.ch_mask_head(0.5 * (feat_ab + feat_ba))
            support_int = torch.sigmoid(logits_int)
            if self.gate_mode == "residual":
                y_int = base_int + support_int * residual_int
            elif self.gate_mode == "blend":
                y_int = ungated_int
            else:
                y_int = support_int * ungated_int
        else:
            y_int = ungated_int
        y = resize_to_original_resolution(y_int, orig_hw)
        if self.gate_mode == "blend" and support_int is not None:
            support = resize_to_original_resolution(support_int, orig_hw)
            delta_occam = x[:, 1:2] - x[:, 0:1]
            y_calib = y
            y = (1.0 - support) * delta_occam + support * y_calib

        if return_aux:
            aux = {
                "m1_pred": resize_to_original_resolution(m1_int, orig_hw),
                "m2_pred": resize_to_original_resolution(m2_int, orig_hw),
                "delta_base": resize_to_original_resolution(base_int, orig_hw),
                "change_residual": resize_to_original_resolution(residual_int, orig_hw),
                "f1_mid": f1[-1],
                "f2_mid": f2[-1],
                "internal_hw": internal,
            }
            if logits_int is not None and support_int is not None:
                aux["change_logits"] = resize_to_original_resolution(logits_int, orig_hw)
                aux["change_probability"] = resize_to_original_resolution(support_int, orig_hw)
            if self.gate_mode == "blend":
                aux["delta_occam"] = x[:, 1:2] - x[:, 0:1]
            return y, aux
        return y


def build_timelapse_model(
    architecture: str,
    *,
    in_ch: int = 2,
    out_ch: int = 1,
    base: int = 32,
    residual: bool = False,
    domain_transfer: bool = True,
    use_cross_attn: Optional[bool] = None,
    attn_heads: int = 4,
    internal_hw: Tuple[int, int] = (64, 128),
    phi_gate_init: float = -6.0,
    calib_gate_mode: str = "off",
    calib_gate_bias: float = 5.0,
    leak_head_base: int = 16,
    use_change_exchange: bool = False,
    change_exchange_fixed: bool = False,
) -> nn.Module:
    """Build the Calib network. Other architectures are not in this repository."""
    del in_ch, leak_head_base
    arch = (architecture or "calib_change").lower().strip()
    if arch not in ("calib_change", "calibrated_change", "accn", "antisym_calib"):
        raise ValueError(
            "this repository only includes CalibratedAntisymmetricChangeNet, "
            f"not architecture {architecture!r}"
        )
    return CalibratedAntisymmetricChangeNet(
        out_ch=out_ch,
        base=base,
        internal_hw=internal_hw,
        residual=residual,
        domain_transfer=domain_transfer,
        use_cross_attn=False if use_cross_attn is None else bool(use_cross_attn),
        attn_heads=attn_heads,
        phi_gate_init=phi_gate_init,
        gate_mode=calib_gate_mode,
        gate_bias=calib_gate_bias,
        use_change_exchange=bool(use_change_exchange),
        change_exchange_fixed=bool(change_exchange_fixed),
    )
