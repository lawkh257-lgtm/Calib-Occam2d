"""Identity / swap time-order tests for calib_change and calib_product."""
from __future__ import annotations

import os
import sys
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from timelapse_net import build_timelapse_model


class TimeOrderTests(unittest.TestCase):
    def _check_identity_swap(self, model, x):
        model.eval()
        with torch.no_grad():
            y = model(x)
            y_swap = model(torch.flip(x, dims=[1]))
            same = torch.cat([x[:, :1], x[:, :1]], dim=1)
            y_id = model(same)
        self.assertLess(float((y + y_swap).abs().mean()), 1e-6)
        self.assertLess(float(y_id.abs().mean()), 1e-6)

    def test_cross_time_attention_preserves_time_order_and_warm_start(self):
        torch.manual_seed(0)
        plain = build_timelapse_model(
            "calib_change", in_ch=2, out_ch=1, base=8, calib_gate_mode="off",
            use_cross_attn=False, internal_hw=(32, 64),
        )
        torch.manual_seed(0)
        attended = build_timelapse_model(
            "calib_change", in_ch=2, out_ch=1, base=8, calib_gate_mode="off",
            use_cross_attn=True, internal_hw=(32, 64),
        )
        x = torch.randn(1, 2, 16, 32)
        plain.eval()
        attended.eval()
        with torch.no_grad():
            gap = (plain(x) - attended(x)).abs().max()
        self.assertLess(float(gap), 1e-5)
        self._check_identity_swap(attended, x)
        self.assertTrue(any(name.startswith("ch_cross") for name, _ in attended.named_parameters()))

    def test_change_exchange_warm_start_time_order_and_calibrator(self):
        torch.manual_seed(0)
        plain = build_timelapse_model(
            "calib_change", in_ch=2, out_ch=1, base=8, calib_gate_mode="off",
            use_change_exchange=False, internal_hw=(32, 64),
        )
        torch.manual_seed(0)
        exchanged = build_timelapse_model(
            "calib_change", in_ch=2, out_ch=1, base=8, calib_gate_mode="off",
            use_change_exchange=True, internal_hw=(32, 64),
        )
        x = torch.randn(1, 2, 16, 32)
        plain.eval()
        exchanged.eval()
        with torch.no_grad():
            gap = (plain(x) - exchanged(x)).abs().max()
        self.assertLess(float(gap), 1e-5)
        self.assertTrue(all(abs(float(p)) < 1e-8 for n, p in exchanged.named_parameters() if n.endswith(".alpha")))
        with torch.no_grad():
            exchanged.ch_ex4.alpha.fill_(0.8)
            exchanged.ch_ex3.alpha.fill_(-0.4)
            exchanged.ch_out.weight.normal_()
            _, aux_plain = plain(x, return_aux=True)
            _, aux_ex = exchanged(x, return_aux=True)
        self.assertLess(float((aux_plain["m1_pred"] - aux_ex["m1_pred"]).abs().max()), 1e-5)
        self.assertLess(float((aux_plain["m2_pred"] - aux_ex["m2_pred"]).abs().max()), 1e-5)
        self._check_identity_swap(exchanged, x)
        with self.assertRaises(ValueError):
            build_timelapse_model(
                "calib_change", in_ch=2, out_ch=1, base=8, calib_gate_mode="off",
                use_cross_attn=True, use_change_exchange=True, internal_hw=(32, 64),
            )

    def test_channel_exchange_detaches_copied_channels(self):
        from timelapse_net import ChannelSkipExchange

        layer = ChannelSkipExchange()
        with torch.no_grad():
            layer.alpha.fill_(1.0)
        left = torch.randn(1, 4, 2, 2, requires_grad=True)
        right = torch.randn(1, 4, 2, 2, requires_grad=True)
        layer(left, right).sum().backward()
        self.assertLess(float(left.grad[:, 0::2].abs().max()), 1e-8)
        self.assertGreater(float(left.grad[:, 1::2].abs().max()), 0.0)
        self.assertLess(float(right.grad[:, 0::2].abs().max()), 1e-8)
        self.assertGreater(float(right.grad[:, 1::2].abs().max()), 0.0)

    def test_fixed_exchange_starts_fully_on(self):
        torch.manual_seed(0)
        model = build_timelapse_model(
            "calib_change", in_ch=2, out_ch=1, base=8, calib_gate_mode="off",
            use_change_exchange=True, change_exchange_fixed=True, internal_hw=(32, 64),
        )
        self.assertEqual(float(model.ch_ex4.alpha), 1.0)
        self.assertEqual(float(model.ch_ex3.alpha), 1.0)
        self.assertFalse(model.ch_ex4.alpha.requires_grad)
        self.assertFalse(model.ch_ex3.alpha.requires_grad)
        x = torch.randn(1, 2, 16, 32)
        self._check_identity_swap(model, x)

    def test_calib_change_off(self):
        torch.manual_seed(0)
        model = build_timelapse_model("calib_change", in_ch=2, out_ch=1, base=8, calib_gate_mode="off")
        x = torch.randn(2, 2, 31, 64)
        self._check_identity_swap(model, x)

    def test_calib_change_blend(self):
        torch.manual_seed(1)
        model = build_timelapse_model(
            "calib_change", in_ch=2, out_ch=1, base=8, calib_gate_mode="blend", calib_gate_bias=2.0
        )
        x = torch.randn(2, 2, 31, 64)
        self._check_identity_swap(model, x)

if __name__ == "__main__":
    unittest.main()
