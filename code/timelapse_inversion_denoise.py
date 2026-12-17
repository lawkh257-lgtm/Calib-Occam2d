"""
反演域 log10ρ 场的轻量噪声注入与去噪（数据集生成 / 训练 / 推理共用）。

默认参数经合成场测试标定：
- 噪声 std=0.010：显式差分 MSE 约 2e-4，相对典型 Δlog10ρ≈0.08–0.18 足够小；
- 去噪 sigma=0.5：在相同噪声下可将差分 MSE 降到约 1.2e-4，且对无噪干净对的偏差约 4e-5。
"""

from __future__ import annotations

from typing import List, Sequence, Union

import numpy as np

LOG10_RHO_MIN = 1.0
LOG10_RHO_MAX = 4.0

# 推荐默认（log10ρ 域）
DEFAULT_INVERSION_NOISE_STD = 0.010
MAX_INVERSION_NOISE_STD = 0.012
DEFAULT_DENOISE_METHOD = "gaussian"
DEFAULT_DENOISE_SIGMA = 0.5
MAX_DENOISE_SIGMA = 0.6

# 典型 time-lapse 弱信号量级（与 autotimelaspe3 扰动一致）
TYPICAL_MIN_DELTA_LOG10 = 0.08
TYPICAL_MAX_DELTA_LOG10 = 0.18

ArrayLike = Union[np.ndarray, np.lib.npyio.NpzFile]


def validate_noise_denoise_settings(
    noise_std: float,
    denoise_sigma: float,
    *,
    clamp: bool = False,
) -> tuple[float, float, list[str]]:
    """
    检查噪声/去噪是否匹配弱 change-learning 任务。
    clamp=True 时将超出推荐范围的值截断到上限。
    """
    messages: list[str] = []
    noise_std = max(0.0, float(noise_std))
    denoise_sigma = max(0.0, float(denoise_sigma))

    if noise_std > MAX_INVERSION_NOISE_STD:
        msg = (
            f"反演噪声 std={noise_std:.4f} 偏大（推荐 ≤{MAX_INVERSION_NOISE_STD}，"
            f"典型 Δlog10ρ∈[{TYPICAL_MIN_DELTA_LOG10},{TYPICAL_MAX_DELTA_LOG10}]）"
        )
        messages.append(msg)
        if clamp:
            noise_std = MAX_INVERSION_NOISE_STD

    diff_noise_std = noise_std * np.sqrt(2.0)
    if noise_std > 0 and diff_noise_std > 0.35 * TYPICAL_MIN_DELTA_LOG10:
        messages.append(
            f"差分域等效噪声 std≈{diff_noise_std:.4f}，接近最小变化量 {TYPICAL_MIN_DELTA_LOG10} 的 35% 以上"
        )

    if denoise_sigma > MAX_DENOISE_SIGMA:
        msg = (
            f"去噪 sigma={denoise_sigma:.2f} 偏大（推荐 ≤{MAX_DENOISE_SIGMA}，"
            "过强平滑会削弱异常边界、影响 change map 学习）"
        )
        messages.append(msg)
        if clamp:
            denoise_sigma = MAX_DENOISE_SIGMA

    return noise_std, denoise_sigma, messages


def add_inversion_noise(
    field: np.ndarray,
    std: float = DEFAULT_INVERSION_NOISE_STD,
    seed: int | None = None,
) -> np.ndarray:
    """在 log10ρ 反演场上叠加零均值高斯噪声（模拟反演/观测残差）。"""
    std = float(std)
    if std <= 0:
        return np.asarray(field, dtype=np.float32)
    arr = np.asarray(field, dtype=np.float32)
    rng = np.random.default_rng(seed)
    noisy = arr + rng.normal(0.0, std, size=arr.shape).astype(np.float32)
    return np.clip(noisy, LOG10_RHO_MIN, LOG10_RHO_MAX)


def denoise_inversion_field(
    field: np.ndarray,
    method: str = DEFAULT_DENOISE_METHOD,
    sigma: float = DEFAULT_DENOISE_SIGMA,
) -> np.ndarray:
    """对单通道 log10ρ 场做轻量去噪（默认弱高斯平滑，尽量保留 change 结构）。"""
    method = (method or "none").lower()
    if method in ("none", "off", "false", "0"):
        return np.asarray(field, dtype=np.float32)
    arr = np.asarray(field, dtype=np.float32)
    sigma = float(sigma)
    if method == "gaussian":
        from scipy.ndimage import gaussian_filter

        return gaussian_filter(arr, sigma=sigma, mode="nearest").astype(np.float32)
    if method == "median":
        from scipy.ndimage import median_filter

        k = int(max(3, round(sigma * 2 + 1)))
        if k % 2 == 0:
            k += 1
        return median_filter(arr, size=k, mode="nearest").astype(np.float32)
    raise ValueError(f"未知去噪方法: {method!r}（可选 gaussian / median / none）")


def prepare_input_channels(
    source: ArrayLike,
    input_keys: Sequence[str],
    *,
    denoise: bool = False,
    denoise_method: str = DEFAULT_DENOISE_METHOD,
    denoise_sigma: float = DEFAULT_DENOISE_SIGMA,
) -> np.ndarray:
    """从 npz 读取 input_keys 并可选去噪，返回 [C, H, W]。"""
    chans: List[np.ndarray] = []
    for k in input_keys:
        arr = np.asarray(source[k], dtype=np.float32)
        if denoise:
            arr = denoise_inversion_field(arr, method=denoise_method, sigma=denoise_sigma)
        chans.append(arr)
    return np.stack(chans, axis=0)


def default_denoise_from_ckpt(meta: dict | None) -> tuple[bool, str, float]:
    """旧 checkpoint 无去噪字段时的默认值。"""
    meta = meta or {}
    enabled = bool(meta.get("denoise_inputs", True))
    method = str(meta.get("denoise_method", DEFAULT_DENOISE_METHOD))
    sigma = float(meta.get("denoise_sigma", DEFAULT_DENOISE_SIGMA))
    return enabled, method, sigma
