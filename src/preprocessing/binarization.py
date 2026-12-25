from typing import Literal

import numpy as np

from .histogram import compute_histogram
from .image_ops import box_sum_2d, gaussian_blur, to_grayscale

BinarizationMethod = Literal[
    "otsu",
    "bradley_roth",
    "sauvola",
    "adaptive_gaussian",
    "adaptive_mean",
]


def _ensure_odd_size(size):
    if size % 2 == 0:
        size += 1
    if size < 3:
        size = 3
    return size


def otsu_threshold(gray, invert=True):
    gray_u8 = to_grayscale(gray)
    _, pdf, _ = compute_histogram(gray_u8)

    total_mean = 0.0
    for level in range(256):
        total_mean += level * float(pdf[level])

    weight_bg = 0.0
    sum_bg = 0.0
    variances = np.zeros(256, dtype=np.float64)

    for level in range(256):
        prob = float(pdf[level])
        weight_bg += prob
        sum_bg += level * prob
        weight_fg = 1.0 - weight_bg

        if weight_bg > 1e-12 and weight_fg > 1e-12:
            mean_bg = sum_bg / weight_bg
            mean_fg = (total_mean - sum_bg) / weight_fg
            diff = mean_bg - mean_fg
            variances[level] = weight_bg * weight_fg * diff * diff

    max_var = float(np.max(variances))
    best_levels = []
    for level in range(256):
        if variances[level] >= max_var - 1e-12:
            best_levels.append(level)

    if len(best_levels) > 0:
        threshold = int(round(sum(best_levels) / len(best_levels)))
    else:
        threshold = 127

    binary = np.zeros(gray_u8.shape, dtype=np.uint8)
    if invert:
        binary[gray_u8 <= threshold] = 255
    else:
        binary[gray_u8 > threshold] = 255

    return threshold, binary


def bradley_roth_threshold(gray, window_size=19, t_percent=12.0, invert=True):
    gray_u8 = to_grayscale(gray)
    window_size = _ensure_odd_size(window_size)

    area = float(window_size * window_size)
    local_mean = box_sum_2d(gray_u8, window_size, window_size) / area
    threshold_map = local_mean * (1.0 - t_percent / 100.0)

    values = gray_u8.astype(np.float64)
    binary = np.zeros(gray_u8.shape, dtype=np.uint8)
    if invert:
        binary[values < threshold_map] = 255
    else:
        binary[values >= threshold_map] = 255
    return binary


def sauvola_threshold(gray, window_size=21, k=0.20, r_dynamic=128.0, invert=True):
    gray_u8 = to_grayscale(gray)
    window_size = _ensure_odd_size(window_size)

    values = gray_u8.astype(np.float64)
    area = float(window_size * window_size)
    local_mean = box_sum_2d(values, window_size, window_size) / area
    local_sq_mean = box_sum_2d(values * values, window_size, window_size) / area

    local_var = local_sq_mean - local_mean * local_mean
    local_var[local_var < 0.0] = 0.0
    local_std = np.sqrt(local_var)

    threshold_map = local_mean * (1.0 + k * (local_std / r_dynamic - 1.0))

    binary = np.zeros(gray_u8.shape, dtype=np.uint8)
    if invert:
        binary[values < threshold_map] = 255
    else:
        binary[values >= threshold_map] = 255
    return binary


def adaptive_gaussian_threshold(gray, block_size=21, c_offset=8.0, invert=True):
    gray_u8 = to_grayscale(gray)
    block_size = _ensure_odd_size(block_size)

    sigma = max(1.0, block_size / 3.0)
    local_gauss = gaussian_blur(gray_u8, ksize=block_size, sigma=sigma)
    threshold_map = local_gauss - float(c_offset)

    values = gray_u8.astype(np.float32)
    binary = np.zeros(gray_u8.shape, dtype=np.uint8)
    if invert:
        binary[values < threshold_map] = 255
    else:
        binary[values >= threshold_map] = 255
    return binary


def adaptive_mean_threshold(gray, block_size=21, c_offset=8.0, invert=True):
    gray_u8 = to_grayscale(gray)
    block_size = _ensure_odd_size(block_size)

    area = float(block_size * block_size)
    local_mean = box_sum_2d(gray_u8, block_size, block_size) / area
    threshold_map = local_mean - float(c_offset)

    values = gray_u8.astype(np.float64)
    binary = np.zeros(gray_u8.shape, dtype=np.uint8)
    if invert:
        binary[values < threshold_map] = 255
    else:
        binary[values >= threshold_map] = 255
    return binary


def apply_binarization(gray, method="sauvola", invert=True, window_size=None):
    gray_u8 = to_grayscale(gray)

    if window_size is None:
        auto_win = int(round(gray_u8.shape[0] * 0.42))
        if auto_win < 11:
            auto_win = 11
        if auto_win > 51:
            auto_win = 51
        window_size = _ensure_odd_size(auto_win)

    if method == "otsu":
        _, binary = otsu_threshold(gray_u8, invert=invert)
        return binary
    if method == "bradley_roth":
        return bradley_roth_threshold(gray_u8, window_size=window_size, t_percent=12.0, invert=invert)
    if method == "sauvola":
        return sauvola_threshold(gray_u8, window_size=window_size, k=0.20, r_dynamic=128.0, invert=invert)
    if method == "adaptive_gaussian":
        return adaptive_gaussian_threshold(gray_u8, block_size=window_size, c_offset=8.0, invert=invert)
    if method == "adaptive_mean":
        return adaptive_mean_threshold(gray_u8, block_size=window_size, c_offset=8.0, invert=invert)

    raise ValueError(f"Unknown binarization method: {method}")
