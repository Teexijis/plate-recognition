from typing import Literal

import numpy as np

from .histogram import compute_histogram
from .image_ops import to_grayscale

IlluminationMethod = Literal[
    "none",
    "gamma_0.5",
    "gamma_1.5",
    "auto_gamma",
    "hist_eq",
    "clahe",
    "auto_gamma_clahe",
]


def gamma_correction(gray, gamma=1.0):
    if gamma <= 0:
        raise ValueError(f"gamma must be positive, got {gamma}")

    gray_u8 = to_grayscale(gray)
    if abs(gamma - 1.0) < 1e-4:
        return gray_u8.copy()

    lut = np.zeros(256, dtype=np.uint8)
    for value in range(256):
        normalized = value / 255.0
        corrected = round((normalized ** gamma) * 255.0)
        if corrected < 0:
            corrected = 0
        if corrected > 255:
            corrected = 255
        lut[value] = corrected

    return lut[gray_u8]


def estimate_auto_gamma(gray, target_mean=135.0, gamma_min=0.35, gamma_max=2.8):
    gray_u8 = to_grayscale(gray)
    mean_val = float(np.mean(gray_u8))

    if mean_val < 8.0:
        mean_val = 8.0
    if mean_val > 247.0:
        mean_val = 247.0

    target_val = float(target_mean)
    if target_val < 8.0:
        target_val = 8.0
    if target_val > 247.0:
        target_val = 247.0

    gamma = float(np.log(target_val / 255.0) / np.log(mean_val / 255.0))
    if gamma < gamma_min:
        gamma = gamma_min
    if gamma > gamma_max:
        gamma = gamma_max
    return gamma


def auto_gamma_correction(gray, target_mean=135.0, gamma_min=0.35, gamma_max=2.8):
    gamma = estimate_auto_gamma(
        gray,
        target_mean=target_mean,
        gamma_min=gamma_min,
        gamma_max=gamma_max,
    )
    corrected = gamma_correction(gray, gamma=gamma)
    return corrected, gamma


def histogram_equalization(gray):
    gray_u8 = to_grayscale(gray)
    counts, _, cdf = compute_histogram(gray_u8)

    nonzero_count = 0
    first_level = -1
    for level in range(256):
        if counts[level] > 0:
            nonzero_count += 1
            if first_level == -1:
                first_level = level

    if nonzero_count <= 1:
        return gray_u8.copy()

    cdf_min = float(cdf[first_level])
    denom = 1.0 - cdf_min
    if denom <= 1e-12:
        return gray_u8.copy()

    lut = np.zeros(256, dtype=np.uint8)
    for level in range(256):
        new_value = round(((float(cdf[level]) - cdf_min) / denom) * 255.0)
        if new_value < 0:
            new_value = 0
        if new_value > 255:
            new_value = 255
        lut[level] = new_value

    return lut[gray_u8]


def _clip_and_redistribute_hist(hist, clip_limit_count):
    clipped = hist.copy()
    excess = 0

    for i in range(256):
        if clipped[i] > clip_limit_count:
            excess += int(clipped[i] - clip_limit_count)
            clipped[i] = clip_limit_count

    add_to_all = excess // 256
    remainder = excess % 256

    for i in range(256):
        clipped[i] += add_to_all

    if remainder > 0:
        step = max(1, 256 // remainder)
        added = 0
        idx = 0
        while added < remainder and idx < 256:
            clipped[idx] += 1
            added += 1
            idx += step

    return clipped


def clahe_equalization(gray, clip_limit=2.0, tile_grid_size=(8, 4)):
    gray_u8 = to_grayscale(gray)
    height, width = gray_u8.shape
    tiles_x = max(1, int(tile_grid_size[0]))
    tiles_y = max(1, int(tile_grid_size[1]))

    pad_h = (tiles_y - (height % tiles_y)) % tiles_y
    pad_w = (tiles_x - (width % tiles_x)) % tiles_x
    if pad_h > 0 or pad_w > 0:
        padded = np.pad(gray_u8, ((0, pad_h), (0, pad_w)), mode="reflect")
    else:
        padded = gray_u8

    tile_h = padded.shape[0] // tiles_y
    tile_w = padded.shape[1] // tiles_x
    clip_count = max(1, int(round(clip_limit * tile_h * tile_w / 256.0)))

    luts = np.zeros((tiles_y, tiles_x, 256), dtype=np.float32)
    for ty in range(tiles_y):
        y0 = ty * tile_h
        y1 = (ty + 1) * tile_h
        for tx in range(tiles_x):
            x0 = tx * tile_w
            x1 = (tx + 1) * tile_w
            tile = padded[y0:y1, x0:x1]
            hist = np.bincount(tile.ravel(), minlength=256).astype(np.int64)
            clipped = _clip_and_redistribute_hist(hist, clip_count)
            cdf = np.cumsum(clipped, dtype=np.float64)

            if cdf[-1] > 0:
                luts[ty, tx] = (cdf / cdf[-1] * 255.0).astype(np.float32)
            else:
                luts[ty, tx] = np.arange(256, dtype=np.float32)

    x_interp = []
    for x in range(width):
        fx = (x - (tile_w - 1) * 0.5) / tile_w
        if fx < 0.0:
            fx = 0.0
        if fx > tiles_x - 1:
            fx = float(tiles_x - 1)
        tx0 = int(np.floor(fx))
        tx1 = min(tx0 + 1, tiles_x - 1)
        wx = fx - tx0
        x_interp.append((tx0, tx1, wx))

    result = np.zeros((height, width), dtype=np.uint8)
    for y in range(height):
        fy = (y - (tile_h - 1) * 0.5) / tile_h
        if fy < 0.0:
            fy = 0.0
        if fy > tiles_y - 1:
            fy = float(tiles_y - 1)
        ty0 = int(np.floor(fy))
        ty1 = min(ty0 + 1, tiles_y - 1)
        wy = fy - ty0

        for x in range(width):
            tx0, tx1, wx = x_interp[x]
            pixel = int(gray_u8[y, x])

            v00 = luts[ty0, tx0, pixel]
            v01 = luts[ty0, tx1, pixel]
            v10 = luts[ty1, tx0, pixel]
            v11 = luts[ty1, tx1, pixel]

            top = (1.0 - wx) * v00 + wx * v01
            bottom = (1.0 - wx) * v10 + wx * v11
            value = round(float((1.0 - wy) * top + wy * bottom))

            if value < 0:
                value = 0
            if value > 255:
                value = 255
            result[y, x] = value

    return result


def apply_illumination_correction(
    gray,
    method="clahe",
    gamma=None,
    clahe_clip_limit=2.0,
    clahe_tile_grid=(8, 4),
):
    gray_u8 = to_grayscale(gray)

    if method == "none":
        return gray_u8.copy()
    if method == "gamma_0.5":
        used_gamma = 0.5 if gamma is None else gamma
        return gamma_correction(gray_u8, gamma=used_gamma)
    if method == "gamma_1.5":
        used_gamma = 1.5 if gamma is None else gamma
        return gamma_correction(gray_u8, gamma=used_gamma)
    if method == "auto_gamma":
        corrected, _ = auto_gamma_correction(gray_u8)
        return corrected
    if method == "hist_eq":
        return histogram_equalization(gray_u8)
    if method == "clahe":
        return clahe_equalization(
            gray_u8,
            clip_limit=clahe_clip_limit,
            tile_grid_size=clahe_tile_grid,
        )
    if method == "auto_gamma_clahe":
        corrected, _ = auto_gamma_correction(gray_u8)
        return clahe_equalization(
            corrected,
            clip_limit=clahe_clip_limit,
            tile_grid_size=clahe_tile_grid,
        )

    raise ValueError(f"Unknown illumination method: {method}")
