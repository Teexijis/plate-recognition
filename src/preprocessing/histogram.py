from typing import Literal

import numpy as np

from .image_ops import to_grayscale

LightingCategory = Literal["dark", "bright", "low_contrast", "normal"]


class HistogramStats:
    def __init__(
        self,
        mean,
        std,
        median,
        p5,
        p95,
        dynamic_range,
        dark_ratio,
        bright_ratio,
        category,
    ):
        self.mean = mean
        self.std = std
        self.median = median
        self.p5 = p5
        self.p95 = p95
        self.dynamic_range = dynamic_range
        self.dark_ratio = dark_ratio
        self.bright_ratio = bright_ratio
        self.category = category


def compute_histogram(gray):
    gray_u8 = to_grayscale(gray)
    counts = np.bincount(gray_u8.ravel(), minlength=256).astype(np.int64)
    total = float(np.sum(counts))

    if total == 0:
        pdf = np.zeros(256, dtype=np.float64)
        cdf = np.zeros(256, dtype=np.float64)
    else:
        pdf = counts / total
        cdf = np.cumsum(pdf)

    return counts, pdf, cdf


def _find_percentile(cdf, target):
    for level in range(256):
        if cdf[level] >= target:
            return float(level)
    return 255.0


def analyze_histogram(gray):
    gray_u8 = to_grayscale(gray)
    _, pdf, cdf = compute_histogram(gray_u8)

    mean = 0.0
    for level in range(256):
        mean += level * float(pdf[level])

    variance = 0.0
    for level in range(256):
        diff = level - mean
        variance += (diff * diff) * float(pdf[level])

    if variance < 0.0:
        variance = 0.0
    std = float(np.sqrt(variance))

    p5 = _find_percentile(cdf, 0.05)
    median = _find_percentile(cdf, 0.50)
    p95 = _find_percentile(cdf, 0.95)
    dynamic_range = p95 - p5

    dark_ratio = float(np.sum(pdf[:40]))
    bright_ratio = float(np.sum(pdf[216:]))

    if mean < 85.0 or (mean < 105.0 and dark_ratio > 0.35):
        category = "dark"
    elif mean > 195.0 or (mean > 175.0 and bright_ratio > 0.45):
        category = "bright"
    elif std < 32.0 or dynamic_range < 95.0:
        category = "low_contrast"
    else:
        category = "normal"

    return HistogramStats(
        mean=mean,
        std=std,
        median=median,
        p5=p5,
        p95=p95,
        dynamic_range=dynamic_range,
        dark_ratio=dark_ratio,
        bright_ratio=bright_ratio,
        category=category,
    )
