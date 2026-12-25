from typing import Literal

import numpy as np

from src.preprocessing.image_ops import binary_dilate, binary_open, resize_bilinear
from .connected_components import connected_components_with_stats

CANONICAL_PLATE_SIZE = (280, 60)

ZoneType = Literal["main", "region"]


class SegmentedChar:
    def __init__(self, bbox, mask, zone, aspect_ratio):
        self.bbox = bbox
        self.mask = mask
        self.zone = zone
        self.aspect_ratio = aspect_ratio


class SegmentationResult:
    def __init__(self, chars, divider_x, region_bottom_y, cleaned_binary):
        self.chars = chars
        self.divider_x = divider_x
        self.region_bottom_y = region_bottom_y
        self.cleaned_binary = cleaned_binary


def resize_plate_canonical(image, size=CANONICAL_PLATE_SIZE):
    return resize_bilinear(image, size)


def _strip_border_frames(binary):
    clean = binary.copy()
    height, width = clean.shape

    clean[:2, :] = 0
    clean[height - 2:, :] = 0
    clean[:, :2] = 0
    clean[:, width - 2:] = 0

    horiz_w = max(25, int(width * 0.16))
    top_h = int(height * 0.20)
    bot_y = int(height * 0.80)

    top_bars = binary_open(clean[:top_h, :], kernel_h=1, kernel_w=horiz_w)
    top_mask = binary_dilate(top_bars, kernel_h=3, kernel_w=1) > 0
    clean[:top_h, :][top_mask] = 0

    bot_bars = binary_open(clean[bot_y:, :], kernel_h=1, kernel_w=horiz_w)
    bot_mask = binary_dilate(bot_bars, kernel_h=3, kernel_w=1) > 0
    clean[bot_y:, :][bot_mask] = 0

    for y in range(2, int(height * 0.13)):
        row_fill = float(np.mean(clean[y, :] > 0))
        if row_fill > 0.38:
            clean[y, :] = 0

    for y in range(int(height * 0.88), height - 2):
        row_fill = float(np.mean(clean[y, :] > 0))
        if row_fill > 0.38:
            clean[y, :] = 0

    vert_h = max(20, int(height * 0.55))
    left_w = int(width * 0.055)
    right_x = int(width * 0.945)

    left_bars = binary_open(clean[:, :left_w], kernel_h=vert_h, kernel_w=1)
    left_mask = binary_dilate(left_bars, kernel_h=1, kernel_w=3) > 0
    clean[:, :left_w][left_mask] = 0

    right_bars = binary_open(clean[:, right_x:], kernel_h=vert_h, kernel_w=1)
    right_mask = binary_dilate(right_bars, kernel_h=1, kernel_w=3) > 0
    clean[:, right_x:][right_mask] = 0

    _, labels, stats = connected_components_with_stats(clean, connectivity=8)
    for comp in stats:
        is_left_rim = False
        if comp.x <= 5 and (comp.x + comp.w) <= int(width * 0.095):
            if comp.h > 0.62 * height or comp.w < 12:
                is_left_rim = True

        is_right_rim = False
        if (comp.x + comp.w) >= width - 5 and comp.x >= int(width * 0.915):
            if comp.h > 0.62 * height or comp.w < 12:
                is_right_rim = True

        is_too_wide = comp.w > 0.42 * width
        is_flat_bar = comp.w > 0.18 * width and comp.h < 0.22 * height
        is_tiny = comp.area < 10

        if is_too_wide or is_flat_bar or is_tiny or is_left_rim or is_right_rim:
            clean[labels == comp.label] = 0

    return clean


def _detect_and_remove_divider(binary):
    height, width = binary.shape
    out = binary.copy()
    x_min = int(round(width * 0.66))
    x_max = int(round(width * 0.80))

    _, labels, stats = connected_components_with_stats(out, connectivity=8)
    best_label = -1
    best_score = -1.0
    best_x = int(round(width * 0.73))

    for comp in stats:
        if comp.cx < x_min or comp.cx > x_max:
            continue
        if comp.h < int(round(height * 0.58)):
            continue
        if comp.y + comp.h < int(round(height * 0.72)):
            continue
        if comp.w > 14:
            continue

        thickness = comp.area / max(comp.h, 1)
        if thickness > 5.8:
            continue

        height_part = (comp.h / height) * 2.0
        center_penalty = 0.01 * abs(comp.cx - 0.735 * width)
        score = height_part - 0.15 * thickness - center_penalty

        if score > best_score:
            best_score = score
            best_label = comp.label
            best_x = int(round(comp.cx))

    if best_label != -1:
        out[labels == best_label] = 0
        return best_x, out

    x_start = int(round(width * 0.675))
    x_end = int(round(width * 0.795))

    best_bar_x = x_start
    best_bar_score = -1.0
    for x in range(x_start, x_end):
        top_part = out[int(height * 0.14):int(height * 0.45), x]
        mid_part = out[int(height * 0.45):int(height * 0.72), x]
        low_part = out[int(height * 0.72):int(height * 0.90), x]

        top_fill = float(np.mean(top_part > 0))
        mid_fill = float(np.mean(mid_part > 0))
        low_fill = float(np.mean(low_part > 0))

        bar_score = min(top_fill, mid_fill, low_fill)
        if bar_score > best_bar_score:
            best_bar_score = bar_score
            best_bar_x = x

    if best_bar_score >= 0.30:
        x_left = max(0, best_bar_x - 1)
        x_right = min(width, best_bar_x + 2)
        out[:, x_left:x_right] = 0
        return best_bar_x, out

    v_start = int(round(width * 0.675))
    v_end = int(round(width * 0.785))
    best_x = int(round(width * 0.730))
    best_cost = 1e9

    for x in range(v_start, v_end):
        col = out[int(height * 0.16):int(height * 0.70), x]
        gap_fill = float(np.mean(col > 0))

        left_x0 = max(0, x - 18)
        left_x1 = max(1, x - 2)
        left_zone = out[int(height * 0.68):int(height * 0.86), left_x0:left_x1]
        left_fill = float(np.mean(left_zone > 0))

        center_penalty = 0.008 * abs(x - 0.730 * width)
        cost = gap_fill * 2.5 - 0.35 * min(left_fill, 0.4) + center_penalty

        if cost < best_cost:
            best_cost = cost
            best_x = x

    return best_x, out


def _find_region_bottom_y(binary, divider_x):
    height, width = binary.shape
    x0 = min(width - 1, divider_x + 4)
    x1 = max(x0 + 1, int(width * 0.96))
    y_start = int(round(height * 0.64))
    y_end = int(round(height * 0.80))
    default_y = int(round(height * 0.71))

    if y_end <= y_start:
        return default_y

    best_y = default_y
    best_score = 1e9
    for y in range(y_start, y_end):
        row = binary[y, x0:x1]
        row_fill = float(np.mean(row > 0))
        score = row_fill + 0.012 * abs(y - default_y)
        if score < best_score:
            best_score = score
            best_y = y

    return best_y


def _split_wide_mask(mask, x_offset, y_offset, max_char_width, min_char_width, depth=0):
    width = mask.shape[1]

    if width <= max_char_width or depth >= 3:
        ys, xs = np.nonzero(mask > 0)
        if xs.size == 0:
            return []
        y0 = int(np.min(ys))
        y1 = int(np.max(ys)) + 1
        x0 = int(np.min(xs))
        x1 = int(np.max(xs)) + 1
        sub_mask = mask[y0:y1, x0:x1]
        return [(x_offset + x0, y_offset + y0, x1 - x0, y1 - y0, sub_mask)]

    projection = np.sum(mask > 0, axis=0).astype(np.float32)
    margin = max(min_char_width, int(round(width * 0.24)))

    if 2 * margin >= width:
        split_x = width // 2
    else:
        interior = projection[margin:width - margin]
        inner_len = len(interior)
        center = (inner_len - 1) / 2.0
        max_val = float(np.max(interior))

        best_idx = 0
        best_cost = 1e9
        for idx in range(inner_len):
            cost = float(interior[idx])
            if width <= 1.7 * max_char_width:
                cost += 0.05 * abs(idx - center) * (max_val / max(inner_len, 1))
            if cost < best_cost:
                best_cost = cost
                best_idx = idx
        split_x = margin + best_idx

    parts = []
    left = mask[:, :split_x]
    right = mask[:, split_x:]

    if left.shape[1] >= 4 and int(np.sum(left > 0)) >= 14:
        left_parts = _split_wide_mask(
            left, x_offset, y_offset, max_char_width, min_char_width, depth + 1
        )
        parts.extend(left_parts)

    if right.shape[1] >= 4 and int(np.sum(right > 0)) >= 14:
        right_parts = _split_wide_mask(
            right, x_offset + split_x, y_offset, max_char_width, min_char_width, depth + 1
        )
        parts.extend(right_parts)

    return parts


def _get_box_x(box):
    return box[0]


def _get_char_x(char):
    return char.bbox[0]


def _merge_overlapping_boxes(boxes, full_binary, max_merged_width):
    if len(boxes) <= 1:
        return boxes

    sorted_boxes = sorted(boxes, key=_get_box_x)
    merged = [sorted_boxes[0]]

    for i in range(1, len(sorted_boxes)):
        x, y, w, h, mask = sorted_boxes[i]
        px, py, pw, ph, _ = merged[-1]

        overlap = min(px + pw, x + w) - max(px, x)
        min_w = max(1, min(pw, w))

        nx0 = min(px, x)
        ny0 = min(py, y)
        nx1 = max(px + pw, x + w)
        ny1 = max(py + ph, y + h)
        new_w = nx1 - nx0
        new_h = ny1 - ny0

        if overlap > 0.45 * min_w and new_w <= max_merged_width:
            combined_mask = full_binary[ny0:ny1, nx0:nx1].copy()
            merged[-1] = (nx0, ny0, new_w, new_h, combined_mask)
        else:
            merged.append((x, y, w, h, mask))

    return merged


def _extract_zone_chars(
    binary,
    roi,
    zone,
    min_h_frac,
    max_h_frac,
    min_w,
    max_char_w,
    min_area,
):
    rx0, ry0, rx1, ry1 = roi
    plate_h, plate_w = binary.shape
    roi_bin = binary[ry0:ry1, rx0:rx1].copy()
    if roi_bin.size == 0:
        return []

    _, labels, stats = connected_components_with_stats(roi_bin, connectivity=8)

    raw_boxes = []
    min_h = int(round(plate_h * min_h_frac))
    max_h = int(round(plate_h * max_h_frac))

    for comp in stats:
        if comp.area < min_area or comp.w < 3:
            continue
        if comp.h < max(8, int(min_h * 0.65)) or comp.h > max_h:
            continue

        abs_x = rx0 + comp.x
        if zone == "main" and abs_x < int(plate_w * 0.065) and comp.h < int(plate_h * 0.36):
            continue
        if zone == "region" and (abs_x + comp.w) > int(plate_w * 0.945) and comp.h < int(plate_h * 0.30):
            continue

        sub_labels = labels[comp.y:comp.y + comp.h, comp.x:comp.x + comp.w]
        comp_mask = np.zeros(sub_labels.shape, dtype=np.uint8)
        comp_mask[sub_labels == comp.label] = 255

        if comp.w > max_char_w:
            split_parts = _split_wide_mask(
                comp_mask,
                x_offset=rx0 + comp.x,
                y_offset=ry0 + comp.y,
                max_char_width=max_char_w,
                min_char_width=max(min_w, 7),
            )
            raw_boxes.extend(split_parts)
        else:
            raw_boxes.append((rx0 + comp.x, ry0 + comp.y, comp.w, comp.h, comp_mask))

    merged = _merge_overlapping_boxes(raw_boxes, binary, max_merged_width=max_char_w)

    chars = []
    for x, y, w, h, mask in merged:
        if h < min_h or w < min_w:
            continue

        white_pixels = float(np.sum(mask > 0))
        fill = white_pixels / max(w * h, 1)
        aspect = w / max(h, 1)

        if fill < 0.12 or fill > 0.93:
            continue
        if aspect > 1.38 or aspect < 0.13:
            continue

        char = SegmentedChar(bbox=(x, y, w, h), mask=mask, zone=zone, aspect_ratio=aspect)
        chars.append(char)

    chars.sort(key=_get_char_x)
    return chars


def _prune_main_zone_to_six(chars, plate_w, plate_h):
    if len(chars) <= 6:
        return chars

    centers_y = []
    for char in chars:
        _, y, _, h = char.bbox
        centers_y.append(y + h / 2.0)
    median_y = float(np.median(centers_y))

    remaining = list(chars)
    while len(remaining) > 6:
        worst_idx = 0
        worst_quality = 1e9

        for idx, char in enumerate(remaining):
            x, y, w, h = char.bbox
            y_center = y + h / 2.0
            y_penalty = abs(y_center - median_y) / max(plate_h, 1)

            edge_penalty = 0.0
            if x < int(plate_w * 0.06) and w < 12:
                edge_penalty = 0.7
            if (x + w) > int(plate_w * 0.69) and w < 9:
                edge_penalty = 0.7

            h_score = h / max(plate_h, 1)
            w_score = min(w, 26) / 26.0
            quality = h_score + 0.5 * w_score - 1.2 * y_penalty - edge_penalty

            if quality < worst_quality:
                worst_quality = quality
                worst_idx = idx

        remaining.pop(worst_idx)

    remaining.sort(key=_get_char_x)
    return remaining


def _prune_region_zone(chars, divider_x, plate_w, plate_h):
    filtered = []
    for char in chars:
        x, _, w, h = char.bbox
        if x <= divider_x + 3 and w <= 4 and h > int(plate_h * 0.52):
            continue
        if (x + w) >= int(plate_w * 0.955) and w <= 5:
            continue
        filtered.append(char)

    remaining = list(filtered)
    while len(remaining) > 3:
        worst_idx = 0
        worst_score = 1e9

        for idx, char in enumerate(remaining):
            x, _, w, h = char.bbox
            edge_penalty = 0.0
            if ((x + w) > int(plate_w * 0.945) or x < divider_x + 4) and w < 8:
                edge_penalty = 0.5

            score = (w * h) / max(plate_w * plate_h, 1) - edge_penalty
            if score < worst_score:
                worst_score = score
                worst_idx = idx

        remaining.pop(worst_idx)

    remaining.sort(key=_get_char_x)
    return remaining


def segment_plate_characters(binary):
    target_h = CANONICAL_PLATE_SIZE[1]
    target_w = CANONICAL_PLATE_SIZE[0]

    if binary.shape[0] != target_h or binary.shape[1] != target_w:
        resized = resize_plate_canonical(binary, CANONICAL_PLATE_SIZE)
        binary = np.zeros(resized.shape, dtype=np.uint8)
        binary[resized >= 127] = 255

    height, width = binary.shape
    cleaned = _strip_border_frames(binary)
    divider_x, sep_bin = _detect_and_remove_divider(cleaned)
    region_bottom_y = _find_region_bottom_y(sep_bin, divider_x)

    main_roi = (
        int(width * 0.02),
        int(height * 0.04),
        max(int(width * 0.05), divider_x),
        int(height * 0.96),
    )
    main_chars = _extract_zone_chars(
        sep_bin,
        roi=main_roi,
        zone="main",
        min_h_frac=0.36,
        max_h_frac=0.90,
        min_w=6,
        max_char_w=37,
        min_area=30,
    )
    main_chars = _prune_main_zone_to_six(main_chars, width, height)

    reg_x0 = min(width - 4, divider_x + 1)
    if len(main_chars) == 6:
        last_main = main_chars[-1]
        sixth_right = last_main.bbox[0] + last_main.bbox[2]
        if sixth_right + 2 < reg_x0 and sixth_right >= int(width * 0.63):
            reg_x0 = sixth_right + 2

    region_roi = (reg_x0, int(height * 0.04), int(width * 0.975), region_bottom_y)
    region_chars = _extract_zone_chars(
        sep_bin,
        roi=region_roi,
        zone="region",
        min_h_frac=0.27,
        max_h_frac=0.68,
        min_w=5,
        max_char_w=26,
        min_area=22,
    )
    region_chars = _prune_region_zone(region_chars, reg_x0 - 1, width, height)

    return SegmentationResult(
        chars=main_chars + region_chars,
        divider_x=divider_x,
        region_bottom_y=region_bottom_y,
        cleaned_binary=sep_bin,
    )
