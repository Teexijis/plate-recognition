import numpy as np

from src.preprocessing.image_ops import gaussian_blur, resize_bilinear

DEFAULT_CHAR_SIZE = (24, 36)


def tight_crop_binary(char_bin):
    ys, xs = np.nonzero(char_bin > 0)
    if xs.size == 0 or ys.size == 0:
        return char_bin

    y_min = int(np.min(ys))
    y_max = int(np.max(ys)) + 1
    x_min = int(np.min(xs))
    x_max = int(np.max(xs)) + 1
    return char_bin[y_min:y_max, x_min:x_max]


def normalize_character(
    char_bin,
    target_size=DEFAULT_CHAR_SIZE,
    margin=2,
    preserve_aspect=True,
):
    target_w = target_size[0]
    target_h = target_size[1]

    cropped = tight_crop_binary(char_bin)
    crop_h = cropped.shape[0]
    crop_w = cropped.shape[1]

    if crop_h == 0 or crop_w == 0:
        return np.zeros((target_h, target_w), dtype=np.uint8)

    inner_w = max(1, target_w - 2 * margin)
    inner_h = max(1, target_h - 2 * margin)

    if preserve_aspect:
        scale_w = inner_w / crop_w
        scale_h = inner_h / crop_h
        scale = min(scale_w, scale_h)
        new_w = max(1, int(round(crop_w * scale)))
        new_h = max(1, int(round(crop_h * scale)))
    else:
        new_w = inner_w
        new_h = inner_h

    resized = resize_bilinear(cropped, (new_w, new_h))

    canvas = np.zeros((target_h, target_w), dtype=np.uint8)
    offset_y = (target_h - new_h) // 2
    offset_x = (target_w - new_w) // 2
    canvas[offset_y:offset_y + new_h, offset_x:offset_x + new_w] = resized

    result = np.zeros((target_h, target_w), dtype=np.uint8)
    result[canvas >= 127] = 255
    return result


def normalize_character_soft(
    char_bin,
    target_size=DEFAULT_CHAR_SIZE,
    margin=2,
    blur_sigma=0.6,
):
    norm_binary = normalize_character(
        char_bin,
        target_size=target_size,
        margin=margin,
        preserve_aspect=True,
    )
    soft = norm_binary.astype(np.float32) / 255.0
    if blur_sigma > 0:
        soft = gaussian_blur(soft, ksize=3, sigma=blur_sigma)
    return soft
