import numpy as np
from PIL import Image


def load_image_rgb(path):
    with Image.open(path) as img:
        rgb_image = img.convert("RGB")
        return np.asarray(rgb_image, dtype=np.uint8)


def to_grayscale(image, channel_order="rgb"):
    arr = np.asarray(image)

    if arr.ndim == 2:
        return arr.astype(np.uint8)

    if arr.ndim == 3 and arr.shape[2] >= 3:
        if channel_order == "rgb":
            red = arr[:, :, 0].astype(np.float32)
            green = arr[:, :, 1].astype(np.float32)
            blue = arr[:, :, 2].astype(np.float32)
        else:
            blue = arr[:, :, 0].astype(np.float32)
            green = arr[:, :, 1].astype(np.float32)
            red = arr[:, :, 2].astype(np.float32)

        gray = 0.299 * red + 0.587 * green + 0.114 * blue
        gray = np.clip(np.round(gray), 0, 255)
        return gray.astype(np.uint8)

    raise ValueError(f"Unsupported image shape: {arr.shape}")


def integral_image(arr):
    height, width = arr.shape
    sat = np.zeros((height + 1, width + 1), dtype=np.float64)
    values = arr.astype(np.float64)

    row_sums = np.cumsum(values, axis=0)
    sat[1:, 1:] = np.cumsum(row_sums, axis=1)
    return sat


def box_sum_2d(
    arr,
    win_h,
    win_w=None,
    pad_mode="reflect",
    constant_value=0.0,
    flip_pad=False,
):
    if win_w is None:
        win_w = win_h

    height, width = arr.shape
    pad_top = win_h // 2
    pad_bottom = win_h - 1 - pad_top
    pad_left = win_w // 2
    pad_right = win_w - 1 - pad_left

    if flip_pad:
        temp_y = pad_top
        pad_top = pad_bottom
        pad_bottom = temp_y

        temp_x = pad_left
        pad_left = pad_right
        pad_right = temp_x

    values = arr.astype(np.float64)
    if pad_mode == "constant":
        padded = np.pad(
            values,
            ((pad_top, pad_bottom), (pad_left, pad_right)),
            mode="constant",
            constant_values=constant_value,
        )
    else:
        padded = np.pad(
            values,
            ((pad_top, pad_bottom), (pad_left, pad_right)),
            mode="reflect",
        )

    sat = integral_image(padded)
    bottom_right = sat[win_h:win_h + height, win_w:win_w + width]
    top_right = sat[0:height, win_w:win_w + width]
    bottom_left = sat[win_h:win_h + height, 0:width]
    top_left = sat[0:height, 0:width]

    return bottom_right - top_right - bottom_left + top_left


def gaussian_kernel_1d(ksize, sigma=None):
    if ksize % 2 == 0:
        ksize += 1
    if ksize < 3:
        ksize = 3

    if sigma is None or sigma <= 0:
        sigma = 0.3 * ((ksize - 1) * 0.5 - 1.0) + 0.8

    radius = ksize // 2
    kernel = np.zeros(ksize, dtype=np.float64)

    for i in range(ksize):
        distance = i - radius
        kernel[i] = np.exp(-0.5 * (distance / sigma) ** 2)

    kernel = kernel / np.sum(kernel)
    return kernel.astype(np.float32)


def gaussian_blur(arr, ksize=3, sigma=None):
    if ksize % 2 == 0:
        ksize += 1
    if ksize < 3:
        ksize = 3

    kernel = gaussian_kernel_1d(ksize, sigma=sigma)
    radius = ksize // 2
    height, width = arr.shape
    img = arr.astype(np.float32)

    pad_x = np.pad(img, ((0, 0), (radius, radius)), mode="reflect")
    blurred_x = np.zeros((height, width), dtype=np.float32)
    for i in range(ksize):
        blurred_x += pad_x[:, i:i + width] * kernel[i]

    pad_y = np.pad(blurred_x, ((radius, radius), (0, 0)), mode="reflect")
    result = np.zeros((height, width), dtype=np.float32)
    for i in range(ksize):
        result += pad_y[i:i + height, :] * kernel[i]

    return result


def resize_bilinear(image, target_size):
    dst_w = int(target_size[0])
    dst_h = int(target_size[1])
    src_h = image.shape[0]
    src_w = image.shape[1]

    if src_h == dst_h and src_w == dst_w:
        return image.copy()

    if src_h == 0 or src_w == 0 or dst_h == 0 or dst_w == 0:
        return np.zeros((dst_h, dst_w), dtype=image.dtype)

    img_float = image.astype(np.float32)
    result = np.zeros((dst_h, dst_w), dtype=np.float32)

    scale_y = src_h / dst_h
    scale_x = src_w / dst_w

    src_x_list = []
    for x in range(dst_w):
        sx = (x + 0.5) * scale_x - 0.5
        if sx < 0.0:
            sx = 0.0
        if sx > src_w - 1.0:
            sx = float(src_w - 1)
        x0 = int(np.floor(sx))
        x1 = min(x0 + 1, src_w - 1)
        wx = sx - x0
        src_x_list.append((x0, x1, wx))

    for y in range(dst_h):
        sy = (y + 0.5) * scale_y - 0.5
        if sy < 0.0:
            sy = 0.0
        if sy > src_h - 1.0:
            sy = float(src_h - 1)
        y0 = int(np.floor(sy))
        y1 = min(y0 + 1, src_h - 1)
        wy = sy - y0

        row0 = img_float[y0]
        row1 = img_float[y1]

        for x in range(dst_w):
            x0, x1, wx = src_x_list[x]
            top = (1.0 - wx) * row0[x0] + wx * row0[x1]
            bottom = (1.0 - wx) * row1[x0] + wx * row1[x1]
            result[y, x] = (1.0 - wy) * top + wy * bottom

    if image.dtype == np.uint8:
        result = np.clip(np.round(result), 0, 255)
        return result.astype(np.uint8)

    return result.astype(image.dtype)


def binary_erode(binary, kernel_h, kernel_w):
    foreground = (binary > 0).astype(np.float64)
    sums = box_sum_2d(foreground, kernel_h, kernel_w, pad_mode="constant", constant_value=0.0)
    area = float(kernel_h * kernel_w)

    result = np.zeros(binary.shape, dtype=np.uint8)
    result[sums >= area - 0.5] = 255
    return result


def binary_dilate(binary, kernel_h, kernel_w):
    foreground = (binary > 0).astype(np.float64)
    sums = box_sum_2d(
        foreground,
        kernel_h,
        kernel_w,
        pad_mode="constant",
        constant_value=0.0,
        flip_pad=True,
    )

    result = np.zeros(binary.shape, dtype=np.uint8)
    result[sums >= 0.5] = 255
    return result


def binary_open(binary, kernel_h, kernel_w):
    eroded = binary_erode(binary, kernel_h, kernel_w)
    opened = binary_dilate(eroded, kernel_h, kernel_w)
    return opened
