from collections import deque
import numpy as np
from src.detection.detector import (
    rgb_to_gray,
    gaussian_blur,
    apply_kernel,
    normalize_image
)

def calculate_gradient(image):
    kernel_x = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ])

    kernel_y = np.array([
        [-1, -2, -1],
        [0, 0, 0],
        [1, 2, 1]
    ])

    gx = apply_kernel(image, kernel_x)
    gy = apply_kernel(image, kernel_y)

    magnitude = np.sqrt(gx ** 2 + gy ** 2)

    direction = np.arctan2(gy, gx)
    direction = direction * 180 / np.pi
    direction = direction % 180

    return magnitude, direction


def non_maximum_suppression(magnitude, direction):
    height, width = magnitude.shape

    result = np.zeros_like(magnitude)

    for y in range(1, height - 1):
        for x in range(1, width - 1):

            angle = direction[y, x]

            # 0 градусов
            if angle < 22.5 or angle >= 157.5:
                first = magnitude[y, x - 1]
                second = magnitude[y, x + 1]

            # 45 градусов
            elif angle < 67.5:
                first = magnitude[y - 1, x - 1]
                second = magnitude[y + 1, x + 1]

            # 90 градусов
            elif angle < 112.5:
                first = magnitude[y - 1, x]
                second = magnitude[y + 1, x]

            # 135 градусов
            else:
                first = magnitude[y - 1, x + 1]
                second = magnitude[y + 1, x - 1]

            current = magnitude[y, x]

            if current >= first and current >= second:
                result[y, x] = current

    return result


def double_threshold(image, low_threshold, high_threshold):
    result = np.zeros_like(image, dtype=np.uint8)
    strong = image >= high_threshold
    weak = ((image >= low_threshold) & (image < high_threshold))

    result[strong] = 255
    result[weak] = 128

    return result


# cохранение слабых границ, связанных с сильными, с помощью bfs
def hysteresis(image):
    height, width = image.shape
    result = image.copy()
    queue = deque()

    for y in range(height):
        for x in range(width):
            if result[y, x] == 255:
                queue.append((y, x))

    directions = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1)
    ]

    while queue:
        cy, cx = queue.popleft()

        for dy, dx in directions:
            ny = cy + dy
            nx = cx + dx

            if 0 <= ny < height and 0 <= nx < width:
                if result[ny, nx] == 128:
                    result[ny, nx] = 255
                    queue.append((ny, nx))

    result[result == 128] = 0

    return result


def canny_edges(plate, low_threshold=30, high_threshold=80):
    gray = rgb_to_gray(plate)
    blurred = gaussian_blur(gray, size=3, sigma=1.0)
    magnitude, direction = calculate_gradient(blurred)
    suppressed = non_maximum_suppression(magnitude, direction)
    normalized = normalize_image(suppressed)
    thresholded = double_threshold(normalized, low_threshold, high_threshold)

    edges = hysteresis(thresholded)

    return {
        "edges": edges
    }