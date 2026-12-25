import numpy as np
from src.geometry.canny import canny_edges
from src.geometry.homography import calculate_homography, transform_point
from src.geometry.hough import (
    hough_transform,
    find_directional_lines,
    select_plate_sides,
    find_plate_corners
)

# поиск углов номера и коррекция перспективы по 4 точкам
def preprocess_plate(plate):
    canny_result = canny_edges(plate, low_threshold=30, high_threshold=80)
    edges = canny_result["edges"]
    accumulator, rhos, thetas = hough_transform(edges)
    horizontal, vertical = find_directional_lines(accumulator, rhos, thetas, max_lines=10, min_votes=10)
    sides = select_plate_sides(horizontal, vertical, plate.shape)
    corners = None

    if sides is not None:
        corners = find_plate_corners(sides)

    return {
        "edges": edges,
        "sides": sides,
        "corners": corners
    }


def bilinear_interpolation(image, x, y):
    height, width = image.shape[:2]

    if not (0 <= x <= width - 1 and 0 <= y <= height - 1):
        return 0

    x0 = int(np.floor(x))
    y0 = int(np.floor(y))

    x1 = min(x0 + 1, width - 1)
    y1 = min(y0 + 1, height - 1)

    dx = x - x0
    dy = y - y0

    i00 = image[y0, x0]
    i10 = image[y0, x1]
    i01 = image[y1, x0]
    i11 = image[y1, x1]

    value = (i00 * (1 - dx) * (1 - dy) + i10 * dx * (1 - dy) + i01 * (1 - dx) * dy + i11 * dx * dy)

    return value


def rectify_plate(image, corners, width=520, height=112):
    # целевые координаты углов
    dst_points = np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1]
    ], dtype=float)

    h = calculate_homography(corners, dst_points)
    h_inv = np.linalg.inv(h)

    result = np.zeros((height, width, 3), dtype=np.uint8)
    for v in range(height):
        for u in range(width):
            x, y = transform_point((u, v), h_inv)
            pixel = bilinear_interpolation(image, x, y)

            result[v, u] = np.clip(np.round(pixel), 0, 255)

    return result