import numpy as np
from itertools import product


def hough_transform(binary):
    height, width = binary.shape
    diagonal = int(np.ceil(np.hypot(width, height)))

    theta_values = np.deg2rad(np.arange(180))
    rho_values = np.arange(-diagonal, diagonal + 1)

    accumulator = np.zeros((len(rho_values), len(theta_values)), dtype=np.int32)

    cos_theta = np.cos(theta_values)
    sin_theta = np.sin(theta_values)

    ys, xs = np.nonzero(binary)

    theta_indices = np.arange(len(theta_values))

    for x, y in zip(xs, ys):
        rhos = x * cos_theta + y * sin_theta

        rho_indices = (np.round(rhos).astype(int) + diagonal)

        accumulator[rho_indices, theta_indices] += 1

    return accumulator, rho_values, theta_values

# поиск прямых по максимумам аккумулятора
def find_lines(accumulator, rho_values, theta_values, max_lines=10, min_votes=10, rho_radius=4, theta_radius=5):
    votes = accumulator.copy()
    lines = []
    for _ in range(max_lines):
        rho_index, theta_index = np.unravel_index(np.argmax(votes), votes.shape)
        count = votes[rho_index, theta_index]

        if count < min_votes:
            break

        rho = rho_values[rho_index]
        theta = theta_values[theta_index]
        lines.append((rho, theta, count))

        # Подавление соседних максимумов
        for offset in range(-theta_radius, theta_radius + 1):
            t = theta_index + offset
            r = rho_index

            if t < 0 or t >= len(theta_values):
                t %= len(theta_values)
                r = len(rho_values) - 1 - r

            r1 = max(0, r - rho_radius)
            r2 = min(len(rho_values), r + rho_radius + 1)
            votes[r1:r2, t] = 0

    return lines


# поиск горизонтальных и вертикальных прямых
def find_directional_lines(accumulator, rho_values, theta_values, max_lines=10, min_votes=10):
    angles = np.rad2deg(theta_values)
    horizontal_mask = ((angles >= 60) & (angles <= 120))
    vertical_mask = ((angles <= 30) | (angles >= 150))
    horizontal_accumulator = accumulator.copy()
    vertical_accumulator = accumulator.copy()
    horizontal_accumulator[:, ~horizontal_mask] = 0
    vertical_accumulator[:, ~vertical_mask] = 0

    horizontal = find_lines(horizontal_accumulator, rho_values, theta_values, max_lines=max_lines, min_votes=min_votes)
    vertical = find_lines(vertical_accumulator, rho_values, theta_values, max_lines=max_lines, min_votes=min_votes)

    return horizontal, vertical


def get_line_y(line, x):
    rho, theta, _ = line

    return (rho - x * np.cos(theta)) / np.sin(theta)


def get_line_x(line, y):
    rho, theta, _ = line

    return (rho - y * np.sin(theta)) / np.cos(theta)

# точка пересечения двух прямых
def intersect_lines(line1, line2):
    rho1, theta1, _ = line1
    rho2, theta2, _ = line2

    a = np.array([
        [np.cos(theta1), np.sin(theta1)],
        [np.cos(theta2), np.sin(theta2)]
    ])

    b = np.array([rho1, rho2])

    # не являются ли прямые параллельными
    if abs(np.linalg.det(a)) < 1e-6:
        return None

    return np.linalg.solve(a, b)

# определение координат четырех углов номера
def find_plate_corners(sides):
    top = sides["top"]
    bottom = sides["bottom"]
    left = sides["left"]
    right = sides["right"]

    top_left = intersect_lines(top, left)
    top_right = intersect_lines(top, right)

    bottom_right = intersect_lines(bottom, right)
    bottom_left = intersect_lines(bottom, left)

    points = [top_left, top_right, bottom_right, bottom_left]

    if any(point is None for point in points):
        return None

    return np.array(points)


# вычисление площади многоугольника по формуле Гаусса
def polygon_area(corners):
    x = corners[:, 0]
    y = corners[:, 1]

    return 0.5 * abs(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)))


def validate_corners(corners, width, height):
    if corners is None:
        return False

    if not np.all(np.isfinite(corners)):
        return False

    x = corners[:, 0]
    y = corners[:, 1]

    # Допустимый выход за пределы изображения
    margin_x = width * 0.05
    margin_y = height * 0.05

    if np.any(x < -margin_x):
        return False

    if np.any(x > width - 1 + margin_x):
        return False

    if np.any(y < -margin_y):
        return False

    if np.any(y > height - 1 + margin_y):
        return False

    # Проверка выпуклости и порядка вершин
    edges = np.roll(corners, -1, axis=0) - corners

    cross_products = []

    for i in range(4):
        v1 = edges[i]
        v2 = edges[(i + 1) % 4]

        cross = (v1[0] * v2[1] - v1[1] * v2[0])
        cross_products.append(cross)

    if not np.all(np.array(cross_products) > 0):
        return False

    area = polygon_area(corners)
    area_ratio = area / (width * height)

    if area_ratio < 0.35:
        return False

    if area_ratio > 1.15:
        return False

    top_width = np.linalg.norm(corners[1] - corners[0])
    bottom_width = np.linalg.norm(corners[2] - corners[3])
    left_height = np.linalg.norm(corners[3] - corners[0])
    right_height = np.linalg.norm(corners[2] - corners[1])
    average_width = (top_width + bottom_width) / 2
    average_height = (left_height + right_height) / 2

    if average_height < 1:
        return False

    aspect_ratio = average_width / average_height

    if not 1.3 <= aspect_ratio <= 8:
        return False

    return True

# выбор оптимальной комбинации четырех сторон номера
def select_plate_sides(horizontal, vertical, shape):
    height, width = shape[:2]

    center_x = (width - 1) / 2
    center_y = (height - 1) / 2

    top_candidates = []
    bottom_candidates = []

    left_candidates = []
    right_candidates = []

    for line in horizontal:
        y = get_line_y(line, center_x)

        if 0 <= y <= height * 0.35:
            top_candidates.append(line)

        elif height * 0.65 <= y <= height - 1:
            bottom_candidates.append(line)

    for line in vertical:
        x = get_line_x(line, center_y)

        if 0 <= x <= width * 0.30:
            left_candidates.append(line)

        elif width * 0.70 <= x <= width - 1:
            right_candidates.append(line)

    if not all([top_candidates, bottom_candidates, left_candidates, right_candidates]):
        return None

    max_horizontal_votes = max(line[2] for line in horizontal)
    max_vertical_votes = max(line[2] for line in vertical)

    best_sides = None
    best_score = -np.inf

    for top, bottom, left, right in product(top_candidates, bottom_candidates, left_candidates, right_candidates):
        sides = {
            "top": top,
            "bottom": bottom,
            "left": left,
            "right": right
        }

        corners = find_plate_corners(sides)
        if not validate_corners(corners, width, height):
            continue

        # Нормализованное количество голосов
        votes_score = (top[2] / max_horizontal_votes + bottom[2] / max_horizontal_votes + left[2] / max_vertical_votes
                       + right[2] / max_vertical_votes) / 4

        # Относительная площадь четырехугольника
        area_score = min(polygon_area(corners) / (width * height), 1.0)

        score = (0.7 * votes_score + 0.3 * area_score)

        if score > best_score:
            best_score = score
            best_sides = sides

    return best_sides