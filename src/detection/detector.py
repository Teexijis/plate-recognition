from collections import deque
import numpy as np


def rgb_to_gray(image):
    red = image[:, :, 0]
    green = image[:, :, 1]
    blue = image[:, :, 2]
    gray = 0.299 * red + 0.587 * green + 0.114 * blue

    return gray


def apply_kernel(image, kernel):
    height, width = image.shape
    kernel_height, kernel_width = kernel.shape

    pad_y = kernel_height // 2
    pad_x = kernel_width // 2

    padded = np.pad(image,((pad_y, pad_y), (pad_x, pad_x)), mode="edge")
    result = np.zeros((height, width), dtype=float)

    for y in range(kernel_height):
        for x in range(kernel_width):
            region = padded[y:y + height, x:x + width]
            result += region * kernel[y, x]

    return result


def create_gaussian_kernel(size, sigma):
    center = size // 2
    kernel = np.zeros((size, size), dtype=float)
    for y in range(size):
        for x in range(size):
            dx = x - center
            dy = y - center
            kernel[y, x] = (1 / (2 * np.pi * sigma ** 2) * np.exp(-(dx ** 2 + dy ** 2)/ (2 * sigma ** 2)))

    kernel = kernel / np.sum(kernel)

    return kernel


def gaussian_blur(image, size=5, sigma=1.0):
    kernel = create_gaussian_kernel(size, sigma)

    return apply_kernel(image, kernel)


def sobel_x(image):
    kernel = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ])
    gradient = apply_kernel(image, kernel)

    return np.abs(gradient)


# Нормализация градиента и глобальная бинаризация

def normalize_image(image):
    max_value = np.max(image)
    if max_value == 0:
        return np.zeros_like(image, dtype=np.uint8)

    return (image / max_value * 255).astype(np.uint8)


def binarize(image: np.ndarray, threshold: int):
    binary = (image > threshold).astype(np.uint8)

    return binary * 255


def otsu_threshold(image):
    histogram = np.bincount(image.ravel(), minlength=256)
    probabilities = histogram / image.size

    best_threshold = 0
    max_variance = 0

    for t in range(256):
        w0 = np.sum(probabilities[:t + 1])
        w1 = np.sum(probabilities[t + 1:])

        if w0 == 0 or w1 == 0:
            continue

        mu0 = np.sum(np.arange(t + 1) * probabilities[:t + 1]) / w0
        mu1 = np.sum(np.arange(t + 1, 256) * probabilities[t + 1:]) / w1
        variance = w0 * w1 * (mu0 - mu1) ** 2

        if variance > max_variance:
            max_variance = variance
            best_threshold = t

    return best_threshold


# Морфологическая обработка бинарной маски
def dilation(image, kernel_height, kernel_width):
    height, width = image.shape

    pad_y = kernel_height // 2
    pad_x = kernel_width // 2

    padded = np.pad(image,((pad_y, pad_y), (pad_x, pad_x)), mode="edge")
    result = image.copy()

    for y in range(kernel_height):
        for x in range(kernel_width):
            region = padded[y:y + height, x:x + width]
            result = np.maximum(result, region)

    return result


def erosion(image, kernel_height, kernel_width):
    height, width = image.shape

    pad_y = kernel_height // 2
    pad_x = kernel_width // 2

    padded = np.pad(image,((pad_y, pad_y), (pad_x, pad_x)), mode="edge")
    result = image.copy()

    for y in range(kernel_height):
        for x in range(kernel_width):
            region = padded[y:y + height, x:x + width]
            result = np.minimum(result, region)

    return result


def opening(image, kernel_height, kernel_width):
    eroded = erosion(image, kernel_height, kernel_width)
    opened = dilation(eroded, kernel_height, kernel_width)

    return opened

def closing(image, kernel_height, kernel_width):
    dilated = dilation(image, kernel_height, kernel_width)
    closed = erosion(dilated, kernel_height, kernel_width)

    return closed

# Связные компоненты и ограничивающие прямоугольники
def find_connected_components(image):
    height, width = image.shape
    visited = np.zeros((height, width), dtype=bool)
    components = []
    directions = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1)
    ]

    for y in range(height):
        for x in range(width):
            if image[y, x] == 0 or visited[y, x]:
                continue

            queue = deque()
            queue.append((y, x))
            visited[y, x] = True
            component = []
            while queue:
                cy, cx = queue.popleft()
                component.append((cy, cx))
                for dy, dx in directions:
                    ny = cy + dy
                    nx = cx + dx
                    if 0 <= ny < height and 0 <= nx < width:
                        if image[ny, nx] == 255 and not visited[ny, nx]:
                            visited[ny, nx] = True
                            queue.append((ny, nx))

            components.append(component)

    return components


def get_bounding_box(component):
    ys = []
    xs = []

    for y, x in component:
        ys.append(y)
        xs.append(x)

    x_min = min(xs)
    y_min = min(ys)

    x_max = max(xs) + 1
    y_max = max(ys) + 1

    return x_min, y_min, x_max, y_max


# Геометрическая фильтрация и оценка кандидатов
def filter_candidates(components, image_shape):
    image_height, image_width = image_shape[:2]
    image_area = image_height * image_width
    candidates = []
    for component in components:
        box = get_bounding_box(component)
        x_min, y_min, x_max, y_max = box
        width = x_max - x_min
        height = y_max - y_min
        area = width * height
        aspect_ratio = width / height
        relative_area = area / image_area
        fill_ratio = len(component) / area

        if not 1.3 <= aspect_ratio <= 8:
            continue

        if not 0.0001 <= relative_area <= 0.2:
            continue

        if fill_ratio < 0.15:
            continue

        candidates.append(box)

    return candidates

# Вычисляет плотность границ внутри области кандидата
def calculate_edge_density(binary, box):
    x_min, y_min, x_max, y_max = box
    region = binary[y_min:y_max, x_min:x_max]
    edge_count = np.count_nonzero(region)
    density = edge_count / region.size

    return density


def calculate_contrast(gray, box):
    x_min, y_min, x_max, y_max = box
    region = gray[y_min:y_max, x_min:x_max]
    mean = np.mean(region)
    variance = np.mean((region - mean) ** 2)
    contrast = np.sqrt(variance)

    return contrast

# Вычисляет оценку кандидата по пропорциям, плотности границ и контрастности
def calculate_score(gray, binary, box):
    x_min, y_min, x_max, y_max = box

    width = x_max - x_min
    height = y_max - y_min
    aspect_ratio = width / height
    ratio_score = np.exp(-((aspect_ratio - 4.64) ** 2) / 8)

    density = calculate_edge_density(binary, box)
    contrast = calculate_contrast(gray, box)
    contrast_score = contrast / 127.5

    score = (0.4 * ratio_score + 0.2 * density + 0.4 * contrast_score)

    return score


def rank_candidates(gray, binary, boxes):
    ranked = []
    for box in boxes:
        score = calculate_score(gray, binary, box)
        ranked.append((box, score))

    ranked.sort(key=lambda item: item[1], reverse=True)

    return ranked


def detect_plates(image, top_k=None, score_threshold=0.55):
    gray = rgb_to_gray(image)
    blurred = gaussian_blur(gray, size=5, sigma=1.0)
    edges = sobel_x(blurred)
    normalized = normalize_image(edges)
    threshold = otsu_threshold(normalized)
    binary = binarize(normalized, threshold)
    # Морфологическое размыкание
    opened = opening(binary, 3, 1)
    # Морфологическое замыкание
    closed = closing(opened, 5, 15)
    components = find_connected_components(closed)

    filtered_boxes = filter_candidates(components, image.shape)

    ranked = rank_candidates(gray, binary, filtered_boxes)

    top_candidates = [
        (box, score)
        for box, score in ranked
        if score >= score_threshold
    ]

    if top_k is not None:
        top_candidates = top_candidates[:top_k]

    return {
        "gray": gray,
        "blurred": blurred,
        "normalized": normalized,
        "threshold": threshold,
        "binary": binary,
        "opened": opened,
        "closed": closed,
        "filtered_boxes": filtered_boxes,
        "top_candidates": top_candidates
    }
