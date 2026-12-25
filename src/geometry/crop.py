import math

# вырезание номера по координатам рамки с дополнительными отступами
def crop_plate(image, box, padding=0.1):
    height, width = image.shape[:2]

    x1, y1, x2, y2 = box

    box_width = x2 - x1
    box_height = y2 - y1

    pad_x = box_width * padding
    pad_y = box_height * padding

    x1 = max(0, math.floor(x1 - pad_x))
    y1 = max(0, math.floor(y1 - pad_y))

    x2 = min(width, math.ceil(x2 + pad_x))
    y2 = min(height, math.ceil(y2 + pad_y))

    plate = image[y1:y2, x1:x2].copy()

    return plate