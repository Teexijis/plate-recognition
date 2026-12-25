import numpy as np
from PIL import Image


def load_image(image_path):
    with Image.open(image_path) as image:
        return np.array(image.convert("RGB"), dtype=np.uint8)
