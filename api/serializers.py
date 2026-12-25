from base64 import b64encode
from io import BytesIO

import numpy as np
from PIL import Image

from src.geometry.crop import crop_plate
from src.pipeline import OCRResult
from src.segmentation import SegmentationResult


# Преобразование массива пикселей в PNG
def image_to_data_url(image, binary: bool = False) -> str | None:
    if image is None or image.size == 0:
        return None

    pixels = image

    # Преобразование бинарной маски 0/1 в 0/255
    if binary and pixels.max() <= 1:
        pixels = pixels.astype(np.uint8) * 255

    if pixels.dtype != np.uint8:
        pixels = np.rint(pixels).clip(0, 255).astype(np.uint8)

    buffer = BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")

    encoded_png = b64encode(buffer.getvalue()).decode("ascii")

    return "data:image/png;base64," + encoded_png


# Результаты обнаружения номеров
def serialize_detection(image, candidates: list) -> dict:
    serialized_candidates = []

    for box, score in candidates:
        cropped_plate = crop_plate(image, box)

        candidate = {
            "box": [float(value) for value in box],
            "score": float(score),
            "cropped_plate": image_to_data_url(cropped_plate),
        }

        serialized_candidates.append(candidate)

    return {"candidates": serialized_candidates}


# Результаты сегментации и распознавания
def serialize_ocr(result: OCRResult) -> dict:
    debug = result.debug
    segmentation = debug.get("segmentation")

    segmented_chars = None

    if isinstance(segmentation, SegmentationResult):
        segmented_chars = []

        for char in segmentation.chars:
            segmented_chars.append({
                "bbox": [int(value) for value in char.bbox],
                "zone": char.zone,
            })

    char_predictions = []

    for prediction in result.char_predictions:
        char_predictions.append({
            "char": prediction.char,
            "score": float(prediction.score),
            "bbox": [int(value) for value in prediction.bbox],
            "normalized_mask": image_to_data_url(
                prediction.normalized_mask, binary=True
            ),
        })

    ocr_debug = {
        "gray_canonical": image_to_data_url(debug.get("gray_canonical")),
        "corrected": image_to_data_url(debug.get("corrected")),
        "binary": image_to_data_url(debug.get("binary"), binary=True),
        "cleaned_binary": image_to_data_url(
            debug.get("cleaned_binary"), binary=True
        ),
        "segmented_chars": segmented_chars,
    }

    return {
        "text": result.text,
        "mean_similarity": float(result.confidence),
        "char_predictions": char_predictions,
        "debug": ocr_debug,
    }


# Параметры прямых, найденных преобразованием Хафа
def serialize_sides(sides: dict | None) -> dict | None:
    if sides is None:
        return None

    serialized_sides = {}

    for name, (rho, theta, votes) in sides.items():
        serialized_sides[name] = {
            "rho": float(rho),
            "theta": float(theta),
            "votes": int(votes),
        }

    return serialized_sides


# Результаты обработки одного номера
def serialize_plate(plate: dict) -> dict:
    corners = plate.get("corners")

    if corners is not None:
        corners = np.asarray(corners).tolist()

    return {
        "box": [float(value) for value in plate["box"]],
        "score": float(plate["score"]),
        "cropped_plate": image_to_data_url(plate.get("cropped_plate")),
        "edges": image_to_data_url(plate.get("edges"), binary=True),
        "sides": serialize_sides(plate.get("sides")),
        "corners": corners,
        "rectified_plate": image_to_data_url(plate.get("rectified_plate")),
        "geometry_success": bool(plate["geometry_success"]),
        "ocr_result": serialize_ocr(plate["ocr_result"]),
    }


# Общий ответ
def serialize_result(image, result: dict) -> dict:
    classical = result["classical_detection"]

    threshold = classical.get("threshold")

    if threshold is not None:
        threshold = int(threshold)

    filtered_boxes = classical.get("filtered_boxes")

    if filtered_boxes is not None:
        filtered_boxes = np.asarray(filtered_boxes).tolist()

    classical_detection = serialize_detection(
        image, classical["top_candidates"]
    )

    classical_detection["gray"] = image_to_data_url(classical.get("gray"))
    classical_detection["blurred"] = image_to_data_url(classical.get("blurred"))
    classical_detection["normalized"] = image_to_data_url(classical.get("normalized"))
    classical_detection["threshold"] = threshold
    classical_detection["binary"] = image_to_data_url(classical.get("binary"), binary=True)
    classical_detection["opened"] = image_to_data_url(classical.get("opened"), binary=True)
    classical_detection["closed"] = image_to_data_url(classical.get("closed"), binary=True)
    classical_detection["filtered_boxes"] = filtered_boxes

    yolo_detection = serialize_detection(image, result["yolo_detection"])

    plates = []

    for plate in result["plates"]:
        plates.append(serialize_plate(plate))

    return {
        "detector": result["detector"],
        "classical_detection": classical_detection,
        "yolo_detection": yolo_detection,
        "plates": plates,
    }
