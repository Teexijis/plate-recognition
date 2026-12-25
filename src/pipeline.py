from __future__ import annotations
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from src.detection.detector import detect_plates
from src.detection.yolo_detector import YOLODetector

from src.geometry.crop import crop_plate
from src.geometry.rectification import preprocess_plate, rectify_plate

from src.preprocessing import (
    BinarizationMethod,
    HistogramStats,
    IlluminationMethod,
    analyze_histogram,
    apply_binarization,
    apply_illumination_correction,
    to_grayscale,
)

from src.recognition import (
    CharPrediction,
    SimilarityMetric,
    TemplateBank,
    TemplateMatcher,
    build_synthetic_template_bank,
)

from src.segmentation import (
    CANONICAL_PLATE_SIZE,
    SegmentationResult,
    resize_plate_canonical,
    segment_plate_characters,
)


@dataclass
class OCRResult:
    text: str
    confidence: float
    char_predictions: list[CharPrediction]
    histogram_stats: HistogramStats
    elapsed_ms: float
    debug: dict[str, object] = field(default_factory=dict)


class PlateOCRRecognizer:
    def __init__(
        self,
        template_bank: TemplateBank | None = None,
        illumination_method: IlluminationMethod = "auto_gamma_clahe",
        binarization_method: BinarizationMethod = "sauvola",
        similarity_metric: SimilarityMetric = "combined",
        use_multi_prototype: bool = True,
        use_syntax_constraints: bool = True,
        canonical_size: tuple[int, int] = CANONICAL_PLATE_SIZE,
        channel_order: Literal["rgb", "bgr"] = "rgb",
    ) -> None:
        self.template_bank = (
            template_bank or build_synthetic_template_bank()
        )

        self.illumination_method = illumination_method
        self.binarization_method = binarization_method
        self.canonical_size = canonical_size
        self.channel_order = channel_order

        self.matcher = TemplateMatcher(
            bank=self.template_bank,
            metric=similarity_metric,
            use_multi_prototype=use_multi_prototype,
            use_syntax_constraints=use_syntax_constraints,
        )

    @classmethod
    def from_template_file(
        cls,
        template_path: str | Path,
        **kwargs: Any,
    ) -> PlateOCRRecognizer:
        bank = TemplateBank.load(template_path)

        return cls(template_bank=bank, **kwargs)

    def recognize(
        self,
        plate_image: np.ndarray,
        return_debug: bool = False,
    ) -> OCRResult:
        t0 = time.perf_counter()

        gray_raw = to_grayscale(
            plate_image,
            channel_order=self.channel_order
        )

        hist_stats = analyze_histogram(gray_raw)

        gray_canonical = resize_plate_canonical(
            gray_raw,
            self.canonical_size
        )

        corrected = apply_illumination_correction(
            gray_canonical,
            method=self.illumination_method
        )

        binary = apply_binarization(
            corrected,
            method=self.binarization_method,
            invert=True
        )

        seg_res: SegmentationResult = segment_plate_characters(
            binary
        )

        preds = self.matcher.recognize_chars(seg_res.chars)

        text = "".join(p.char for p in preds)

        confidence = (
            float(np.mean([p.score for p in preds]))
            if preds else 0.0
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        debug: dict[str, object] = {}

        if return_debug:
            debug = {
                "gray_canonical": gray_canonical,
                "corrected": corrected,
                "binary": binary,
                "cleaned_binary": seg_res.cleaned_binary,
                "divider_x": seg_res.divider_x,
                "region_bottom_y": seg_res.region_bottom_y,
                "segmentation": seg_res,
            }

        return OCRResult(
            text=text,
            confidence=confidence,
            char_predictions=preds,
            histogram_stats=hist_stats,
            elapsed_ms=elapsed_ms,
            debug=debug,
        )


class LicensePlatePipeline:
    def __init__(
        self,
        model_path: str | Path = "models/yolov8n_russian_plates.pt",
        template_path: str | Path = "models/russian_plate_templates.npz",
    ):
        self.yolo_detector = YOLODetector(model_path)
        self.recognizer = PlateOCRRecognizer.from_template_file(template_path)

    def process_plate(self, image, box, score, use_geometry=True):
        plate = crop_plate(image, box)
        if plate.size == 0:
            raise ValueError("Получено пустое изображение номера")
        edges = None
        sides = None
        corners = None
        rectified_plate = plate
        geometry_success = False
        if use_geometry:
            geometry = preprocess_plate(plate)
            edges = geometry["edges"]
            sides = geometry["sides"]
            corners = geometry["corners"]

            if corners is not None:
                try:
                    rectified_plate = rectify_plate(plate, corners)
                    geometry_success = True
                except np.linalg.LinAlgError:
                    rectified_plate = plate

        ocr_result = self.recognizer.recognize(rectified_plate, return_debug=True)

        return {
            "box": box,
            "score": float(score),
            "cropped_plate": plate,
            "edges": edges,
            "sides": sides,
            "corners": corners,
            "rectified_plate": rectified_plate,
            "geometry_enabled": use_geometry,
            "geometry_success": geometry_success,
            "ocr_result": ocr_result,
        }

    def process(self, image, detector: Literal["classical", "yolo"] = "yolo", use_geometry=True):
        classical_result = detect_plates(image)
        yolo_result = self.yolo_detector.detect_plates(image)

        if detector == "classical":
            candidates = classical_result["top_candidates"]
        else:
            candidates = yolo_result

        plates = []

        for box, score in candidates:
            plate_result = self.process_plate(image, box, score, use_geometry=use_geometry)
            plates.append(plate_result)

        return {
            "detector": detector,
            "classical_detection": classical_result,
            "yolo_detection": yolo_result,
            "plates": plates,
        }
