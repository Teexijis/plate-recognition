from typing import Literal

from pydantic import BaseModel, Field

Detector = Literal["classical", "yolo"]
Box = tuple[float, float, float, float]
CharacterBox = tuple[int, int, int, int]
Point = tuple[float, float]

class ProcessRequest(BaseModel):
    image_id: str
    detector: Detector = "yolo"
    use_geometry: bool = True

class DatasetImage(BaseModel):
    image_id: str
    filename: str
    preview_url: str


class DetectionCandidate(BaseModel):
    box: Box = Field(description="Координаты x1, y1, x2, y2 на исходном изображении.")
    score: float
    cropped_plate: str | None


class Detection(BaseModel):
    candidates: list[DetectionCandidate]


class ClassicalDetection(Detection):
    gray: str | None
    blurred: str | None
    normalized: str | None
    threshold: int | None
    binary: str | None
    opened: str | None
    closed: str | None
    filtered_boxes: list[Box] | None


class Side(BaseModel):
    rho: float
    theta: float = Field(description="Угол нормали в радианах.")
    votes: int


class PlateSides(BaseModel):
    top: Side
    bottom: Side
    left: Side
    right: Side


class SegmentedChar(BaseModel):
    bbox: CharacterBox = Field(description="Координаты x, y, ширина, высота в каноническом изображении.")
    zone: Literal["main", "region"]


class OCRDebug(BaseModel):
    gray_canonical: str | None
    corrected: str | None
    binary: str | None
    cleaned_binary: str | None
    segmented_chars: list[SegmentedChar] | None


class CharPrediction(BaseModel):
    char: str
    score: float = Field(description="Оценка сходства с выбранным символом.")
    bbox: CharacterBox = Field(description="Координаты x, y, ширина, высота в каноническом изображении.")
    normalized_mask: str | None


class OCRResult(BaseModel):
    text: str
    mean_similarity: float = Field(description="Средняя оценка сходства распознанных символов.")
    char_predictions: list[CharPrediction]
    debug: OCRDebug


class PlateResult(DetectionCandidate):
    edges: str | None
    sides: PlateSides | None
    corners: tuple[Point, Point, Point, Point] | None = Field(
        description="Углы вырезанного номера по часовой стрелке, начиная с верхнего левого.",
    )
    rectified_plate: str | None
    geometry_success: bool
    ocr_result: OCRResult


class ProcessResult(BaseModel):
    detector: Detector
    classical_detection: ClassicalDetection
    yolo_detection: Detection
    plates: list[PlateResult]
