from io import BytesIO
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from PIL import Image

from api.schemas import DatasetImage, ProcessRequest, ProcessResult
from api.serializers import serialize_result
from src.detection.dataset import load_image
from src.pipeline import LicensePlatePipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "data" / "detection"
MODELS_ROOT = PROJECT_ROOT / "models"


def load_dataset_index() -> dict:
    index = {}
    subset_path = DATASET_ROOT / "dev_subset.txt"
    entries = subset_path.read_text(encoding="utf-8-sig").splitlines()

    for i, entry in enumerate(entries, start=1):
        if entry.strip():
            image_path = (PROJECT_ROOT / entry.strip()).resolve()

            if not image_path.is_relative_to(DATASET_ROOT):
                raise RuntimeError("Некорректный путь к изображению.")

            index[str(i)] = image_path

    return index


dataset_index = load_dataset_index()

model_path = MODELS_ROOT / "yolov8n_russian_plates.pt"
template_path = MODELS_ROOT / "russian_plate_templates.npz"

for path in (model_path, template_path):
    if not path.is_file():
        raise FileNotFoundError(f"Файл не найден: {path}")

pipeline = LicensePlatePipeline(model_path=model_path, template_path=template_path)

pipeline_lock = Lock()

app = FastAPI(title="Распознавание автомобильных номеров")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"]
)


def load_dataset_image(image_id: str):
    image_path = dataset_index.get(image_id)

    if image_path is None or not image_path.is_file():
        raise HTTPException(404, "Изображение не найдено.")

    if not image_path.resolve().is_relative_to(DATASET_ROOT):
        raise HTTPException(404, "Изображение не найдено.")

    try:
        return load_image(image_path)
    except (OSError, ValueError) as error:
        raise HTTPException(500, "Не удалось прочитать изображение.") from error


@app.get("/api/dataset/images", response_model=list[DatasetImage])
def list_dataset_images():
    images = []

    for image_id, image_path in dataset_index.items():
        images.append(DatasetImage(
            image_id=image_id,
            filename=image_path.name,
            preview_url=f"/api/dataset/images/{image_id}"
        ))

    return images


@app.get(
    "/api/dataset/images/{image_id}",
    response_class=Response,
    responses={200: {"content": {"image/png": {}}}}
)
def preview_dataset_image(image_id: str):
    image = load_dataset_image(image_id)

    buffer = BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")

    return Response(content=buffer.getvalue(), media_type="image/png")


@app.post("/api/process", response_model=ProcessResult)
def process_image(data: ProcessRequest):
    image = load_dataset_image(data.image_id)

    with pipeline_lock:
        result = pipeline.process(image, detector=data.detector, use_geometry=data.use_geometry)

    return serialize_result(image, result)