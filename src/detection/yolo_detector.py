from ultralytics import YOLO


class YOLODetector:
    def __init__(self, model_path):
        self.model = YOLO(model_path)

    def detect_plates(self, image, conf=0.25):
        image_bgr = image[:, :, ::-1].copy()

        results = self.model.predict(source=image_bgr, conf=conf, imgsz=640, device="cpu", verbose=False)
        boxes = results[0].boxes.xyxy.cpu().numpy()
        scores = results[0].boxes.conf.cpu().numpy()

        detections = []

        for box, score in zip(boxes, scores):
            x_min, y_min, x_max, y_max = box

            coordinates = (
                float(x_min),
                float(y_min),
                float(x_max),
                float(y_max)
            )

            detections.append((coordinates, float(score)))

        return detections