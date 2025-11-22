# inner_cameras/yolo_detector.py
from ultralytics import YOLO

class YOLOFaceDetector:
    def __init__(self, model_path="models/yolov8n-face-lindevs.pt"):
        self.model = YOLO(model_path)

    def detect_faces(self, image):
        """
        Returns a list of bounding boxes [x1, y1, x2, y2] for detected faces.
        """
        results = self.model(image)
        boxes = []
        for r in results:
            for box in r.boxes.xyxy:
                boxes.append([int(coord) for coord in box])
        return boxes
