from ultralytics import YOLO
import config


class VehicleDetector:

    def __init__(self):

        print("Loading YOLO Model...")

        self.model = YOLO(config.MODEL_PATH)
        model_names = self.model.names
        names_to_ids = model_names.items() if isinstance(model_names, dict) else enumerate(model_names)
        self.allowed_class_ids = [
            class_id
            for class_id, class_name in names_to_ids
            if str(class_name).lower() in config.ALLOWED_CLASSES
        ]

        print("Model Loaded Successfully.")

    def detect(self, frame):

        results = self.model(
           frame,
           conf=config.CONFIDENCE_THRESHOLD,
           imgsz=config.IMAGE_SIZE,
           iou=config.IOU_THRESHOLD,
           classes=self.allowed_class_ids or None,
           agnostic_nms=False,
           verbose=False
        )

        return results
