class ClassManager:

    def __init__(self):
        self.track_classes = {}
        self.class_scores = {}

    def get_class(self, track_id):
        return self.track_classes.get(track_id)

    def update_class(self, track_id, class_name, confidence=1.0):
        """Stabilise labels across short detector misses and noisy detections."""
        if class_name and class_name != "unknown":
            scores = self.class_scores.setdefault(track_id, {})
            scores[class_name] = scores.get(class_name, 0.0) + max(0.0, confidence)
            self.track_classes[track_id] = max(scores, key=scores.get)

        return self.track_classes.get(track_id, "unknown")
