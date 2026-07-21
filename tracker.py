from deep_sort_realtime.deepsort_tracker import DeepSort
import config


class VehicleTracker:

    def __init__(self):

        print("Loading DeepSORT Tracker...")

        self.tracker = DeepSort(
            max_age=config.MAX_TRACK_AGE,
            n_init=config.MIN_TRACK_HITS,
            max_cosine_distance=config.MAX_COSINE_DISTANCE,
            max_iou_distance=config.MAX_IOU_DISTANCE,
            nn_budget=config.NN_BUDGET,
            nms_max_overlap=config.NMS_MAX_OVERLAP,
        )

        print("DeepSORT Loaded Successfully.")

    def update(self, detections, frame):

        """
        detections format:
        [
            ([x, y, w, h], confidence, class_name),
            ...
        ]
        """

        tracks = self.tracker.update_tracks(
            detections,
            frame=frame
        )

        return tracks
