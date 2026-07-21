class DetectionMatcher:

    @staticmethod
    def calculate_iou(boxA, boxB):

        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])

        interWidth = max(0, xB - xA)
        interHeight = max(0, yB - yA)

        interArea = interWidth * interHeight

        areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

        union = areaA + areaB - interArea

        if union == 0:
            return 0

        return interArea / union

    @staticmethod
    def get_class_name(track_box, detections, min_iou=0.20):

        best_iou = 0
        matched_class = None

        for det in detections:

            iou = DetectionMatcher.calculate_iou(
                track_box,
                det["box"]
            )

            if iou >= min_iou and iou > best_iou:

                best_iou = iou
                matched_class = det["class_name"]

        return matched_class
