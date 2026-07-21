class VehicleCounter:

    def __init__(self, debug=False):

        self.debug = debug

        # Already counted vehicle IDs
        self.counted_ids = set()

        # Previous center positions
        self.previous_centers = {}

        # Track ID -> Vehicle Class
        self.track_classes = {}

        # Total Count
        self.total_count = 0

        # Individual Counts
        self.car_count = 0
        self.bus_count = 0
        self.truck_count = 0
        self.motorcycle_count = 0

    def update(self, track_id, class_name, cx, cy, line_y):

        crossed_line = False

        # Save class name for this track
        self.track_classes[track_id] = class_name

        if track_id in self.previous_centers:

            _, prev_cy = self.previous_centers[track_id]

            # Vehicle crossed line (Top -> Bottom)
            if prev_cy < line_y <= cy:

                if track_id not in self.counted_ids:

                    crossed_line = True
                    self.counted_ids.add(track_id)

                    self.total_count += 1

                    vehicle = class_name.lower()

                    if vehicle == "car":
                        self.car_count += 1

                    elif vehicle == "bus":
                        self.bus_count += 1

                    elif vehicle == "truck":
                        self.truck_count += 1

                    elif vehicle in ["motorcycle", "motorbike", "bike"]:
                        self.motorcycle_count += 1

        self.previous_centers[track_id] = (cx, cy)

        if self.debug:
            print(
                f"[COUNT DEBUG] Track ID = {track_id} | Crossed Line = "
                f"{'YES' if crossed_line else 'NO'} | Class = {class_name} | "
                f"Cars = {self.car_count} | Total = {self.total_count}"
            )

        return crossed_line

    # -----------------------------
    # Getter Functions
    # -----------------------------

    def get_total_count(self):
        return self.total_count

    def get_car_count(self):
        return self.car_count

    def get_bus_count(self):
        return self.bus_count

    def get_truck_count(self):
        return self.truck_count

    def get_motorcycle_count(self):
        return self.motorcycle_count
