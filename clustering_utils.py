import numpy as np
from scipy.spatial.distance import cdist


class DistanceMatrix:
    def __init__(self, points, chunk_size=256):
        self.size = len(points)
        self.values = np.empty((self.size, self.size), dtype=np.float32)
        self.centers = np.asarray(points, dtype=float).copy()

        for start in range(0, self.size, chunk_size):
            end = min(start + chunk_size, self.size)
            self.values[start:end] = cdist(self.centers[start:end], self.centers).astype(np.float32)

        rows = np.arange(self.size)
        self.values[rows, rows] = np.inf
        self.active_slots = rows.astype(np.int32)
        self.nearest_slots = np.argmin(self.values, axis=1).astype(np.int32)
        self.nearest_distances = self.values[rows, self.nearest_slots].copy()

    def closest_pair(self):
        active_distances = self.nearest_distances[self.active_slots]
        row = int(np.argmin(active_distances))
        slot_a = int(self.active_slots[row])
        return slot_a, int(self.nearest_slots[slot_a])

    def merge(self, slot_a, slot_b, new_center):
        self.active_slots = self.active_slots[self.active_slots != slot_b]
        self.centers[slot_a] = new_center
        self.values[slot_b, :] = np.inf
        self.values[:, slot_b] = np.inf

        other_slots = self.active_slots[self.active_slots != slot_a]
        new_distances = np.linalg.norm(self.centers[other_slots] - new_center, axis=1).astype(np.float32)
        self.values[slot_a, other_slots] = new_distances
        self.values[other_slots, slot_a] = new_distances
        self.values[slot_a, slot_a] = np.inf

        if len(other_slots) == 0:
            self.nearest_slots[slot_a] = slot_a
            self.nearest_distances[slot_a] = np.inf
            self.nearest_slots[slot_b] = -1
            self.nearest_distances[slot_b] = np.inf
            return

        invalid = (self.nearest_slots[other_slots] == slot_a) | (self.nearest_slots[other_slots] == slot_b)
        valid_slots = other_slots[~invalid]
        better = self.values[valid_slots, slot_a] < self.nearest_distances[valid_slots]
        better_slots = valid_slots[better]
        self.nearest_slots[better_slots] = slot_a
        self.nearest_distances[better_slots] = self.values[better_slots, slot_a]

        for slot in other_slots[invalid]:
            row = self.values[slot, self.active_slots]
            index = int(np.argmin(row))
            self.nearest_slots[slot] = self.active_slots[index]
            self.nearest_distances[slot] = row[index]

        row = self.values[slot_a, self.active_slots]
        index = int(np.argmin(row))
        self.nearest_slots[slot_a] = self.active_slots[index]
        self.nearest_distances[slot_a] = row[index]
        self.nearest_slots[slot_b] = -1
        self.nearest_distances[slot_b] = np.inf

