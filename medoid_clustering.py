import numpy as np
from scipy.spatial.distance import cdist

import main
from clustering_utils import DistanceMatrix


def medoid_method(points, k, chunk_size=256):
    points = np.asarray(points, dtype=float)
    n = len(points)
    if k < 1 or k > n:
        raise ValueError("k is out of range")

    matrix = DistanceMatrix(points)
    cluster_ids = np.arange(n, dtype=np.int64)
    clusters = {i: np.asarray([i], dtype=np.int32) for i in range(n)}
    distance_sums = {i: np.zeros(1) for i in range(n)}
    next_id = n

    while len(matrix.active_slots) > k:
        slot_a, slot_b = matrix.closest_pair()
        id_a = int(cluster_ids[slot_a])
        id_b = int(cluster_ids[slot_b])
        members_a = clusters[id_a]
        members_b = clusters[id_b]
        cross_a = np.zeros(len(members_a))
        cross_b = np.zeros(len(members_b))

        for start in range(0, len(members_a), chunk_size):
            end = min(start + chunk_size, len(members_a))
            distances = cdist(points[members_a[start:end]], points[members_b])
            cross_a[start:end] = distances.sum(axis=1)
            cross_b += distances.sum(axis=0)

        members = np.concatenate((members_a, members_b))
        sums = np.concatenate((distance_sums[id_a] + cross_a, distance_sums[id_b] + cross_b))
        medoid_index = int(members[np.argmin(sums)])
        new_center = points[medoid_index].copy()

        clusters[next_id] = members
        distance_sums[next_id] = sums
        del clusters[id_a], clusters[id_b]
        del distance_sums[id_a], distance_sums[id_b]
        cluster_ids[slot_a] = next_id
        matrix.merge(slot_a, slot_b, new_center)
        next_id += 1

    centers = {
        int(cluster_ids[slot]): matrix.centers[slot].copy()
        for slot in matrix.active_slots
    }
    clusters = {cluster_id: clusters[cluster_id] for cluster_id in centers}

    return points, clusters, centers


if __name__ == "__main__":
    from plot_generator import generate_plot_clusters

    points = main.generate_points(next_points=9980)
    points, clusters, centers = medoid_method(points, 20)
    generate_plot_clusters(clusters, centers, points, "Medoid clustering")
