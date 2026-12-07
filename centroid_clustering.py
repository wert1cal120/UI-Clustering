import numpy as np

import main
from clustering_utils import DistanceMatrix


def centroid_method(points, k):
    points = np.asarray(points, dtype=float)
    n = len(points)
    if k < 1 or k > n:
        raise ValueError("k is out of range")

    matrix = DistanceMatrix(points)
    sizes = np.ones(n, dtype=np.int64)
    cluster_ids = np.arange(n, dtype=np.int64)
    children = {}
    next_id = n

    while len(matrix.active_slots) > k:
        slot_a, slot_b = matrix.closest_pair()
        size = sizes[slot_a] + sizes[slot_b]
        center = (
            matrix.centers[slot_a] * sizes[slot_a]
            + matrix.centers[slot_b] * sizes[slot_b]
        ) / size

        children[next_id] = (int(cluster_ids[slot_a]), int(cluster_ids[slot_b]))
        sizes[slot_a] = size
        cluster_ids[slot_a] = next_id
        matrix.merge(slot_a, slot_b, center)
        next_id += 1

    roots = cluster_ids[matrix.active_slots]
    centers = {
        int(cluster_id): matrix.centers[slot].copy()
        for slot, cluster_id in zip(matrix.active_slots, roots)
    }
    clusters = {}
    for root in roots:
        members = []
        stack = [int(root)]
        while stack:
            current = stack.pop()
            if current in children:
                stack.extend(children[current])
            else:
                members.append(current)
        clusters[int(root)] = members

    return points, clusters, centers


if __name__ == "__main__":
    from plot_generator import generate_plot_clusters

    points = main.generate_points()
    points, clusters, centers = centroid_method(points, 20)
    generate_plot_clusters(clusters, centers, points, "Centroid clustering")
