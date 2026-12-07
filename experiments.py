import csv
import time
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

import main
from centroid_clustering import centroid_method
from medoid_clustering import medoid_method
from plot_generator import generate_plot_clusters


def evaluate_clusters(points, clusters, centers):
    averages = {}
    for cluster_id, point_indices in clusters.items():
        cluster_points = points[np.asarray(point_indices, dtype=int)]
        distances = np.linalg.norm(cluster_points - centers[cluster_id], axis=1)
        averages[cluster_id] = float(distances.mean())

    maximum = max(averages.values())
    return maximum, maximum <= 500, averages


def run_experiments(trials=3, k_values=(20,), output_dir="results", show_plots=False):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []

    for trial in range(trials):
        seed = main.SEED + trial
        all_points = main.generate_points(seed=seed)

        for k in k_values:
            for name, method, points in (
                ("centroid", centroid_method, all_points),
                ("medoid", medoid_method, all_points[:10000]),
            ):
                started = time.perf_counter()
                points, clusters, centers = method(points, k)
                seconds = time.perf_counter() - started
                max_average, success, averages = evaluate_clusters(points, clusters, centers)

                image_path = output_dir / f"{name}_trial_{trial + 1}_k_{k}.png"
                generate_plot_clusters(
                    clusters,
                    centers,
                    points,
                    f"{name.title()} clustering, trial {trial + 1}, k={k}",
                    image_path,
                    show_plots,
                )

                results.append(
                    {
                        "trial": trial + 1,
                        "seed": seed,
                        "method": name,
                        "points": len(points),
                        "k": k,
                        "seconds": round(seconds, 2),
                        "max_cluster_average_distance": round(max_average, 2),
                        "successful": success,
                        "plot": str(image_path),
                    }
                )
                print(results[-1])

    csv_path = output_dir / "results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print(f"Saved results to {csv_path}")
    return results


if __name__ == "__main__":
    run_experiments()
