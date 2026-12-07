from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import main


def generate_plot_points(points, title="Generated points", save_path=None, show=True):
    fig, ax = plt.subplots(figsize=(12, 9))
    ax.scatter(points[:, 0], points[:, 1], s=5, color="black")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def generate_plot_clusters(clusters, centers, points, title="Clusters", save_path=None, show=True):
    fig, ax = plt.subplots(figsize=(12, 9))
    colors = plt.get_cmap("tab20")

    for color_index, (cluster_id, point_indices) in enumerate(clusters.items()):
        indices = np.asarray(point_indices, dtype=int)
        cluster_points = points[indices]
        color = colors(color_index % 20)
        ax.scatter(
            cluster_points[:, 0],
            cluster_points[:, 1],
            s=5,
            color=color,
            label=f"Cluster {color_index + 1}",
        )
        ax.scatter(centers[cluster_id][0], centers[cluster_id][1], marker="x", s=70, color="black")

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(markerscale=2)
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    generate_plot_points(main.generate_points())
