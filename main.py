"""Customer Segmentation Kmeans."""

from src.preprocess import load_and_prepare
from src.clustering import find_optimal_clusters, run_clustering


def main():
    X, df, cols, scaler = load_and_prepare("data/dataset.csv")
    inertias, silhouettes = find_optimal_clusters(X)
    print("Silhouette scores:", [f"{s:.3f}" for s in silhouettes])

    labels, centers, score = run_clustering(X, n_clusters=4)
    print(f"\nOptimal clustering silhouette: {score:.3f}")
    print(f"Cluster sizes: {dict(zip(*np.unique(labels, return_counts=True)))}")


if __name__ == "__main__":
    main()
