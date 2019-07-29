"""KMeans clustering implementation."""

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import numpy as np


def find_optimal_clusters(X, max_k=10):
    inertias = []
    silhouettes = []
    for k in range(2, max_k + 1):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X, labels))
    return inertias, silhouettes


def run_clustering(X, n_clusters=4):
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = km.fit_predict(X)
    score = silhouette_score(X, labels)
    return labels, km.cluster_centers_, score
