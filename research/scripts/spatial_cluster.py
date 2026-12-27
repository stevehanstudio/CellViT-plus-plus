#!/usr/bin/env python3
"""Spatial clustering helpers using physical coordinates."""

from __future__ import annotations

import numpy as np


def pairwise_distances(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    delta = pts[:, None, :] - pts[None, :, :]
    return np.sqrt(np.sum(delta * delta, axis=2))


def dbscan_labels(points: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    """Cluster points with DBSCAN. Noise points receive label -1."""
    pts = np.asarray(points, dtype=float)
    n = len(pts)
    labels = np.full(n, -1, dtype=int)
    if n == 0:
        return labels
    distances = pairwise_distances(pts)
    neighbors = [np.flatnonzero(distances[i] <= eps) for i in range(n)]
    visited = np.zeros(n, dtype=bool)
    cluster_id = 0
    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        if len(neighbors[i]) < min_samples:
            continue
        labels[i] = cluster_id
        seeds = list(neighbors[i])
        j = 0
        while j < len(seeds):
            idx = seeds[j]
            if not visited[idx]:
                visited[idx] = True
                if len(neighbors[idx]) >= min_samples:
                    for nb in neighbors[idx]:
                        if nb not in seeds:
                            seeds.append(int(nb))
            if labels[idx] < 0:
                labels[idx] = cluster_id
            j += 1
        cluster_id += 1
    return labels


def neighborhood_counts_excluding_self(points: np.ndarray, radius: float) -> np.ndarray:
    distances = pairwise_distances(points)
    np.fill_diagonal(distances, np.inf)
    return np.sum(distances <= radius, axis=1).astype(int)


def nearest_neighbor_distances(points: np.ndarray) -> np.ndarray:
    distances = pairwise_distances(points)
    np.fill_diagonal(distances, np.inf)
    if len(points) == 0:
        return np.array([], dtype=float)
    return np.min(distances, axis=1)
