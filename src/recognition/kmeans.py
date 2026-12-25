import numpy as np


def _kmeans_plus_plus_init(data, k, rng):
    num_samples = data.shape[0]
    num_features = data.shape[1]
    centers = np.zeros((k, num_features), dtype=np.float32)

    first_idx = int(rng.integers(0, num_samples))
    centers[0] = data[first_idx]
    min_sq_dist = np.sum((data - centers[0]) ** 2, axis=1)

    for cluster_idx in range(1, k):
        total = float(np.sum(min_sq_dist))
        if total <= 1e-12:
            chosen = int(rng.integers(0, num_samples))
        else:
            probs = min_sq_dist / total
            chosen = int(rng.choice(num_samples, p=probs))

        centers[cluster_idx] = data[chosen]
        sq_dist = np.sum((data - centers[cluster_idx]) ** 2, axis=1)
        min_sq_dist = np.minimum(min_sq_dist, sq_dist)

    return centers


def kmeans_numpy(data, n_clusters, max_iter=40, n_init=3, tol=1e-4, seed=42):
    points = np.asarray(data, dtype=np.float32)
    num_samples = points.shape[0]
    num_features = points.shape[1]

    k = int(n_clusters)
    if k < 1:
        k = 1
    if k > num_samples:
        k = num_samples

    if k == 1:
        center = np.mean(points, axis=0, keepdims=True)
        labels = np.zeros(num_samples, dtype=np.int32)
        inertia = float(np.sum((points - center) ** 2))
        return center, labels, inertia

    rng = np.random.default_rng(seed)
    best_centers = np.zeros((k, num_features), dtype=np.float32)
    best_labels = np.zeros(num_samples, dtype=np.int32)
    best_inertia = float("inf")

    runs = max(1, n_init)
    for _ in range(runs):
        centers = _kmeans_plus_plus_init(points, k, rng)
        labels = np.zeros(num_samples, dtype=np.int32)

        for _ in range(max_iter):
            dists = np.zeros((num_samples, k), dtype=np.float32)
            for ci in range(k):
                diff = points - centers[ci]
                dists[:, ci] = np.sum(diff * diff, axis=1)

            new_labels = np.argmin(dists, axis=1).astype(np.int32)
            new_centers = np.zeros_like(centers)

            for ci in range(k):
                members = points[new_labels == ci]
                if len(members) > 0:
                    new_centers[ci] = np.mean(members, axis=0)
                else:
                    min_dists = np.min(dists, axis=1)
                    farthest = int(np.argmax(min_dists))
                    new_centers[ci] = points[farthest]

            max_shift = 0.0
            for ci in range(k):
                shift = float(np.linalg.norm(new_centers[ci] - centers[ci]))
                if shift > max_shift:
                    max_shift = shift

            centers = new_centers
            labels = new_labels
            if max_shift < tol:
                break

        inertia = 0.0
        for i in range(num_samples):
            diff = points[i] - centers[labels[i]]
            inertia += float(np.sum(diff * diff))

        if inertia < best_inertia:
            best_inertia = inertia
            best_centers = centers.copy()
            best_labels = labels.copy()

    return best_centers, best_labels, best_inertia
