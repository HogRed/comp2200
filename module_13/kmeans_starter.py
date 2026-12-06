# ================================================================================
#  K-Means Clustering from Scratch
#  COMP-2200: Intro to Machine Learning
#
# Name:
# Date:
# ================================================================================

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs, make_moons
from sklearn.cluster import KMeans

# ==============================================================================
# SETUP
# ==============================================================================


# ==============================================================================
# PART 1 --- BUILDING BLOCKS
# ==============================================================================
# K-Means is just four small pieces. Master these and the rest is free.
# ==============================================================================


def euclidean_distance(a, b):
    """Compute the Euclidean distance between two 1-D points.

    d(a, b) = sqrt( sum_j (a_j - b_j)^2 )"""
    pass


def initialize_centroids(X, k, rng):
    """Choose k starting centroids by picking k rows of X at random,
    WITHOUT replacement."""
    pass


def assign_clusters(X, centroids):
    """For every point in X, find the index of the nearest centroid."""
    pass


def update_centroids(X, labels, k, old_centroids):
    """Recompute each centroid as the MEAN of the points currently assigned
    to it."""
    pass


def compute_inertia(X, labels, centroids):
    """Within-cluster sum of squares --- aka WCSS, aka inertia, aka J.

    J = sum_j sum_{x_i in S_j} ||x_i - mu_j||^2"""
    pass


# ==============================================================================
# PART 2 --- FULL ALGORITHM
# ==============================================================================
# Now we assemble the pieces into Lloyd's algorithm.
# ==============================================================================


def kmeans(X, k, rng, max_iter=100, tol=1e-6):
    """Lloyd's algorithm for K-Means clustering."""
    pass


def plot_clusters(X, labels, centroids, title="K-Means result"):
    """Convenience wrapper for the scatter-plot-with-centroids pattern."""
    pass


def demo_part2():
    """Part 2.1 + 2.2 --- run K-Means with k=4 on the well-behaved blobs."""
    pass


# ==============================================================================
# PART 3 --- ELBOW METHOD
# ==============================================================================


def demo_part3():
    """Part 3 --- elbow plot from k=1 to k=10."""
    pass


# ==============================================================================
# PART 4 --- CONFRONTING THE PITFALLS
# ==============================================================================
# Each subsection makes one lecture pitfall painfully concrete.
# ==============================================================================


def demo_part4_1_init_sensitivity():
    """4.1 --- different random seeds produce different final inertias."""
    pass


def demo_part4_2_feature_scale():
    """4.2 --- what happens when one feature dominates the distance metric."""
    pass


def demo_part4_3_outlier():
    """4.3 --- a single outlier pulls a centroid off course."""
    pass


def demo_part4_4_moons():
    """4.4 --- K-Means' spherical assumption fails on non-convex clusters."""
    pass


# ==============================================================================
# PART 5 --- SANITY CHECK AGAINST SCIKIT-LEARN
# ==============================================================================


def demo_part5_sklearn_check():
    """Compare our implementation to sklearn's."""
    pass


# ==============================================================================
# MAIN ENTRY POINT
# ==============================================================================
if __name__ == "__main__":
    demo_part2()
    demo_part3()
    demo_part4_1_init_sensitivity()
    demo_part4_2_feature_scale()
    demo_part4_3_outlier()
    demo_part4_4_moons()
    demo_part5_sklearn_check()

    print("\n" + "=" * 60)
    print("Done!")
