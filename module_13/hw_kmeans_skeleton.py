"""
COMP-2200: Introduction to Machine Learning
Homework: K-Means Clustering from Scratch

In this assignment you will implement K-Means (Lloyd's algorithm) using only
NumPy, check it against the worked example from the lecture, use it to choose
k, and run into each of K-Means' pitfalls on purpose.

IMPORTANT: Do NOT use scikit-learn's KMeans in your own functions. You may use:
    - numpy (for all numerical operations)
    - matplotlib (for plotting)
    - sklearn.datasets  (make_blobs, make_moons -- for generating data ONLY)
    - sklearn.metrics.silhouette_score (in elbow_and_silhouette ONLY)
    - sklearn.cluster.KMeans (in compare_with_sklearn ONLY)

Author: [YOUR NAME HERE]
Date:   [DATE]
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import silhouette_score


# =============================================================================
# DATA: THE WORKED EXAMPLE FROM THE LECTURE (do not modify)
# =============================================================================
# The six points from the "Worked Example" slides, with the same starting
# centroids (mu1 = A, mu2 = D). Your kmeans() must reproduce the slides.

WORKED_POINTS = np.array([
    [1.0, 1.0],   # A
    [1.5, 2.0],   # B
    [3.0, 4.0],   # C
    [5.0, 7.0],   # D
    [3.5, 5.0],   # E
    [4.5, 5.0],   # F
])
WORKED_NAMES = ["A", "B", "C", "D", "E", "F"]
WORKED_INIT = np.array([
    [1.0, 1.0],   # mu1 starts at A
    [5.0, 7.0],   # mu2 starts at D
])


# =============================================================================
# PART 1: BUILDING BLOCKS
# =============================================================================
# K-Means is four small pieces. Get these right and Part 2 is easy.
# =============================================================================

def euclidean_distance(a, b):
    """
    Compute the Euclidean distance between two points.

        d(a, b) = sqrt( sum_j (a_j - b_j)^2 )

    Parameters
    ----------
    a, b : np.ndarray, shape (n_features,)

    Returns
    -------
    float
    """
    # YOUR CODE HERE
    # --------------

    # Hint: subtract, square, sum, square root -- one line with NumPy.
    # Wrap the result in float(...) so you return a plain number.

    pass  # Remove this line

    # --------------
    # END YOUR CODE


def initialize_centroids(X, k, rng):
    """
    Choose k starting centroids by picking k DIFFERENT rows of X at random.

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, n_features)
    k : int
        Number of clusters.
    rng : np.random.Generator
        Random number generator, e.g. np.random.default_rng(42).
        Always draw randomness from rng so results are reproducible.

    Returns
    -------
    np.ndarray, shape (k, n_features), dtype float
    """
    # YOUR CODE HERE
    # --------------

    # Step 1: Pick k different row indices.
    # Hint: rng.choice(n_samples, size=k, replace=False)
    # idx = ...

    # Step 2: Return those rows of X as floats.
    # Hint: X[idx].astype(float)

    pass  # Remove this line

    # --------------
    # END YOUR CODE


def assign_clusters(X, centroids):
    """
    ASSIGN step: for every point, find the index of the nearest centroid.

        c_i = argmin_j  || x_i - mu_j ||

    If a point is exactly as close to two centroids, choose the LOWER index
    (np.argmin does this for you). That's the tie rule from the lecture's
    worked example, where point C is tied and goes to cluster 1.

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, n_features)
    centroids : np.ndarray, shape (k, n_features)

    Returns
    -------
    labels : np.ndarray, shape (n_samples,), dtype int, values in 0..k-1
    """
    # YOUR CODE HERE
    # --------------

    # labels = np.zeros(X.shape[0], dtype=int)
    # for i in range(X.shape[0]):
    #     Step 1: distance from X[i] to EVERY centroid (use euclidean_distance)
    #     distances = [...]
    #     Step 2: index of the smallest distance
    #     labels[i] = np.argmin(distances)
    # return labels

    pass  # Remove this line

    # --------------
    # END YOUR CODE


def update_centroids(X, labels, k, old_centroids):
    """
    UPDATE step: move each centroid to the MEAN of the points assigned to it.

        mu_j = (1 / |S_j|) * sum_{x_i in S_j} x_i

    If a cluster ends up with NO points, it has no mean -- keep its old
    centroid instead.

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, n_features)
    labels : np.ndarray, shape (n_samples,)
    k : int
    old_centroids : np.ndarray, shape (k, n_features)

    Returns
    -------
    np.ndarray, shape (k, n_features), dtype float
    """
    # YOUR CODE HERE
    # --------------

    # Step 1: Start from a float COPY of the old centroids (so empty clusters
    #         keep their old position).
    # new_centroids = np.array(old_centroids, dtype=float)

    # Step 2: For each cluster j, select its members and average them.
    # Hint: X[labels == j] selects the rows assigned to cluster j.
    #       .mean(axis=0) averages down the rows (one mean per feature).
    # for j in range(k):
    #     members = ...
    #     if len(members) > 0:
    #         new_centroids[j] = ...

    # return new_centroids

    pass  # Remove this line

    # --------------
    # END YOUR CODE


def compute_inertia(X, labels, centroids):
    """
    Within-cluster sum of squares (WCSS), a.k.a. inertia, a.k.a. J:

        J = sum_j  sum_{x_i in S_j}  || x_i - mu_j ||^2

    In words: the total SQUARED distance from every point to its own centroid.

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, n_features)
    labels : np.ndarray, shape (n_samples,)
    centroids : np.ndarray, shape (k, n_features)

    Returns
    -------
    float
    """
    # YOUR CODE HERE
    # --------------

    # Hint: centroids[labels] builds an array the same shape as X whose row i
    #       is the centroid that point i belongs to. Then subtract, square,
    #       and sum everything. Wrap the result in float(...).

    pass  # Remove this line

    # --------------
    # END YOUR CODE


# =============================================================================
# PART 2: LLOYD'S ALGORITHM
# =============================================================================

def kmeans(X, k, rng=None, max_iter=100, init_centroids=None):
    """
    Lloyd's algorithm for K-Means.

        1. Initialize k centroids
        2. ASSIGN every point to its nearest centroid
        3. If no assignment changed, STOP (converged)
        4. UPDATE every centroid to the mean of its points; record inertia
        5. Go back to step 2 (at most max_iter times)

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, n_features)
    k : int
    rng : np.random.Generator or None
        Used for random initialization when init_centroids is None.
    max_iter : int
        Safety limit on the number of ASSIGN steps.
    init_centroids : np.ndarray, shape (k, n_features), or None
        If given, start from these centroids instead of random ones.

    Returns
    -------
    centroids : np.ndarray, shape (k, n_features)
    labels : np.ndarray, shape (n_samples,)
    inertia_history : list of float
        Inertia recorded after every UPDATE step. It should never go up.
    n_iter : int
        Number of ASSIGN steps performed, including the final one where
        nothing changed. (The lecture's worked example takes 2.)
    """
    # YOUR CODE HERE
    # --------------

    # Step 1: Starting centroids.
    # if init_centroids is None:
    #     centroids = initialize_centroids(X, k, rng)
    # else:
    #     centroids = np.array(init_centroids, dtype=float)

    # labels = None
    # inertia_history = []
    # n_iter = 0

    # for _ in range(max_iter):
    #     n_iter += 1
    #     Step 2: ASSIGN
    #     new_labels = ...
    #     Step 3: converged? (np.array_equal compares two arrays)
    #     if labels is not None and np.array_equal(new_labels, labels):
    #         break
    #     labels = new_labels
    #     Step 4: UPDATE, then record the inertia
    #     centroids = ...
    #     inertia_history.append(...)

    # return centroids, labels, inertia_history, n_iter

    pass  # Remove this line

    # --------------
    # END YOUR CODE


def kmeans_best_of(X, k, n_init, rng, max_iter=100):
    """
    Run kmeans() n_init times from different random starts and return the
    result with the LOWEST final inertia. (This is what scikit-learn's n_init
    does -- see "Connection to Optimization" in the lecture.)

    Pass the SAME rng into every run: each call draws new random numbers from
    it, so every run starts somewhere different.

    Returns
    -------
    The best (centroids, labels, inertia_history, n_iter) tuple.
    """
    # YOUR CODE HERE
    # --------------

    # best = None
    # for _ in range(n_init):
    #     result = kmeans(X, k, rng=rng, max_iter=max_iter)
    #     Final inertia of this run is result[2][-1]
    #     if best is None or ...:
    #         best = result
    # return best

    pass  # Remove this line

    # --------------
    # END YOUR CODE


# =============================================================================
# PART 3: CHOOSING k
# =============================================================================

def elbow_and_silhouette(X, k_values, rng):
    """
    For each k in k_values, cluster X with kmeans_best_of(..., n_init=10, rng=rng)
    and record:
        - the final inertia
        - the average silhouette score: silhouette_score(X, labels)
          (only defined for k >= 2 -- record np.nan for k = 1)

    Print a table like:
          k |    Inertia | Silhouette
        ------------------------------
          1 |   XXXXX.XX |         --
          2 |   XXXXX.XX |     X.XXXX
        ...

    Then save a two-panel plot as "elbow_silhouette.png":
        - Left panel:  k vs. inertia     (title "Elbow Method")
        - Right panel: k vs. silhouette  (title "Silhouette Score")
    Label both axes.

    Returns
    -------
    inertias : list of float
    silhouettes : list of float (np.nan for k = 1)
    """
    # YOUR CODE HERE
    # --------------

    # inertias = []
    # silhouettes = []

    # print(f"\n    {'k':>3} | {'Inertia':>10} | {'Silhouette':>10}")
    # print("    " + "-" * 30)
    # for k in k_values:
    #     _, labels, history, _ = kmeans_best_of(X, k, n_init=10, rng=rng)
    #     ...

    # fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    # ax1.plot(k_values, inertias, "bo-")
    # ...
    # plt.tight_layout()
    # plt.savefig("elbow_silhouette.png", dpi=150, bbox_inches="tight")
    # plt.close()
    # print("    Saved: elbow_silhouette.png")

    # return inertias, silhouettes

    pass  # Remove this line

    # --------------
    # END YOUR CODE


# =============================================================================
# PART 4: CONFRONTING THE PITFALLS
# =============================================================================

def init_sensitivity(X, k, seeds):
    """
    Pitfall 1 -- initialization. For each seed, run ONE kmeans() with
    rng = np.random.default_rng(seed) and record its final inertia.

    Print one line per seed, then the best and worst:
        seed  0: inertia = XXX.XX
        ...
        Best: XXX.XX   Worst: XXX.XX

    Returns
    -------
    list of float -- the final inertia for each seed, in order
    """
    # YOUR CODE HERE
    # --------------

    pass  # Remove this line

    # --------------
    # END YOUR CODE


def standardize(X):
    """
    Pitfall -- feature scale. Z-score every column:

        z = (x - mean of the column) / (standard deviation of the column)

    Returns
    -------
    np.ndarray, same shape as X; every column has mean 0 and std 1
    """
    # YOUR CODE HERE
    # --------------

    # Hint: X.mean(axis=0) and X.std(axis=0) give one value per column, and
    #       NumPy broadcasting applies them to every row. One line.

    pass  # Remove this line

    # --------------
    # END YOUR CODE


# =============================================================================
# PART 5: SANITY CHECK AGAINST SCIKIT-LEARN
# =============================================================================

def compare_with_sklearn(X, k, rng):
    """
    If two correct implementations start from the SAME centroids, they must
    end at the SAME clusters. Check yours against scikit-learn.

    1. init = initialize_centroids(X, k, rng)
    2. Run YOUR kmeans(X, k, init_centroids=init)
    3. Run KMeans(n_clusters=k, init=init, n_init=1, algorithm="lloyd",
                  tol=0.0, max_iter=300).fit(X)
       (tol=0.0 makes it stop exactly when assignments stop changing, like yours)
    4. Print both final inertias, the percentage of labels that agree, and the
       largest absolute difference between the two sets of centroids.

    Expect 100.0% agreement and a centroid difference below 1e-8.

    Returns
    -------
    agree : float        -- percentage of labels that match (0-100)
    max_diff : float     -- largest absolute centroid difference
    """
    from sklearn.cluster import KMeans

    # YOUR CODE HERE
    # --------------

    # init = ...
    # our_centroids, our_labels, our_history, _ = ...
    # sk = KMeans(...)
    # sk.fit(X)
    # agree = np.mean(our_labels == sk.labels_) * 100
    # max_diff = np.max(np.abs(our_centroids - sk.cluster_centers_))

    # print(f"\n    {'':<26}{'Ours':>12}{'scikit-learn':>14}")
    # print("    " + "-" * 52)
    # print(f"    {'Final inertia':<26}{our_history[-1]:>12.4f}{sk.inertia_:>14.4f}")
    # print(f"    Labels that agree:            {agree:.1f}%")
    # print(f"    Largest centroid difference:  {max_diff:.2e}")
    # return agree, max_diff

    pass  # Remove this line

    # --------------
    # END YOUR CODE


# =============================================================================
# PROVIDED HELPERS (do not modify)
# =============================================================================

def cluster_purity(labels, true_labels):
    """Fraction of points whose cluster's majority true label matches theirs.

    1.0 means every cluster is a single true group. Cluster numbers are
    arbitrary, so we can't compare labels directly -- purity sidesteps that.
    """
    total = 0
    for j in np.unique(labels):
        members = true_labels[labels == j]
        total += np.bincount(members).max()
    return total / len(labels)


def plot_clusters(X, labels, centroids, title, filename):
    """Scatter plot coloured by cluster, centroids as red X's; saved to file."""
    plt.figure(figsize=(6, 5))
    plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis", s=25)
    plt.scatter(centroids[:, 0], centroids[:, 1], c="red", marker="X",
                s=200, edgecolors="black", label="Centroids")
    plt.legend()
    plt.title(title)
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"    Saved: {filename}")


def demo_outlier(rng):
    """Two real groups plus ONE far-away point, clustered with k = 2.

    Runs K-Means from two different starting points and compares J.
    """
    group_a = rng.normal([0.0, 0.0], 0.5, size=(50, 2))
    group_b = rng.normal([4.0, 0.0], 0.5, size=(50, 2))
    outlier = np.array([[30.0, 30.0]])
    X = np.vstack([group_a, group_b, outlier])

    starts = {
        "Start at the two real groups": np.array([[0.0, 0.0], [4.0, 0.0]]),
        "Start with one on the outlier": np.array([[2.0, 0.0], [30.0, 30.0]]),
    }
    for i, (name, init) in enumerate(starts.items(), start=1):
        centroids, labels, history, _ = kmeans(X, 2, init_centroids=init)
        sizes = np.bincount(labels, minlength=2)
        print(f"    {name}:")
        print(f"        sizes {sizes.tolist()}, "
              f"centroids {np.round(centroids, 2).tolist()}, J = {history[-1]:.1f}")
        plot_clusters(X, labels, centroids, f"Outlier demo: {name.lower()}",
                      f"outlier_demo_{i}.png")


def demo_moons():
    """Two interlocking crescents, clustered with k = 2."""
    X, y = make_moons(n_samples=300, noise=0.05, random_state=42)
    rng = np.random.default_rng(42)
    centroids, labels, _, _ = kmeans_best_of(X, 2, n_init=10, rng=rng)
    print(f"    Purity on the moons: {cluster_purity(labels, y):.2f}")
    plot_clusters(X, labels, centroids, "Moons demo (k = 2)", "moons_demo.png")


# =============================================================================
# MAIN (do not modify)
# =============================================================================

def main():
    print("=" * 60)
    print("COMP-2200: K-Means Clustering from Scratch")
    print("=" * 60)

    # -------------------------------------------------------------------------
    # [1] Reproduce the lecture's worked example
    # -------------------------------------------------------------------------
    print("\n[1] Worked example from the lecture (k=2, start at A and D)...")
    d = euclidean_distance(WORKED_POINTS[0], WORKED_INIT[1])
    print(f"    d(A, mu2) at the start: {d:.4f}  (slide: 7.21)")
    centroids, labels, history, n_iter = kmeans(
        WORKED_POINTS, 2, init_centroids=WORKED_INIT)
    for j in range(2):
        members = [WORKED_NAMES[i] for i in range(6) if labels[i] == j]
        print(f"    Cluster {j + 1}: {{{', '.join(members)}}}  "
              f"centroid = ({centroids[j, 0]:.2f}, {centroids[j, 1]:.2f})")
    print(f"    Final inertia J: {history[-1]:.4f}")
    print(f"    Iterations:      {n_iter}")

    # -------------------------------------------------------------------------
    # [2] Cluster four blobs
    # -------------------------------------------------------------------------
    print("\n[2] Clustering 300 points drawn from 4 blobs (k=4)...")
    X_blobs, y_blobs = make_blobs(n_samples=300, centers=4,
                                  cluster_std=0.8, random_state=42)
    rng = np.random.default_rng(42)
    centroids, labels, history, n_iter = kmeans_best_of(
        X_blobs, 4, n_init=10, rng=rng)
    print(f"    Final inertia:  {history[-1]:.2f}")
    print(f"    Cluster sizes:  {sorted(np.bincount(labels).tolist())}")
    print(f"    Purity:         {cluster_purity(labels, y_blobs):.2f}")
    plot_clusters(X_blobs, labels, centroids, "K-Means on 4 blobs (k = 4)",
                  "clusters_k4.png")

    # -------------------------------------------------------------------------
    # [3] Choosing k
    # -------------------------------------------------------------------------
    print("\n[3] Elbow method and silhouette score (k = 1..8)...")
    elbow_and_silhouette(X_blobs, list(range(1, 9)), np.random.default_rng(0))

    # -------------------------------------------------------------------------
    # [4] Pitfall: initialization
    # -------------------------------------------------------------------------
    print("\n[4] Initialization sensitivity (10 single runs, k=8)...")
    X_many, _ = make_blobs(n_samples=400, centers=8, cluster_std=1.0,
                           random_state=3)
    init_sensitivity(X_many, 8, seeds=range(10))
    _, _, best_history, _ = kmeans_best_of(X_many, 8, n_init=10,
                                           rng=np.random.default_rng(0))
    print(f"    kmeans_best_of(n_init=10): {best_history[-1]:.2f}")

    # -------------------------------------------------------------------------
    # [5] Pitfall: feature scale
    # -------------------------------------------------------------------------
    print("\n[5] Feature scale (feature 2 recorded in much bigger units)...")
    X_scale, y_scale = make_blobs(n_samples=300,
                                  centers=[[0, 0], [6, 6], [12, 0]],
                                  cluster_std=1.0, random_state=0)
    X_scale[:, 1] *= 1000   # same data, feature 2 now in "millimeters"
    _, raw_labels, _, _ = kmeans_best_of(X_scale, 3, n_init=10,
                                         rng=np.random.default_rng(0))
    _, std_labels, _, _ = kmeans_best_of(standardize(X_scale), 3, n_init=10,
                                         rng=np.random.default_rng(0))
    print(f"    Purity without scaling: {cluster_purity(raw_labels, y_scale):.2f}")
    print(f"    Purity with scaling:    {cluster_purity(std_labels, y_scale):.2f}")

    # -------------------------------------------------------------------------
    # [6] Pitfalls: outliers and non-round clusters (provided)
    # -------------------------------------------------------------------------
    print("\n[6] Outlier demo (two real groups + one far point, k=2)...")
    demo_outlier(np.random.default_rng(1))
    print("\n    Moons demo (two crescents, k=2)...")
    demo_moons()

    # -------------------------------------------------------------------------
    # [7] Compare with scikit-learn
    # -------------------------------------------------------------------------
    print("\n[7] Comparing with scikit-learn (same starting centroids)...")
    compare_with_sklearn(X_blobs, 4, np.random.default_rng(7))

    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


# =============================================================================
# PART 6: CRITICAL THINKING (answer in comments or a separate text file)
# =============================================================================

# Q1. Look at the inertia_history from any of your runs: it never goes up.
#     In 2-3 sentences, explain WHY, using what the ASSIGN step and the UPDATE
#     step each do to J. Then: if your inertia ever DID go up, what would that
#     tell you about your code?
#
# YOUR ANSWER:
#


# Q2. In step [3], which k does the elbow plot suggest, and which k has the
#     highest silhouette score? Do they agree? In 1-2 sentences, explain why
#     we can't simply choose the k with the LOWEST inertia.
#
# YOUR ANSWER:
#


# Q3. Pick ONE of the step [6] demos and explain in 2-3 sentences why K-Means
#     gets it "wrong."
#     - Outlier: the demo runs K-Means from two starting points. Which run
#       has the LOWER J? Why does that mean K-Means "prefers" giving the
#       single outlier its own cluster and lumping the two real groups
#       together? (Hint: look at how much the outlier alone adds to J.)
#     - Moons: why can't K-Means separate two crescents? (Hint: think about
#       the shape of the region of points closest to each centroid.)
#
# YOUR ANSWER:
#


# =============================================================================
# RUN
# =============================================================================

if __name__ == "__main__":
    main()
