"""
COMP-2200: Introduction to Machine Learning
Homework: K-Nearest Neighbors (KNN) from Scratch

In this assignment you will build a KNN classifier from the ground up using
NumPy, then explore how two distance metrics -- Euclidean distance and
cosine similarity -- react to RAW versus SCALED data, using the Breast
Cancer Wisconsin dataset.

IMPORTANT: Do NOT use scikit-learn for the KNN classifier or accuracy
function. You may only use:
    - numpy                              (all numerical operations)
    - collections.Counter                (majority vote)
    - sklearn.datasets                   (loading data ONLY)
    - sklearn.model_selection            (train_test_split ONLY)
    - sklearn.preprocessing              (StandardScaler ONLY)
    - sklearn.neighbors.KNeighborsClassifier  (Step 3 comparison ONLY)

Author: [YOUR NAME HERE]
Date:   [DATE]
"""

import numpy as np
from collections import Counter
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

K = 5  # number of neighbors used in every experiment (do not change)


# =============================================================================
# PART 1: MANUAL ACCURACY  (2 points)
# =============================================================================

def calculate_accuracy(y_true, y_pred):
    """
    Fraction of predictions that are correct.

        accuracy = (# correct) / (# total)

    Do NOT use sklearn.metrics.

    Parameters
    ----------
    y_true, y_pred : array-like, same length

    Returns
    -------
    float between 0 and 1
    """
    # YOUR CODE HERE
    # --------------
    # Hint: (np.array(y_true) == np.array(y_pred)) is an array of True/False.
    #       True counts as 1 when you take the mean.

    pass  # Remove this line

    # --------------
    # END YOUR CODE


# =============================================================================
# PART 2: THE KNN CLASSIFIER  (6 points distance logic + 4 points voting)
# =============================================================================

class KNNClassifier:
    """
    A K-Nearest Neighbors classifier built from scratch.

    Parameters
    ----------
    k : int
        Number of neighbors that vote.
    metric : str
        'euclidean' or 'cosine'.
    """

    def __init__(self, k=5, metric="euclidean"):
        self.k = k
        self.metric = metric
        self.X_train, self.y_train = None, None

    def fit(self, X, y):
        """KNN 'training' is just memorizing the data (provided)."""
        self.X_train, self.y_train = np.array(X), np.array(y)

    def predict(self, X_test):
        """Predict a label for every row of X_test (provided)."""
        return np.array([self._predict_single(x) for x in np.array(X_test)])

    # -------------------------------------------------------------------------
    # Distance logic (6 points)
    # -------------------------------------------------------------------------

    def _euclidean_distance(self, row1, row2):
        """
        Euclidean (L2) distance:  sqrt( sum_i (x_i - y_i)^2 )
        """
        # YOUR CODE HERE
        # --------------

        pass  # Remove this line

        # --------------
        # END YOUR CODE

    def _cosine_similarity(self, row1, row2):
        """
        Cosine similarity:  (u . v) / (||u|| * ||v||)

        If either vector has length 0, return 0.0 (avoid dividing by zero).
        """
        # YOUR CODE HERE
        # --------------
        # Hint: np.dot(u, v) and np.linalg.norm(u)

        pass  # Remove this line

        # --------------
        # END YOUR CODE

    # -------------------------------------------------------------------------
    # Voting (4 points)
    # -------------------------------------------------------------------------

    def _predict_single(self, x_new):
        """
        Predict the label of ONE new point:
            1. Compute the distance from x_new to every training point
            2. Sort by distance (smallest first)
            3. Keep the k closest
            4. Return the most common label among them (majority vote)

        For metric='cosine', use  distance = 1 - similarity
        (so 'more similar' means 'smaller distance').
        """
        distances = []

        # YOUR CODE HERE
        # --------------

        # Step 1: Build a list of (distance, label) pairs
        # for i, x_train in enumerate(self.X_train):
        #     if self.metric == "euclidean":
        #         dist = ...
        #     else:  # cosine
        #         dist = ...
        #     distances.append((dist, self.y_train[i]))

        # Step 2: Sort by distance
        # Hint: distances.sort(key=lambda pair: pair[0])

        # Step 3: Keep the first k labels
        # k_labels = ...

        # Step 4: Majority vote
        # Hint: Counter(k_labels).most_common(1)[0][0]

        pass  # Remove this line

        # --------------
        # END YOUR CODE


# =============================================================================
# PART 3: THE "GREAT DIVERGENCE" WORKFLOW  (3 points)
# =============================================================================

def evaluate(X_train, y_train, X_test, y_test, metric):
    """Train your KNN with the given metric and return test accuracy."""
    # YOUR CODE HERE
    # --------------
    # 1. Create a KNNClassifier(k=K, metric=metric)
    # 2. fit on the training data
    # 3. predict on the test data
    # 4. return calculate_accuracy(...)

    pass  # Remove this line

    # --------------
    # END YOUR CODE


def main():
    print("=" * 60)
    print("COMP-2200: KNN from Scratch -- The Great Divergence")
    print("=" * 60)

    # Load and split the data (provided)
    data = load_breast_cancer()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=42
    )
    print(f"\nTraining samples: {len(X_train)}   Test samples: {len(X_test)}")
    print(f"Features: {X_train.shape[1]}   k = {K}")

    # ---- Step 1: Raw data -------------------------------------------------
    print("\n--- Step 1: Raw Data (Unscaled) ---")
    # TODO: Evaluate Euclidean and Cosine on the RAW data and print both
    #       accuracies, e.g.  print(f"  Euclidean: {acc:.4f}")

    # ---- Step 2: Scaled data ----------------------------------------------
    print("\n--- Step 2: Scaled Data (StandardScaler) ---")
    # TODO: Fit a StandardScaler on X_train ONLY, then transform both
    #       X_train and X_test. Evaluate both metrics on the scaled data.

    # ---- Step 3: Check against scikit-learn -------------------------------
    print("\n--- Step 3: scikit-learn Comparison ---")
    # TODO: Train KNeighborsClassifier(n_neighbors=K) on the SCALED data and
    #       print its accuracy next to your Scaled Euclidean accuracy.
    #       They should match.

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()


# =============================================================================
# PART 4: CRITICAL THINKING QUESTIONS  (5 points)
# =============================================================================
#
# Q1. The Magnitude Bias: On RAW data, Euclidean distance did quite well
#     (over 95%). Features like "mean area" are in the hundreds or
#     thousands, while "smoothness" is below 0.1. Why might the big features
#     dominate the distance in a way that is actually HELPFUL for this
#     particular problem?
#     Your answer:
#
#
# Q2. The Scaling Paradox: Euclidean accuracy went DOWN slightly after
#     scaling. Why can giving every feature (including noisy ones like
#     "fractal dimension") equal weight sometimes hurt a model?
#     Your answer:
#
#
# Q3. The Cosine Shift: Multiplying a vector by a scalar doesn't change its
#     angle -- but StandardScaler changes the RATIOS between features.
#     Why did cosine accuracy change between Step 1 and Step 2? What does
#     this tell you about feature scaling and vector direction?
#     Your answer:
#
#
