"""
COMP-2200: Introduction to Machine Learning
Homework: AdaBoost from Scratch

In this assignment, you will implement the AdaBoost algorithm from scratch
using only NumPy. You will train an ensemble of decision stumps (depth-1 trees)
and see how boosting focuses on misclassified samples.

IMPORTANT: Do NOT use scikit-learn for the classifier itself. You may only use:
    - numpy (for numerical operations)
    - matplotlib (for plotting)
    - sklearn.datasets (for loading data ONLY)
    - sklearn.model_selection (for train_test_split ONLY)
    - sklearn.ensemble.AdaBoostClassifier (for comparison ONLY)

Author: [YOUR NAME HERE]
Date: [DATE]
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

# =============================================================================
# PART 0: DATA LOADING (PROVIDED - DO NOT MODIFY)
# =============================================================================


def load_data():
    """
    Load the Breast Cancer Wisconsin dataset.

    Returns:
        X: numpy array of shape (n_samples, n_features)
        y: numpy array of shape (n_samples,) with values in {-1, +1}
    """
    data = load_breast_cancer()
    X = data.data
    y = data.target

    # Convert labels from {0, 1} to {-1, +1} for AdaBoost
    y = 2 * y - 1  # 0 -> -1, 1 -> +1

    return X, y


# =============================================================================
# PART 1: DECISION STUMP (WEAK LEARNER)
# =============================================================================


class DecisionStump:
    """
    A decision stump is a decision tree with only one split (depth 1).

    It finds the best feature and threshold to split on, considering
    sample weights. This is the "weak learner" used by AdaBoost.

    Attributes (set during fit):
        feature_idx: int, the feature to split on
        threshold: float, the threshold value
        polarity: int (+1 or -1), determines the direction of the split
    """

    def __init__(self):
        self.feature_idx = None
        self.threshold = None
        self.polarity = 1  # +1 means: predict +1 if x <= threshold

    def fit(self, X, y, sample_weights):
        """
        Find the best split that minimizes weighted classification error.

        Args:
            X: numpy array of shape (n_samples, n_features)
            y: numpy array of shape (n_samples,) with values in {-1, +1}
            sample_weights: numpy array of shape (n_samples,)

        Returns:
            self

        TODO: Implement this method!

        Steps:
        1. Initialize best_error to infinity
        2. For each feature j:
            a. Get unique values of that feature as potential thresholds
            b. For each threshold:
                - For each polarity (+1 and -1):
                    * Make predictions based on (feature, threshold, polarity)
                    * Compute weighted error = sum of weights where prediction != y
                    * If this error is better, save this configuration
        3. Store the best (feature_idx, threshold, polarity) in self

        Hint: For efficiency, you can sample thresholds instead of trying all unique values.
              Try using np.percentile(X[:, j], range(10, 100, 10)) for 9 thresholds per feature.
        """

        # YOUR CODE HERE

        # --------------
        # END YOUR CODE

        return self

    def predict(self, X):
        """
        Make predictions using the learned stump.

        Args:
            X: numpy array of shape (n_samples, n_features)

        Returns:
            predictions: numpy array of shape (n_samples,) with values in {-1, +1}

        TODO: Implement this method!

        If polarity == 1:  predict +1 where X[:, feature_idx] <= threshold, else -1
        If polarity == -1: predict -1 where X[:, feature_idx] <= threshold, else +1
        """

        # YOUR CODE HERE
        # --------------

        pass  # Remove this line

        # --------------
        # END YOUR CODE


# =============================================================================
# PART 2: ADABOOST CLASSIFIER
# =============================================================================


class AdaBoostClassifier:
    """
    AdaBoost classifier using decision stumps as weak learners.

    Attributes:
        n_estimators: int, number of boosting rounds
        stumps: list of trained DecisionStump objects
        alphas: list of model weights (one per stump)
        weight_history: list of sample weight arrays (for visualization)
    """

    def __init__(self, n_estimators=50):
        """
        Initialize the AdaBoost classifier.

        Args:
            n_estimators: number of boosting rounds (weak learners to train)
        """
        self.n_estimators = n_estimators
        self.stumps = []
        self.alphas = []
        self.weight_history = []  # Store weights at each round for visualization

    def fit(self, X, y):
        """
        Train the AdaBoost classifier.

        Args:
            X: numpy array of shape (n_samples, n_features)
            y: numpy array of shape (n_samples,) with values in {-1, +1}

        Returns:
            self

        TODO: Implement this method!

        Steps:
        1. Initialize sample weights: w_i = 1/n for all i
        2. For t = 1 to n_estimators:
            a. Save current weights to weight_history
            b. Train a DecisionStump on (X, y) with current sample_weights
            c. Get predictions from the stump
            d. Compute weighted error: epsilon = sum of w_i where h(x_i) != y_i
            e. Compute model weight: alpha = 0.5 * ln((1 - epsilon) / epsilon)
            f. Update sample weights: w_i = w_i * exp(-alpha * y_i * h(x_i))
            g. Normalize weights so they sum to 1
            h. Store the stump and alpha

        Remember:
            - If epsilon >= 0.5, print a warning (stump is worse than random)
            - If epsilon == 0, clip alpha to avoid infinity
        """

        # YOUR CODE HERE

        # --------------
        # END YOUR CODE

        return self

    def predict(self, X):
        """
        Make predictions using the trained ensemble.

        Args:
            X: numpy array of shape (n_samples, n_features)

        Returns:
            predictions: numpy array of shape (n_samples,) with values in {-1, +1}

        TODO: Implement this method!

        Final prediction: H(x) = sign(sum over t of alpha_t * h_t(x))
        """

        # YOUR CODE HERE
        # --------------

        pass  # Remove this line

        # --------------
        # END YOUR CODE


# =============================================================================
# PART 3: EVALUATION AND ANALYSIS
# =============================================================================


def accuracy_score(y_true, y_pred):
    """Compute classification accuracy."""
    return np.mean(y_true == y_pred)


def plot_weight_evolution(clf, y_train, save_path=None):
    """
    Plot how sample weights evolve during AdaBoost training.

    Args:
        clf: trained AdaBoostClassifier with weight_history
        y_train: training labels (to color points by class)
        save_path: if provided, save figure to this path

    TODO: Implement this function!

    Create a plot showing:
    - X-axis: boosting round
    - Y-axis: sample weight
    - One line per sample (or a subset of samples for clarity)
    - Color by class (positive vs negative)

    Hint: You may want to only plot a subset of samples (e.g., 20-30) for clarity.
    """
    # YOUR CODE HERE
    # --------------

    pass  # Remove this line

    # --------------
    # END YOUR CODE


def compare_with_sklearn(X_train, y_train, X_test, y_test, n_estimators=50):
    """
    Compare your AdaBoost implementation with scikit-learn's.

    TODO: Implement this function!

    1. Train your AdaBoostClassifier
    2. Train sklearn's AdaBoostClassifier
    3. Compare test accuracies
    """
    from sklearn.ensemble import AdaBoostClassifier as SklearnAdaBoost
    from sklearn.tree import DecisionTreeClassifier

    # YOUR CODE HERE
    # --------------

    pass  # Remove this line

    # --------------
    # END YOUR CODE


# =============================================================================
# PART 4: MAIN - PUT IT ALL TOGETHER
# =============================================================================


def main():
    """
    Main function to run the complete AdaBoost pipeline.
    """
    print("=" * 60)
    print("COMP-2200: AdaBoost from Scratch")
    print("=" * 60)

    # Step 1: Load data
    print("\n[1] Loading Breast Cancer dataset...")
    X, y = load_data()
    print(f"    Total samples: {X.shape[0]}")
    print(f"    Features: {X.shape[1]}")
    unique, counts = np.unique(y, return_counts=True)
    print(f"    Class distribution: {dict(zip(unique, counts))}")

    # Step 2: Train/test split
    print("\n[2] Splitting data (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"    Training samples: {len(X_train)}")
    print(f"    Test samples: {len(X_test)}")

    # Step 3: Train AdaBoost
    print("\n[3] Training AdaBoost (T=50 rounds)...")
    # YOUR CODE HERE
    # --------------
    # Create and train your AdaBoostClassifier

    # --------------
    # END YOUR CODE

    # Step 4: Evaluate
    print("\n[4] Evaluation Results:")
    print("-" * 40)
    # YOUR CODE HERE
    # --------------

    # END YOUR CODE

    # Step 5: Compare with sklearn
    print("\n[5] Comparison with sklearn:")
    print("-" * 40)
    # YOUR CODE HERE
    # --------------
    # Call compare_with_sklearn()

    # --------------
    # END YOUR CODE

    # Step 6: Visualize weight evolution
    print("\n[6] Plotting weight evolution...")
    # YOUR CODE HERE
    # --------------
    # Call plot_weight_evolution()

    # --------------
    # END YOUR CODE

    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


# =============================================================================
# RUN
# =============================================================================

if __name__ == "__main__":
    main()

# =============================================================================
# CRITICAL THINKING QUESTIONS
# =============================================================================

# Q1. (2 pts) In AdaBoost, the weight update rule increases the weight of misclassified samples
# and decreases the weight of correctly classified samples. Explain why this re-weighting strategy
# leads to a strong classifier, connecting your answer to how the confidence value α_t and the
# weighted error ε_t interact. What would happen to α_t if a weak learner performed no better
# than random guessing (i.e., ε_t = 0.5)?

# Q2. (2 pts) AdaBoost is sometimes described as a method that primarily reduces bias rather
# than variance. In your own words, explain what this means in the context of the bias-variance
# tradeoff. Why might combining many high-bias weak learners (decision stumps) result in a
# low-bias ensemble, while a technique like bagging (e.g., Random Forests) is typically described
# as reducing variance instead?

# Q3. (1 pt) Suppose your dataset contained a significant number of mislabeled samples (label
# noise). Based on how AdaBoost updates sample weights, explain why boosting can be especially
# sensitive to noisy labels. What observable symptom would you expect to see in the
# weight evolution plot if several noisy samples were present?
