"""
COMP-2200: Introduction to Machine Learning
Homework: Cross-Validation & Hyperparameter Tuning (From Scratch)

In this assignment, you will implement cross-validation infrastructure
from scratch using only NumPy. A simple KNN classifier is PROVIDED so
you can focus on the CV mechanics, not the model itself.

IMPORTANT: Do NOT use scikit-learn for cross-validation or grid search.
    You may only use:
    - numpy (for numerical operations)
    - itertools (for parameter combinations)
    - matplotlib (for bonus plotting)
    - sklearn.datasets (for loading data ONLY)

Author: [YOUR NAME HERE]
Date: [DATE]
"""

import numpy as np
from itertools import product
from sklearn.datasets import load_wine

# =============================================================================
# PART 0: PROVIDED CODE (DO NOT MODIFY)
# =============================================================================

def load_data():
    """
    Load the Wine dataset.

    Returns:
        X: numpy array of shape (178, 13) - 13 chemical features
        y: numpy array of shape (178,) - wine class (0, 1, or 2)
    """
    data = load_wine()
    X = data.data.astype(np.float64)
    y = data.target
    return X, y


class SimpleKNN:
    """
    A simple K-Nearest Neighbors classifier.

    This is PROVIDED for you. Use it as the model to tune with cross-validation.

    Parameters:
        k: int, number of neighbors (default=5)
        weights: str, 'uniform' or 'distance' (default='uniform')
            - 'uniform': all neighbors vote equally
            - 'distance': closer neighbors have more influence
    """

    def __init__(self, k=5, weights='uniform'):
        self.k = k
        self.weights = weights
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        """Store training data (KNN is lazy - no real training)."""
        self.X_train = X.copy()
        self.y_train = y.copy()
        return self

    def predict(self, X):
        """Predict class labels for samples in X."""
        predictions = np.zeros(X.shape[0], dtype=int)
        for i, x in enumerate(X):
            # Compute distances to all training points
            distances = np.sqrt(np.sum((self.X_train - x) ** 2, axis=1))

            # Find k nearest neighbors
            nearest_idx = np.argsort(distances)[:self.k]
            nearest_labels = self.y_train[nearest_idx]
            nearest_dists = distances[nearest_idx]

            if self.weights == 'uniform':
                # Simple majority vote
                classes, counts = np.unique(nearest_labels, return_counts=True)
                predictions[i] = classes[np.argmax(counts)]
            else:
                # Distance-weighted vote
                classes = np.unique(nearest_labels)
                weighted_votes = np.zeros(len(classes))
                for j, c in enumerate(classes):
                    mask = nearest_labels == c
                    # Add small epsilon to avoid division by zero
                    weighted_votes[j] = np.sum(1.0 / (nearest_dists[mask] + 1e-10))
                predictions[i] = classes[np.argmax(weighted_votes)]

        return predictions


def accuracy_score(y_true, y_pred):
    """Compute classification accuracy."""
    return np.mean(y_true == y_pred)


# =============================================================================
# PART 1: K-FOLD SPLIT (4 points)
# =============================================================================

def k_fold_split(n_samples, k=5, shuffle=True, random_state=None):
    """
    Generate k-fold cross-validation indices.

    Args:
        n_samples: int, total number of samples
        k: int, number of folds (default=5)
        shuffle: bool, whether to shuffle indices before splitting
        random_state: int or None, random seed for reproducibility

    Returns:
        folds: list of k tuples (train_indices, val_indices)
               Each tuple contains numpy arrays of indices.

    TODO: Implement this function!

    Steps:
    1. Create an array of indices [0, 1, 2, ..., n_samples-1]
    2. If shuffle is True, shuffle the indices (use random_state for reproducibility)
    3. Split indices into k roughly equal-sized folds
       - Some folds may have 1 extra sample if n_samples is not divisible by k
       - Example: 10 samples, 3 folds -> fold sizes [4, 3, 3]
    4. For each fold i, the validation set is fold i and the training set is
       all other folds combined
    5. Return list of (train_indices, val_indices) tuples

    Hint: np.array_split() can split an array into k parts of roughly equal size.
    """
    # YOUR CODE HERE
    # --------------

    pass  # Remove this line

    # --------------
    # END YOUR CODE


# =============================================================================
# PART 2: CROSS-VALIDATE (5 points)
# =============================================================================

def cross_validate(model_class, model_params, X, y, k=5):
    """
    Perform k-fold cross-validation.

    Args:
        model_class: the class to instantiate (e.g., SimpleKNN)
        model_params: dict of parameters to pass to model_class (e.g., {'k': 5})
        X: numpy array of shape (n_samples, n_features)
        y: numpy array of shape (n_samples,)
        k: int, number of folds

    Returns:
        scores: numpy array of k accuracy scores (one per fold)

    TODO: Implement this function!

    Steps:
    1. Get fold indices using k_fold_split()
    2. For each fold:
        a. Split X and y into training and validation sets using the indices
        b. Fit the scaler on TRAINING data only (compute mean, std)
        c. Transform BOTH train and val using the TRAINING statistics
        d. Create a new model: model = model_class(**model_params)
        e. Fit the model on the scaled training set
        f. Predict on the scaled validation set
        g. Compute accuracy
    3. Print per-fold scores and the mean +/- std
    4. Return the array of scores

    Hint: Use the standardize() helper:
        X_train_s, mu, sigma = standardize(X_train)        # fit + transform
        X_val_s, _, _        = standardize(X_val, mu, sigma) # transform only

    Example output:
        Fold 1: 0.9444
        Fold 2: 0.9167
        Fold 3: 0.9722
        Fold 4: 0.9429
        Fold 5: 0.9143
        Mean CV Accuracy: 0.9381 (+/- 0.0213)
    """
    # YOUR CODE HERE
    # --------------

    pass  # Remove this line

    # --------------
    # END YOUR CODE


# =============================================================================
# PART 3: GRID SEARCH CV (5 points)
# =============================================================================

def grid_search_cv(model_class, param_grid, X, y, k=5):
    """
    Exhaustive search over parameter combinations using cross-validation.

    Args:
        model_class: the class to instantiate (e.g., SimpleKNN)
        param_grid: dict of parameter names -> lists of values to try
                    e.g., {'k': [1, 3, 5, 7], 'weights': ['uniform', 'distance']}
        X: numpy array of shape (n_samples, n_features)
        y: numpy array of shape (n_samples,)
        k: int, number of CV folds

    Returns:
        best_params: dict, the parameter combination with highest mean CV score
        best_score: float, the best mean CV accuracy

    TODO: Implement this function!

    Steps:
    1. Extract parameter names and their possible values from param_grid
    2. Generate all combinations using itertools.product
    3. For each combination:
        a. Create a parameter dict (zip names with values)
        b. Run cross_validate() with those parameters (scaling happens inside)
        c. Compute mean CV score
        d. Track the best combination
    4. Print a results table showing all combinations and their scores
    5. Print the best parameters and score
    6. Return (best_params, best_score)

    Example output:
        ----------------------------------------
        Grid Search Results:
        ----------------------------------------
        k=1, weights=uniform    -> Mean CV: 0.7191
        k=1, weights=distance   -> Mean CV: 0.7191
        k=3, weights=uniform    -> Mean CV: 0.7247
        ...
        ----------------------------------------
        Best: k=5, weights=distance -> 0.9551
        ----------------------------------------
    """
    # YOUR CODE HERE
    # --------------

    pass  # Remove this line

    # --------------
    # END YOUR CODE


# =============================================================================
# PART 4: DATA LEAKAGE EXPERIMENT (4 points)
# =============================================================================

def standardize(X, mean=None, std=None):
    """
    Standardize features to zero mean and unit variance.
    PROVIDED helper function.

    Args:
        X: numpy array to standardize
        mean: precomputed mean (if None, compute from X)
        std: precomputed std (if None, compute from X)

    Returns:
        X_scaled: standardized array
        mean: the mean used
        std: the std used
    """
    if mean is None:
        mean = np.mean(X, axis=0)
    if std is None:
        std = np.std(X, axis=0)
        std[std == 0] = 1.0  # Avoid division by zero
    X_scaled = (X - mean) / std
    return X_scaled, mean, std


def cross_validate_leaky(model_class, model_params, X, y, k=5):
    """
    Cross-validation WITHOUT proper scaling (DATA LEAKAGE!).

    This is the WRONG way: it receives pre-scaled data (scaled on the
    full dataset) and runs CV without any per-fold scaling.
    Validation statistics leak into training.

    This function is PROVIDED for the leakage experiment.
    You do NOT need to modify it.

    Args:
        model_class: the class to instantiate
        model_params: dict of parameters
        X: numpy array - ALREADY SCALED on full dataset (this is the mistake!)
        y: numpy array of labels
        k: int, number of folds

    Returns:
        scores: numpy array of k accuracy scores
    """
    folds = k_fold_split(len(y), k=k, shuffle=True, random_state=42)
    scores = np.zeros(k)

    for i, (train_idx, val_idx) in enumerate(folds):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # No per-fold scaling — data was already scaled on ALL samples (leaky!)
        model = model_class(**model_params)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        scores[i] = accuracy_score(y_val, y_pred)

    return scores


def leakage_experiment(X, y):
    """
    Demonstrate the effect of data leakage in cross-validation.

    TODO: Implement this function!

    Steps:
    1. WRONG WAY: Scale ALL data first, then cross-validate without per-fold scaling
       - Call standardize(X) on the full dataset
       - Run cross_validate_leaky() on the pre-scaled data
       - Print the (inflated) mean accuracy

    2. RIGHT WAY: Use cross_validate() which scales inside each fold
       - Run cross_validate() on the RAW data
       - Print the (honest) mean accuracy

    3. Print both results side-by-side for comparison

    Example output:
        ============================================================
        Data Leakage Experiment
        ============================================================

        WRONG: Scale first, then CV
          Mean CV Accuracy: 0.XXXX

        RIGHT: Scale inside each fold
          Mean CV Accuracy: 0.XXXX (honest estimate)

        Difference: 0.XXXX
        The 'wrong' way leaks validation info into training via scaling!
        ============================================================
    """
    # YOUR CODE HERE
    # --------------

    pass  # Remove this line

    # --------------
    # END YOUR CODE


# =============================================================================
# PART 5: MAIN - PUT IT ALL TOGETHER
# =============================================================================

def main():
    """
    Main function to run the complete cross-validation pipeline.

    TODO: Complete steps 3-6 below.
    """
    print("=" * 60)
    print("COMP-2200: Cross-Validation & Hyperparameter Tuning")
    print("=" * 60)

    # Step 1: Load data
    print("\n[1] Loading Wine dataset...")
    X, y = load_data()
    print(f"    Samples: {X.shape[0]}")
    print(f"    Features: {X.shape[1]}")
    print(f"    Classes: {np.unique(y)}")
    unique, counts = np.unique(y, return_counts=True)
    print(f"    Distribution: {dict(zip(unique, counts))}")

    # Step 2: Hold out a test set FIRST (before any tuning)
    print("\n[2] Splitting held-out test set (80/20)...")
    np.random.seed(42)
    indices = np.random.permutation(len(X))
    split = int(0.8 * len(X))
    X_dev, X_test = X[indices[:split]], X[indices[split:]]
    y_dev, y_test = y[indices[:split]], y[indices[split:]]
    print(f"    Development set: {len(X_dev)} samples (for CV & tuning)")
    print(f"    Held-out test:   {len(X_test)} samples (touched ONCE at the end)")

    # Step 3: Basic cross-validation with default KNN
    #   cross_validate() scales inside each fold, so pass RAW data.
    print("\n[3] Cross-validation with default KNN (k=5)...")
    print("-" * 40)
    # YOUR CODE HERE
    # --------------
    # Call cross_validate(SimpleKNN, {'k': 5, 'weights': 'uniform'}, X_dev, y_dev)

    # --------------
    # END YOUR CODE

    # Step 4: Grid search for best hyperparameters
    #   grid_search_cv() also uses cross_validate(), so pass RAW data.
    print("\n[4] Grid search over KNN hyperparameters...")
    print("-" * 40)
    # YOUR CODE HERE
    # --------------
    # param_grid = {
    #     'k': [1, 3, 5, 7, 9, 11, 15],
    #     'weights': ['uniform', 'distance']
    # }
    # Call grid_search_cv(SimpleKNN, param_grid, X_dev, y_dev)

    # --------------
    # END YOUR CODE

    # Step 5: Data leakage experiment
    print("\n[5] Data leakage experiment...")
    # YOUR CODE HERE
    # --------------
    # Call leakage_experiment(X_dev, y_dev)

    # --------------
    # END YOUR CODE

    # Step 6: Final evaluation on the HELD-OUT test set
    #   Scale using dev set statistics, then evaluate once.
    print("\n[6] Final evaluation on held-out test set...")
    print("-" * 40)
    # YOUR CODE HERE
    # --------------
    # Scale properly: fit on dev, transform both
    # X_dev_scaled, mu, sigma = standardize(X_dev)
    # X_test_scaled, _, _ = standardize(X_test, mu, sigma)
    #
    # Train with best params from grid search on full dev set
    # final_model = SimpleKNN(**best_params)
    # final_model.fit(X_dev_scaled, y_dev)
    # y_pred = final_model.predict(X_test_scaled)
    # test_acc = accuracy_score(y_test, y_pred)
    # print(f"    Best params: {best_params}")
    # print(f"    Test Accuracy: {test_acc:.4f}")

    # --------------
    # END YOUR CODE

    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


# =============================================================================
# BONUS: VALIDATION CURVE (Optional)
# =============================================================================

def plot_validation_curve(X, y):
    """
    Plot a validation curve showing mean CV accuracy vs. k value.

    X-axis: k values (1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21)
    Y-axis: Mean CV accuracy with +/- 1 std shaded region

    This helps visualize the bias-variance tradeoff:
    - Small k = low bias, high variance (overfitting)
    - Large k = high bias, low variance (underfitting)

    Use matplotlib to create the plot.
    """
    # YOUR CODE HERE (optional)
    pass


# =============================================================================
# RUN
# =============================================================================

if __name__ == "__main__":
    main()