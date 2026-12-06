"""
COMP-2200: Introduction to Machine Learning
Homework: Feature Engineering & PCA from Scratch

In this assignment, you will implement a complete feature engineering and PCA
pipeline from scratch using only NumPy. You will work with the Palmer Penguins
dataset, encoding categorical features, scaling numerical features, and
performing PCA to reduce dimensionality.

IMPORTANT: Do NOT use scikit-learn for the core algorithms. You may only use:
    - numpy (for numerical operations)
    - matplotlib (for plotting)
    - sklearn.model_selection (for train_test_split ONLY)
    - sklearn.decomposition.PCA (for comparison ONLY, in Part 4)

Author: [YOUR NAME HERE]
Date: [DATE]
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# =============================================================================
# PART 0: DATA LOADING (PROVIDED - DO NOT MODIFY)
# =============================================================================

def load_penguins():
    """
    Load the Palmer Penguins dataset from a CSV URL.

    Returns:
        X_raw: list of lists (each row is a sample, each element is a string)
        y: numpy array of species labels (strings)
        feature_names: list of feature column names
    """
    import urllib.request
    import csv

    url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv"
    response = urllib.request.urlopen(url)
    lines = response.read().decode('utf-8').splitlines()
    reader = csv.reader(lines)
    header = next(reader)

    # Columns: species, island, bill_length_mm, bill_depth_mm,
    #          flipper_length_mm, body_mass_g, sex
    rows = []
    for row in reader:
        # Skip rows with any missing values
        if '' in row or '.' in row:
            continue
        rows.append(row)

    # Separate target (species) from features
    y = np.array([row[0] for row in rows])
    feature_names = header[1:]  # island, bill_length, bill_depth, flipper_length, body_mass, sex
    X_raw = [row[1:] for row in rows]

    print(f"    Loaded {len(X_raw)} samples (after dropping NaN)")
    print(f"    Features: {feature_names}")
    print(f"    Species: {dict(zip(*np.unique(y, return_counts=True)))}")

    return X_raw, y, feature_names


# =============================================================================
# PART 1: FEATURE ENCODING (4 points)
# =============================================================================

def one_hot_encode(X, column_idx):
    """
    One-hot encode a single categorical column in a 2D numpy array.

    Args:
        X: numpy array of shape (n_samples, n_features) - may contain mixed types
        column_idx: int, the index of the column to one-hot encode

    Returns:
        X_new: numpy array with the original column REMOVED and new binary
               columns appended at the end (one per unique category,
               sorted alphabetically)

    TODO: Implement this function! (2 points)

    Steps:
    1. Extract the column to encode
    2. Find the sorted unique categories in that column
    3. Create a binary matrix: n_samples x n_categories
       (each row has a 1 in the column matching its category, 0 elsewhere)
    4. Remove the original column from X
    5. Append the binary columns to the end of X

    Hint: np.unique() returns sorted unique values.
    Hint: Use np.delete(X, column_idx, axis=1) to remove a column.
    Hint: Use np.hstack() to combine arrays horizontally.
    """
    n_samples = X.shape[0]

    # YOUR CODE HERE
    # --------------

    pass  # Remove this line

    # --------------
    # END YOUR CODE


def prepare_features(X_raw):
    """
    Convert raw data (list of string lists) into a numeric feature matrix.

    The Palmer Penguins raw features are:
        [island, bill_length_mm, bill_depth_mm, flipper_length_mm, body_mass_g, sex]
        Index:  0      1              2              3                 4          5

    Target output: 9 numeric features
        - 4 numerical features (bill_length, bill_depth, flipper_length, body_mass)
        - 3 one-hot columns for island (Biscoe, Dream, Torgersen)
        - 2 one-hot columns for sex (Female, Male)

    Args:
        X_raw: list of lists, each element is a string

    Returns:
        X: numpy array of shape (n_samples, 9), dtype float64
        encoded_feature_names: list of 9 feature name strings

    TODO: Implement this function! (2 points)

    Steps:
    1. Convert X_raw to a numpy array
    2. Extract the 4 numerical columns (indices 1-4) and convert to float
    3. One-hot encode 'island' (index 0) and 'sex' (index 5)
       - Or: manually build the one-hot columns
    4. Combine: [numerical_columns | island_one_hot | sex_one_hot]
    5. Build the list of feature names to match

    Hint: You can use your one_hot_encode() function, or do it manually here.
          Manual approach may be simpler since you know the exact columns.
    """
    # YOUR CODE HERE
    # --------------

    pass  # Remove this line

    # --------------
    # END YOUR CODE


# =============================================================================
# PART 2: FEATURE SCALING (2 points)
# =============================================================================

def fit_scaler(X_train):
    """
    Compute the mean and standard deviation of each feature from training data.

    Args:
        X_train: numpy array of shape (n_samples, n_features)

    Returns:
        mean: numpy array of shape (n_features,)
        std: numpy array of shape (n_features,)

    TODO: Implement this function! (1 point)

    Steps:
    1. Compute the mean of each column
    2. Compute the standard deviation of each column (use ddof=0)
    3. Handle zero std: replace any 0 in std with 1.0 to avoid division by zero

    Hint: np.mean(X, axis=0) computes column-wise means.
    Hint: np.std(X, axis=0) computes column-wise standard deviations.
    """
    # YOUR CODE HERE
    # --------------

    pass  # Remove this line

    # --------------
    # END YOUR CODE


def transform_scaler(X, mean, std):
    """
    Apply z-score standardization: X_scaled = (X - mean) / std

    Args:
        X: numpy array of shape (n_samples, n_features)
        mean: numpy array of shape (n_features,) from fit_scaler
        std: numpy array of shape (n_features,) from fit_scaler

    Returns:
        X_scaled: numpy array of shape (n_samples, n_features)

    TODO: Implement this function! (1 point)

    This is a one-liner! Apply the z-score formula element-wise.

    Remember: Use the mean and std from TRAINING data, even when
    transforming test data. This prevents data leakage.
    """
    # YOUR CODE HERE
    # --------------

    pass  # Remove this line

    # --------------
    # END YOUR CODE


# =============================================================================
# PART 3: PCA FROM SCRATCH (7 points)
# =============================================================================

def compute_covariance_matrix(X):
    """
    Compute the covariance matrix of the data.

    Args:
        X: numpy array of shape (n_samples, n_features), ALREADY CENTERED

    Returns:
        cov_matrix: numpy array of shape (n_features, n_features)

    TODO: Implement this function! (2 points)

    Formula: C = (1 / (n - 1)) * X^T @ X

    where X is already centered (mean subtracted).

    Hint: This is a one-liner using matrix multiplication.
    Hint: X.T gives the transpose of X. Use @ for matrix multiplication.
    """
    n_samples = X.shape[0]

    # YOUR CODE HERE
    # --------------

    pass  # Remove this line

    # --------------
    # END YOUR CODE


def pca_fit(X, n_components):
    """
    Fit PCA: compute principal components from the data.

    Args:
        X: numpy array of shape (n_samples, n_features)
        n_components: int, number of principal components to keep

    Returns:
        mean: numpy array of shape (n_features,) - the mean of each feature
        components: numpy array of shape (n_components, n_features) - the
                    principal component directions (eigenvectors)
        explained_variance_ratio: numpy array of shape (n_components,) -
                    fraction of total variance explained by each component

    TODO: Implement this function! (4 points)

    Steps:
    1. Compute the mean of each feature
    2. Center the data by subtracting the mean
    3. Compute the covariance matrix (use your compute_covariance_matrix function)
    4. Compute eigenvalues and eigenvectors using np.linalg.eigh()
       - eigh() returns eigenvalues in ASCENDING order, so you need to reverse!
    5. Sort eigenvectors by eigenvalue (largest first)
    6. Keep only the top n_components eigenvectors
    7. Compute explained variance ratio = eigenvalue_k / sum(all eigenvalues)

    Hint: np.linalg.eigh() is for symmetric matrices (covariance is symmetric).
    Hint: To reverse arrays, use [::-1] slicing.
    Hint: Eigenvectors from eigh() are columns, so eigenvalues[i] corresponds
          to eigenvectors[:, i]. Transpose after selecting to get shape
          (n_components, n_features).
    """
    # YOUR CODE HERE
    # --------------

    pass  # Remove this line

    # --------------
    # END YOUR CODE


def pca_transform(X, mean, components):
    """
    Transform data by projecting onto principal components.

    Args:
        X: numpy array of shape (n_samples, n_features) - original (uncentered) data
        mean: numpy array of shape (n_features,) - from pca_fit
        components: numpy array of shape (n_components, n_features) - from pca_fit

    Returns:
        X_pca: numpy array of shape (n_samples, n_components) - projected data

    TODO: Implement this function! (1 point)

    Steps:
    1. Center the data: X_centered = X - mean
    2. Project: X_pca = X_centered @ components.T

    Remember: Use the mean from TRAINING data, even when transforming test data.
    """
    # YOUR CODE HERE
    # --------------

    pass  # Remove this line

    # --------------
    # END YOUR CODE


# =============================================================================
# PART 4: ANALYSIS & VISUALIZATION (4 points)
# =============================================================================

def plot_pca_scatter(X_pca, y, save_path=None):
    """
    Create a 2D scatter plot of the first two principal components,
    colored by species.

    Args:
        X_pca: numpy array of shape (n_samples, n_components) with n_components >= 2
        y: numpy array of species labels (strings)
        save_path: if provided, save figure to this path

    TODO: Implement this function! (1 point)

    Steps:
    1. Create a figure
    2. For each unique species, plot its points in a different color
    3. Label axes as "PC1" and "PC2"
    4. Add a legend and title
    """
    # YOUR CODE HERE
    # --------------

    pass  # Remove this line

    # --------------
    # END YOUR CODE


def plot_explained_variance(explained_variance_ratio, save_path=None):
    """
    Create a bar chart of individual explained variance per component,
    with a cumulative variance line overlaid.

    Args:
        explained_variance_ratio: numpy array of shape (n_components,)
        save_path: if provided, save figure to this path

    TODO: Implement this function! (1 point)

    Steps:
    1. Create a figure
    2. Bar chart of individual explained variance ratios
    3. Line plot of cumulative explained variance (use np.cumsum)
    4. Add a horizontal dashed line at 95%
    5. Label axes, add legend and title
    """
    # YOUR CODE HERE
    # --------------

    pass  # Remove this line

    # --------------
    # END YOUR CODE


def compare_with_sklearn(X_train_scaled, X_test_scaled, y_train, y_test,
                         my_components, my_mean, my_explained_variance_ratio):
    """
    Compare your PCA implementation with scikit-learn's PCA.

    Args:
        X_train_scaled, X_test_scaled: scaled feature matrices
        y_train, y_test: labels
        my_components: your principal components from pca_fit
        my_mean: your mean from pca_fit
        my_explained_variance_ratio: your explained variance ratios

    TODO: Implement this function! (1 point)

    Steps:
    1. Fit sklearn's PCA on X_train_scaled with the same number of components
    2. Compare explained variance ratios (print both, check np.allclose)
    3. Transform X_test_scaled with both your PCA and sklearn's PCA
    4. Compare the transformed results (note: signs may be flipped, so
       compare absolute values with np.allclose)
    """
    from sklearn.decomposition import PCA

    n_components = my_components.shape[0]

    # YOUR CODE HERE
    # --------------

    pass  # Remove this line

    # --------------
    # END YOUR CODE


def interpret_loadings(components, feature_names, n_top=3):
    """
    Print the top contributing features for PC1.

    Args:
        components: numpy array of shape (n_components, n_features)
        feature_names: list of feature name strings
        n_top: number of top features to display

    TODO: Implement this function! (1 point)

    Steps:
    1. Get the loadings (weights) for PC1 (first row of components)
    2. Sort features by absolute loading value (largest first)
    3. Print each feature and its loading
    4. Briefly interpret what PC1 captures
    """
    # YOUR CODE HERE
    # --------------

    pass  # Remove this line

    # --------------
    # END YOUR CODE


# =============================================================================
# PART 5: CRITICAL THINKING QUESTIONS (3 points)
#
# Answer each question in a comment (2-3 sentences each). These are graded
# on thoughtfulness and correctness.
# =============================================================================

# Q1 (1 point): Why is it important to scale features BEFORE running PCA?
#     If you skipped scaling and ran PCA on the raw (unscaled) features,
#     which feature(s) would likely dominate the first principal component? Why?
#
# YOUR ANSWER:
#


# Q2 (1 point): Look at the top PC1 loadings from your interpret_loadings()
#     output. Why might those features have the highest loadings? What does
#     it tell you about how those features correlate with each other?
#
# YOUR ANSWER:
#


# Q3 (1 point): Based on your explained variance results, how many principal
#     components would you keep if you were building a classifier on this data?
#     What is the trade-off between keeping fewer components vs. more?
#
# YOUR ANSWER:
#


# =============================================================================
# PART 6: MAIN - PUT IT ALL TOGETHER
# =============================================================================

def main():
    """
    Main function to run the complete Feature Engineering & PCA pipeline.
    """
    print("=" * 60)
    print("COMP-2200: Feature Engineering & PCA from Scratch")
    print("=" * 60)

    # Step 1: Load data
    print("\n[1] Loading Palmer Penguins dataset...")
    X_raw, y, feature_names = load_penguins()

    # Step 2: Encode features
    print("\n[2] Encoding features...")
    # YOUR CODE HERE
    # --------------
    # Call prepare_features() and print the result shape and feature names

    X = None  # Replace with your implementation
    encoded_feature_names = None  # Replace with your implementation

    # print(f"    Encoded shape: {X.shape}")
    # print(f"    Feature names: {encoded_feature_names}")

    # --------------
    # END YOUR CODE

    # Step 3: Train/test split
    print("\n[3] Splitting data (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"    Training samples: {len(X_train)}")
    print(f"    Test samples: {len(X_test)}")

    # Step 4: Scale features
    print("\n[4] Scaling features (fit on train, transform both)...")
    # YOUR CODE HERE
    # --------------
    # Fit the scaler on X_train, then transform both X_train and X_test

    # mean, std = fit_scaler(X_train)
    # X_train_scaled = transform_scaler(X_train, mean, std)
    # X_test_scaled = transform_scaler(X_test, mean, std)

    # Verify: training data should have mean ~0, std ~1
    # print(f"    Train mean (should be ~0): {X_train_scaled.mean(axis=0).round(4)}")
    # print(f"    Train std  (should be ~1): {X_train_scaled.std(axis=0).round(4)}")

    # --------------
    # END YOUR CODE

    # Step 5: PCA
    print("\n[5] Performing PCA...")
    # YOUR CODE HERE
    # --------------
    # Fit PCA on X_train_scaled, then transform both train and test

    # pca_mean, components, explained_var = pca_fit(X_train_scaled, n_components=9)
    # X_train_pca = pca_transform(X_train_scaled, pca_mean, components)
    # X_test_pca = pca_transform(X_test_scaled, pca_mean, components)

    # Print explained variance
    # print(f"    Explained variance ratio: {explained_var.round(4)}")
    # print(f"    Cumulative variance: {np.cumsum(explained_var).round(4)}")
    # print(f"    Components needed for 95% variance: "
    #       f"{np.argmax(np.cumsum(explained_var) >= 0.95) + 1}")

    # --------------
    # END YOUR CODE

    # Step 6: Visualize
    print("\n[6] Creating visualizations...")
    # YOUR CODE HERE
    # --------------
    # Call plot_pca_scatter() and plot_explained_variance()

    # plot_pca_scatter(X_train_pca[:, :2], y_train, save_path='pca_scatter.png')
    # plot_explained_variance(explained_var, save_path='pca_variance.png')

    # --------------
    # END YOUR CODE

    # Step 7: Compare with sklearn & interpret
    print("\n[7] Comparing with sklearn PCA...")
    print("-" * 40)
    # YOUR CODE HERE
    # --------------

    # compare_with_sklearn(X_train_scaled, X_test_scaled, y_train, y_test,
    #                      components, pca_mean, explained_var)

    # print("\n    PC1 Loadings (top features):")
    # interpret_loadings(components, encoded_feature_names)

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
