# -*- coding: utf-8 -*-
"""COMP2200_HW1_Skeleton.py

Part 1: Data Exploration and Linear Classification
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ==========================================
# Helper Functions
# ==========================================

def ensure_output_folder(folder_name="outputs"):
    """Ensures the output directory exists."""
    if not os.path.exists(folder_name):
        os.makedirs(folder_name)
        print(f"Created directory: {folder_name}")

def train_test_split(X, y, train_ratio=0.8, random_seed=None):
    """
    Splits the dataset into training and testing sets.

    Args:
        X: Feature matrix
        y: Target vector
        train_ratio: Proportion of data to use for training (default 0.8)
        random_seed: Seed for reproducibility

    Returns:
        X_train, X_test, y_train, y_test
    """
    # TODO 1: Set the random seed if provided
    # Hint: Use np.random.seed(random_seed)
    
    # TODO 2: Calculate the number of training samples based on the ratio
    # Hint: Use X.shape[0] to get total samples. 
    #       Multiply by train_ratio and cast to int.

    # TODO 3: Create an array of indices (0 to num_samples) and shuffle them
    # Hint: Use np.arange(num_samples) then np.random.shuffle(indices)

    # TODO 4: Slice the X and y arrays using the shuffled indices to create
    #         train and test sets.
    # Hint: indices[:num_train] gives training indices
    #       indices[num_train:] gives testing indices
    #       Use these to index into X and y.
    
    # Placeholder return (Replace None with your variables)
    return None, None, None, None


# ==========================================
# Main Execution
# ==========================================

if __name__ == "__main__":
    # 1. Setup
    ensure_output_folder()

    # ==========================================
    # Part 1: Load and Explore the Data
    # ==========================================

    print("--- Part 1: Loading Data ---")
    # TODO 5: Load the Digits dataset from sklearn
    # Hint: Use datasets.load_digits()
    digits = None 

    # TODO 6: Assign the feature matrix to X and targets to y
    # Hint: 'data' contains the flattened pixels (features), 'target' contains labels
    X = None
    y = None

    # TODO 7: Print the shape of X and y
    # Hint: Use .shape attribute
    print(f"Feature Matrix (X) shape: ???")
    print(f"Label Vector (y) shape: ???")

    # TODO 8: Visualize the first 5 images
    # Hint: Use plt.subplots(1, 5).
    # Loop through the axes and digits.images (not digits.data) together using enumerate().
    # Use ax.imshow(image, cmap='gray') and ax.set_title()
    # Finally, save fig using plt.savefig('outputs/digits_preview.png')


    # ==========================================
    # Part 2: Statistical Exploration
    # ==========================================

    print("\n--- Part 2: Deep Exploration ---")

    # TODO 9: Calculate pixel statistics
    # Hint: Use X.min(), X.max(), X.mean(). 
    # Note: X contains flattened arrays, which is fine for these stats.
    print("Pixel Value Statistics:")
    # print(...)

    # TODO 10: Compute the "Mean Image"
    # Hint: Calculate mean of X along axis 0.
    #       Then use .reshape(8, 8) to make it a 2D image again.
    #       Visualize using plt.imshow() and save to 'outputs/pixel_stats.png'.

    # TODO 11: Check for Class Imbalance
    # Hint: Use np.unique(y, return_counts=True) to get unique labels and their counts.
    #       Find the index of the max count using np.argmax().
    #       Print the digit with the highest count.
    # Optional: Plot a bar chart with plt.bar(unique, counts) and save.

    # TODO 12: Average image of a specific digit (e.g., "3")
    # Hint: Use boolean indexing: X[y == 3] selects all rows where the label is 3.
    #       Calculate the mean of those selected rows.
    #       Reshape to (8, 8) and plot.
    #       Save to 'outputs/average_digit_3.png'.

    print("\nObservations:")
    print("TODO: Write 1-2 sentences here about whether the dataset is balanced.")
    print("TODO: Comment on what the 'Mean Image' looks like.")


    # ==========================================
    # Part 3: Train and Compare Models
    # ==========================================

    print("\n--- Part 3: Model Training ---")

    # Experiment with different random seeds to see how splitting affects accuracy
    random_seeds = [0, 42]

    for r_seed in random_seeds:
        print(f"\n--- Experiment with random_seed={r_seed} ---")

        # TODO 13: Call your train_test_split function
        # X_train, X_test, y_train, y_test = train_test_split(..., random_seed=r_seed)

        # TODO 14: Train Logistic Regression
        # Hint: model = LogisticRegression(max_iter=2000)
        #       model.fit(X_train, y_train)
        #       acc = accuracy_score(y_test, model.predict(X_test))
        #       print(f"Logistic Regression Accuracy: {acc:.4f}")

        # TODO 15: Train K-Nearest Neighbors (k=1)
        # Hint: Similar to above, but use KNeighborsClassifier(n_neighbors=1)

        # TODO 16: Train K-Nearest Neighbors (k=15)
        # Hint: Use n_neighbors=15


    # ==========================================
    # Part 4: Small Data Experiment
    # ==========================================

    print("\n--- Part 4: Small Data Experiment ---")

    # TODO 17: Create a small subset of the training data
    # Hint: Calculate size = int(0.1 * X_train.shape[0])
    #       Slice X_train[:size] and y_train[:size]

    # TODO 18: Train Logistic Regression on this small subset
    # Hint: Fit on small train data, but predict on the FULL X_test.
    #       Print the accuracy.

    print("\nExplanation:")
    print("TODO: Explain why the performance changed compared to the full dataset.")


    # ==========================================
    # Part 5: Error Analysis
    # ==========================================

    print("\n--- Part 5: Error Analysis ---")
    # Use the best model from the loop (or the last trained one) for analysis.

    # TODO 19: Find Misclassified Images
    # Hint: Get predictions: y_pred = best_model.predict(X_test)
    #       Find indices: mis_idx = np.where(y_pred != y_test)[0]
    #       Loop over first 3 indices in mis_idx.
    #       Reshape X_test[idx] to (8,8) to plot.
    #       Title the plot with "True: {y_test[idx]}, Pred: {y_pred[idx]}"
    #       Save to 'outputs/misclassified_examples.png'

    # TODO 20: Confusion Matrix
    # Hint: cm = confusion_matrix(y_test, y_pred)
    #       disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=best_model.classes_)
    #       disp.plot()
    #       Save to 'outputs/confusion_matrix.png'

    print("\nConfusion Analysis:")
    print("TODO: Look at the matrix. Which digits are commonly confused with each other?")
    print("TODO: What feature do these confused digits share (e.g. loops, vertical lines)?")