"""
COMP-2200: Introduction to Machine Learning
Homework: Linear SVM from Scratch

Name:
Date:
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score


# =============================================================================
# PART 1: HINGE LOSS
# =============================================================================


def compute_hinge_loss(w, b, X, y, C):
    """
    Compute the SVM primal objective over the full dataset.
    """
    pass


# =============================================================================
# PART 2: LINEAR SVM CLASSIFIER
# =============================================================================


class LinearSVM:
    """
    Linear SVM trained via stochastic subgradient descent.
    """

    def __init__(self, C=1.0, learning_rate=0.001, n_epochs=100, verbose=True):
        self.C = C
        self.learning_rate = learning_rate
        self.n_epochs = n_epochs
        self.verbose = verbose
        self.w = None
        self.b = None
        self.loss_history = []

    def fit(self, X, y):

        return self

    def predict(self, X):
        """
        Predict class labels: compute w . x + b for each sample.

        The raw score tells us which side of the boundary a point falls on:
          score > 0  -> class +1
          score < 0  -> class -1
          score = 0  -> exactly on the boundary (we assign +1 by convention)

        The magnitude of the score indicates confidence -- farther from the
        boundary = more confident. (This is analogous to how logistic
        regression's raw score z = w.x + b indicates confidence before
        the sigmoid squashes it to a probability.)
        """
        scores = X @ self.w + self.b
        return np.where(scores >= 0, 1, -1)


# =============================================================================
# PART 3: ANALYSIS
# =============================================================================


def plot_loss_curve(svm_model):
    """Plot total loss over epochs. Should show a decreasing trend."""
    pass


def effect_of_C(X_train, y_train, X_test, y_test):
    """
    Train with different C values to show the margin-accuracy tradeoff.
    """
    C_values = [0.001, 0.01, 0.1, 1.0, 10.0]
    accuracies = []
    norms = []


def compare_with_sklearn(X_train, y_train, X_test, y_test, C=1.0):
    """
    Compare our from-scratch SVM with sklearn's LinearSVC.

    """
    from sklearn.svm import LinearSVC

    # print(f"\n    {'Method':<30} {'Test Accuracy':>13}")
    # print("    " + "-" * 44)
    # print(f"    {'Our LinearSVM':<30} {our_acc:>13.4f}")
    # print(f"    {'sklearn LinearSVC':<30} {sklearn_acc:>13.4f}")
    # print(f"\n    Difference: {abs(our_acc - sklearn_acc):.4f}")


# =============================================================================
# CRITICAL THINKING QUESTIONS (answer in the comments below)
# =============================================================================
#
# Q1. In Step [3], you verified that when w = 0 and b = 0, the
# average hinge loss is exactly 1.0. Explain in 1–2 sentences why this is the case.
# (Hint: What is the margin for every sample when the weight vector is zero?)
#
#
#
# Q2. Look at your effect of C results. As C increases, what
# happens to ∥w∥, the margin width (2/∥w∥), and test accuracy? Is there a value of C where
# test accuracy peaks and then decreases? In 2–3 sentences, explain why a very large C can
# hurt generalization, even though it classifies training points more aggressively.
#
#
# Q3. Both SVM (hinge loss) and logistic regression (log
# loss) learn a linear decision boundary using gradient descent. Yet SVM produces a "maximum
# margin" classifier and logistic regression does not. In 2–3 sentences, explain what property of
# hinge loss causes this difference. (Hint: Think about what happens to the loss and gradient
# for a training point that is correctly classified and far from the boundary.)


# =============================================================================
# MAIN
# =============================================================================


def main():
    print("=" * 60)
    print("COMP-2200: Linear SVM from Scratch")
    print("=" * 60)

    # -------------------------------------------------------------------------
    # [1] Load data
    # -------------------------------------------------------------------------
    print("\n[1] Loading Breast Cancer dataset...")

    # print(f"    Total samples:      {X.shape[0]}")
    # print(f"    Features:           {X.shape[1]}")
    # print(f"    Class distribution: {{-1: {(y == -1).sum()}, +1: {(y == 1).sum()}}}")

    # -------------------------------------------------------------------------
    # [2] Split and scale
    # -------------------------------------------------------------------------
    print("\n[2] Splitting and scaling...")

    # print(f"    Training samples: {X_train.shape[0]}")
    # print(f"    Test samples:     {X_test.shape[0]}")

    # -------------------------------------------------------------------------
    # [3] Verify hinge loss at initialization
    # -------------------------------------------------------------------------
    print("\n[3] Verifying hinge loss at w=0, b=0...")

    # print(f"    Total loss:     {loss:.4f}")
    # print(f"    Avg hinge term: {avg_hinge:.4f}  (should be 1.0 -- why?)")

    # -------------------------------------------------------------------------
    # [4] Train LinearSVM
    # -------------------------------------------------------------------------
    print("\n[4] Training LinearSVM (C=1.0)...")

    # print(f"\n    Training Accuracy: {train_acc:.4f}")
    # print(f"    Test Accuracy:     {test_acc:.4f}")
    # print(f"    ||w||:             {np.linalg.norm(svm.w):.4f}")

    # -------------------------------------------------------------------------
    # [5] Plot loss curve
    # -------------------------------------------------------------------------
    print("\n[5] Plotting loss curve...")

    # -------------------------------------------------------------------------
    # [6] Effect of C
    # -------------------------------------------------------------------------
    print("\n[6] Effect of C on margin and accuracy...")

    # -------------------------------------------------------------------------
    # [7] Compare with sklearn
    # -------------------------------------------------------------------------
    print("\n[7] Comparing with sklearn LinearSVC (C=1.0)...")

    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()
