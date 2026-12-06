"""
COMP-2200: Introduction to Machine Learning
Homework: Linear SVM from Scratch

In this assignment you will implement a Linear Support Vector Machine trained
via stochastic subgradient descent on the primal objective. This is the same
gradient-descent loop you used for logistic regression -- just with hinge loss
instead of log loss.

IMPORTANT: Do NOT use scikit-learn for the SVM classifier itself. You may only use:
    - numpy (for all numerical operations)
    - matplotlib (for plotting)
    - sklearn.datasets      (for loading data ONLY)
    - sklearn.model_selection (for train_test_split ONLY)
    - sklearn.preprocessing   (StandardScaler ONLY)
    - sklearn.svm.LinearSVC   (for comparison in Part 3 ONLY)
    - sklearn.metrics.accuracy_score (ONLY in compare_with_sklearn)

Author: [YOUR NAME HERE]
Date:   [DATE]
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
    Compute the SVM primal objective (regularization + hinge loss).

    The objective is:
        L = (1/2) * ||w||^2  +  C * sum_i( max(0, 1 - y_i * (w . x_i + b)) )

    Parameters
    ----------
    w : np.ndarray, shape (n_features,)
        Weight vector.
    b : float
        Bias term.
    X : np.ndarray, shape (n_samples, n_features)
        Feature matrix.
    y : np.ndarray, shape (n_samples,), values in {-1, +1}
        True labels.
    C : float
        Regularization parameter.

    Returns
    -------
    total_loss : float
        The full SVM objective value.
    avg_hinge : float
        Average hinge term across samples (without C or regularization).
        Useful for monitoring how many samples are violating the margin.
    """
    # YOUR CODE HERE
    # --------------

    # Step 1: Compute the margin for each sample: y_i * (w . x_i + b)
    # Hint: this is one line using matrix multiplication (X @ w)
    # margins = ...

    # Step 2: Compute the hinge term for each sample: max(0, 1 - margin)
    # Hint: np.maximum(0, ...) applies max(0, ...) element-wise
    # hinge_terms = ...

    # Step 3: Compute regularization: (1/2) * ||w||^2
    # Hint: np.dot(w, w) gives ||w||^2
    # regularization = ...

    # Step 4: Combine into total loss and compute avg_hinge
    # total_loss = regularization + C * sum(hinge_terms)
    # avg_hinge  = mean of hinge_terms (not multiplied by C)
    # total_loss = ...
    # avg_hinge  = ...

    pass  # Remove this line

    # --------------
    # END YOUR CODE

    return total_loss, avg_hinge


# =============================================================================
# PART 2: LINEAR SVM CLASSIFIER
# =============================================================================

class LinearSVM:
    """
    Linear SVM trained via stochastic subgradient descent on the primal objective.

    Minimizes:  (1/2)||w||^2  +  C * sum_i( max(0, 1 - y_i(w.x_i + b)) )

    The subgradient for a single sample (x_i, y_i) with margin m_i = y_i(w.x_i + b):

        If m_i >= 1  (correct, outside margin):
            grad_w = w/N,              grad_b = 0

        If m_i < 1   (inside margin or wrong side):
            grad_w = w/N - C*y_i*x_i,   grad_b = -C*y_i

    We divide the regularization gradient by N (number of training samples) so
    that each sample contributes equally to the regularization and hinge terms.

    Attributes
    ----------
    w : np.ndarray, shape (n_features,)
        Learned weight vector (set by fit).
    b : float
        Learned bias (set by fit).
    loss_history : list of float
        Total loss recorded at the end of each epoch.
    """

    def __init__(self, C=1.0, learning_rate=0.001, n_epochs=100, verbose=True):
        """
        Parameters
        ----------
        C : float
            Regularization parameter. Larger C = stricter margin enforcement.
        learning_rate : float
            Step size for gradient updates.
        n_epochs : int
            Number of full passes over the training data.
        verbose : bool
            If True, print loss every 20 epochs.
        """
        self.C = C
        self.learning_rate = learning_rate
        self.n_epochs = n_epochs
        self.verbose = verbose

        self.w = None
        self.b = None
        self.loss_history = []

    def fit(self, X, y):
        """
        Train the SVM using stochastic subgradient descent.

        For each epoch, loop over all training samples one at a time.
        For each sample, compute the subgradient and update w and b.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)
        y : np.ndarray, shape (n_samples,), values in {-1, +1}

        Returns
        -------
        self
        """
        n_samples, n_features = X.shape

        # YOUR CODE HERE
        # --------------

        # Step 1: Initialize w to a vector of zeros and b to 0.0
        # self.w = ...
        # self.b = ...
        self.loss_history = []

        for epoch in range(self.n_epochs):

            # Step 2: Loop over each training sample
            for i in range(n_samples):
                x_i = X[i]
                y_i = y[i]

                # Step 3: Compute the margin for this sample
                # margin = y_i * (w . x_i + b)
                # Hint: np.dot(self.w, x_i) computes w . x_i
                # margin = ...

                # Step 4: Compute the subgradient (two cases)
                if True:  # TODO: replace True with the correct condition (margin >= 1)
                    # Correct and outside margin -- only regularization gradient
                    # grad_w = ...    (Hint: self.w / n_samples)
                    # grad_b = ...
                    pass
                else:
                    # Inside margin or misclassified -- add hinge gradient
                    # grad_w = ...    (Hint: self.w / n_samples - self.C * y_i * x_i)
                    # grad_b = ...
                    pass

                # Step 5: Update w and b using the gradient descent rule
                # self.w = self.w - self.learning_rate * grad_w
                # self.b = self.b - self.learning_rate * grad_b
                pass

            # Record loss at the end of each epoch (do not modify this block)
            loss, avg_hinge = compute_hinge_loss(self.w, self.b, X, y, self.C)
            self.loss_history.append(loss)

            if self.verbose and (epoch + 1) % 20 == 0:
                print(f"    Epoch {epoch + 1:3d}/{self.n_epochs}: "
                      f"loss={loss:.4f}, avg_hinge={avg_hinge:.4f}")

        # --------------
        # END YOUR CODE

        return self

    def predict(self, X):
        """
        Predict class labels for samples in X.

        Compute the raw score for each sample: score = w . x + b
        Return +1 where score >= 0, and -1 elsewhere.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)

        Returns
        -------
        np.ndarray, shape (n_samples,), values in {-1, +1}
        """
        # YOUR CODE HERE
        # --------------

        # Step 1: Compute raw scores for all samples at once
        # Hint: X @ self.w gives w . x for each row; add self.b
        # scores = ...

        # Step 2: Return +1 where score >= 0, -1 elsewhere
        # Hint: np.where(condition, value_if_true, value_if_false)
        # return np.where(..., 1, -1)

        pass  # Remove this line

        # --------------
        # END YOUR CODE


# =============================================================================
# PART 3: ANALYSIS
# =============================================================================

def plot_loss_curve(svm_model):
    """
    Plot the training loss over epochs.

    The x-axis should be epoch number (1-indexed).
    The y-axis should be total loss.
    Include a title and axis labels.

    Parameters
    ----------
    svm_model : LinearSVM
        A trained LinearSVM with a non-empty loss_history.
    """
    # YOUR CODE HERE
    # --------------

    # plt.figure(figsize=(8, 4))
    # plt.plot(range(1, len(svm_model.loss_history) + 1), svm_model.loss_history, ...)
    # plt.xlabel(...)
    # plt.ylabel(...)
    # plt.title(...)
    # plt.grid(True, alpha=0.3)
    # plt.tight_layout()

    pass  # Remove this line

    # --------------
    # END YOUR CODE


def effect_of_C(X_train, y_train, X_test, y_test):
    """
    Train LinearSVM with different values of C. Record test accuracy and ||w||.

    For C in [0.001, 0.01, 0.1, 1.0, 10.0]:
        - Train a LinearSVM (use verbose=False to suppress epoch output)
        - Record test accuracy (use accuracy_score from sklearn.metrics)
        - Record ||w|| (np.linalg.norm(svm.w))

    Print a summary table like:
           C |    ||w|| | Test Acc
        --------------------------
       0.001 |   X.XXXX |   X.XXXX
        ...

    Then write ONE sentence observing the relationship between C and ||w||.
    (Recall: margin = 2 / ||w||. What does a larger ||w|| mean for the margin?)

    Finally, save a two-panel plot:
        - Left panel:  C (log scale x-axis) vs. ||w||
        - Right panel: C (log scale x-axis) vs. test accuracy
    Save as "effect_of_C.png".

    Parameters
    ----------
    X_train, y_train, X_test, y_test : np.ndarray
    """
    C_values = [0.001, 0.01, 0.1, 1.0, 10.0]

    # YOUR CODE HERE
    # --------------

    # accuracies = []
    # norms = []

    # print(f"\n    {'C':>8} | {'||w||':>8} | {'Test Acc':>9}")
    # print("    " + "-" * 33)

    # for C in C_values:
    #     svm = LinearSVM(C=C, learning_rate=0.001, n_epochs=100, verbose=False)
    #     svm.fit(X_train, y_train)
    #     acc  = accuracy_score(y_test, svm.predict(X_test))
    #     norm = np.linalg.norm(svm.w)
    #     accuracies.append(acc)
    #     norms.append(norm)
    #     print(f"    {C:>8.3f} | {norm:>8.4f} | {acc:>9.4f}")

    # print("\n    Observation: [your one sentence here]")

    # # Two-panel plot
    # fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    # ax1.semilogx(C_values, norms, 'o-', ...)
    # ax2.semilogx(C_values, accuracies, 's-', ...)
    # plt.tight_layout()
    # plt.savefig("effect_of_C.png", dpi=150, bbox_inches="tight")
    # plt.close()
    # print("    Saved: effect_of_C.png")

    pass  # Remove this line

    # --------------
    # END YOUR CODE


def compare_with_sklearn(X_train, y_train, X_test, y_test, C=1.0):
    """
    Compare your LinearSVM with sklearn's LinearSVC using the same C.

    Train both classifiers and print their test accuracies side by side.
    They should be within a few percentage points of each other.

    Use LinearSVC with loss='hinge' and max_iter=10000 for a fair comparison.

    Parameters
    ----------
    X_train, y_train, X_test, y_test : np.ndarray
    C : float
    """
    from sklearn.svm import LinearSVC

    # YOUR CODE HERE
    # --------------

    # Train your LinearSVM
    # our_svm = LinearSVM(C=C, learning_rate=0.001, n_epochs=100)
    # our_svm.fit(X_train, y_train)
    # our_acc = accuracy_score(y_test, our_svm.predict(X_test))

    # Train sklearn's LinearSVC
    # sklearn_svm = LinearSVC(C=C, loss='hinge', max_iter=10000, random_state=42)
    # sklearn_svm.fit(X_train, y_train)
    # sklearn_acc = accuracy_score(y_test, sklearn_svm.predict(X_test))

    # Print results
    # print(f"\n    {'Method':<30} {'Test Accuracy':>13}")
    # print("    " + "-" * 44)
    # print(f"    {'Our LinearSVM':<30} {our_acc:>13.4f}")
    # print(f"    {'sklearn LinearSVC':<30} {sklearn_acc:>13.4f}")

    pass  # Remove this line

    # --------------
    # END YOUR CODE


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
    data = load_breast_cancer()
    X, y_raw = data.data, data.target

    # Convert labels from {0, 1} to {-1, +1}
    y = np.where(y_raw == 1, 1, -1)

    print(f"    Total samples:      {X.shape[0]}")
    print(f"    Features:           {X.shape[1]}")
    print(f"    Class distribution: {{-1: {(y == -1).sum()}, +1: {(y == 1).sum()}}}")

    # -------------------------------------------------------------------------
    # [2] Split and scale
    # -------------------------------------------------------------------------
    print("\n[2] Splitting and scaling...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # TODO: Scale features using StandardScaler.
    # IMPORTANT: fit on training data only, then transform both sets.
    # YOUR CODE HERE
    # scaler = StandardScaler()
    # X_train = scaler.fit_transform(X_train)
    # X_test  = scaler.transform(X_test)

    print(f"    Training samples: {X_train.shape[0]}")
    print(f"    Test samples:     {X_test.shape[0]}")

    # -------------------------------------------------------------------------
    # [3] Verify hinge loss at initialization
    # -------------------------------------------------------------------------
    print("\n[3] Verifying hinge loss at w=0, b=0...")
    w_zero = np.zeros(X_train.shape[1])
    b_zero = 0.0
    loss, avg_hinge = compute_hinge_loss(w_zero, b_zero, X_train, y_train, C=1.0)
    print(f"    Total loss:     {loss:.4f}")
    print(f"    Avg hinge term: {avg_hinge:.4f}  (should be 1.0 -- why?)")

    # -------------------------------------------------------------------------
    # [4] Train LinearSVM
    # -------------------------------------------------------------------------
    print("\n[4] Training LinearSVM (C=1.0)...")
    svm = LinearSVM(C=1.0, learning_rate=0.001, n_epochs=100, verbose=True)
    svm.fit(X_train, y_train)

    train_preds = svm.predict(X_train)
    test_preds  = svm.predict(X_test)
    train_acc   = accuracy_score(y_train, train_preds)
    test_acc    = accuracy_score(y_test, test_preds)

    print(f"\n    Training Accuracy: {train_acc:.4f}")
    print(f"    Test Accuracy:     {test_acc:.4f}")
    print(f"    ||w||:             {np.linalg.norm(svm.w):.4f}")

    # -------------------------------------------------------------------------
    # [5] Plot loss curve
    # -------------------------------------------------------------------------
    print("\n[5] Plotting loss curve...")
    plot_loss_curve(svm)
    plt.savefig("loss_curve.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("    Saved: loss_curve.png")

    # -------------------------------------------------------------------------
    # [6] Effect of C
    # -------------------------------------------------------------------------
    print("\n[6] Effect of C on margin and accuracy...")
    effect_of_C(X_train, y_train, X_test, y_test)

    # -------------------------------------------------------------------------
    # [7] Compare with sklearn
    # -------------------------------------------------------------------------
    print("\n[7] Comparing with sklearn LinearSVC (C=1.0)...")
    compare_with_sklearn(X_train, y_train, X_test, y_test, C=1.0)

    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


# =============================================================================
# PART 4: CRITICAL THINKING (answer in comments or a separate text file)
# =============================================================================

# Q1. In Step [3], you verified that when w=0 and b=0, the average hinge loss
#     is exactly 1.0. Explain in 1-2 sentences WHY this is the case.
#     (Hint: what is the margin for every sample when the weight vector is zero?)
#
# YOUR ANSWER:
#


# Q2. Look at your effect_of_C results. As C increases, what happens to ||w||,
#     the margin width (2/||w||), and test accuracy? Is there a value of C
#     where test accuracy peaks and then decreases? In 2-3 sentences, explain
#     why a very large C can hurt generalization, even though it classifies
#     training points more aggressively.
#
# YOUR ANSWER:
#


# Q3. Both SVM (hinge loss) and logistic regression (log loss) learn a linear
#     decision boundary using gradient descent. Yet SVM produces a "maximum
#     margin" classifier and logistic regression does not. In 2-3 sentences,
#     explain what property of hinge loss causes this difference.
#     (Hint: think about what happens to the loss/gradient for a training point
#     that is correctly classified and far from the boundary.)
#
# YOUR ANSWER:
#


# =============================================================================
# RUN
# =============================================================================

if __name__ == "__main__":
    main()
