"""
COMP-2200: Introduction to Machine Learning
Homework: Model Evaluation Deep Dive

In this assignment, you will implement key evaluation tools from scratch:
- ROC curves and AUC
- K-fold cross-validation
- Threshold analysis

You will then use these tools to properly evaluate classifiers on imbalanced data.

IMPORTANT:
- You MAY use scikit-learn for the MODELS (LogisticRegression, GaussianNB)
- You may NOT use scikit-learn for evaluation (roc_curve, auc, cross_val_score, etc.)

Author: [YOUR NAME HERE]
Date: [DATE]
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB

# =============================================================================
# PART 0: DATA LOADING (PROVIDED - DO NOT MODIFY)
# =============================================================================

def load_spam_data():
    """
    Load the SMS Spam dataset.
    Returns X (bag-of-words), y (labels), and vocab.
    """
    import os
    import re
    from collections import Counter
    from urllib.request import urlretrieve
    import pandas as pd

    # Download if needed
    if not os.path.exists("SMSSpamCollection"):
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
        print("Downloading SMS Spam Collection dataset...")
        urlretrieve(url, "smsspamcollection.zip")
        import zipfile
        with zipfile.ZipFile("smsspamcollection.zip", 'r') as zip_ref:
            zip_ref.extractall(".")
        os.remove("smsspamcollection.zip")

    # Load data
    df = pd.read_csv("SMSSpamCollection", sep='\t', header=None, names=['label', 'message'])
    df['label'] = (df['label'] == 'spam').astype(int)

    # Preprocess
    def preprocess(text):
        text = text.lower()
        text = re.sub(r'[^a-z\s]', '', text)
        return text.split()

    # Build vocabulary
    word_counts = Counter()
    for text in df['message']:
        word_counts.update(preprocess(text))

    vocab = {word: i for i, (word, count) in enumerate(word_counts.items()) if count >= 2}

    # Convert to bag-of-words
    X = np.zeros((len(df), len(vocab)), dtype=np.float32)
    for i, text in enumerate(df['message']):
        for word in preprocess(text):
            if word in vocab:
                X[i, vocab[word]] += 1

    y = df['label'].values

    return X, y, vocab


# Metric helper functions (provided for your use)
def accuracy(y_true, y_pred):
    """Compute accuracy."""
    return np.mean(y_true == y_pred)

def precision(y_true, y_pred):
    """Compute precision: TP / (TP + FP)."""
    tp = np.sum((y_pred == 1) & (y_true == 1))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    return tp / (tp + fp) if (tp + fp) > 0 else 0.0

def recall(y_true, y_pred):
    """Compute recall: TP / (TP + FN)."""
    tp = np.sum((y_pred == 1) & (y_true == 1))
    fn = np.sum((y_pred == 0) & (y_true == 1))
    return tp / (tp + fn) if (tp + fn) > 0 else 0.0

def f1(y_true, y_pred):
    """Compute F1 score: harmonic mean of precision and recall."""
    p = precision(y_true, y_pred)
    r = recall(y_true, y_pred)
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


# =============================================================================
# PART 1: ROC CURVE AND AUC (6 points)
# =============================================================================

def compute_roc_curve(y_true, y_scores):
    """
    Compute the ROC curve (TPR vs FPR at various thresholds).

    Args:
        y_true: numpy array of true labels (0 or 1)
        y_scores: numpy array of predicted probabilities for class 1

    Returns:
        fpr: numpy array of false positive rates
        tpr: numpy array of true positive rates
        thresholds: numpy array of thresholds used

    TODO: Implement this function! (3 points)

    Steps:
    1. Get sorted unique thresholds from y_scores (add endpoints)
    2. For each threshold:
       - Predict positive if score >= threshold
       - Compute TPR = TP / (TP + FN)
       - Compute FPR = FP / (FP + TN)
    3. Return arrays sorted by increasing FPR

    Hint: Start with threshold=max+epsilon (everything negative) and decrease.
          This gives you points from (0,0) to (1,1).
    """
    # YOUR CODE HERE
    # --------------

    pass  # Remove this line

    # --------------
    # END YOUR CODE


def compute_auc(fpr, tpr):
    """
    Compute Area Under the ROC Curve using the trapezoidal rule.

    Args:
        fpr: numpy array of false positive rates (sorted ascending)
        tpr: numpy array of true positive rates

    Returns:
        auc: float, area under the curve

    TODO: Implement this function! (3 points)

    Hint: The trapezoidal rule for area:
          AUC = sum over i of: (fpr[i+1] - fpr[i]) * (tpr[i+1] + tpr[i]) / 2

    Or use numpy's built-in: np.trapezoid(tpr, fpr)
    (named np.trapz before NumPy 2.0; the old name now prints a warning)
    """
    # YOUR CODE HERE
    # --------------

    pass  # Remove this line

    # --------------
    # END YOUR CODE


# =============================================================================
# PART 2: CROSS-VALIDATION (6 points)
# =============================================================================

def k_fold_indices(n_samples, k, shuffle=True, random_state=42):
    """
    Generate indices for k-fold cross-validation.

    Args:
        n_samples: int, total number of samples
        k: int, number of folds
        shuffle: bool, whether to shuffle before splitting
        random_state: int, random seed for reproducibility

    Returns:
        folds: list of k tuples, each containing (train_indices, test_indices)

    TODO: Implement this function! (3 points)

    Steps:
    1. Create array of indices [0, 1, 2, ..., n_samples-1]
    2. Shuffle if requested (use np.random.seed for reproducibility)
    3. Split into k roughly equal parts
    4. For each fold, test = that part, train = everything else
    """
    # YOUR CODE HERE
    # --------------

    pass  # Remove this line

    # --------------
    # END YOUR CODE


def cross_validate(model_class, X, y, k=5, metric='accuracy'):
    """
    Perform k-fold cross-validation and return scores.

    Args:
        model_class: class with fit() and predict() methods
        X: numpy array of features
        y: numpy array of labels
        k: number of folds
        metric: 'accuracy', 'precision', 'recall', or 'f1'

    Returns:
        scores: numpy array of k scores (one per fold)
        mean_score: float, mean of scores
        std_score: float, standard deviation of scores

    TODO: Implement this function! (3 points)

    Steps:
    1. Get fold indices using k_fold_indices
    2. For each fold:
       - Create a NEW model instance: model = model_class()
       - Train on training data: model.fit(X[train_idx], y[train_idx])
       - Predict on test data: y_pred = model.predict(X[test_idx])
       - Compute the requested metric
    3. Return all scores plus mean and std
    """
    # YOUR CODE HERE
    # --------------

    pass  # Remove this line

    # --------------
    # END YOUR CODE


# =============================================================================
# PART 3: THRESHOLD ANALYSIS (4 points)
# =============================================================================

def find_best_threshold(y_true, y_scores, metric='f1', thresholds=None):
    """
    Find the threshold that maximizes the given metric.

    Args:
        y_true: numpy array of true labels
        y_scores: numpy array of predicted probabilities for class 1
        metric: 'f1', 'precision', or 'recall'
        thresholds: optional array of thresholds to try (default: 100 values from 0 to 1)

    Returns:
        best_threshold: float
        best_score: float
        all_scores: numpy array of scores at each threshold

    TODO: Implement this function! (4 points)

    Steps:
    1. If thresholds not provided, create array from 0 to 1
    2. For each threshold, predict classes and compute the metric
    3. Return the threshold with the highest score
    """
    # YOUR CODE HERE
    # --------------

    pass  # Remove this line

    # --------------
    # END YOUR CODE


# =============================================================================
# PART 4: PUTTING IT ALL TOGETHER (4 points)
# =============================================================================

def main():
    """
    Main function: Compare Logistic Regression vs Gaussian Naive Bayes
    on the spam dataset using your evaluation tools.

    TODO: Complete this function to:
    1. Load data and create train/test split
    2. Train both classifiers
    3. Evaluate using cross-validation
    4. Generate and plot ROC curves
    5. Find optimal thresholds
    6. Print comprehensive results
    """
    print("=" * 60)
    print("COMP-2200: Model Evaluation Homework")
    print("=" * 60)

    # Step 1: Load data
    print("\n[1] Loading data...")
    X, y, vocab = load_spam_data()
    print(f"    Total samples: {len(y)}")
    print(f"    Spam (positive): {np.sum(y)} ({100*np.mean(y):.1f}%)")
    print(f"    Ham (negative): {np.sum(y==0)} ({100*np.mean(y==0):.1f}%)")

    # Train/test split (80/20)
    np.random.seed(42)
    indices = np.random.permutation(len(y))
    split = int(0.8 * len(y))
    train_idx, test_idx = indices[:split], indices[split:]

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    print(f"    Training samples: {len(y_train)}")
    print(f"    Test samples: {len(y_test)}")

    # Step 2: Train classifiers
    print("\n[2] Training classifiers...")
    # YOUR CODE HERE
    # --------------
    # Train LogisticRegression and GaussianNB on X_train, y_train
    # Example:
    #   lr_clf = LogisticRegression(max_iter=1000)
    #   lr_clf.fit(X_train, y_train)

    lr_clf = None   # Replace with trained LogisticRegression
    gnb_clf = None  # Replace with trained GaussianNB

    # --------------
    # END YOUR CODE

    # Step 3: Cross-validation comparison
    print("\n[3] Cross-validation results (5-fold):")
    print("-" * 40)
    # YOUR CODE HERE
    # --------------
    # Use cross_validate to compare both models
    # Report accuracy and F1 for each

    # Example output format:
    # print(f"    Logistic Regression:")
    # print(f"        Accuracy:  {mean:.4f} (+/- {std:.4f})")
    # print(f"        F1 Score:  {mean:.4f} (+/- {std:.4f})")

    # --------------
    # END YOUR CODE

    # Step 4: ROC curves
    print("\n[4] Generating ROC curves...")
    # YOUR CODE HERE
    # --------------
    # Get predicted probabilities for test set using predict_proba()
    # Compute ROC curves for both models
    # Plot them on the same figure
    # Report AUC for each

    # Example:
    # lr_proba = lr_clf.predict_proba(X_test)[:, 1]  # Probability of spam
    # fpr_lr, tpr_lr, _ = compute_roc_curve(y_test, lr_proba)
    # auc_lr = compute_auc(fpr_lr, tpr_lr)

    # plt.figure(figsize=(8, 6))
    # plt.plot(fpr_lr, tpr_lr, label=f'Logistic Regression (AUC = {auc_lr:.3f})')
    # ... add GaussianNB curve ...
    # plt.plot([0, 1], [0, 1], 'k--', label='Random')
    # plt.xlabel('False Positive Rate')
    # plt.ylabel('True Positive Rate')
    # plt.title('ROC Curves: Spam Classification')
    # plt.legend()
    # plt.savefig('roc_curves.png', dpi=150, bbox_inches='tight')
    # plt.close()

    # --------------
    # END YOUR CODE

    # Step 5: Threshold analysis
    print("\n[5] Threshold analysis (Logistic Regression):")
    print("-" * 40)
    # PROVIDED: carve a VALIDATION set out of the TRAINING data (20%).
    # We choose the threshold here, NOT on the test set. If the test set
    # picked the threshold, the test F1 we report would be too optimistic
    # (we'd be grading ourselves on the answers we tuned to).
    rng = np.random.RandomState(0)
    perm = rng.permutation(len(y_train))
    n_val = len(y_train) // 5
    val_idx, fit_idx = perm[:n_val], perm[n_val:]

    # YOUR CODE HERE
    # --------------
    # 1. Train a NEW LogisticRegression(max_iter=1000) on the fit rows:
    #      X_train[fit_idx], y_train[fit_idx]
    # 2. Get its spam probabilities on the validation rows (X_train[val_idx])
    #    and use find_best_threshold(y_train[val_idx], val_proba, metric='f1')
    #    to choose the threshold.
    # 3. Now use the TEST set, once: with lr_clf's test probabilities (from
    #    Step 4), report precision, recall and F1 at threshold 0.5 and at your
    #    chosen threshold.

    # --------------
    # END YOUR CODE

    # Step 6: Final summary
    print("\n[6] Summary:")
    print("-" * 40)
    # YOUR CODE HERE
    # --------------
    # Print a brief summary comparing the two models
    # Which is better? Why?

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
#
# Question 1: AUC Interpretation
# --------------------------------
# Model A has an AUC of 0.98 and Model B has an AUC of 0.92. Your
# colleague says "Model A is clearly better, let's deploy it." However,
# when you look at the ROC curves, Model B actually has a higher TPR
# than Model A in the FPR range of 0.00 to 0.05. In what situation
# would you choose Model B despite its lower AUC? What does this tell
# you about the limitations of summarizing an entire ROC curve with a
# single number?
#
#
# Question 2: Metric Disagreement
# ---------------------------------
# After running cross-validation, you find that Logistic Regression has
# higher accuracy than Naive Bayes, but Naive Bayes has a higher F1
# score. How is this possible? (Hint: think about the class imbalance
# in the spam dataset.) Which metric would you report to your manager,
# and why? Is there a scenario where accuracy would actually be the
# more appropriate metric to use?
#
#
# Question 3: Cross-Validation Surprise
# ---------------------------------------
# Suppose your 5-fold cross-validation returns F1 scores of
# [0.95, 0.93, 0.94, 0.72, 0.94]. One fold is dramatically lower than
# the others. List at least three possible explanations for why this
# might happen. For each explanation, describe what you would do to
# investigate whether that's the actual cause. Should you simply drop
# that fold and report the average of the other four? Why or why not?
#
# =============================================================================
