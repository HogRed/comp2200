"""
COMP-2200: Decision Trees Homework
==================================

In this assignment, you will:
1. Implement Gini impurity and entropy calculations from scratch
2. Implement information gain to evaluate splits
3. Build a simple decision stump (single split)
4. Use sklearn's DecisionTreeClassifier to explore hyperparameters
5. Analyze feature importance and tree structure

Dataset: Iris (classic ML dataset for classification)

You may use NumPy for numerical operations.
You may use sklearn ONLY for DecisionTreeClassifier and data loading.
You must implement the impurity and split functions FROM SCRATCH.

NAME:
DATE:
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split


# =============================================================================
# PART 1: IMPURITY MEASURES (4 points)
# =============================================================================

def gini_impurity(y):
    """
    Compute the Gini impurity of a set of labels.

    Gini(S) = 1 - sum(p_c^2) for each class c

    where p_c is the proportion of class c in the set.

    Parameters
    ----------
    y : np.ndarray
        Array of class labels (integers)

    Returns
    -------
    float
        Gini impurity (between 0 and 1 - 1/n_classes)
        0 means pure (all same class), higher means more mixed

    Examples
    --------
    >>> gini_impurity(np.array([0, 0, 0, 0]))  # Pure
    0.0
    >>> gini_impurity(np.array([0, 0, 1, 1]))  # Perfectly mixed (binary)
    0.5
    >>> gini_impurity(np.array([0, 0, 0, 1]))  # Mostly one class
    0.375
    """
    # TODO: Implement Gini impurity
    # Hint: Use np.unique with return_counts=True to get class counts
    # Hint: Be careful with empty arrays (return 0.0)
    pass


def entropy(y):
    """
    Compute the entropy of a set of labels.

    Entropy(S) = -sum(p_c * log2(p_c)) for each class c

    where p_c is the proportion of class c in the set.

    Parameters
    ----------
    y : np.ndarray
        Array of class labels (integers)

    Returns
    -------
    float
        Entropy (between 0 and log2(n_classes))
        0 means pure, higher means more mixed

    Examples
    --------
    >>> entropy(np.array([0, 0, 0, 0]))  # Pure
    0.0
    >>> entropy(np.array([0, 0, 1, 1]))  # Perfectly mixed (binary)
    1.0
    >>> entropy(np.array([0, 0, 0, 1]))  # Mostly one class
    0.811...
    """
    # TODO: Implement entropy
    # Hint: Use np.unique with return_counts=True
    # Hint: Be careful with log2(0) - skip classes with 0 count
    # Hint: Be careful with empty arrays (return 0.0)
    pass


# =============================================================================
# PART 2: INFORMATION GAIN (3 points)
# =============================================================================

def information_gain(y, left_mask, impurity_func=gini_impurity):
    """
    Compute the information gain from a split.

    Information Gain = Impurity(parent) - Weighted Average Impurity(children)

    Parameters
    ----------
    y : np.ndarray
        Array of class labels for the parent node
    left_mask : np.ndarray
        Boolean array indicating which samples go to the left child
    impurity_func : callable
        Function to compute impurity (gini_impurity or entropy)

    Returns
    -------
    float
        Information gain (higher is better)

    Examples
    --------
    >>> y = np.array([0, 0, 0, 1, 1, 1])
    >>> left_mask = np.array([True, True, True, False, False, False])  # Perfect split
    >>> information_gain(y, left_mask)  # Should be 0.5 (parent Gini) - 0 = 0.5
    0.5
    """
    # TODO: Implement information gain
    # 1. Compute impurity of parent (all of y)
    # 2. Split y into left (y[left_mask]) and right (y[~left_mask])
    # 3. Compute weighted average impurity of children
    # 4. Return parent_impurity - weighted_child_impurity
    # Hint: Weight by the proportion of samples in each child
    pass


# =============================================================================
# PART 3: FINDING THE BEST SPLIT (4 points)
# =============================================================================

def find_best_split(X, y, feature_idx, impurity_func=gini_impurity):
    """
    Find the best split threshold for a single feature.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix (n_samples, n_features)
    y : np.ndarray
        Class labels (n_samples,)
    feature_idx : int
        Index of the feature to split on
    impurity_func : callable
        Function to compute impurity

    Returns
    -------
    tuple (best_threshold, best_gain)
        best_threshold : float or None
            The threshold value that gives the best split
        best_gain : float
            The information gain from that split

    Notes
    -----
    For each unique value in the feature, try the midpoint between consecutive
    values as a potential threshold. Return the threshold with highest info gain.
    """
    # TODO: Implement finding the best split for a feature
    # 1. Get the feature column: X[:, feature_idx]
    # 2. Get sorted unique values
    # 3. For each pair of consecutive values, compute midpoint threshold
    # 4. Create left_mask = (feature_values <= threshold)
    # 5. Compute information gain
    # 6. Track the best threshold and gain
    # Hint: Skip thresholds that result in empty children
    pass


def find_best_feature_and_split(X, y, impurity_func=gini_impurity):
    """
    Find the best feature and threshold to split on.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix (n_samples, n_features)
    y : np.ndarray
        Class labels (n_samples,)
    impurity_func : callable
        Function to compute impurity

    Returns
    -------
    tuple (best_feature, best_threshold, best_gain)
        best_feature : int
            Index of the best feature to split on
        best_threshold : float
            The threshold value for that feature
        best_gain : float
            The information gain from that split
    """
    # TODO: Implement finding the best feature and split
    # Loop over all features, call find_best_split for each,
    # return the feature/threshold with highest gain
    pass


# =============================================================================
# PART 4: DECISION STUMP (4 points)
# =============================================================================

class DecisionStump:
    """
    A decision stump is a decision tree with only one split (depth=1).

    This is a simple classifier that makes a single yes/no decision.
    """

    def __init__(self, impurity_func=gini_impurity):
        """
        Initialize the decision stump.

        Parameters
        ----------
        impurity_func : callable
            Function to compute impurity (gini_impurity or entropy)
        """
        self.impurity_func = impurity_func
        self.feature_idx = None
        self.threshold = None
        self.left_class = None
        self.right_class = None

    def fit(self, X, y):
        """
        Fit the decision stump to the data.

        Parameters
        ----------
        X : np.ndarray
            Feature matrix (n_samples, n_features)
        y : np.ndarray
            Class labels (n_samples,)

        Returns
        -------
        self
        """
        # TODO: Implement fitting
        # 1. Use find_best_feature_and_split to find the best split
        # 2. Store feature_idx and threshold
        # 3. Compute left_class = majority class of samples where feature <= threshold
        # 4. Compute right_class = majority class of samples where feature > threshold
        # Hint: Use np.bincount and np.argmax to find majority class
        pass

    def predict(self, X):
        """
        Make predictions using the fitted stump.

        Parameters
        ----------
        X : np.ndarray
            Feature matrix (n_samples, n_features)

        Returns
        -------
        np.ndarray
            Predicted class labels (n_samples,)
        """
        # TODO: Implement prediction
        # For each sample, if feature <= threshold, predict left_class, else right_class
        pass


# =============================================================================
# PART 5: SKLEARN EXPLORATION
# =============================================================================

def explore_tree_depth(X_train, y_train, n_repeats=20):
    """
    Explore how tree depth affects training and validation accuracy.

    Iris is small: a single validation split would hold only ~20 flowers, so
    its accuracy jumps around from split to split. Instead we split the
    TRAINING data 80/20 into fit/validation sets many times (n_repeats
    different random splits) and AVERAGE the accuracies. Repeating and
    averaging is the core idea behind cross-validation (coming soon!).

    The test set is never touched here. It is used once, at the very end.

    Returns
    -------
    tuple (depths, train_accs, val_accs), accuracies averaged over the repeats
    """
    depths = range(1, 11)
    train_accs = np.zeros(len(depths))
    val_accs = np.zeros(len(depths))

    for seed in range(n_repeats):
        # PROVIDED: a fresh random fit/validation split of the training data
        X_fit, X_val, y_fit, y_val = train_test_split(
            X_train, y_train, test_size=0.2, random_state=seed, stratify=y_train
        )

        for i, depth in enumerate(depths):
            # TODO: Train a DecisionTreeClassifier(max_depth=depth, random_state=42)
            #       on (X_fit, y_fit)
            # Add its training accuracy (on X_fit, y_fit) to train_accs[i]
            # Add its validation accuracy (on X_val, y_val) to val_accs[i]
            pass

    # Average over the repeats
    train_accs /= n_repeats
    val_accs /= n_repeats

    # Plot results
    plt.figure(figsize=(10, 6))
    plt.plot(depths, train_accs, 'b-o', label='Training Accuracy')
    plt.plot(depths, val_accs, 'r-o', label=f'Validation Accuracy (avg of {n_repeats} splits)')
    plt.xlabel('Max Depth')
    plt.ylabel('Accuracy')
    plt.title('Effect of Tree Depth on Accuracy')
    plt.legend()
    plt.grid(True)
    plt.savefig('depth_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()

    return depths, train_accs, val_accs


def visualize_tree(clf, feature_names, class_names, filename='tree_visualization.png'):
    """
    Visualize a fitted decision tree.

    Parameters
    ----------
    clf : DecisionTreeClassifier
        Fitted decision tree
    feature_names : list
        Names of the features
    class_names : list
        Names of the classes
    filename : str
        Output filename for the visualization
    """
    plt.figure(figsize=(20, 10))
    plot_tree(clf, feature_names=feature_names, class_names=class_names,
              filled=True, rounded=True, fontsize=10)
    plt.title('Decision Tree Visualization')
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.show()


def analyze_feature_importance(clf, feature_names):
    """
    Analyze and display feature importance from a fitted tree.

    Parameters
    ----------
    clf : DecisionTreeClassifier
        Fitted decision tree
    feature_names : list
        Names of the features
    """
    importances = clf.feature_importances_

    # Sort by importance
    indices = np.argsort(importances)[::-1]

    print("Feature Importance Ranking:")
    print("-" * 40)
    for i, idx in enumerate(indices):
        print(f"{i+1}. {feature_names[idx]}: {importances[idx]:.4f}")

    # Plot
    plt.figure(figsize=(10, 6))
    plt.bar(range(len(importances)), importances[indices])
    plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=45)
    plt.xlabel('Feature')
    plt.ylabel('Importance')
    plt.title('Feature Importance')
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight')
    plt.show()


# =============================================================================
# MAIN FUNCTION
# =============================================================================

def main():
    """Main function to run all parts of the homework."""

    print("=" * 60)
    print("DECISION TREES HOMEWORK")
    print("=" * 60)

    # Load data
    iris = load_iris()
    X, y = iris.data, iris.target
    feature_names = iris.feature_names
    class_names = list(iris.target_names)

    print(f"\nDataset: Iris")
    print(f"Samples: {X.shape[0]}")
    print(f"Features: {X.shape[1]} - {feature_names}")
    print(f"Classes: {len(class_names)} - {class_names}")

    # -------------------------------------------------------------------------
    # Split data: 70% training, 30% test
    # -------------------------------------------------------------------------
    # The TEST set is set aside now and used ONCE, at the very end, for a fair
    # estimate of real-world accuracy. To choose the tree depth (Part 5) we
    # carve VALIDATION sets out of the training data instead. If we picked the
    # depth with the test set, we'd be "peeking", and the final test accuracy
    # would be overly optimistic.
    # -------------------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    print(f"\nTrain size: {len(X_train)}, Test size: {len(X_test)}")

    # -------------------------------------------------------------------------
    # PART 1: Test impurity functions
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("PART 1: IMPURITY MEASURES")
    print("=" * 60)

    # Test cases
    pure = np.array([0, 0, 0, 0])
    mixed_binary = np.array([0, 0, 1, 1])
    mixed_ternary = np.array([0, 0, 1, 1, 2, 2])

    print("\nGini Impurity Tests:")
    print(f"  Pure [0,0,0,0]: {gini_impurity(pure):.4f} (expected: 0.0)")
    print(f"  Mixed binary [0,0,1,1]: {gini_impurity(mixed_binary):.4f} (expected: 0.5)")
    print(f"  Mixed ternary [0,0,1,1,2,2]: {gini_impurity(mixed_ternary):.4f} (expected: 0.6667)")

    print("\nEntropy Tests:")
    print(f"  Pure [0,0,0,0]: {entropy(pure):.4f} (expected: 0.0)")
    print(f"  Mixed binary [0,0,1,1]: {entropy(mixed_binary):.4f} (expected: 1.0)")
    print(f"  Mixed ternary [0,0,1,1,2,2]: {entropy(mixed_ternary):.4f} (expected: 1.585)")

    # -------------------------------------------------------------------------
    # PART 2: Test information gain
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("PART 2: INFORMATION GAIN")
    print("=" * 60)

    # Perfect split test
    y_test_split = np.array([0, 0, 0, 1, 1, 1])
    perfect_mask = np.array([True, True, True, False, False, False])
    bad_mask = np.array([True, False, True, False, True, False])

    print("\nInformation Gain Tests (using Gini):")
    print(f"  Perfect split: {information_gain(y_test_split, perfect_mask):.4f} (expected: 0.5)")
    print(f"  Bad split: {information_gain(y_test_split, bad_mask):.4f} (expected: 0.0556)")

    # -------------------------------------------------------------------------
    # PART 3: Test finding best split
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("PART 3: FINDING BEST SPLIT")
    print("=" * 60)

    print("\nFinding best split for each feature on training data:")
    for i, name in enumerate(feature_names):
        threshold, gain = find_best_split(X_train, y_train, i)
        print(f"  {name}: threshold={threshold:.2f}, gain={gain:.4f}")

    print("\nFinding overall best feature and split:")
    best_feat, best_thresh, best_gain = find_best_feature_and_split(X_train, y_train)
    print(f"  Best feature: {feature_names[best_feat]}")
    print(f"  Best threshold: {best_thresh:.2f}")
    print(f"  Information gain: {best_gain:.4f}")

    # -------------------------------------------------------------------------
    # PART 4: Test decision stump
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("PART 4: DECISION STUMP")
    print("=" * 60)

    stump = DecisionStump()
    stump.fit(X_train, y_train)

    print(f"\nDecision Stump trained:")
    print(f"  Split feature: {feature_names[stump.feature_idx]}")
    print(f"  Split threshold: {stump.threshold:.2f}")
    print(f"  Left class: {class_names[stump.left_class]}")
    print(f"  Right class: {class_names[stump.right_class]}")

    y_pred_train = stump.predict(X_train)
    y_pred_test = stump.predict(X_test)
    train_acc = np.mean(y_pred_train == y_train)
    test_acc = np.mean(y_pred_test == y_test)

    print(f"\n  Training accuracy: {train_acc:.4f}")
    print(f"  Test accuracy: {test_acc:.4f}")

    # -------------------------------------------------------------------------
    # PART 5: Sklearn exploration
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("PART 5: SKLEARN EXPLORATION")
    print("=" * 60)

    # Explore depth effect (validation splits come from the TRAINING data)
    print("\nAnalyzing effect of tree depth...")
    depths, train_accs, val_accs = explore_tree_depth(X_train, y_train)

    # Find optimal depth using AVERAGE VALIDATION accuracy (not test!)
    best_depth = list(depths)[int(np.argmax(val_accs))]
    print(f"\nBest depth based on average validation accuracy: {best_depth}")

    # Train final tree with optimal depth on ALL the training data
    print(f"\nTraining tree with max_depth={best_depth}...")
    clf = DecisionTreeClassifier(max_depth=best_depth, random_state=42)
    clf.fit(X_train, y_train)

    print(f"  Training accuracy: {clf.score(X_train, y_train):.4f}")
    print(f"  Test accuracy:     {clf.score(X_test, y_test):.4f}")
    print("  (Test accuracy is our unbiased estimate of real-world performance)")

    # Visualize tree
    print("\nVisualizing tree...")
    visualize_tree(clf, feature_names, class_names)

    # Feature importance
    print("\nAnalyzing feature importance...")
    analyze_feature_importance(clf, feature_names)

    # -------------------------------------------------------------------------
    # ANALYSIS QUESTIONS (Answer in comments or separate document)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("ANALYSIS QUESTIONS")
    print("=" * 60)
    print("""
    Answer the following questions based on your results:

1. Impurity Measures (1 point)
Compare Gini impurity and Entropy. When might you prefer one over the other? Do they
give similar results in practice?

2. Overfitting (1 point)
Based on your depth analysis plot, at what depth does overfitting begin to appear? How can
you tell from the training vs. validation accuracy curves? Why do we choose the depth
using the validation set instead of the test set?

3. Feature Importance (1 point)
Which features are most important for classifying Iris species according to your tree? Does
this make intuitive sense given what you know about the dataset?

4. Stump vs. Full Tree (1 point)
Compare the accuracy of your decision stump to the full sklearn tree. What does this tell
you about how separable the Iris classes are?

5. Interpretability (1 point)
Look at your tree visualization. Could you explain the tree’s decision-making process to
someone without ML knowledge? Write a 2–3 sentence explanation of how the tree classifies
an Iris flower.

    """)

    print("\n" + "=" * 60)
    print("HOMEWORK COMPLETE")
    print("=" * 60)
    print("\nFiles generated:")
    print("  - depth_analysis.png")
    print("  - tree_visualization.png")
    print("  - feature_importance.png")


if __name__ == "__main__":
    main()