"""
COMP-2200: Introduction to Machine Learning
Homework: Naive Bayes Spam Classifier (From Scratch)

In this assignment, you will implement a Multinomial Naive Bayes classifier
from scratch using only NumPy. You will then use it to classify SMS messages
as spam or ham (not spam).

IMPORTANT: Do NOT use scikit-learn for the classifier itself. You may only use:
    - numpy (for numerical operations)
    - pandas (for data loading)
    - urllib/requests (for downloading data)
    - re (for text preprocessing)
    - collections.Counter (for counting)

Author: [YOUR NAME HERE]
Date: [DATE]
"""

import numpy as np
import pandas as pd
import re
from collections import Counter
from urllib.request import urlretrieve
import os

# =============================================================================
# PART 0: DATA LOADING (PROVIDED - DO NOT MODIFY)
# =============================================================================

def download_data():
    """Download the SMS Spam Collection dataset if not already present."""
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
    zip_path = "smsspamcollection.zip"

    if not os.path.exists("SMSSpamCollection"):
        print("Downloading SMS Spam Collection dataset...")
        urlretrieve(url, zip_path)

        import zipfile
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(".")
        os.remove(zip_path)
        print("Download complete!")
    else:
        print("Dataset already exists.")


def load_data():
    """Load and return the SMS spam dataset."""
    download_data()

    # Load the data
    df = pd.read_csv("SMSSpamCollection", sep='\t', header=None, names=['label', 'message'])

    # Convert labels to binary (spam=1, ham=0)
    df['label'] = (df['label'] == 'spam').astype(int)

    return df


def preprocess_text(text):
    """
    Basic text preprocessing:
    - Convert to lowercase
    - Remove non-alphabetic characters
    - Split into words
    """
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    words = text.split()
    return words


def create_vocabulary(texts, min_freq=2):
    """
    Create a vocabulary from a list of texts.
    Only include words that appear at least min_freq times.

    Returns:
        vocab: dict mapping word -> index
    """
    word_counts = Counter()
    for text in texts:
        words = preprocess_text(text)
        word_counts.update(words)

    # Filter by minimum frequency and create vocab
    vocab = {}
    idx = 0
    for word, count in word_counts.items():
        if count >= min_freq:
            vocab[word] = idx
            idx += 1

    return vocab


def texts_to_bow(texts, vocab):
    """
    Convert a list of texts to a bag-of-words matrix.

    Args:
        texts: list of strings
        vocab: dict mapping word -> index

    Returns:
        X: numpy array of shape (n_samples, vocab_size)
           where X[i, j] = count of word j in document i
    """
    n_samples = len(texts)
    vocab_size = len(vocab)
    X = np.zeros((n_samples, vocab_size), dtype=np.int32)

    for i, text in enumerate(texts):
        words = preprocess_text(text)
        for word in words:
            if word in vocab:
                X[i, vocab[word]] += 1

    return X


# =============================================================================
# PART 1: IMPLEMENT THE NAIVE BAYES CLASSIFIER
# =============================================================================

class NaiveBayesClassifier:
    """
    Multinomial Naive Bayes Classifier for text classification.

    You must implement:
        - fit(X, y): Learn the model parameters from training data
        - predict(X): Predict class labels for new data
        - predict_proba(X): Predict class probabilities for new data

    Remember:
        - Use Laplace smoothing (alpha=1) to avoid zero probabilities
        - Use log probabilities to avoid numerical underflow
    """

    def __init__(self, alpha=1.0):
        """
        Initialize the classifier.

        Args:
            alpha: Laplace smoothing parameter (default=1.0)
        """
        self.alpha = alpha

        # These will be set during fit()
        self.classes_ = None          # Unique class labels
        self.class_log_prior_ = None  # Log of class prior probabilities
        self.feature_log_prob_ = None # Log of feature likelihoods P(word|class)

    def fit(self, X, y):
        """
        Fit the Naive Bayes classifier.

        Args:
            X: numpy array of shape (n_samples, n_features)
               Bag-of-words representation (word counts)
            y: numpy array of shape (n_samples,)
               Class labels (0 or 1)

        Returns:
            self

        TODO: Implement this method!

        Steps:
        1. Identify unique classes and store in self.classes_
        2. Compute class priors P(C) and store LOG priors in self.class_log_prior_
           - P(C) = (# samples in class C) / (total # samples)
        3. For each class, compute feature likelihoods P(word|C) with Laplace smoothing
           - P(word|C) = (count of word in class C + alpha) / (total words in class C + alpha * vocab_size)
           - Store LOG probabilities in self.feature_log_prob_

        Hint: self.feature_log_prob_ should have shape (n_classes, n_features)
        """
        # YOUR CODE HERE
        # --------------

        pass  # Remove this line when you implement the method

        # --------------
        # END YOUR CODE

        return self

    def predict(self, X):
        """
        Predict class labels for samples in X.

        Args:
            X: numpy array of shape (n_samples, n_features)
               Bag-of-words representation (word counts)

        Returns:
            y_pred: numpy array of shape (n_samples,)
                    Predicted class labels

        TODO: Implement this method!

        Steps:
        1. Compute log-probability scores for each class
           - score(C) = log P(C) + sum over words of (word_count * log P(word|C))
        2. Predict the class with the highest score

        Hint: Use numpy's argmax function
        """
        # YOUR CODE HERE
        # --------------

        pass  # Remove this line when you implement the method

        # --------------
        # END YOUR CODE

    def predict_proba(self, X):
        """
        Predict class probabilities for samples in X.

        Args:
            X: numpy array of shape (n_samples, n_features)
               Bag-of-words representation (word counts)

        Returns:
            proba: numpy array of shape (n_samples, n_classes)
                   Predicted class probabilities

        TODO: Implement this method!

        Steps:
        1. Compute log-probability scores for each class (same as predict)
        2. Convert to actual probabilities using softmax:
           - Subtract max score for numerical stability
           - Apply exp()
           - Normalize so each row sums to 1
        """
        # YOUR CODE HERE
        # --------------

        pass  # Remove this line when you implement the method

        # --------------
        # END YOUR CODE


# =============================================================================
# PART 2: IMPLEMENT EVALUATION METRICS
# =============================================================================

def accuracy_score(y_true, y_pred):
    """
    Compute accuracy: (# correct) / (# total)

    TODO: Implement this function!
    """
    # YOUR CODE HERE
    # --------------

    pass  # Remove this line

    # --------------
    # END YOUR CODE


def precision_score(y_true, y_pred, positive_class=1):
    """
    Compute precision: TP / (TP + FP)

    Precision answers: "Of all predicted positives, how many were actually positive?"

    TODO: Implement this function!

    Hint:
        - TP (True Positives) = predicted positive AND actually positive
        - FP (False Positives) = predicted positive AND actually negative
    """
    # YOUR CODE HERE
    # --------------

    pass  # Remove this line

    # --------------
    # END YOUR CODE


def recall_score(y_true, y_pred, positive_class=1):
    """
    Compute recall: TP / (TP + FN)

    Recall answers: "Of all actual positives, how many did we catch?"

    TODO: Implement this function!

    Hint:
        - TP (True Positives) = predicted positive AND actually positive
        - FN (False Negatives) = predicted negative AND actually positive
    """
    # YOUR CODE HERE
    # --------------

    pass  # Remove this line

    # --------------
    # END YOUR CODE


def f1_score(y_true, y_pred, positive_class=1):
    """
    Compute F1 score: 2 * (precision * recall) / (precision + recall)

    F1 is the harmonic mean of precision and recall.

    TODO: Implement this function!

    Hint: Use your precision_score and recall_score functions!
    """
    # YOUR CODE HERE
    # --------------

    pass  # Remove this line

    # --------------
    # END YOUR CODE


def confusion_matrix(y_true, y_pred):
    """
    Compute the confusion matrix.

    Returns:
        matrix: 2x2 numpy array where:
            matrix[0,0] = TN (True Negatives)
            matrix[0,1] = FP (False Positives)
            matrix[1,0] = FN (False Negatives)
            matrix[1,1] = TP (True Positives)

    TODO: Implement this function!
    """
    # YOUR CODE HERE
    # --------------

    pass  # Remove this line

    # --------------
    # END YOUR CODE


# =============================================================================
# PART 3: ANALYSIS
# =============================================================================

def get_top_spam_words(clf, vocab, n=20):
    """
    Find the words most indicative of spam.

    Args:
        clf: trained NaiveBayesClassifier
        vocab: vocabulary dict (word -> index)
        n: number of top words to return

    Returns:
        List of (word, score) tuples for the top spam-indicating words

    TODO: Implement this function!

    Hint: Compare log P(word|spam) - log P(word|ham) for each word.
          Higher values = more indicative of spam.
    """
    # YOUR CODE HERE
    # --------------

    pass  # Remove this line

    # --------------
    # END YOUR CODE


def get_top_ham_words(clf, vocab, n=20):
    """
    Find the words most indicative of ham (not spam).

    TODO: Implement this function!

    Hint: Same as above, but look for words where log P(word|ham) - log P(word|spam) is high.
    """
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
    Main function to run the complete pipeline.

    TODO: Complete this function to:
    1. Load and preprocess the data
    2. Split into training and test sets
    3. Train your Naive Bayes classifier
    4. Evaluate on the test set
    5. Print results and analysis
    """
    print("=" * 60)
    print("COMP-2200: Naive Bayes Spam Classifier")
    print("=" * 60)

    # Step 1: Load data
    print("\n[1] Loading data...")
    df = load_data()
    print(f"    Total messages: {len(df)}")
    print(f"    Spam messages: {df['label'].sum()}")
    print(f"    Ham messages: {len(df) - df['label'].sum()}")

    # Step 2: Create train/test split (80/20)
    print("\n[2] Splitting data...")
    np.random.seed(42)  # For reproducibility
    indices = np.random.permutation(len(df))
    split_idx = int(0.8 * len(df))

    train_idx = indices[:split_idx]
    test_idx = indices[split_idx:]

    train_texts = df.iloc[train_idx]['message'].values
    test_texts = df.iloc[test_idx]['message'].values
    y_train = df.iloc[train_idx]['label'].values
    y_test = df.iloc[test_idx]['label'].values

    print(f"    Training samples: {len(train_texts)}")
    print(f"    Test samples: {len(test_texts)}")

    # Step 3: Create vocabulary and convert to bag-of-words
    print("\n[3] Creating vocabulary and bag-of-words representation...")
    vocab = create_vocabulary(train_texts, min_freq=2)
    print(f"    Vocabulary size: {len(vocab)}")

    X_train = texts_to_bow(train_texts, vocab)
    X_test = texts_to_bow(test_texts, vocab)

    # Step 4: Train classifier
    print("\n[4] Training Naive Bayes classifier...")
    # YOUR CODE HERE
    # --------------
    # Create and train your NaiveBayesClassifier

    clf = None  # Replace with: clf = NaiveBayesClassifier(alpha=1.0)
                # Then call: clf.fit(X_train, y_train)

    # --------------
    # END YOUR CODE

    # Step 5: Make predictions
    print("\n[5] Making predictions on test set...")
    # YOUR CODE HERE
    # --------------
    # Use clf.predict() to get predictions

    y_pred = None  # Replace with actual predictions

    # --------------
    # END YOUR CODE

    # Step 6: Evaluate
    print("\n[6] Evaluation Results:")
    print("-" * 40)
    # YOUR CODE HERE
    # --------------
    # Calculate and print: accuracy, precision, recall, F1
    # Print the confusion matrix

    # Example output format:
    # print(f"    Accuracy:  {accuracy:.4f}")
    # print(f"    Precision: {precision:.4f}")
    # print(f"    Recall:    {recall:.4f}")
    # print(f"    F1 Score:  {f1:.4f}")
    # print(f"\n    Confusion Matrix:")
    # print(f"    {cm}")

    # --------------
    # END YOUR CODE

    # Step 7: Analysis - Top spam/ham words
    print("\n[7] Top Words Analysis:")
    print("-" * 40)
    # YOUR CODE HERE
    # --------------
    # Use get_top_spam_words() and get_top_ham_words()
    # Print the results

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