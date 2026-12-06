"""
COMP-2200: Introduction to Machine Learning
Homework: Neural Networks

In this assignment you will explore neural networks at the conceptual level:

  Part 1 - Implement a forward pass step-by-step (numpy only, no sklearn)
  Part 2 - Train your first MLP and see why scaling matters
  Part 3 - Compare activation functions on real data
  Part 4 - Investigate how learning rate affects training

IMPORTANT:
  - Part 1: numpy ONLY (no sklearn for the forward pass computation)
  - Parts 2-4: use sklearn's MLPClassifier (not TensorFlow/PyTorch/Keras)

Allowed libraries:
  - numpy
  - matplotlib
  - sklearn.datasets      (load_digits ONLY)
  - sklearn.model_selection (train_test_split ONLY)
  - sklearn.preprocessing   (StandardScaler ONLY)
  - sklearn.neural_network  (MLPClassifier ONLY)
  - sklearn.metrics         (accuracy_score ONLY)

Author: [YOUR NAME HERE]
Date:   [DATE]
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score


# =============================================================================
# PART 1: THE FORWARD PASS  (5 points)
# =============================================================================
#
# This part has NOTHING to do with sklearn.  You are implementing the math
# from the lecture slides using only numpy.
#
# Goal: understand exactly what happens when data flows through a network.
#
# =============================================================================

def relu(z):
    """
    Apply the ReLU activation function element-wise.
    
    Parameters
    ----------
    z : np.ndarray or float
        Pre-activation value(s).

    Returns
    -------
    np.ndarray or float
        z where z > 0, else 0.
    """
    # YOUR CODE HERE
    # --------------
    # Hint: np.maximum(0, z) applies max(0, ...) element-wise.
    # return ...

    pass  # Remove this line

    # --------------
    # END YOUR CODE


def sigmoid(z):
    """
    Apply the sigmoid activation function element-wise.


    Parameters
    ----------
    z : np.ndarray or float
        Pre-activation value(s).

    Returns
    -------
    np.ndarray or float
        Values in (0, 1).
    """
    # YOUR CODE HERE
    # --------------
    # Hint: np.exp(-z) computes e^(-z).
    # return ...

    pass  # Remove this line

    # --------------
    # END YOUR CODE


def forward_pass(x, W1, b1, W2, b2):
    """
    Compute one forward pass through a 2-layer network.


    Parameters
    ----------
    x  : np.ndarray, shape (n_inputs,)
        A single input sample.
    W1 : np.ndarray, shape (n_hidden, n_inputs)
        Hidden layer weights.  Row i holds the weights for hidden neuron i.
    b1 : np.ndarray, shape (n_hidden,)
        Hidden layer biases.
    W2 : np.ndarray, shape (n_hidden,)
        Output layer weights.  (One output neuron, so this is a 1-D array.)
    b2 : float
        Output bias.

    Returns
    -------
    y_hat : float
        Network output --- a probability between 0 and 1.
    a1 : np.ndarray, shape (n_hidden,)
        Hidden layer activations (useful for checking your work).
    z1 : np.ndarray, shape (n_hidden,)
        Hidden layer pre-activations (useful for checking your work).
    """
    # YOUR CODE HERE

    pass  # Remove this line

    # --------------
    # END YOUR CODE

    return y_hat, a1, z1


# =============================================================================
# PART 2: TRAINING YOUR FIRST MLP  (7 points)
# =============================================================================

def train_mlp(X_train, y_train, X_test, y_test):
    """
    Train an MLP classifier on the digits dataset and plot its loss curve.

    Parameters
    ----------
    X_train, X_test : np.ndarray   (already scaled by main)
    y_train, y_test : np.ndarray

    Returns
    -------
    clf : MLPClassifier
        The trained classifier.
    """
    # YOUR CODE HERE

    pass  # Remove this line

    # --------------
    # END YOUR CODE

    return clf


def compare_scaling(X_train_raw, y_train, X_test_raw, y_test,
                    X_train_sc, X_test_sc):
    """
    Show why feature scaling matters for neural networks.


    Parameters
    ----------
    X_train_raw, X_test_raw : np.ndarray   original pixel values (0-16)
    y_train, y_test         : np.ndarray
    X_train_sc, X_test_sc   : np.ndarray   StandardScaler applied
    """
    # YOUR CODE HERE
    # --------------

    pass  # Remove this line

    # --------------
    # END YOUR CODE


# =============================================================================
# PART 3: ACTIVATION FUNCTION COMPARISON  (4 points)
# =============================================================================

def compare_activations(X_train, y_train, X_test, y_test):
    """
    Compare three hidden-layer activation functions on the digits dataset.

    Parameters
    ----------
    X_train, X_test : np.ndarray   (already scaled)
    y_train, y_test : np.ndarray
    """
    activations = ['relu', 'tanh', 'logistic']

    # YOUR CODE HERE

    pass  # Remove this line

    # --------------
    # END YOUR CODE


# =============================================================================
# PART 4: LEARNING RATE EFFECTS  (4 points)
# =============================================================================

def learning_rate_effects(X_train, y_train, X_test, y_test):
    """
    Investigate how learning rate affects training.

    Parameters
    ----------
    X_train, X_test : np.ndarray   (already scaled)
    y_train, y_test : np.ndarray
    """
    learning_rates = [1e-5, 0.01, 2.0]

    # YOUR CODE HERE
    # --------------

    pass  # Remove this line

    # --------------
    # END YOUR CODE


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 60)
    print("COMP-2200: Neural Networks Homework")
    print("=" * 60)

    # -------------------------------------------------------------------------
    # [1] Verify forward pass against the lecture worked example
    # -------------------------------------------------------------------------
    print("\n[1] Verifying forward pass (lecture worked example)...")


    # -------------------------------------------------------------------------
    # [2] Load and prepare the digits dataset
    # -------------------------------------------------------------------------
    print("\n[2] Loading digits dataset...")


    # -------------------------------------------------------------------------
    # [3] Train MLP
    # -------------------------------------------------------------------------
    print("\n[3] Training MLP  (hidden_layer_sizes=(64, 32), relu, 300 epochs)...")

    # -------------------------------------------------------------------------
    # [4] Scaling comparison
    # -------------------------------------------------------------------------
    print("\n[4] Comparing scaled vs. unscaled training...")


    # -------------------------------------------------------------------------
    # [5] Activation function comparison
    # -------------------------------------------------------------------------
    print("\n[5] Comparing activation functions...")

    # -------------------------------------------------------------------------
    # [6] Learning rate effects
    # -------------------------------------------------------------------------
    print("\n[6] Investigating learning rate effects...")

    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


# =============================================================================
# CRITICAL THINKING QUESTIONS  (3 points, 1 point each)
# =============================================================================
#
# Answer each question by replacing the placeholder text in the strings below.
# Write 2-3 sentences per question.  Your answers will be printed when you
# run the script.
#
# =============================================================================

QUESTION_1 = """
[Your answer here]

Q1 Prompt: In your forward pass, hidden neuron 1 produced an activation of 0.0
because its pre-activation was -1.4 (negative, killed by ReLU).  If a neuron
always outputs 0 for every training example, its incoming weights never receive
a useful gradient update --- this is called a "dead neuron."  Based on what you
know about gradient descent, explain WHY a neuron that always outputs 0 cannot
learn.  What does the weight update rule need, and what is missing when the
activation is always 0?  (2-3 sentences)
"""

QUESTION_2 = """
[Your answer here]

Q2 Prompt: In Part 2, scaling improved both accuracy and convergence speed.
Most students can see THAT scaling helps; the deeper question is WHY.  Explain
the mechanism: what specifically goes wrong in the gradient descent update when
one feature has values in the range [0, 16] and another has values in [0, 1]?
Your answer should mention weights and gradient magnitudes.  (2-3 sentences)
"""

QUESTION_3 = """
[Your answer here]

Q3 Prompt: Your MLP achieved ~97% accuracy on the digits test set.  A
classmate also gets 97% using a Random Forest and concludes: "Neural networks
are not worth the extra complexity here."  Do you agree or disagree?  Give one
situation where you would strongly prefer the neural network and one where you
would prefer the Random Forest, citing specific reasons from the lecture.
(3-4 sentences)
"""


# =============================================================================
# RUN
# =============================================================================

def print_critical_thinking():
    print("\n[7] Critical Thinking Answers")
    print("\n  Q1 --- Dead Neurons:")
    print("  " + QUESTION_1.strip())
    print("\n  Q2 --- Scaling and Gradients:")
    print("  " + QUESTION_2.strip())
    print("\n  Q3 --- When to Use Neural Networks:")
    print("  " + QUESTION_3.strip())


if __name__ == "__main__":
    main()
    print_critical_thinking()
