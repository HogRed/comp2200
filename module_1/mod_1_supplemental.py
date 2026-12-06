## supplemental model primers
import numpy as np
import matplotlib.pyplot as plt

# create two functions; sigmoid and softmax
def sigmoid(z):
    return 1 / (1 + np.exp(-z)) # e^-z

def softmax(z):
    # subtraction in the numerator is for numerical stability
    # we do this because np.exp() grows extremely fast.
    # if any entry of z is even moderately large, np.exp(z)
    # can overflow to Inf, and then that makes your calc
    # become Inf / Inf; this yields either NaN or undefined behavior
    exp_z = np.exp(z - np.max(z))
    return exp_z / exp_z.sum(axis=0)

# demo data
# imagine a model predicts scores for two classes (binary)
logit_binary = 2.5

# imagine a model predicts scores for 3 classes: [Cat, Dog, Bird]
logits_multiclass = np.array([2.0, 1.0, 0.1])

# apply functions
sig_output = sigmoid(logit_binary)
soft_output = softmax(logits_multiclass)

# outputs
print(f'Raw logit: {logit_binary}')
print(f'Probability: {sig_output:.4f} (roughly {sig_output*100:.1f}%)')
print(f'Interpretation: the model is {sig_output*100:.1f}% sure that this is class 1.')

print(f'Raw logits: {logits_multiclass}')
print(f'Probabilities: {soft_output}')
print(f'Sum of probs: {np.sum(soft_output)}')
print(f'Interpretation: Model is most confident point is of the cat class.')

## how to plot sigmoid curve
# generate data
z = np.linspace(-10, 10, 100)
output = sigmoid(z)

plt.figure(figsize=(8,4))
plt.plot(z, output, label=r'$\sigma(z) = \frac{1}{1+e^{-z}}$',
         color = 'blue', linewidth=3)

plt.axvline(x = 0, color = 'k', linestyle='--', alpha=0.3) # center line
plt.axhline(y = 0.5, color='r', linestyle = ':', alpha= 0.5, label= 'Decision threshold (0.5)')
plt.title('The Sigmoid Activation Function')
plt.xlabel('Input (z)')
plt.ylabel('Probability')
plt.grid(True, alpha=0.3)
plt.legend(fontsize=12)
plt.tight_layout()
plt.show()

## decision boundary plot
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.datasets import make_moons # half moons dataset

# generate synthetic data (two interleaving half circles)
X, y = make_moons(n_samples = 300, noise = 0.2, random_state = 42)

# train models
log_reg = LogisticRegression()
log_reg.fit(X, y)

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X,y)

# set up plotting mesh
x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
y_min, y_max = X[:, 1].min() -0.5, X[:, 1].max() + 0.5

# create grid
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                    np.arange(y_min, y_max, 0.02))


# function to plot decision boundary
def plot_boundary(model, ax, title):
    # predict for every single point on the background grid
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]) # concat together x & y grid points
                                                     # ravel() makes them each 1D
    # reshaping preds to match xx grid shape
    Z = Z.reshape(xx.shape)
    print(Z.shape)

    # plot contour and data points
    ax.contourf(xx, yy, Z, alpha=0.3, cmap='coolwarm')
    ax.scatter(X[:, 0], X[:, 1], c = y, s = 30, edgecolor = 'k', cmap='coolwarm')
    ax.set_title(title)

# create a comparison plot for the two models
fig, axes = plt.subplots(1, 2, figsize=(12,5))
plot_boundary(log_reg, axes[0], 'Logistic Regression\n(Linear Boundary)')
plot_boundary(knn, axes[1], 'KNN (k=5)\n(Non-Linear Boundary)')
plt.tight_layout()
plt.show()

## accuracy paradox
from sklearn.metrics import accuracy_score, confusion_matrix
# scenario: 100 patients
# 0 healthy (95)
# 1 sick (5 patients)
y_true = ([0]*95) + ([1] * 5)

# model a: lazy model; it predicts 0 no matter what
y_pred_lazy = [0] * 100

# model b; real model, it catches 3 sick people but falsely alarms 2 healthy
y_pred_real = ([0]*93) + ([1]*2) + ([1]*3) + ([0]*2)

# calculate our accuracy
acc_lazy = accuracy_score(y_true, y_pred_lazy)
acc_real = accuracy_score(y_true, y_pred_real)

print(f'Lazy model accuracy: {acc_lazy:.2f}')
print(f'Real model accuracy: {acc_real:.2f}')

# confusion matrix, follow this format: [[TN, FP], [FN, TP]]
cm_lazy = confusion_matrix(y_true, y_pred_lazy)
cm_real = confusion_matrix(y_true, y_pred_real)

print(f'Lazy model caught: {cm_lazy[1,1]} sick people.')
print(f'Real model caught: {cm_real[1,1]} sick people.')