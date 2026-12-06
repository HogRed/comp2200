# COMP-2200: Introduction to Machine Learning

Starter code, class notebooks, and setup guides for **COMP 2200 — Introduction to Machine Learning** at Harding University, taught by Dr. Joe Faith.

The course takes an intuition-first approach to machine learning, helping students understand models through the lens of **linear algebra, vectors, shapes, and geometric reasoning**. Inside this repo you'll find:

- **From-scratch Python starters** that avoid "magic" ML functions — you build the algorithm, then check it against scikit-learn
- **Visual, well-commented class notebooks** designed to build strong intuition
- **Module-organized content** that follows the flow of the course
- **Setup guides** ([Git & GitHub](SETUP_GIT_GITHUB.md), [Python & VS Code](SETUP_PYTHON_VSCODE.md)) to get your environment working

The goal is to help you see ML not just as code, but as a set of interconnected mathematical ideas — each grounded in vectors, matrices, and the geometry behind data.

---

## What's in each module

| Folder | Topic | Starter / homework |
|---|---|---|
| `module_1/` | Why ML? Python, NumPy & plotting basics | `comp2200_Hw1_Skeleton.py` |
| `module_2/` | Working with vectors | `hw_vector_matchmaker_skeleton.py` |
| `module_3/` | Linear algebra continued & K-Nearest Neighbors | `hw_knn_skeleton.py` |
| `module_4/` | Calculus, gradient descent & logistic regression | `comp2200_hw4_skeleton.py` |
| `module_5/` | Probability & Naive Bayes | `hw_naive_bayes_skeleton.py` |
| `module_6/` | Model evaluation | `hw_evaluation_skeleton.py` |
| `module_7/` | Decision trees | `hw_decision_trees_skeleton.py` |
| `module_8/` | Ensembles & AdaBoost | `hw_adaboost_skeleton.py` |
| `module_9/` | Cross-validation & hyperparameter tuning | `hw_cross_validation_skeleton.py` |
| `module_10/` | Feature engineering & PCA | `hw_feature_pca_skeleton.py` |
| `module_11/` | Support vector machines | `hw_svm_skeleton.py` |
| `module_12/` | Neural networks | `hw_neural_networks_skeleton.py` |
| `module_13/` | K-Means clustering | `hw_kmeans_skeleton.py` |

Lecture slides and assignment handouts are posted on Canvas.

### Readings

Classic papers we read during the course (follow the links — they are not stored in this repo):

- **AdaBoost (module 8):** Y. Freund and R. E. Schapire, "A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting," *Journal of Computer and System Sciences* 55(1), 1997. <https://doi.org/10.1006/jcss.1997.1504>
- **Support Vector Machines (module 11):** V. N. Vapnik, *The Nature of Statistical Learning Theory*, Springer, 1995. Chapter 5, "Constructing Learning Algorithms," §5.4–5.8 (pp. 127–149). <https://doi.org/10.1007/978-1-4757-2440-0_6> (book chapter: check the Harding library for access)
- **The Perceptron (module 12):** F. Rosenblatt, "The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain," *Psychological Review* 65(6), 1958. <https://doi.org/10.1037/h0042519>
- **K-Means (module 13):** S. Lloyd, "Least Squares Quantization in PCM," *IEEE Transactions on Information Theory* 28(2), 1982. <https://doi.org/10.1109/TIT.1982.1056489> (free copy: <https://hal.science/hal-04614938>)

### Final project

The final project instructions are posted on **Canvas**, along with a worked example.

> **The example is only an example.** It shows the *shape* of a finished project (a dataset, a model, and an honest evaluation), not a template to copy. Your project should use your own dataset, your own question, and your own analysis.

---

## Getting the course files and saving your work

You will **clone** this repository to get the course files, and **push your work to a private repository of your own**. Here's the whole setup — you only do it once.

### Step 1 — Clone this repository

```bash
git clone https://github.com/HogRed/comp2200.git
cd comp2200
```

### Step 2 — Make your own private repository

On GitHub, create a new **private** repository — call it `comp2200-work` or anything you like — and create it **empty**: no README, no .gitignore, no license. Then, from inside your `comp2200` folder:

```bash
git remote add backup https://github.com/YOUR-USERNAME/comp2200-work.git
git push -u backup main
```

Now `origin` is the course repo (where new assignments come from) and `backup` is your private repo (where your work lives). Check with `git remote -v`.

### Step 3 — Add the instructor so your work can be graded

Private repositories aren't visible to anyone else, so in your private repo go to **Settings → Collaborators → Add people** and add `HogRed`.

> **Do not fork this repository.** Forking is the obvious move, and it's the wrong one here: GitHub doesn't let you make a fork of a public repository private, so a forked course repo **publishes your homework answers to everyone, permanently.** That's a collaboration-policy problem for you. A separate private repository, as above, keeps your work yours.

### For each assignment

```bash
git switch main
git pull origin main                 # get the newest course files
git switch -c hw-matchmaker          # a new branch for this assignment
# ... do the work, commit early and often ...
git push -u backup hw-matchmaker
```

Then, on **your private repo** on GitHub, open a Pull Request from your branch into `main` and merge it. The Week 1 Git mini-assignment walks you through this step by step.

The first `git push` will ask who you are. GitHub's own instructions are the freshest: <https://docs.github.com/get-started/git-basics/caching-your-github-credentials-in-git>. If it fights you, bring it to class or office hours — it's not worth an evening alone.

### Team projects

Teams use **one** private repo (one teammate's `comp2200-work`):
- The repo owner adds teammates and `HogRed` as collaborators.
- Teammates create branches and open PRs into the team repo's `main`.
- Resolve PR conversations before merging.

---

## Environment & Setup

This course uses a small, consistent set of Python libraries, so you can focus on the ideas instead of fighting installations. Start with the two setup guides:
[Setting Up Git and GitHub](SETUP_GIT_GITHUB.md) and [Getting Set Up with Python and VS Code](SETUP_PYTHON_VSCODE.md).

### Recommended Python version

**Python 3.12 or newer.** If `pip install` fails on a brand-new Python release, the scientific libraries may not support it yet. Install the previous Python version instead.

### Virtual environment (highly recommended)

A virtual environment keeps this course's libraries separate from your other Python projects. From the root of this repo:

```bash
python -m venv venv
```

Activate it:

```bash
# Windows (PowerShell)
.\venv\Scripts\Activate

# macOS / Linux
source venv/bin/activate
```

You'll know it worked when you see `(venv)` at the start of your terminal prompt.

### Install course libraries

```bash
pip install -r requirements.txt
```

---

## Troubleshooting

### "Python was not found"
Python isn't installed or isn't on your PATH. Reinstall Python and check **"Add Python to PATH"** during installation.

### "pip is not recognized"
```bash
python -m ensurepip --upgrade
python -m pip install --upgrade pip
```

### Permission errors (Mac/Linux)
Make sure your virtual environment is activated, and do **not** use `sudo pip install`.

### Windows execution policy error (PowerShell)
If PowerShell says scripts are disabled:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### If things act strange, try these in order
```bash
python -m pip install --upgrade pip
pip install --force-reinstall -r requirements.txt
pip install --upgrade setuptools wheel      # if NumPy / SciPy fail to build
```

### "Permission denied" or 403 when pushing
You're pushing to `origin` (the course repo), which you can't write to. Push to `backup` instead: `git push backup <branch-name>`.

---

## When things go wrong

Don't panic. This is normal.

- Copy the full error message
- Try rerunning the command
- Bring the error to class or office hours

Part of learning machine learning is learning to calmly debug environments too. 😊

---

## License

Course materials © Joe Faith, Harding University, licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). See [`LICENSE`](LICENSE).
