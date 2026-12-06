# Student Guide: Setting Up Git and GitHub

Welcome to **COMP-2200: Introduction to Machine Learning**. In this course you'll manage your code with **Git** and keep it on **GitHub**. Follow these four steps to get ready.

## Step 1: Install Git on your machine

Git is the tool on your computer that tracks changes in your code. Think of it as a "save game" system for your programming projects.

### Windows

1. Go to [git-scm.com](https://git-scm.com/).
2. Download and run the `.exe` installer.
3. **Pro tip:** When the installer asks for a "default editor," you can choose VS Code if you have it installed. For every other setting, **the defaults are fine**.

### macOS

1. Open **Terminal** (Cmd + Space, then type "Terminal").
2. Type `git --version` and press Enter.
3. If Git isn't installed, a pop-up will offer to install the **Xcode Command Line Tools**. Click **Install**.

### Linux (Ubuntu/Debian)

```bash
sudo apt update && sudo apt install git
```

> **Check it worked:** In your terminal or command prompt, type `git --version`. If you see a version number (e.g., `git version 2.x.x`), you're ready!

## Step 2: Create your GitHub account

GitHub is the website where your code lives online. It lets you back up your work and collaborate with teammates.

1. Visit [github.com](https://github.com/).
2. **Use your university email address.** This makes it much easier to get verified for the education benefits in Step 3.
3. Pick a professional username (e.g., `jdoe-data` or `firstname-lastname`) — it becomes part of your professional portfolio.
4. Complete the CAPTCHA and verify your email with the link sent to your inbox.

## Step 3: Join the GitHub Student Developer Pack

As a student, you're eligible for the **GitHub Student Developer Pack**: free access to premium tools, including GitHub Copilot (an AI pair programmer), extra storage for large datasets (LFS), and cloud credits.

1. Go to the [GitHub Education](https://education.github.com/pack) page.
2. Click **"Get your pack."**
3. Select **"Get student benefits."**
4. When you apply:
   - Select your university email address.
   - When asked "How do you plan to use GitHub?", you can say: *"Using it for version control and collaborating on projects in COMP-2200: Introduction to Machine Learning."*
   - You may need to upload a photo of your **student ID** or a current **tuition receipt** to prove enrollment.

## Step 4: Connect Git to GitHub

Now that you have both tools, introduce them to each other.

1. Open your terminal.
2. Set your identity (use the same email you used for GitHub):

   ```bash
   git config --global user.name "Your Name"
   git config --global user.email "your-email@university.edu"
   ```

3. **Sign in:** The first time you `git push`, Git asks you to sign in to GitHub. On Windows and macOS a browser window usually opens — just log in. If it doesn't, GitHub's instructions are here: <https://docs.github.com/get-started/git-basics/caching-your-github-credentials-in-git>. (Prefer clicking to typing? The [GitHub Desktop](https://desktop.github.com/) app handles sign-in for you.)

**Next:** follow *Getting the course files and saving your work* in the [README](README.md) to clone the course repo and set up your private `comp2200-work` repo.

## Why we use this in machine learning

In this course, you'll use Git to:

- **Version control:** Track changes to your models and code as you develop them.
- **Collaboration:** Work in teams without emailing code back and forth.
- **Portfolio:** Build a record of your own projects you can show future employers. (Keep graded homework in your **private** repo — see the README.)
