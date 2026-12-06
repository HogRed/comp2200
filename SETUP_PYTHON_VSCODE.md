# COMP-2200: Getting Set Up with Python and VS Code

## Phase 1: Install Python

Python is the backbone of machine learning. Many systems come with Python pre-installed, but we need a specific version (**3.12 or newer**) and the right configuration.

1. **Download:** Go to [python.org/downloads](https://www.python.org/downloads/) and click the button to download the latest version for your OS (Windows or macOS).
2. **The crucial step (Windows users):** When you run the installer, you **must** check the box that says **"Add Python to PATH."** If you skip this, your computer won't know where to find Python when you try to run code.
3. **Install:** Click "Install Now."
4. **Verify:** Open your Terminal (Mac) or Command Prompt (Windows) and type `python --version` (or `python3 --version` on Mac). You should see a version number like **Python 3.12.x** or newer.

## Phase 2: Install Visual Studio Code (VS Code)

VS Code is the most popular editor for ML work because it's fast and has a huge ecosystem of extensions.

1. **Download:** Visit [code.visualstudio.com](https://code.visualstudio.com/) and download the installer for your operating system.
2. **Install:** Run the installer. On Windows, check the box for **"Add 'Open with Code' action to Windows Explorer context menu"** — it makes opening projects much faster.
3. **Launch:** Open VS Code. You'll be greeted by a "Welcome" screen.

## Phase 3: Install the Essential Extensions

VS Code is a blank slate until you add extensions. You need three for this course.

1. **Open the Extensions view:** Click the **Extensions** icon on the left sidebar (it looks like four squares) or press `Ctrl+Shift+X`.
2. **Python** (published by Microsoft): search for it and click **Install**. This adds code completion (IntelliSense) and debugging.
3. **Live Share** (published by Microsoft): search for it and click **Install**. It lets you collaborate in real time, like a Google Doc for code.
4. **Jupyter** (published by Microsoft): this lets you work with notebooks. You may work with either `.py` or `.ipynb` files in this course.

## Phase 4: Collaborative Coding with Live Share

Live Share lets you share your workspace with your teammates so you can edit the same files and debug together.

### How to host a session

1. Click the **Live Share** button in the bottom status bar (or the Live Share icon in the sidebar).
2. **Sign in** with a **GitHub** or **Microsoft** account. (I recommend GitHub — it's the standard for ML developers.)
3. **Share the link:** Once you're signed in, a join link is copied to your clipboard. Send it to your teammates by Slack, Discord, or email.

### How to join a session

1. Click the link your teammate sent.
2. VS Code opens automatically and connects you to their session.
3. You can now see their cursor, follow them as they scroll, and type in the same file at the same time.

> **Note for machine learning:** We'll use Jupyter notebooks (`.ipynb` files) often. If VS Code asks you to install the "Jupyter" extension when you open one, click **Install**.

## Phase 5: Working with Repositories

Once you've cloned a repository (with `git clone` in the terminal, or through the VS Code UI), open the **specific project folder** so the Python interpreter and extensions work correctly.

### 1. Open the folder

The most common mistake is opening a "parent" folder (like your whole Documents folder) instead of the **project root**.

- **The UI way:** Go to **File → Open Folder…** (Windows) or **File → Open…** (Mac). Navigate to the exact folder the clone created (for this course, `comp2200`) and click **Select Folder**.
- **The terminal way:** If you just cloned in your terminal, type:

  ```bash
  cd comp2200
  code .
  ```

  The `.` tells VS Code to open the current directory as a project.

### 2. Workspace trust

When you open a new folder, VS Code asks: **"Do you trust the authors of the files in this folder?"**

- Since this is your own course work, or code cloned from a known source like the course GitHub repo, click **"Yes, I trust the authors."**
- This turns on the automated Python tools and Live Share features.

### 3. Select the Python interpreter

With the folder open, look at the **bottom-right corner** of the VS Code status bar.

- If it says **"Select Interpreter"**, click it and choose the Python you installed in Phase 1 — or, better, the course virtual environment (`venv`) once you've created it (see the README).
- If you don't see it, press `Ctrl+Shift+P` (`Cmd+Shift+P` on Mac), type **"Python: Select Interpreter"**, and choose it there.

> **Pro tip for assignments:** Always open the folder that contains the hidden `.git` directory as your root. VS Code then tracks your changes in the **Source Control** tab (the branch icon on the left), so you can see what you've changed before you submit.
