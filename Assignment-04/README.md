# Computer Vision | Course Experiment 2: Frequency Domain of Image

This directory belongs inside your existing Computer-Vision Git repository. It contains three independently runnable scripts, a synthetic grayscale input image, and no pre-generated outputs. Each nonblank Python line includes a comment explaining its purpose.

## 1. Prepare the existing repository

Open Terminal and enter:

```bash
cd ~/Documents/GitHub/Computer-Vision
git status --short
git remote -v
git branch --show-current
```

If `git status --short` prints existing changes, review or finish them before switching branches. Do not discard unrelated work. Create a new branch only once:

```bash
git switch -c experiment-02-frequency-domain
```

Extract the ZIP. Copy the entire `Experiment-02-Frequency-Domain` folder into the repository root. If that directory already exists, inspect its contents before copying or replacing files. Open the existing repository in VS Code (File > Open Folder), or run `code .` if its shell command is installed.

Activate your existing environment and select it in VS Code using Command Palette > Python: Select Interpreter > CV.

```bash
conda activate CV
python --version
python -c "import cv2, numpy, matplotlib; print('CV environment ready')"
```

If an import fails, install only the missing dependency in the activated environment. The script works with NumPy, Matplotlib and OpenCV; avoid installing both opencv-python and opencv-python-headless in the same environment. The requirements file is a fallback for a fresh compatible environment; no upgrades are required if the imports already work.

First commit the setup files:

```bash
git add Experiment-02-Frequency-Domain/images/input/frequency_input_256.png Experiment-02-Frequency-Domain/README.md Experiment-02-Frequency-Domain/requirements.txt
git diff --cached --stat
git commit -m "Initialize frequency domain experiment and grayscale input"
git push -u origin experiment-02-frequency-domain
```

## 2. Question 1: Fourier transform and zero-padding

Open `01_fourier_padding.py` in VS Code and review the inline comments. Run from the repository root:

```bash
python Experiment-02-Frequency-Domain/01_fourier_padding.py
open Experiment-02-Frequency-Domain/images/output/01_fourier_padding.png
```

Check original 256x256 and padded 512x512 dimensions; original and padded DC sums should agree. Both inverse-reconstruction MSEs and common-bin error should be near zero. Paste the generated figure into section 1.6 of the Word assignment and record your terminal measurements.

```bash
git add Experiment-02-Frequency-Domain/01_fourier_padding.py
git diff --cached --check
git commit -m "Implement Fourier transform and zero-padding analysis"
git push
```

## 3. Question 2: Rotation property

Open `02_rotation.py` and follow its comments. Run:

```bash
python Experiment-02-Frequency-Domain/02_rotation.py
open Experiment-02-Frequency-Domain/images/output/02_rotation.png
```

Check the 30-degree counterclockwise rotation and centered spectral orientation. Record the original and rotated DC values. Small differences can occur because the rotation interpolates and rounds pixel intensities. Insert the four-panel figure in section 2.4.

```bash
git add Experiment-02-Frequency-Domain/02_rotation.py
git diff --cached --check
git commit -m "Verify image and centered Fourier spectrum rotation"
git push
```

## 4. Question 3: Ideal low-pass filtering

Open `03_low_pass.py` and read the comments. Run:

```bash
python Experiment-02-Frequency-Domain/03_low_pass.py
open Experiment-02-Frequency-Domain/images/output/03_low_pass_comparison.png
```

Compare cutoffs 12, 25 and 50 bins. The larger cutoff should retain at least as much spectral energy and yield no greater raw MSE. Inspect the gradient, stripes and fine edges. Record the actual terminal metrics and insert the comparison in section 3.4.

```bash
git add Experiment-02-Frequency-Domain/03_low_pass.py
git diff --cached --check
git commit -m "Implement ideal low-pass filtering and cutoff comparison"
git push
```

## 5. Final checks

```bash
git status --short
git log --oneline -5
```

If you want to track results, inspect the output directory and repository ignore rules first. Stage only specific approved output files, rather than using `git add .` or forcing ignored files. Otherwise keep the generated PNGs locally for your report. Fill in the Word placeholders using actual output figures and terminal values. The code package intentionally has no generated results.

The scripts were execution-tested separately in a local Python environment. Your Mac and installed dependency versions may produce slightly different floating-point or interpolation values. No GitHub changes have been made on your behalf.
