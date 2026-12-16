# Assignment-05 — Robust Fitting

Computer Vision course assignment: Q1 compares ordinary least squares, Hough transform and RANSAC for 2D line fitting. Q2 fits a plane to a reproducible synthetic 3D point cloud with RANSAC.

## Layout

- `src/01_line_fitting.py`: deterministic point generation, three line estimators, visual comparison and metrics.
- `src/02_plane_ransac.py`: reads 3D coordinates, estimates a plane, plots input and consensus, saves residuals.
- `images/input/`: generated 2D input scatter and CSV.
- `images/output/`: generated result figures and metrics (ignored by Git by default).
- `src/00_generate_3d_data.py`: generates the synthetic XYZ dataset and ground-truth records.
- `data.txt`: included synthetic XYZ dataset (240 points).
- `images/input/data_3d_ground_truth.csv` and `data_3d_metadata.json`: evaluation labels and generation settings.

## Run from the Computer-Vision repository root

Use the existing CV Conda environment. Python 3.9.23, NumPy 1.26.4 and Matplotlib 3.9.4 are the target versions. No new library is required.

```bash
conda activate CV
python Assignment-05/src/01_line_fitting.py
```

Q1 creates 80 noisy points near `y = 0.65x + 2` and 30 deliberately separated outliers; random seed 42. All three models receive the same points without labels. Ordinary least squares minimizes vertical error, Hough searches a signed-rho accumulator (0.5 coordinate units and 0.5 degrees), RANSAC uses 1,000 two-point samples and perpendicular distance tolerance 0.65. RANSAC attempts a total-least-squares consensus refit. Evaluation uses perpendicular RMSE for all points and known generated inliers, consensus size, precision, recall and orientation error. The common inlier threshold is applied to each estimator for fair classification comparison. Ground-truth labels are used only in evaluation and visualization.

Q1 outputs: `images/input/points_2d.csv`, `images/input/01_points_2d.png`, `images/output/01_line_comparison.png`, `02_hough_accumulator.png`, `03_line_rmse.png`, `q1_metrics.csv`.

## Q2: 3D plane fitting

The instructor did not supply data.txt, so this assignment uses the included synthetic file. It contains 180 noisy inliers and 60 separated outliers, randomly shuffled with seed 42. Reference plane: z = 0.5x - 0.3y + 2. Gaussian perpendicular noise standard deviation: 0.08; generated outliers have distance at least 0.75 from the reference plane. Ground-truth labels are stored separately and never used in fitting. The generator is included for reproducibility; do not run it over existing data.

```bash
python Assignment-05/src/02_plane_ransac.py --threshold 0.25
```

The model is `Ax + By + Cz + D = 0`, with a normalized unit normal. RANSAC samples three noncollinear points and scores the entire cloud by perpendicular distance. It uses 2,000 trials with seed 42 and attempts a consensus SVD refinement. Use explicit tolerance 0.25 coordinate units for this synthetic experiment (3.125 times the known perpendicular noise standard deviation). If no threshold is specified, the script falls back to a scale-dependent heuristic. `--input PATH`, `--iterations N` and `--output-dir PATH` are optional. The script fails clearly if the file is missing or malformed.

Q2 outputs: `04_plane_ransac.png`, `05_plane_residuals.png`, `q2_metrics.json`, `q2_point_residuals.csv` in `images/output/`. Inlier ratio is a model-consensus statistic, not classification accuracy; compare predictions with the separate generated labels to measure classification accuracy if needed.

## Version control

Commit setup files first, then Q1 and Q2 separately after successful tests. Commit the synthetic data and generation records for reproducibility. Generated figures and metric tables remain local for report preparation. No code is needed in the final report.
