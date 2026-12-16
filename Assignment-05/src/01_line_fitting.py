"""Q1: compare ordinary least squares, Hough voting and RANSAC on 2D points."""
from pathlib import Path  # Locate files relative to this script.
import csv  # Save numerical results in a portable table.
import numpy as np  # Perform matrix and vector operations.
import matplotlib  # Configure plotting before importing pyplot.
matplotlib.use('Agg')  # Save figures without requiring a GUI.
import matplotlib.pyplot as plt  # Draw the points, fitted lines and metrics.

ROOT = Path(__file__).resolve().parents[1]  # Assignment-05 directory.
INPUT = ROOT / 'images' / 'input'  # Generated input dataset and plot.
OUTPUT = ROOT / 'images' / 'output'  # Experiment figures and metrics.
SEED = 42  # Repeatable random samples.
THRESHOLD = 0.65  # Shared perpendicular inlier distance in coordinate units.
ITERATIONS = 1000  # Fixed RANSAC iteration budget.
RHO_STEP = 0.5  # Hough distance resolution.
THETA_STEP = 0.5  # Hough normal angle resolution in degrees.


def generate_points():
    """Generate noisy points near a known line plus distant random outliers."""
    rng = np.random.default_rng(SEED)  # Create a reproducible generator.
    x = rng.uniform(-12, 12, 80)  # Sample horizontal positions.
    y = 0.65 * x + 2 + rng.normal(0, 0.35, len(x))  # Add Gaussian vertical noise.
    clean = np.column_stack((x, y))  # Store the noisy line samples.
    candidates = rng.uniform([-12, -12], [12, 16], (300, 2))  # Random clutter.
    distances = np.abs(0.65*candidates[:, 0] - candidates[:, 1] + 2) / np.hypot(0.65, 1)  # True perpendicular distance.
    outliers = candidates[distances > 2][:30]  # Keep 30 points far from the true line.
    if len(outliers) != 30:  # Ensure the intended dataset size.
        raise RuntimeError('Insufficient outlier samples.')
    points = np.vstack((clean, outliers))  # Combine both groups.
    labels = np.r_[np.ones(len(clean), dtype=bool), np.zeros(len(outliers), dtype=bool)]  # Ground truth for evaluation only.
    order = rng.permutation(len(points))  # Remove group ordering before fitting.
    return points[order], labels[order]


def canonical(line):
    """Return a normalized line [a,b,c] with a deterministic sign."""
    line = np.asarray(line, dtype=float)  # Convert coefficients to floats.
    norm = np.linalg.norm(line[:2])  # Length of the normal vector.
    if norm <= 1e-12:  # Reject invalid or degenerate lines.
        raise ValueError('Invalid line normal.')
    line = line / norm  # Unit normal makes residuals perpendicular distances.
    if line[np.argmax(np.abs(line[:2]))] < 0:  # Choose a consistent orientation.
        line = -line  # Equivalent line with opposite sign.
    return line


def distances(points, line):
    """Calculate absolute perpendicular distances for a unit-normal line."""
    return np.abs(points @ line[:2] + line[2])  # Evaluate ax+by+c.


def least_squares(points):
    """Fit y=mx+b by minimizing the sum of squared vertical residuals."""
    design = np.column_stack((points[:, 0], np.ones(len(points))))  # Design matrix [x,1].
    slope, intercept = np.linalg.lstsq(design, points[:, 1], rcond=None)[0]  # Solve for m,b.
    return canonical([slope, -1, intercept])  # Convert to ax+by+c=0.


def hough(points):
    """Vote in a signed-rho, half-circle normal-angle accumulator."""
    theta = np.deg2rad(np.arange(0, 180, THETA_STEP))  # Angles in radians.
    normals = np.column_stack((np.cos(theta), np.sin(theta)))  # Unit normal vectors.
    radius = np.ceil(np.max(np.linalg.norm(points, axis=1)) / RHO_STEP) * RHO_STEP  # Safe signed rho range.
    rho = np.arange(-radius, radius + RHO_STEP/2, RHO_STEP)  # Distance bins.
    values = points @ normals.T  # Evaluate x*cos(theta)+y*sin(theta) for all points.
    indices = np.rint((values + radius) / RHO_STEP).astype(int)  # Quantize rho values.
    indices = np.clip(indices, 0, len(rho)-1)  # Guard against floating-point boundary effects.
    accumulator = np.zeros((len(rho), len(theta)), dtype=int)  # One bin per rho/theta pair.
    columns = np.broadcast_to(np.arange(len(theta)), indices.shape)  # Angle index of each vote.
    np.add.at(accumulator, (indices.ravel(), columns.ravel()), 1)  # Count every vote, including duplicates.
    r, t = np.unravel_index(np.argmax(accumulator), accumulator.shape)  # Find the strongest voting peak.
    line = canonical([normals[t, 0], normals[t, 1], -rho[r]])  # Convert rho/theta to line form.
    return line, accumulator, rho, theta, r, t  # Preserve the accumulator for inspection.


def orthogonal_refit(points):
    """Refit a consensus set using total least squares (perpendicular error)."""
    center = points.mean(axis=0)  # Centroid of the inliers.
    _, _, vt = np.linalg.svd(points - center, full_matrices=False)  # Principal axes of centered points.
    normal = vt[-1]  # Direction of smallest variation is the line normal.
    return canonical(np.r_[normal, -normal @ center])  # Line passing through centroid.


def ransac(points):
    """Repeatedly fit two points, score consensus, and refine the winner."""
    rng = np.random.default_rng(SEED + 1)  # Independent reproducible RANSAC sampling.
    best_line = None  # Store the best model.
    best_score = (-1, -np.inf)  # Prefer more inliers, then smaller squared inlier error.
    for _ in range(ITERATIONS):  # Repeat the random experiment.
        p, q = points[rng.choice(len(points), 2, replace=False)]  # Two distinct indices.
        direction = q - p  # Direction vector of the candidate line.
        if np.linalg.norm(direction) <= 1e-12:  # Skip duplicate coordinates.
            continue
        normal = np.array([-direction[1], direction[0]])  # Rotate direction by 90 degrees.
        candidate = canonical(np.r_[normal, -normal @ p])  # Candidate unit-normal line.
        residual = distances(points, candidate)  # Measure all point distances.
        mask = residual <= THRESHOLD  # Classify the consensus points.
        score = (int(mask.sum()), -float(np.sum(residual[mask]**2)))  # Rank the candidate.
        if score > best_score:  # Retain the best candidate found so far.
            best_line, best_score = candidate, score
    if best_line is None:  # A line could not be estimated.
        raise RuntimeError('RANSAC found no nondegenerate pair.')
    mask = distances(points, best_line) <= THRESHOLD  # Consensus of the best candidate.
    refined = orthogonal_refit(points[mask])  # Re-estimate with all consensus points.
    residual = distances(points, refined)  # Recompute distances after refinement.
    new_mask = residual <= THRESHOLD  # Recompute consensus after refinement.
    score = (int(new_mask.sum()), -float(np.sum(residual[new_mask]**2)))  # Compare to the unrefined model.
    return refined if score >= best_score else best_line  # Do not degrade the consensus score.


def scatter(ax, points, labels):
    """Plot ground-truth groups for evaluation, not for fitting."""
    ax.scatter(*points[labels].T, s=19, label='Generated inliers', alpha=.8)  # Noisy true-line points.
    ax.scatter(*points[~labels].T, s=25, marker='x', label='Generated outliers')  # Deliberate clutter.
    ax.set(xlim=(-13, 13), ylim=(-13, 17), xlabel='x', ylabel='y')  # Shared axes.
    ax.set_aspect('equal', adjustable='box')  # Preserve geometric distances.
    ax.grid(alpha=.2)  # Light reference grid.


def draw_line(ax, line, **kwargs):
    """Draw even vertical lines without dividing by a near-zero coefficient."""
    a, b, c = line  # Extract normalized coefficients.
    if abs(b) > 1e-10:  # Ordinary nonvertical line.
        x = np.array(ax.get_xlim())  # Horizontal plotting extent.
        ax.plot(x, -(a*x+c)/b, **kwargs)  # Solve for y.
    else:  # Vertical line.
        ax.axvline(-c/a, **kwargs)  # Solve for x.


def main():
    INPUT.mkdir(parents=True, exist_ok=True)  # Create the input directory if missing.
    OUTPUT.mkdir(parents=True, exist_ok=True)  # Create the result directory if missing.
    points, labels = generate_points()  # Create identical data for the three methods.
    np.savetxt(INPUT/'points_2d.csv', np.column_stack((points, labels.astype(int))), delimiter=',', header='x,y,is_generated_inlier', comments='', fmt=['%.12g','%.12g','%d'])  # Save the reproducible inputs.
    fig, ax = plt.subplots(figsize=(6, 6))  # Create input scatter figure.
    scatter(ax, points, labels)  # Draw the input points.
    ax.legend(loc='upper left', fontsize=8)  # Identify both groups.
    ax.set_title('Synthetic 2D input: 80 inliers, 30 outliers')  # Explain dataset design.
    fig.tight_layout(); fig.savefig(INPUT/'01_points_2d.png', dpi=180); plt.close(fig)  # Save the input figure.
    h_line, acc, rho, theta, r, t = hough(points)  # Run the Hough transform once.
    models = {'Least squares': least_squares(points), 'Hough': h_line, 'RANSAC': ransac(points)}  # Fit every method to all points.
    true_line = canonical([0.65, -1, 2])  # Reference line for synthetic evaluation only.
    rows = []  # Hold numerical comparisons.
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.3), sharex=True, sharey=True)  # Fair side-by-side comparison.
    for ax, (name, line) in zip(axes, models.items()):  # Process each fitted model.
        residual = distances(points, line)  # Perpendicular distances for common evaluation.
        pred = residual <= THRESHOLD  # Apply the same consensus threshold to all three methods.
        tp = int(np.sum(pred & labels))  # Correctly identified generated inliers.
        fp = int(np.sum(pred & ~labels))  # Outliers classified as inliers.
        fn = int(np.sum(~pred & labels))  # Inliers missed by the model.
        a,b,c = line  # Normalized line coefficients.
        slope = -a/b if abs(b)>1e-12 else np.nan  # Convert to slope if possible.
        intercept = -c/b if abs(b)>1e-12 else np.nan  # Convert to intercept if possible.
        angle = np.degrees(np.arccos(np.clip(abs(line[:2] @ true_line[:2]), 0, 1)))  # Orientation error in degrees.
        row = dict(method=name, a=a, b=b, c=c, slope=slope, intercept=intercept, rmse_all=np.sqrt(np.mean(residual**2)), rmse_true_inliers=np.sqrt(np.mean(residual[labels]**2)), consensus=int(pred.sum()), precision=tp/max(tp+fp,1), recall=tp/max(tp+fn,1), angle_error_deg=angle)  # Metrics use labels only after fitting.
        rows.append(row)  # Keep the measurements.
        scatter(ax, points, labels)  # Plot exactly the same input each time.
        draw_line(ax, true_line, color='gray', linestyle='--', linewidth=1.4, label='True line')  # Reference.
        draw_line(ax, line, color='black', linewidth=2, label='Fitted line')  # Estimated model.
        ax.set_title(f"{name}\nInlier RMSE={row['rmse_true_inliers']:.3f}; consensus={row['consensus']}")  # Measured performance.
    handles, legend = axes[0].get_legend_handles_labels()  # Reuse one legend for all panels.
    fig.legend(handles, legend, loc='lower center', ncol=4, fontsize=9)  # Common legend.
    fig.tight_layout(rect=(0,.08,1,.95)); fig.savefig(OUTPUT/'01_line_comparison.png', dpi=180); plt.close(fig)  # Save comparisons.
    fig, ax = plt.subplots(figsize=(8,5))  # Visualize the Hough accumulator.
    im = ax.imshow(acc, origin='lower', aspect='auto', extent=[-THETA_STEP/2,180-THETA_STEP/2,rho[0]-RHO_STEP/2,rho[-1]+RHO_STEP/2])  # Display voting counts.
    ax.plot(np.rad2deg(theta[t]),rho[r],'rx',markersize=10,label='Maximum vote')  # Mark the chosen peak.
    ax.set(xlabel='Normal angle theta (degrees)',ylabel='Signed rho',title='Hough parameter-space voting'); ax.legend()  # Label axes.
    fig.colorbar(im, ax=ax, label='Votes'); fig.tight_layout(); fig.savefig(OUTPUT/'02_hough_accumulator.png', dpi=180); plt.close(fig)  # Save parameter space.
    fig, ax = plt.subplots(figsize=(7,4))  # Plot the comparable inlier error.
    ax.bar([r['method'] for r in rows], [r['rmse_true_inliers'] for r in rows])  # Lower is better on true inliers.
    ax.set(ylabel='Perpendicular RMSE',title='Error on known generated inliers'); fig.tight_layout(); fig.savefig(OUTPUT/'03_line_rmse.png', dpi=180); plt.close(fig)  # Save metric chart.
    with (OUTPUT/'q1_metrics.csv').open('w', newline='') as file:  # Save exact numerical metrics.
        writer = csv.DictWriter(file, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)  # Write the table.
    print(f'Seed={SEED}; total={len(points)}; true inliers={labels.sum()}; true outliers={(~labels).sum()}; threshold={THRESHOLD}')  # Record configuration.
    print(f'Hough peak: theta={np.rad2deg(theta[t]):.2f} deg, rho={rho[r]:.2f}, votes={acc[r,t]}')  # Record parameter estimate.
    for row in rows:  # Print each model and its metrics.
        print(f"{row['method']}: {row['a']:+.6f}x {row['b']:+.6f}y {row['c']:+.6f}=0; m={row['slope']:.6f}; intercept={row['intercept']:.6f}")  # Equation.
        print(f"  RMSE all={row['rmse_all']:.6f}; RMSE true inliers={row['rmse_true_inliers']:.6f}; consensus={row['consensus']}; precision={row['precision']:.4f}; recall={row['recall']:.4f}; angle error={row['angle_error_deg']:.4f} deg")  # Evaluation.
    print('Saved:', OUTPUT)  # Show the result location.


if __name__ == '__main__':  # Execute only when invoked as a script.
    main()  # Run Question 1.
