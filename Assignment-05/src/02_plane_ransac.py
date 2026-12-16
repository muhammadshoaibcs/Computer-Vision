"""Q2: robust plane fitting to the 3D data.txt coordinates."""
from pathlib import Path  # Resolve paths independently of the working directory.
import argparse  # Accept optional threshold and input-file arguments.
import json  # Save the fitted plane and numerical results.
import re  # Split whitespace- or comma-separated coordinates.
import numpy as np  # Calculate distances, cross products and SVD.
import matplotlib  # Configure plotting.
matplotlib.use('Agg')  # Save figures without opening GUI windows.
import matplotlib.pyplot as plt  # Visualize the 3D point cloud and residuals.

ROOT = Path(__file__).resolve().parents[1]  # Assignment-05 directory.
SEED = 42  # Reproducible random sampling.


def load_points(path):
    """Read exactly three finite coordinates per row; allow x y z header and # comments."""
    rows = []  # Store coordinate triples.
    with path.open(encoding='utf-8-sig') as file:  # Accept ordinary UTF-8 or UTF-8 with BOM.
        for number, line in enumerate(file, 1):  # Track original line numbers.
            line = line.split('#', 1)[0].strip()  # Remove comments and surrounding whitespace.
            if not line:  # Skip blank rows.
                continue
            tokens = re.split(r'[\s,]+', line)  # Split on spaces, tabs or commas.
            if not rows and [t.lower() for t in tokens] == ['x','y','z']:  # Optional coordinate header.
                continue
            if len(tokens) != 3:  # The expected format is one XYZ triple per line.
                raise ValueError(f'{path.name}, line {number}: expected exactly three coordinates, got {len(tokens)}.')
            try:  # Convert all three coordinates to numbers.
                row = [float(t) for t in tokens]
            except ValueError as exc:  # Report unreadable rows rather than silently dropping data.
                raise ValueError(f'{path.name}, line {number}: invalid numeric coordinate.') from exc
            if not np.all(np.isfinite(row)):  # Reject NaN or infinity.
                raise ValueError(f'{path.name}, line {number}: coordinates must be finite.')
            rows.append(row)  # Keep every valid point.
    points = np.asarray(rows, dtype=float)  # Convert to an N-by-3 array.
    if len(points) < 3:  # A plane needs at least three noncollinear points.
        raise ValueError('At least three coordinate rows are required.')
    if np.linalg.matrix_rank(points - points.mean(axis=0)) < 2:  # Reject wholly collinear clouds.
        raise ValueError('The point cloud is collinear or coincident; no unique plane can be fitted.')
    return points


def canonical(normal, offset):
    """Normalize the coefficients and choose a consistent normal orientation."""
    length = np.linalg.norm(normal)  # Calculate the normal magnitude.
    if length == 0:  # Reject invalid normals.
        raise ValueError('Zero plane normal.')
    plane = np.r_[normal/length, offset/length]  # Make sqrt(A^2+B^2+C^2)=1.
    if plane[np.argmax(np.abs(plane[:3]))] < 0:  # Resolve arbitrary sign.
        plane = -plane  # This represents the same plane.
    return plane


def residuals(points, plane):
    """Return perpendicular distances to a unit-normal plane."""
    return np.abs(np.einsum('ij,j->i', points, plane[:3]) + plane[3])  # |Ax+By+Cz+D|.


def score_model(points, plane, threshold):
    """Rank candidates by inlier count, breaking ties by squared inlier error."""
    errors = residuals(points, plane)  # Calculate point-to-plane distances.
    mask = errors <= threshold  # Find the consensus set.
    score = (int(mask.sum()), -float(np.sum(errors[mask]**2)))  # More inliers are preferred.
    return score, mask


def fit_plane(points, threshold, iterations):
    """Estimate a plane from random triplets and refine on the winning consensus."""
    rng = np.random.default_rng(SEED)  # Fix the random sequence.
    best_plane = None  # No model has yet been found.
    best_score = (-1, -np.inf)  # Initial score is worse than any valid candidate.
    valid_samples = 0  # Count nondegenerate triplets.
    for _ in range(iterations):  # Run the requested number of RANSAC trials.
        p, q, r = points[rng.choice(len(points), 3, replace=False)]  # Three distinct row indices.
        v1, v2 = q-p, r-p  # Two vectors lying in the proposed plane.
        length_product = np.linalg.norm(v1)*np.linalg.norm(v2)  # Scale for degeneracy test.
        normal = np.cross(v1, v2)  # Vector perpendicular to both directions.
        if length_product == 0 or np.linalg.norm(normal) <= 1e-10*length_product:  # Reject coincident/collinear triplets.
            continue
        valid_samples += 1  # Record a valid random sample.
        candidate = canonical(normal, -normal @ p)  # Compute D and normalize coefficients.
        score, _ = score_model(points, candidate, threshold)  # Evaluate the complete cloud.
        if score > best_score:  # Keep the strongest consensus.
            best_score, best_plane = score, candidate
    if best_plane is None:  # No valid sample means fitting failed.
        raise RuntimeError('RANSAC found no valid noncollinear triplet.')
    initial_count = best_score[0]  # Record the consensus before refinement.
    for _ in range(5):  # Attempt a small number of consensus refinements.
        _, mask = score_model(points, best_plane, threshold)  # Use the current inliers.
        inliers = points[mask]  # Extract their coordinates.
        if len(inliers) < 3 or np.linalg.matrix_rank(inliers-inliers.mean(axis=0)) < 2:  # Require a valid plane.
            break
        center = inliers.mean(axis=0)  # Plane passes through the inlier centroid.
        _, _, vt = np.linalg.svd(inliers-center, full_matrices=False)  # Total least-squares fit.
        normal = vt[-1]  # Least-variation direction is the plane normal.
        refined = canonical(normal, -normal @ center)  # Refined normalized equation.
        score, refined_mask = score_model(points, refined, threshold)  # Recheck consensus.
        if score < best_score:  # Never accept a worse score.
            break
        best_plane, best_score = refined, score  # Keep the refined result.
        if np.array_equal(mask, refined_mask):  # Stop when membership is unchanged.
            break
    _, mask = score_model(points, best_plane, threshold)  # Final inlier classification.
    return best_plane, mask, initial_count, valid_samples


def draw_cloud(ax, points, title, view):
    """Apply consistent view, axis labels and geometric proportions."""
    ax.set(xlabel='X', ylabel='Y', zlabel='Z', title=title)  # Label the coordinate axes.
    ax.view_init(elev=view[0], azim=view[1])  # Use the same non-edge-on view for both panels.
    low, high = points.min(axis=0), points.max(axis=0)  # Cloud bounds.
    extent = high-low  # Extent along each axis.
    pad = .04*max(float(extent.max()), 1e-12)  # Small plotting margin.
    ax.set_xlim(low[0]-pad, high[0]+pad); ax.set_ylim(low[1]-pad, high[1]+pad); ax.set_zlim(low[2]-pad, high[2]+pad)  # Preserve view bounds.
    ax.set_box_aspect(np.maximum(extent+2*pad, 1e-12))  # Keep consistent coordinate proportions.


def plane_patch(points, plane):
    """Build a finite surface patch without dividing by C (supports vertical planes)."""
    n = plane[:3]  # Unit normal vector.
    center = points.mean(axis=0)  # Consensus centroid.
    center = center - (center @ n + plane[3])*n  # Project centroid onto the fitted plane.
    axis = np.eye(3)[np.argmin(np.abs(n))]  # Choose a coordinate axis not parallel to normal.
    u = np.cross(n, axis); u /= np.linalg.norm(u)  # First in-plane unit direction.
    v = np.cross(n, u)  # Second in-plane unit direction.
    uv = (points-center) @ np.column_stack((u,v))  # Project support into plane coordinates.
    a,b = np.meshgrid(np.linspace(uv[:,0].min(),uv[:,0].max(),25), np.linspace(uv[:,1].min(),uv[:,1].max(),25))  # Surface grid covering consensus.
    patch = center + a[...,None]*u + b[...,None]*v  # Convert the grid to XYZ.
    return patch[...,0], patch[...,1], patch[...,2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)  # Define command-line arguments.
    parser.add_argument('--input', type=Path, default=ROOT/'data.txt', help='XYZ text file, one point per row.')  # Default dataset file.
    parser.add_argument('--threshold', type=float, default=None, help='Perpendicular inlier tolerance in data coordinate units.')  # Optional threshold override.
    parser.add_argument('--iterations', type=int, default=2000, help='Number of RANSAC random triplet trials.')  # Trial budget.
    parser.add_argument('--output-dir', type=Path, default=ROOT/'images'/'output', help='Destination for Q2 figures and metrics.')  # Result directory.
    args = parser.parse_args()  # Read arguments.
    if not args.input.is_file():  # Require an explicit existing dataset.
        parser.exit(2, f'Missing required 3D file: {args.input}\nPlace data.txt in Assignment-05/ or specify --input.\n')
    if args.iterations < 1:  # Require a positive iteration budget.
        parser.error('--iterations must be positive.')
    try:  # Show useful input errors rather than a long traceback.
        points = load_points(args.input)  # Load the XYZ coordinates.
    except (OSError, ValueError) as exc:  # Report data format problems.
        parser.error(str(exc))
    q05,q95 = np.percentile(points,[5,95],axis=0)  # Robust bounding-box limits.
    scale = float(np.linalg.norm(q95-q05))  # Robust cloud extent in coordinate units.
    if scale <= 0:  # Fall back when robust percentiles coincide.
        scale = float(np.linalg.norm(np.ptp(points,axis=0)))
    threshold = args.threshold if args.threshold is not None else .01*scale  # Default heuristic: 1% of robust extent.
    if not np.isfinite(threshold) or threshold <= 0:  # Validate tolerance.
        parser.error('Threshold must be finite and positive.')
    plane, mask, initial_count, valid_samples = fit_plane(points, threshold, args.iterations)  # Estimate the plane.
    errors = residuals(points, plane)  # Final perpendicular residuals.
    A,B,C,D = plane  # Extract the normalized equation.
    result = dict(input_file=args.input.name, points=len(points), seed=SEED, iterations=args.iterations, valid_trials=valid_samples, threshold=float(threshold), threshold_source='explicit' if args.threshold is not None else '1% robust extent heuristic', robust_extent=scale, A=float(A), B=float(B), C=float(C), D=float(D), initial_consensus=initial_count, inliers=int(mask.sum()), outliers=int((~mask).sum()), inlier_ratio=float(mask.mean()), rmse_all=float(np.sqrt(np.mean(errors**2))), rmse_inliers=float(np.sqrt(np.mean(errors[mask]**2))), median_distance=float(np.median(errors)), max_inlier_distance=float(np.max(errors[mask])))  # Record measured results.
    args.output_dir.mkdir(parents=True, exist_ok=True)  # Create output only after successful fitting.
    n = plane[:3]  # Fitted unit normal.
    tangent = np.cross(n, np.eye(3)[np.argmin(np.abs(n))])  # Pick a direction in the plane.
    tangent /= np.linalg.norm(tangent)  # Normalize the viewing tangent.
    camera = .75*n + np.sqrt(1-.75**2)*tangent  # Oblique view avoids an edge-on plane.
    view = (np.degrees(np.arcsin(np.clip(camera[2],-1,1))), np.degrees(np.arctan2(camera[1],camera[0])))  # Camera elevation and azimuth.
    fig = plt.figure(figsize=(12,6))  # Plot original and fitted cloud together.
    ax1 = fig.add_subplot(121,projection='3d')  # Original cloud panel.
    ax2 = fig.add_subplot(122,projection='3d')  # Robust model panel.
    ax1.scatter(*points.T,s=9,alpha=.65,label='Input points')  # Plot unlabeled input points.
    draw_cloud(ax1, points, 'Original 3D point cloud', view)  # Set the common geometry.
    ax1.legend(loc='upper left')  # Input legend.
    ax2.scatter(*points[mask].T,s=9,alpha=.75,label='RANSAC inliers')  # Consensus points.
    ax2.scatter(*points[~mask].T,s=16,marker='x',label='RANSAC outliers')  # Rejected points.
    X,Y,Z = plane_patch(points[mask],plane)  # Create the fitted plane mesh.
    ax2.plot_surface(X,Y,Z,alpha=.32,color='gray',linewidth=0)  # Show the plane within its support.
    draw_cloud(ax2,points,f"Fitted plane: {mask.sum()}/{len(points)} inliers", view)  # Set view and title.
    ax2.legend(loc='upper left')  # Consensus legend.
    fig.subplots_adjust(left=.025,right=.96,bottom=.09,top=.88,wspace=.08); fig.savefig(args.output_dir/'04_plane_ransac.png',dpi=180); plt.close(fig)  # Save the comparison.
    fig,ax = plt.subplots(figsize=(8,4.5))  # Inspect residual distribution.
    ax.hist(errors,bins=40,label='Point-to-plane distances',alpha=.8)  # All residuals.
    ax.axvline(threshold,color='black',linestyle='--',label=f'Threshold = {threshold:.5g}')  # Inlier boundary.
    ax.set(xlabel='Perpendicular distance (coordinate units)',ylabel='Number of points',title='RANSAC plane residual distribution'); ax.legend()  # Label the histogram.
    fig.tight_layout(); fig.savefig(args.output_dir/'05_plane_residuals.png',dpi=180); plt.close(fig)  # Save evaluation figure.
    np.savetxt(args.output_dir/'q2_point_residuals.csv',np.column_stack((points,errors,mask.astype(int))),delimiter=',',header='x,y,z,distance,is_ransac_inlier',comments='',fmt=['%.12g']*4+['%d'])  # Save point-level predictions.
    (args.output_dir/'q2_metrics.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')  # Save summary.
    print(f'Input: {args.input}; points={len(points)}; seed={SEED}; iterations={args.iterations}; valid trials={valid_samples}')  # Record configuration.
    print(f'Threshold={threshold:.8g} ({result["threshold_source"]}); robust extent={scale:.8g}')  # Record tolerance.
    print(f'Plane: {A:+.9g}x {B:+.9g}y {C:+.9g}z {D:+.9g}=0')  # Print requested equation.
    print(f'Initial consensus={initial_count}; final inliers={mask.sum()}; outliers={(~mask).sum()}; inlier ratio={100*mask.mean():.4f}%')  # Print consensus.
    print(f'RMSE all={result["rmse_all"]:.8g}; RMSE inliers={result["rmse_inliers"]:.8g}; median distance={result["median_distance"]:.8g}')  # Print distance metrics.
    print('Saved:',args.output_dir)  # Show the output location.
    if mask.sum() <= 3:  # Warn if only the minimum sample supports the result.
        print('WARNING: only minimal consensus; check threshold and whether a dominant plane exists.')


if __name__ == '__main__':  # Run only when the file is executed directly.
    main()  # Execute Question 2.
