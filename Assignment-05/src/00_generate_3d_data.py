"""Create the reproducible synthetic XYZ dataset for Question 2."""
from pathlib import Path  # Resolve paths relative to this assignment.
import json  # Record the known reference plane and dataset settings.
import numpy as np  # Generate random points and calculate distances.

ROOT = Path(__file__).resolve().parents[1]  # Assignment-05 directory.
SEED = 42  # Fixed seed for reproducibility.
N_INLIERS = 180  # Number of noisy points near the reference plane.
N_OUTLIERS = 60  # Number of deliberately separated points.
SIGMA = 0.08  # Standard deviation of perpendicular Gaussian noise.
MIN_OUTLIER_DISTANCE = 0.75  # Minimum distance of generated outliers.


def main():
    data_path = ROOT / 'data.txt'  # Coordinate file required by the assignment.
    truth_path = ROOT / 'images' / 'input' / 'data_3d_ground_truth.csv'  # Labels for evaluation only.
    metadata_path = ROOT / 'images' / 'input' / 'data_3d_metadata.json'  # Dataset generation record.
    if any(p.exists() for p in (data_path, truth_path, metadata_path)):  # Protect existing data.
        raise SystemExit('Dataset already exists. Move the existing files elsewhere before regenerating.')
    rng = np.random.default_rng(SEED)  # Initialize random number generator.
    coefficients = np.array([-0.5, 0.3, 1.0, -2.0])  # z = 0.5x - 0.3y + 2.
    unit_plane = coefficients / np.linalg.norm(coefficients[:3])  # Normalize the plane normal.
    xy = rng.uniform(-5.0, 5.0, size=(N_INLIERS, 2))  # Generate horizontal coordinates.
    z = 0.5 * xy[:, 0] - 0.3 * xy[:, 1] + 2.0  # Calculate exact plane heights.
    inliers = np.column_stack((xy, z))  # Combine the three coordinates.
    noise = rng.normal(0.0, SIGMA, size=N_INLIERS)  # Generate perpendicular Gaussian noise.
    inliers += noise[:, None] * unit_plane[:3]  # Move each point slightly along the normal.
    outliers = []  # Collect points sufficiently far from the reference plane.
    while len(outliers) < N_OUTLIERS:  # Continue until the target count is reached.
        p = rng.uniform([-5, -5, -4], [5, 5, 8])  # Sample a random XYZ coordinate.
        distance = abs(p @ unit_plane[:3] + unit_plane[3])  # Calculate perpendicular distance.
        if distance >= MIN_OUTLIER_DISTANCE:  # Keep only deliberately separated points.
            outliers.append(p)  # Record the generated outlier.
    points = np.vstack((inliers, np.array(outliers)))  # Combine both groups.
    labels = np.r_[np.ones(N_INLIERS, dtype=int), np.zeros(N_OUTLIERS, dtype=int)]  # Known labels.
    order = rng.permutation(len(points))  # Shuffle so fitting cannot rely on row order.
    points, labels = points[order], labels[order]  # Apply the same shuffle to coordinates and labels.
    truth_path.parent.mkdir(parents=True, exist_ok=True)  # Ensure input directory exists.
    np.savetxt(data_path, points, fmt='%.10f')  # Write only XYZ coordinates, without labels.
    np.savetxt(truth_path, np.column_stack((points, labels)), delimiter=',', fmt=['%.10f']*3+['%d'], header='x,y,z,is_generated_inlier', comments='')  # Keep truth separately.
    metadata = dict(source='synthetic; instructor data not supplied', seed=SEED, total_points=len(points), generated_inliers=N_INLIERS, generated_outliers=N_OUTLIERS, reference_plane=coefficients.tolist(), normalized_reference_plane=unit_plane.tolist(), perpendicular_noise_sigma=SIGMA, minimum_outlier_distance=MIN_OUTLIER_DISTANCE, recommended_ransac_threshold=0.25)  # Document parameters.
    metadata_path.write_text(json.dumps(metadata, indent=2)+'\n', encoding='utf-8')  # Save generation record.
    print(f'Saved {len(points)} synthetic XYZ points to {data_path}')  # Confirm dataset creation.


if __name__ == '__main__':  # Run the generator only when called directly.
    main()  # Create the dataset and its evaluation records.
