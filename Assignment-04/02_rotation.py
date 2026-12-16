from pathlib import Path  # Locate files independently of the terminal directory.
import cv2  # Load and rotate the image.
import numpy as np  # Compute centered Fourier spectra.
import matplotlib.pyplot as plt  # Create a visual comparison.

ROOT = Path(__file__).resolve().parent  # Find this script's folder.
OUTPUT = ROOT / 'images' / 'output'  # Select the output folder.
OUTPUT.mkdir(parents=True, exist_ok=True)  # Ensure the folder exists.
image = cv2.imread(str(ROOT / 'images' / 'input' / 'frequency_input_256.png'), cv2.IMREAD_GRAYSCALE)  # Read grayscale input.
if image is None:  # Check the image was loaded.
    raise FileNotFoundError('Input grayscale image is missing.')  # Stop if the file cannot be read.
rows, cols = image.shape  # Obtain the image dimensions.
angle = 30.0  # Choose a 30-degree counterclockwise rotation.
center = ((cols - 1) / 2, (rows - 1) / 2)  # Use the geometric center of the image.
M = cv2.getRotationMatrix2D(center, angle, 1.0)  # Build the rotation matrix with no scaling.
rotated = cv2.warpAffine(image, M, (cols, rows), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)  # Rotate using bilinear interpolation and a black border.

F = np.fft.fftshift(np.fft.fft2(image))  # Compute the original centered complex spectrum.
Fr = np.fft.fftshift(np.fft.fft2(rotated))  # Compute the rotated centered complex spectrum.
S = np.log1p(np.abs(F))  # Calculate the original log magnitude.
Sr = np.log1p(np.abs(Fr))  # Calculate the rotated log magnitude.
vmax = max(S.max(), Sr.max())  # Keep the spectrum display scale consistent.
fig, axes = plt.subplots(2, 2, figsize=(9, 8))  # Create a two-by-two comparison.
for ax, data, title, upper in zip(axes.flat, [image, rotated, S, Sr], ['Original image', 'Rotated +30 degrees', 'Original centered spectrum', 'Rotated centered spectrum'], [255, 255, vmax, vmax]):  # Match each result to a panel.
    ax.imshow(data, cmap='gray', vmin=0, vmax=upper, interpolation='nearest')  # Display intensities or log magnitudes.
    ax.set_title(title)  # Identify the panel.
    ax.axis('off')  # Remove axis ticks.
fig.tight_layout()  # Arrange the four panels neatly.
fig.savefig(OUTPUT / '02_rotation.png', dpi=160, bbox_inches='tight')  # Save the comparison figure.
plt.close(fig)  # Close the completed figure.
cv2.imwrite(str(OUTPUT / '02_rotated_image.png'), rotated)  # Save the rotated grayscale image.
print(f'Rotation angle: {angle:.1f} degrees counterclockwise')  # Confirm the selected rotation.
print(f'Image shape: {image.shape}; rotated shape: {rotated.shape}')  # Verify dimensions are unchanged.
print(f'Original DC: {np.abs(F[rows//2, cols//2]):.2f}')  # Read the centered zero-frequency value.
print(f'Rotated DC: {np.abs(Fr[rows//2, cols//2]):.2f}')  # Show the effect of interpolation/rounding.
print(f'Saved: {OUTPUT / "02_rotation.png"}')  # Show where to find the figure.
