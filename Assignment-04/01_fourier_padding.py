from pathlib import Path  # Build paths relative to this script.
import cv2  # Read grayscale images.
import numpy as np  # Calculate the discrete Fourier transform (DFT).
import matplotlib.pyplot as plt  # Display and save the experiment figures.

ROOT = Path(__file__).resolve().parent  # Locate the experiment directory.
INPUT = ROOT / 'images' / 'input' / 'frequency_input_256.png'  # Select the input image.
OUTPUT = ROOT / 'images' / 'output'  # Select the output directory.
OUTPUT.mkdir(parents=True, exist_ok=True)  # Create it if it does not exist.

image = cv2.imread(str(INPUT), cv2.IMREAD_GRAYSCALE)  # Load one intensity channel.
if image is None:  # Check whether OpenCV could open the image.
    raise FileNotFoundError(f'Cannot load {INPUT}')  # Stop with a useful error message.
image = image.astype(np.float64)  # Use floating point for calculations.
rows, cols = image.shape  # Read the height and width.

F = np.fft.fft2(image)  # Transform spatial intensities into complex frequencies.
Fc = np.fft.fftshift(F)  # Move the zero-frequency component to the center.
reconstructed = np.fft.ifft2(F).real  # Reconstruct the original intensities.
mse = np.mean((image - reconstructed) ** 2)  # Measure reconstruction error.

padded = np.pad(image, ((0, rows), (0, cols)), mode='constant')  # Append zero rows and columns.
Fp = np.fft.fft2(padded)  # Calculate the DFT on the larger grid.
Fpc = np.fft.fftshift(Fp)  # Center the padded spectrum too.
padded_reconstructed = np.fft.ifft2(Fp).real  # Reconstruct the entire padded image.
cropped = padded_reconstructed[:rows, :cols]  # Recover the original image region.
padded_mse = np.mean((image - cropped) ** 2)  # Verify that padding preserved the original samples.
shared_bin_error = np.max(np.abs(Fp[::2, ::2] - F))  # Compare common unshifted frequency bins.

S = np.log1p(np.abs(Fc))  # Compress the magnitude range for visibility.
Sp = np.log1p(np.abs(Fpc))  # Apply the same display transform after padding.
vmax = max(S.max(), Sp.max())  # Use a common display scale for both spectra.
fig, axes = plt.subplots(2, 3, figsize=(12, 8))  # Prepare six comparison panels.
panels = [(image, 'Original spatial image', 255), (S, 'Original centered spectrum', vmax), (reconstructed, 'Inverse DFT', 255), (padded, 'Zero-padded spatial image', 255), (Sp, 'Padded centered spectrum', vmax), (cropped, 'Inverse DFT, cropped', 255)]  # Specify images and display limits.
for ax, (data, title, upper) in zip(axes.flat, panels):  # Draw every panel in order.
    ax.imshow(data, cmap='gray', vmin=0, vmax=upper, interpolation='nearest')  # Display without extra smoothing.
    ax.set_title(title)  # Label the result.
    ax.axis('off')  # Hide image-axis ticks.
fig.tight_layout()  # Avoid overlapping labels.
fig.savefig(OUTPUT / '01_fourier_padding.png', dpi=160, bbox_inches='tight')  # Save the report figure.
plt.close(fig)  # Free the figure resources.
print(f'Original: {rows} x {cols}; padded: {2*rows} x {2*cols}')  # Report array dimensions.
print(f'Original DC: {F[0, 0].real:.2f}; padded DC: {Fp[0, 0].real:.2f}')  # Compare intensity sums.
print(f'Original reconstruction MSE: {mse:.3e}')  # Print the first verification result.
print(f'Padded/cropped reconstruction MSE: {padded_mse:.3e}')  # Print the second verification result.
print(f'Max shared frequency-bin error: {shared_bin_error:.3e}')  # Verify padding theory numerically.
print(f'Saved: {OUTPUT / "01_fourier_padding.png"}')  # Show the figure location.
