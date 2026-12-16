from pathlib import Path  # Build reliable input and output paths.
import cv2  # Load and save grayscale images.
import numpy as np  # Perform frequency-domain calculations.
import matplotlib.pyplot as plt  # Draw the experiment comparison.

ROOT = Path(__file__).resolve().parent  # Locate the experiment folder.
OUTPUT = ROOT / 'images' / 'output'  # Select the result folder.
OUTPUT.mkdir(parents=True, exist_ok=True)  # Create the result folder if necessary.
image = cv2.imread(str(ROOT / 'images' / 'input' / 'frequency_input_256.png'), cv2.IMREAD_GRAYSCALE)  # Read grayscale pixels.
if image is None:  # Verify that the image exists.
    raise FileNotFoundError('Input grayscale image is missing.')  # Stop rather than process invalid data.
image = image.astype(np.float64)  # Preserve precision during filtering.
rows, cols = image.shape  # Obtain the image dimensions.
F = np.fft.fftshift(np.fft.fft2(image))  # Compute the centered complex Fourier spectrum.
S = np.log1p(np.abs(F))  # Prepare the original spectrum for display only.
y, x = np.ogrid[:rows, :cols]  # Create row and column coordinate grids.
D = np.sqrt((y - rows//2)**2 + (x - cols//2)**2)  # Calculate distance from the centered DC bin.
cutoffs = [12, 25, 50]  # Choose three radii, measured in frequency bins.
fig, axes = plt.subplots(3, 4, figsize=(14, 10))  # Reserve one column for the original and three for filtering.
axes[0, 0].imshow(image, cmap='gray', vmin=0, vmax=255)  # Display original intensities.
axes[0, 0].set_title('Original image')  # Identify the reference image.
axes[1, 0].imshow(S, cmap='gray', vmin=0, vmax=S.max())  # Show the original centered log magnitude.
axes[1, 0].set_title('Original spectrum')  # Label the reference spectrum.
axes[2, 0].axis('off')  # Leave the reference mask position empty.

for col, cutoff in enumerate(cutoffs, start=1):  # Process each cutoff radius separately.
    H = (D <= cutoff).astype(np.float64)  # Create an ideal circular low-pass mask.
    G = F * H  # Keep original complex coefficients inside the mask and suppress the rest.
    filtered = np.fft.ifft2(np.fft.ifftshift(G)).real  # Undo the shift and reconstruct spatial intensities.
    mse = np.mean((image - filtered) ** 2)  # Quantify the raw change from the original image.
    retained = 100 * np.sum(np.abs(G)**2) / np.sum(np.abs(F)**2)  # Compute the percentage of spectral energy retained.
    filtered_u8 = np.clip(np.rint(filtered), 0, 255).astype(np.uint8)  # Round and clip only when exporting the image.
    cv2.imwrite(str(OUTPUT / f'03_low_pass_D{cutoff}.png'), filtered_u8)  # Save the filtered grayscale image.
    axes[0, col].imshow(filtered, cmap='gray', vmin=0, vmax=255)  # Display the filtered spatial result consistently.
    axes[0, col].set_title(f'Filtered: D0={cutoff}')  # Identify the cutoff radius.
    axes[1, col].imshow(np.log1p(np.abs(G)), cmap='gray', vmin=0, vmax=S.max())  # Show only retained frequency coefficients.
    axes[1, col].set_title(f'Retained: {retained:.1f}%')  # Label the energy retained.
    axes[2, col].imshow(H, cmap='gray', vmin=0, vmax=1)  # Show the binary frequency mask.
    axes[2, col].set_title(f'Mask; MSE={mse:.1f}')  # Label the mask and raw spatial error.
    print(f'D0={cutoff}: MSE={mse:.4f}; energy retained={retained:.4f}%')  # Print report-ready numerical results.

for ax in axes.flat:  # Visit all the panels.
    ax.axis('off')  # Hide pixel coordinates for a clean figure.
fig.tight_layout()  # Prevent overlapping labels.
fig.savefig(OUTPUT / '03_low_pass_comparison.png', dpi=160, bbox_inches='tight')  # Save the report comparison.
plt.close(fig)  # Release figure resources.
print(f'Saved: {OUTPUT / "03_low_pass_comparison.png"}')  # Show the output location.
