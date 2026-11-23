
import numpy as np
import matplotlib.pyplot as plt

def plot_2d_heatmap_slice(data_path, fixed_phi_idx, fixed_phi_val, varying_phi1_idx, varying_phi2_idx, title, filename):
    data = np.loadtxt(data_path)

    # Filter data for the fixed dihedral angle
    # Use a small tolerance for floating point comparison
    tolerance = 1e-6
    sliced_data = data[np.abs(data[:, fixed_phi_idx] - fixed_phi_val) < tolerance]

    if sliced_data.size == 0:
        print(f"No data found for {data_path} with fixed phi at index {fixed_phi_idx} and value {fixed_phi_val}")
        return

    phi1_unique = np.unique(sliced_data[:, varying_phi1_idx])
    phi2_unique = np.unique(sliced_data[:, varying_phi2_idx])
    energy_grid = np.zeros((len(phi2_unique), len(phi1_unique)))

    for i, p2_val in enumerate(phi2_unique):
        for j, p1_val in enumerate(phi1_unique):
            row = sliced_data[(np.abs(sliced_data[:, varying_phi1_idx] - p1_val) < tolerance) & 
                              (np.abs(sliced_data[:, varying_phi2_idx] - p2_val) < tolerance)]
            if row.size > 0:
                energy_grid[i, j] = row[0, 3] # Energy is the 4th column (index 3)

    plt.figure(figsize=(10, 8))
    plt.imshow(energy_grid, extent=[phi1_unique.min(), phi1_unique.max(), phi2_unique.min(), phi2_unique.max()],
               origin='lower', cmap='viridis', aspect='auto', interpolation='bicubic')
    plt.colorbar(label='Energy')
    plt.xlabel(f'Phi{varying_phi1_idx + 1}')
    plt.ylabel(f'Phi{varying_phi2_idx + 1}')
    plt.title(f'{title} (Fixed Phi{fixed_phi_idx + 1} = {fixed_phi_val}°)')
    plt.savefig(filename)
    plt.close()

if __name__ == '__main__':
    # Define files and fixed phi values
    files = [
        ('ref_3d.dat', 'Reference'),
        ('mm_3d.dat', 'MM'),
        ('fit_curve_run7_3d.dat', 'Fit Curve')
    ]
    
    fixed_phi_idx = 2 # phi3 is at index 2 (0-indexed)
    fixed_phi_values = [-180.0, -120.0, -60.0, 0.0, 60.0, 120.0, 180.0]

    # Determine varying phi indices
    all_phi_indices = [0, 1, 2] # phi1, phi2, phi3
    varying_phi_indices = [idx for idx in all_phi_indices if idx != fixed_phi_idx]
    varying_phi1_idx = varying_phi_indices[0]
    varying_phi2_idx = varying_phi_indices[1]

    for data_path, label in files:
        for val in fixed_phi_values:
            plot_2d_heatmap_slice(
                data_path=data_path,
                fixed_phi_idx=fixed_phi_idx,
                fixed_phi_val=val,
                varying_phi1_idx=varying_phi1_idx,
                varying_phi2_idx=varying_phi2_idx,
                title=f'{label} Energy Heatmap',
                filename=f'{label.lower().replace(" ", "_")}_phi{fixed_phi_idx + 1}_{int(val)}_heatmap.png'
            )
