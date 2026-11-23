
import numpy as np
import matplotlib.pyplot as plt

def plot_2d_heatmap_slice(data_path, fixed_phi_idx, fixed_phi_val, varying_phi1_idx, varying_phi2_idx, title, filename):
    data = np.loadtxt(data_path)

    # Filter data for the fixed dihedral angle
    sliced_data = data[data[:, fixed_phi_idx] == fixed_phi_val]

    if sliced_data.size == 0:
        print(f"No data found for {data_path} with fixed phi at index {fixed_phi_idx} and value {fixed_phi_val}")
        return

    phi1_unique = np.unique(sliced_data[:, varying_phi1_idx])
    phi2_unique = np.unique(sliced_data[:, varying_phi2_idx])
    energy_grid = np.zeros((len(phi2_unique), len(phi1_unique)))

    for i, p2_val in enumerate(phi2_unique):
        for j, p1_val in enumerate(phi1_unique):
            row = sliced_data[(sliced_data[:, varying_phi1_idx] == p1_val) & (sliced_data[:, varying_phi2_idx] == p2_val)]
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
    # Define files and fixed phi3 values
    files = [
        ('ref_3d.dat', 'Reference'),
        ('mm_3d.dat', 'MM'),
        ('fit_curve_run7_3d.dat', 'Fit Curve')
    ]
    fixed_phi3_values = [-180.0, -90.0, 0.0, 90.0, 180.0] # Example values for phi3

    for data_path, label in files:
        for val in fixed_phi3_values:
            plot_2d_heatmap_slice(
                data_path=data_path,
                fixed_phi_idx=2, # phi3 is at index 2 (0-indexed)
                fixed_phi_val=val,
                varying_phi1_idx=0, # phi1 is at index 0
                varying_phi2_idx=1, # phi2 is at index 1
                title=f'{label} Energy Heatmap',
                filename=f'{label.lower().replace(" ", "_")}_phi3_{int(val)}_heatmap.png'
            )
