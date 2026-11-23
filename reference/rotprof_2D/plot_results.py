
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.patches import Patch
import glob
import os

# Find the latest fit curve file
fit_files = glob.glob('fit_curve_run*.dat')
if not fit_files:
    print("Error: No 'fit_curve_run*.dat' files found.")
    exit()

latest_fit_file = max(fit_files, key=os.path.getctime)
print(f"Using latest fit file: {latest_fit_file}")

# Load the data
def load_data(file_path):
    try:
        return np.loadtxt(file_path)
    except IOError:
        print(f"Error: Could not read file {file_path}")
        return np.array([])

ref_data = load_data('ref_2d.dat')
mm_data = load_data('mm_2d.dat')
fit_data = load_data(latest_fit_file)
#fit_data = load_data('fit_curve_run3.dat')

if not all(d.size > 0 for d in [ref_data, mm_data, fit_data]):
    print("Exiting due to file loading errors.")
    exit()

# --- 2D Plot: Energy vs one dihedral ---
def plot_2d(phi1_val=None, phi2_val=0, phi3_val=0):
    plt.figure(figsize=(10, 6))
    
    # Filter data
    ref_slice = ref_data[(ref_data[:, 1] == phi2_val) & (ref_data[:, 2] == phi3_val)]
    mm_slice = mm_data[(mm_data[:, 1] == phi2_val) & (mm_data[:, 2] == phi3_val)]
    fit_slice = fit_data[(fit_data[:, 1] == phi2_val) & (fit_data[:, 2] == phi3_val)]

    if not len(ref_slice):
        print(f"No data found for 2D plot with phi2={phi2_val} and phi3={phi3_val}")
        return

    # Sort by the varying dihedral
    ref_slice = ref_slice[ref_slice[:, 0].argsort()]
    mm_slice = mm_slice[mm_slice[:, 0].argsort()]
    fit_slice = fit_slice[fit_slice[:, 0].argsort()]

    plt.plot(ref_slice[:, 0], ref_slice[:, 3], 'o-', label='Reference (QM)')
    plt.plot(mm_slice[:, 0], mm_slice[:, 3], 's-', label='Initial (MM)')
    plt.plot(fit_slice[:, 0], fit_slice[:, 3], 'x-', label='Fitted')

    plt.title(f'Energy Profile vs Dihedral 1 (phi2={phi2_val}°, phi3={phi3_val}°)')
    plt.xlabel('Dihedral Angle phi1 (°)')
    plt.ylabel('Relative Energy (kcal/mol)')
    plt.grid(True)
    plt.legend()
    plt.savefig('plot_2d_energy_profile.png')
    print("2D plot saved as plot_2d_energy_profile.png")

# --- 3D Plot: Energy surface vs two dihedrals ---
def plot_3d(phi3_val=0):
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Filter data
    ref_slice = ref_data[ref_data[:, 2] == phi3_val]
    fit_slice = fit_data[fit_data[:, 2] == phi3_val]

    if not len(ref_slice):
        print(f"No data found for 3D plot with phi3={phi3_val}")
        return

    # Create grid
    phi1 = np.unique(ref_slice[:, 0])
    phi2 = np.unique(ref_slice[:, 1])
    X, Y = np.meshgrid(phi1, phi2)
    
    # Map energies to grid
    ref_Z = np.empty(X.shape)
    fit_Z = np.empty(X.shape)
    ref_Z[:] = np.nan
    fit_Z[:] = np.nan

    for row in ref_slice:
        ix = np.where(phi1 == row[0])[0][0]
        iy = np.where(phi2 == row[1])[0][0]
        ref_Z[iy, ix] = row[3]

    for row in fit_slice:
        ix = np.where(phi1 == row[0])[0][0]
        iy = np.where(phi2 == row[1])[0][0]
        fit_Z[iy, ix] = row[3]

    # Plot surfaces
    ax.plot_surface(X, Y, ref_Z, cmap='viridis', alpha=0.7, label='Reference (QM)')
    ax.plot_surface(X, Y, fit_Z, cmap='plasma', alpha=0.7, label='Fitted')

    ax.set_title(f'Energy Surface (phi3={phi3_val}°)')
    ax.set_xlabel('Dihedral Angle phi1 (°)')
    ax.set_ylabel('Dihedral Angle phi2 (°)')
    ax.set_zlabel('Relative Energy (kcal/mol)')
    # Dummy plots for legend
    ref_proxy = Patch(facecolor=plt.cm.viridis(0.5), label='Reference (QM)')
    fit_proxy = Patch(facecolor=plt.cm.plasma(0.5), label='Fitted')
    ax.legend(handles=[ref_proxy, fit_proxy])
    plt.savefig('plot_3d_energy_surface.png')
    print("3D plot saved as plot_3d_energy_surface.png")

if __name__ == "__main__":
    # --- Generate Plots ---
    # You can change the fixed values for the plots here
    
    # For the 2D plot, we vary phi1 and fix phi2 and phi3
    plot_2d(phi2_val=0, phi3_val=0)
    
    # For the 3D plot, we vary phi1 and phi2, and fix phi3
    plot_3d(phi3_val=0)

    plt.show()
