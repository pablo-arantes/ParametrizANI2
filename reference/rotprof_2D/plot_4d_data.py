
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def plot_4d_scatter(data_path, title, filename):
    data = np.loadtxt(data_path)
    phi1 = data[:, 0]
    phi2 = data[:, 1]
    phi3 = data[:, 2]
    energy = data[:, 3]

    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')

    scatter = ax.scatter(phi1, phi2, phi3, c=energy, cmap='viridis', s=20)

    ax.set_xlabel('phi1')
    ax.set_ylabel('phi2')
    ax.set_zlabel('phi3')
    plt.title(title)
    cbar = fig.colorbar(scatter, ax=ax, pad=0.1)
    cbar.set_label('Energy')

    plt.savefig(filename)
    plt.close()

if __name__ == '__main__':
    plot_4d_scatter('ref_3d.dat', 'Reference 4D Data', 'ref_3d_scatter.png')
    plot_4d_scatter('mm_3d.dat', 'MM 4D Data', 'mm_3d_scatter.png')
    plot_4d_scatter('fit_curve_run7_3d.dat', 'Fit Curve 4D Data', 'fit_curve_run7_3d_scatter.png')
