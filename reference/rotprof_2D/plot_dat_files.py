import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def plot_ref_2d():
    data = np.loadtxt('ref_2d.dat')
    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_trisurf(data[:, 0], data[:, 1], data[:, 2], cmap='viridis')
    ax.set_xlabel('phi1')
    ax.set_ylabel('phi2')
    ax.set_zlabel('energy')
    plt.title('ref_2d.dat')
    plt.savefig('ref_2d.png')
    plt.close()

def plot_mm_2d():
    data = np.loadtxt('mm_2d.dat')
    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_trisurf(data[:, 0], data[:, 1], data[:, 2], cmap='viridis')
    ax.set_xlabel('phi1')
    ax.set_ylabel('phi2')
    ax.set_zlabel('energy')
    plt.title('mm_2d.dat')
    plt.savefig('mm_2d.png')
    plt.close()

def plot_fit_curve():
    data = np.loadtxt('fit_curve_run7.dat')
    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_trisurf(data[:, 0], data[:, 1], data[:, 2], cmap='viridis')
    ax.set_xlabel('phi1')
    ax.set_ylabel('phi2')
    ax.set_zlabel('energy')
    plt.title('fit_curve_run7.dat')
    plt.savefig('fit_curve_run7.png')
    plt.close()

def plot_imshow(data, title, filename):
    phi1_unique = np.unique(data[:, 0])
    phi2_unique = np.unique(data[:, 1])
    energy_grid = np.zeros((len(phi2_unique), len(phi1_unique)))

    for i, phi2 in enumerate(phi2_unique):
        for j, phi1 in enumerate(phi1_unique):
            row = data[(data[:, 0] == phi1) & (data[:, 1] == phi2)]
            if row.size > 0:
                energy_grid[i, j] = row[0, 2]

    plt.figure(figsize=(10, 6))
    plt.imshow(energy_grid, extent=[phi1_unique.min(), phi1_unique.max(), phi2_unique.min(), phi2_unique.max()], origin='lower', cmap='viridis', aspect='auto', interpolation='bicubic')
    plt.colorbar(label='energy')
    plt.xlabel('phi1')
    plt.ylabel('phi2')
    plt.title(title)
    plt.savefig(filename)
    plt.close()

if __name__ == '__main__':
    plot_ref_2d()
    plot_mm_2d()
    plot_fit_curve()

    ref_data = np.loadtxt('ref_2d.dat')
    mm_data = np.loadtxt('mm_2d.dat')
    fit_data = np.loadtxt('fit_curve_run5.dat')

    plot_imshow(ref_data, 'ref_2d.dat (imshow)', 'ref_2d_imshow.png')
    plot_imshow(mm_data, 'mm_2d.dat (imshow)', 'mm_2d_imshow.png')
    plot_imshow(fit_data, 'fit_curve_run7.dat (imshow)', 'fit_curve_run7_imshow.png')
