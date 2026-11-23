#Optimize Dihedral Parameters Based on Reference Energy Profile

#This step fits an empirical energy profile to a reference profile (e.g., from TorchANI, AIMNet2, MACE-OFF, or GFN2-xTB).
#We use a Python implementation of the [Rotational Profiler](https://rotprof.lncc.br/index.php) (Rusu *et al.*), which provides an analytical algorithm for computing classical torsional parameters. The fitting uses a **linear least-squares regression** method to determine optimal parameters.

#The generated dihedral profiles are compatible with standard functional forms used in popular biomolecular force fields such as **GROMOS**, **AMBER**, **OPLS**, and **CHARMM**.

#Users can select the preferred fitting function to best reproduce the reference conformational energy landscape. Notably, **Rotational Profiler does not constrain the phase shift (δ) to 0° or 180°**, allowing for **asymmetric δ values**. While this improves the fit accuracy, it may reduce parameter transferability across stereoisomers.


import argparse
import logging
import os
import numpy as np
import errno

pi = 3.1415926535897932384626433832795028841971693993751058209749445923078164062862089986280348253421170679
SMALL_REAL = 1.0E-8

# FileLogger class
class FileLogger:
    def __init__(self, file_name, mode='a'):
        self.file_name = file_name
        self.logger = logging.getLogger(__name__)
        self.set_up_file_logger(mode)

    def set_up_file_logger(self, mode):
        # Avoid adding handlers if they already exist
        if not self.logger.handlers:
            file_handler = logging.FileHandler(self.file_name, mode=mode)
            formatter = logging.Formatter('[%(levelname)s] %(message)s')
            file_handler.setFormatter(formatter)
            self.logger.addHandler(file_handler)

    def set_level(self, level):
        self.logger.setLevel(level)

    def debug(self, message, *args):
        self.logger.debug(message, *args)

    def info(self, message, *args):
        self.logger.info(message, *args)

    def warning(self, message, *args):
        self.logger.warning(message, *args)

    def error(self, message, *args):
        self.logger.error(message, *args)


# DataFileReader class
class DataFileReader:
    def __init__(self, file_name):
        self.file_name = file_name
        self.logger = logging.getLogger(__name__)

    def read_file(self, num_dihedrals=1):
        phis = []
        enes = []
        try:
            with open(self.file_name, 'r') as file:
                for line in file:
                    if line.startswith('#') or not line.strip():
                        continue
                    parts = line.split()
                    if len(parts) >= num_dihedrals + 1:
                        try:
                            phi_vals = [float(p) for p in parts[:num_dihedrals]]
                            ene = float(parts[num_dihedrals])
                            phis.append(phi_vals)
                            enes.append(ene)
                            self.logger.debug("data line: %s", line.strip())
                        except ValueError as e:
                            self.logger.error("Invalid data format: %s", e)
        except IOError as e:
            self.logger.error("Error reading file %s: %s", self.file_name, e)
            return np.array([]), np.array([])

        if not phis:
            self.logger.error("No data found in %s", self.file_name)
            return np.array([]), np.array([])
        
        return np.array(phis), np.array(enes)

# IniFileReader class
class IniFileReader:
    def __init__(self, file_name):
        self.file_name = file_name
        self.logger = logging.getLogger(__name__)

    def read_file(self, N):
        is_active = [0] * N
        pshift = [0] * N
        multiplicities = [0] * N
        phase_offsets = [0.0] * N

        try:
            with open(self.file_name, 'r') as file:
                nlines = 0
                for line in file:
                    if line.startswith('#') or not line.strip():
                        continue
                    parts = line.split()
                    if len(parts) >= 4:
                        try:
                            multi = int(parts[0])
                            phi_shift = int(parts[1])
                            phase_offset = float(parts[2])
                            active = int(parts[3])

                            if nlines < N:
                                multiplicities[nlines] = multi
                                pshift[nlines] = phi_shift
                                phase_offsets[nlines] = phase_offset
                                is_active[nlines] = active
                                nlines += 1
                            else:
                                break

                            self.logger.debug("ini line: %s", line.strip())
                        except ValueError as e:
                            self.logger.error("Invalid data format: %s", e)
            if nlines != N:
                self.logger.error(f"Expected {N} lines in file, found {nlines}")
                return [], [], [], []

            num_active_coeffs = sum(is_active)
            if num_active_coeffs < 1:
                self.logger.error("There are no active coefficients")
                return [], [], [], []

            return multiplicities, pshift, phase_offsets, is_active
        except IOError as e:
            self.logger.error("Error reading file %s: %s", self.file_name, e)
            return [], [], [], []


def m_prod(a, b, ndim):
    c = np.zeros((ndim, ndim))
    a = a.reshape(ndim, ndim)
    b = b.reshape(ndim, ndim)
    for i in range(ndim):
        for j in range(ndim):
            sum_val = 0.0
            for k in range(ndim):
                sum_val += a[k, i] * b[j, k]
            c[j, i] = sum_val
    return c.ravel()

def mv_prod(a, u, ndim):
    v = np.zeros(ndim)
    a_reshaped = a.reshape(ndim, ndim)
    for i in range(ndim):
        sum_val = 0.0
        for j in range(ndim):
            sum_val += a_reshaped[i, j] * u[j]
        v[i] = sum_val
    return v

def m_gjpdiag(a, ndim):
    d = 1.0
    l = np.zeros(ndim, dtype=int)
    m = np.zeros(ndim, dtype=int)
    a = a.reshape(ndim, ndim)

    for k in range(ndim):
        l[k] = m[k] = k
        biga = a[k, k]

        for j in range(k, ndim):
            for i in range(k, ndim):
                hold = a[i, j]
                if abs(biga) < abs(hold):
                    biga = hold
                    l[k] = i
                    m[k] = j
        
        if l[k] != k:
            a[[k, l[k]]] = a[[l[k], k]]

        if m[k] != k:
            a[:, [k, m[k]]] = a[:, [m[k], k]]

        if abs(biga) < SMALL_REAL:
            return a.ravel(), 0.0

        for i in range(ndim):
            if i != k:
                a[i, k] /= -biga

        for i in range(ndim):
            if i != k:
                for j in range(ndim):
                    if j != k:
                        a[i, j] += a[i, k] * a[k, j]

        for j in range(ndim):
            if j != k:
                a[k, j] /= biga
        
        d *= biga
        a[k, k] = 1.0 / biga

    for k in range(ndim - 2, -1, -1):
        if l[k] != k:
            a[:, [k, l[k]]] = a[:, [l[k], k]]
        if m[k] != k:
            a[[k, m[k]]] = a[[m[k], k]]

    return a.ravel(), d

def fit_dihedrals(num_dihedrals, basis_params, phis, ref_energies, mm_energies, weights):
    nPTS = len(phis)
    
    coeff_map = []
    dihedral_active_coeffs_indices = []
    for i in range(num_dihedrals):
        params = basis_params[i]
        is_active = params['is_active']
        active_indices = [j for j, active in enumerate(is_active) if active]
        dihedral_active_coeffs_indices.append(active_indices)
        for j in active_indices:
            coeff_map.append((i, j))
    
    total_coeffs = len(coeff_map)
    if total_coeffs == 0:
        logging.warning("No active coefficients to fit.")
        return np.copy(mm_energies), [], []

    a = np.zeros((total_coeffs * total_coeffs))
    b = np.zeros(total_coeffs)
    delta_energies = np.array(ref_energies) - np.array(mm_energies)

    f_values = np.zeros((nPTS, total_coeffs))
    for m in range(nPTS):
        for flat_idx in range(total_coeffs):
            dih_i, basis_i = coeff_map[flat_idx]
            params_i = basis_params[dih_i]
            phi_val = phis[m, dih_i]
            ph = (phi_val - params_i['phase_offset'][basis_i]) / 360.0 * 2.0 * pi
            f_values[m, flat_idx] = (1.0 + params_i['pshift'][basis_i] * np.cos(params_i['mult'][basis_i] * ph))

    for i in range(total_coeffs):
        for j in range(total_coeffs):
            sum_val = np.dot(f_values[:, i] * weights, f_values[:, j])
            a[total_coeffs * i + j] = sum_val

    for i in range(total_coeffs):
        b[i] = np.dot(f_values[:, i] * weights, delta_energies)

    a_inv, det = m_gjpdiag(a.copy(), total_coeffs)
    if det == 0.0:
        logging.warning("Matrix inversion error, det = 0. Using pseudo-inverse.")
        try:
            A_matrix = a.reshape(total_coeffs, total_coeffs)
            coeffs = np.linalg.pinv(A_matrix) @ b
        except np.linalg.LinAlgError:
            logging.error("Singular matrix, and pseudo-inverse failed.")
            return None, None, None
    else:
        coeffs = mv_prod(a_inv, b, total_coeffs)

    fittedcurve = np.array(mm_energies) + f_values @ coeffs

    fitted_coeffs_structured = []
    flat_idx = 0
    for i in range(num_dihedrals):
        params = basis_params[i]
        num_basis_funcs = len(params['mult'])
        dihedral_coeffs = np.zeros(num_basis_funcs)
        for j in dihedral_active_coeffs_indices[i]:
            dihedral_coeffs[j] = coeffs[flat_idx]
            flat_idx += 1
        fitted_coeffs_structured.append(dihedral_coeffs)

    return fittedcurve, fitted_coeffs_structured, coeff_map

def create_dir(path):
    try:
        os.makedirs(path, exist_ok=True)
        return True
    except OSError as e:
        if e.errno != errno.EEXIST:
            logging.error(f"Error creating directory {path}: {e}")
            return False
        return True

def calculate_rmse(predicted, actual):
    return np.sqrt(np.mean((np.array(predicted) - np.array(actual)) ** 2))

def main():
    parser = argparse.ArgumentParser(description='Optimize Dihedral Parameters for multi-dimensional energy profiles.')
    parser.add_argument('--dih', type=int, default=1, help='Number of dihedrals to fit (1 for 1D, 2 for 2D, etc.).')
    parser.add_argument('--ref', type=str, default='ANI-2x_rotprof_8_9_10_15.dat', help='File with reference profile.')
    parser.add_argument('--mm', type=str, default='gaff2_rotprof_8_9_10_15.dat', help='File with MM profile.')
    args = parser.parse_args()

    num_dihedrals = args.dih
    ref_filename = args.ref
    mm_filename = args.mm
    
    basedir = './'
    logfile_name = os.path.join(basedir, 'output.log')

    if not create_dir(basedir):
        print(f"Unable to create directory {basedir}")
        return

    file_logger = FileLogger(logfile_name, mode='w')
    file_logger.set_level(logging.INFO)
    logging.basicConfig(level=logging.INFO)

    # Define your parameters here
    mult = [0, 1, 1, 2, 2, 3, 6]
    pshift = [1, 1, 1, 1, 1, 1, 1]
    phase_offsets = [0, 0, 120, 0, 120, 0, 0]
    
    basis_params = []
    for _ in range(num_dihedrals):
        basis_params.append({
            'mult': mult,
            'pshift': pshift,
            'phase_offset': phase_offsets,
            'is_active': [1] * len(mult) # Initially all active
        })

    run_sequences = [
        [3],
        [0, 3],
        [0, 3, 5],
        [0, 3, 5, 6],
        [0, 1, 3, 5, 6],
        [0, 1, 2, 3, 5, 6],
        [0, 1, 2, 3, 4, 5, 6]
    ]

    ref_reader = DataFileReader(ref_filename)
    ref_phis, ref_energies = ref_reader.read_file(num_dihedrals)

    mm_reader = DataFileReader(mm_filename)
    mm_phis, mm_energies = mm_reader.read_file(num_dihedrals)

    if ref_phis.shape[0] == 0 or mm_phis.shape[0] == 0:
        logging.error("Could not read data, exiting.")
        return

    if ref_phis.shape != mm_phis.shape:
        logging.error("Number of reference and MM points or dimensions are not the same")
        return

    minimum_ref_value = np.min(ref_energies) if ref_energies.size > 0 else 0
    minimum_mm_value = np.min(mm_energies) if mm_energies.size > 0 else 0

    if abs(minimum_ref_value) > SMALL_REAL:
        ref_energies -= minimum_ref_value
    if abs(minimum_mm_value) > SMALL_REAL:
        mm_energies -= minimum_mm_value

    weights = [1.0] * len(ref_phis)

    for run_index, sequence in enumerate(run_sequences, start=1):
        run_basis_params = []
        for i in range(num_dihedrals):
            num_base_funcs = len(basis_params[i]['mult'])
            current_is_active = [0] * num_base_funcs
            for idx in sequence:
                if idx < len(current_is_active):
                    # Only allow mult=0 term (index 0) for the first dihedral
                    # to avoid linear dependencies in the basis set.
                    if idx == 0 and i > 0:
                        continue
                    current_is_active[idx] = 1
            
            run_basis_params.append({
                'mult': basis_params[i]['mult'],
                'pshift': basis_params[i]['pshift'],
                'phase_offset': basis_params[i]['phase_offset'],
                'is_active': current_is_active
            })

        fitted_curve, fitted_coeffs_structured, _ = fit_dihedrals(
            num_dihedrals,
            run_basis_params,
            ref_phis,
            ref_energies,
            mm_energies,
            weights
        )

        if fitted_curve is None:
            logging.error(f"Fitting failed for run {run_index}")
            continue

        print(f"\n--- Run {run_index} with sequence {sequence} ---")

        for i in range(num_dihedrals):
            print(f"\nCoefficients for Dihedral {i+1}:")
            print("Multiplicity\tOffset\tCoefficient")
            
            params = run_basis_params[i]
            coeffs = fitted_coeffs_structured[i]
            
            for j, is_active_flag in enumerate(params['is_active']):
                if is_active_flag:
                    mult_val = params['mult'][j]
                    offset_val = params['phase_offset'][j]
                    coeff_val = coeffs[j]
                    print(f"{mult_val}\t{offset_val}\t{coeff_val:.4f}")

        rmse = calculate_rmse(fitted_curve, ref_energies)
        print(f"\nRMSE for fitted curve: {rmse:.4f}\n")

        curve_file_name = f"fit_curve_run{run_index}.dat"
        with open(curve_file_name, 'w') as f_curve:
            f_curve.write("# Dihedrals ... Fitted_Energy\n")
            for i in range(len(ref_phis)):
                phi_str = " ".join(map(str, ref_phis[i]))
                f_curve.write(f"{phi_str} {fitted_curve[i]:.4f}\n")

        coeff_file_name = f"fit_coeff_run{run_index}.dat"
        with open(coeff_file_name, 'w') as f_coeff:
            for i in range(num_dihedrals):
                f_coeff.write(f"# Coefficients for Dihedral {i+1}\n")
                f_coeff.write("Multiplicity\tOffset\tCoefficient\n")
                
                params = run_basis_params[i]
                coeffs = fitted_coeffs_structured[i]

                for j, is_active_flag in enumerate(params['is_active']):
                    if is_active_flag:
                        mult_val = params['mult'][j]
                        offset_val = params['phase_offset'][j]
                        coeff_val = coeffs[j]
                        f_coeff.write(f"{mult_val}\t{offset_val}\t{coeff_val:.4f}\n")
                f_coeff.write("\n")

if __name__ == "__main__":
    main()
