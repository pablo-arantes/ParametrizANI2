"""ParametrizANI2 - simultaneous n-dimensional torsion parameterization.

Fits two or more torsions together on a full n-dimensional surface, using
sparse random sampling of dihedral space instead of a full grid scan.

Credits
-------
* Rotational Profiler linear-least-squares torsion fit:
  Rusu et al., https://rotprof.lncc.br
* The n-dimensional sparse-sampling idea:
  C. Hopkins, PhD thesis, University of Florida, Ch. 3 (Roitberg group).
* ParametrizANI v1: Arantes et al., J. Chem. Inf. Model. 2025,
  doi:10.1021/acs.jcim.5c01957
"""

__version__ = "0.1.0.dev0"

from . import basis, conformers, fitting, mm, reference, topology  # noqa: F401
from .types import (  # noqa: F401
    DihedralSpec,
    FitResult,
    FitSettings,
    FitTerm,
    ParameterSet,
    SamplePoint,
    TorsionInstance,
    periodic_distance,
    wrap_deg,
)
from .basis import (  # noqa: F401
    GAFF_PERIODICITIES,
    HOPKINS_PERIODICITIES,
    BasisColumn,
    TorsionBasis,
    nested_term_sequences,
)
from .fitting import (  # noqa: F401
    FitData,
    amber_correction,
    build_fit_data,
    cv_rmse,
    fit,
    fit_data_from_arrays,
    fit_surface,
    fit_v1_profile,
    fitted_energies,
    rmse_relative,
    solve_lls,
    to_frcmod,
)

__all__ = [
    "__version__",
    "basis",
    "conformers",
    "fitting",
    "mm",
    "reference",
    "topology",
    # shared contracts
    "DihedralSpec",
    "TorsionInstance",
    "SamplePoint",
    "FitTerm",
    "ParameterSet",
    "FitResult",
    "FitSettings",
    "wrap_deg",
    "periodic_distance",
    # basis
    "BasisColumn",
    "TorsionBasis",
    "GAFF_PERIODICITIES",
    "HOPKINS_PERIODICITIES",
    "nested_term_sequences",
    # fitting engine
    "FitData",
    "fit",
    "fit_surface",
    "fit_data_from_arrays",
    "build_fit_data",
    "solve_lls",
    "cv_rmse",
    "fitted_energies",
    "amber_correction",
    "rmse_relative",
    "to_frcmod",
    "fit_v1_profile",
]
