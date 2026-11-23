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

__all__ = [
    "__version__",
    "DihedralSpec",
    "TorsionInstance",
    "SamplePoint",
    "FitTerm",
    "ParameterSet",
    "FitResult",
    "FitSettings",
    "wrap_deg",
    "periodic_distance",
]
