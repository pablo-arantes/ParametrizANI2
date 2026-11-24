"""
``d``-dimensional constrained reference optimization (ML / semi-empirical).

This generalizes ParametrizANI v1's
``ReferenceEnergyCalculator._apply_dihedral_constraint``, which constrains
**one** dihedral at its *current* value, to

* **all ``d``** dihedrals at once, through a single
  ``FixInternals(dihedrals_deg=[...])``, and
* held at the **requested target**, not at whatever the input geometry happens
  to have.

Defaults (DESIGN.md 6): ``fmax = 0.01`` eV/A, ``steps = 500``, BFGS, float64,
backend ``ani2x``.  Backends are selected exactly the way v1 selects them (same
method strings, same aliases): TorchANI ANI-2x and its siblings, AIMNet2, MACE
and GFN2-xTB.

Three hard requirements, every one of them paid for in Phase 1
--------------------------------------------------------------

**1. ``FixInternals`` cannot drive.**  It enforces its targets with a
SHAKE-style iteration capped at 50 sweeps (``epsilon = 1e-7``) inside *every*
optimizer step.  Hand it a geometry too far from the target and it raises
``ValueError: ... did not converge`` on the **first** step.  The usable pull
range is about **45 deg at ``d = 2`` and 30 deg at ``d = 3``**
(:func:`pull_range_deg`), shrinking with ``d`` because all ``d`` constraints
must hold simultaneously.  Worse, *inside* the range the starting offset still
changes the answer - butanol from a 60 deg offset lands 0.87 kcal/mol lower
than from 0-45 deg.  So the conformer generator must land on the target, and
this module **asserts** that it did (``input_tol_deg``) and fails loudly
instead of trying to pull.

**2. Non-convergence is a hard failure.**  At a 45 deg offset on ``d = 3`` the
benchmark got a geometry whose dihedrals were correct to ``1e-8`` deg and whose
energy was **62 kcal/mol too high**.  The only thing that caught it was
``opt.run()`` returning ``False``.  A non-converged optimization is never a
usable point here, not even with a warning.

**3. The silent NaN class.**  When the SHAKE iteration *diverges* rather than
failing to converge it does not raise at all: ASE emits
``RuntimeWarning: overflow encountered in square`` from
``ase/geometry/geometry.py`` and carries on with NaN coordinates.  NaN then
flows into the achieved angles, and ``nan > tol`` is ``False`` - so the point
would be reported as ``ok`` with a NaN energy.  This happened for real on the
ring system.  Finite coordinates, finite angles **and** a finite energy are
asserted after every optimization.

What comes back
---------------

:class:`ReferenceResult` carries the energy, the relaxed geometry, the achieved
angles of the driven torsions **and** the measured angle of *every* torsion
instance (``angles_instances``).  The ``shared`` design matrix (DESIGN.md 3.4)
is a sum over all instances carrying a parameter set - a methyl contributes
three - so those angles are not a diagnostic, they are input to the fit.  They
are also exposed through ``ReferenceOutcome.meta['angles_instances']``, because
:class:`parametrizani2.driver.ReferenceOutcome` has no field for them and
``driver.py`` is frozen.

Memoization
-----------

:meth:`ReferenceOptimizer.run` is a deterministic function of
``(target, positions)`` and its results are memoized (``cache_size``).  That is
what makes multi-start cost ``n_starts`` reference optimizations rather than
``n_starts + 1``: the selector in
:class:`parametrizani2.conformers.MultiStartGenerator` scores each candidate,
and the driver's own call on the winner is a cache hit.  It is also how
``mm.py``'s ``single_point_at_reference`` mode finds the reference geometry.
"""

from __future__ import annotations

import logging
import math
import os
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .conformers import (
    MoleculeContext,
    compare_structures,
    fingerprint,
    max_angle_error,
    measure_quartets,
)
from .types import wrap_deg

# TorchANI prints a C++-extension warning on import that is noise here.
os.environ.setdefault("TORCHANI_NO_WARN_EXTENSIONS", "1")

logger = logging.getLogger(__name__)

__all__ = [
    # units
    "EV_TO_KCAL",
    "HARTREE_TO_KCAL",
    # defaults
    "DEFAULT_BACKEND",
    "DEFAULT_FMAX",
    "DEFAULT_STEPS",
    "DEFAULT_OPTIMIZER",
    "DEFAULT_DTYPE",
    "DEFAULT_INPUT_TOL_DEG",
    "DEFAULT_RING_INPUT_TOL_DEG",
    "DEFAULT_ANGLE_TOL_DEG",
    "SUPPORTED_BACKENDS",
    "TORCHANI_MODELS",
    "BACKEND_ALIASES",
    "pull_range_deg",
    "normalize_backend",
    # errors
    "ReferenceError",
    "ReferencePullRangeError",
    "BackendUnavailableError",
    # api
    "ReferenceSettings",
    "ReferenceResult",
    "ReferenceOptimizer",
    "AIMNet2Calculator",
    "make_calculator",
    # the CLI stage factory (docs/api/cli.md)
    "shared_reference_optimizer",
    "make_reference_engine",
]


# ==========================================================================
# units and documented defaults
# ==========================================================================

#: eV -> kcal/mol.  Every ASE calculator reports eV by contract, so this is
#: the conversion used for all four backends.
EV_TO_KCAL = 23.060547830619026

#: Hartree -> kcal/mol.  Used only by ``energy_unit="hartree"``, which exists
#: to reproduce v1's AIMNet2 numbers; see :class:`ReferenceSettings`.
HARTREE_TO_KCAL = 627.5094740631

DEFAULT_BACKEND = "ani2x"
DEFAULT_FMAX = 0.01          #: eV/A (DESIGN.md 6)
DEFAULT_STEPS = 500          #: BFGS steps (DESIGN.md 6)
DEFAULT_OPTIMIZER = "BFGS"   #: DESIGN.md 6; v1 used LBFGS, which is also wired
DEFAULT_DTYPE = "float64"    #: float32/float64 model weights differ by
                             #: 3.5e-4 kcal/mol and float64 is free at this size

#: How far the *input* geometry may sit from the target before the point is
#: refused, degrees.  The generator verifies its own output to
#: ``conformers.DEFAULT_GEN_TOL_DEG`` (1 deg), and ``SetDihedralDeg`` itself is
#: exact to 5.7e-14 deg, so 1 deg is the honest contract for acyclic systems.
DEFAULT_INPUT_TOL_DEG = 1.0

#: Same, when a driven torsion is endocyclic: a ring torsion cannot be set
#: rigidly, and the warm-start generator arrives 5.4 deg (median) to 14.8 deg
#: (p95) away on the benchmark's ring grid, with the reference optimizer
#: finishing the job.
DEFAULT_RING_INPUT_TOL_DEG = 15.0

#: Tolerance on the *achieved* angles after the optimization.  When
#: ``FixInternals`` converges it holds all ``d`` dihedrals to ~1e-8 deg, so
#: this is a tripwire, not a tuning knob: the quantity is binary in practice.
DEFAULT_ANGLE_TOL_DEG = 1.0

#: v1's TorchANI model names, keyed by v1's method strings.
TORCHANI_MODELS: Dict[str, str] = {
    "torchani": "ANI2x",
    "ani2x": "ANI2x",
    "ani1x": "ANI1x",
    "ani1ccx": "ANI1ccx",
    "ani2xr": "ANI2xr",
    "ani2dr": "ANI2dr",
    "ani2xr_snn": "SnnANI2xr",
    "ani_mbis": "ANImbis",
}

#: ``normalized method -> family``, i.e. v1's ``SUPPORTED_METHODS`` with the
#: dispatch v1's ``_setup_calculator`` performs.
SUPPORTED_BACKENDS: Dict[str, str] = {
    **{name: "torchani" for name in TORCHANI_MODELS},
    "wb97m_d3": "aimnet2",
    "aimnet2": "aimnet2",
    "b97_3c": "aimnet2",
    "mace": "mace",
    "xtb": "xtb",
    "gfn2xtb": "xtb",
}

#: Spellings v1 would reject but a user naturally types.  v1's normalization
#: maps ``-`` to ``_``, so ``"ANI-2x"`` becomes ``"ani_2x"``, which is not in
#: v1's ``SUPPORTED_METHODS``; accepting it is a strict superset of v1 and
#: never changes which model is loaded.
_EXTRA_SPELLINGS: Dict[str, str] = {
    "ani_2x": "ani2x",
    "ani_1x": "ani1x",
    "ani_1ccx": "ani1ccx",
    "ani_2xr": "ani2xr",
    "ani_2dr": "ani2dr",
    "gfn2_xtb": "gfn2xtb",
}

#: AIMNet2 model-file candidates per variant, in v1's preference order.
BACKEND_ALIASES: Dict[str, Tuple[str, ...]] = {
    "wb97m_d3": ("aimnet2_wb97m-d3_ens.jpt", "aimnet2_wb97m_0.jpt"),
    "aimnet2": ("aimnet2_wb97m-d3_ens.jpt", "aimnet2_wb97m_0.jpt"),
    "b97_3c": ("aimnet2_b973c_ens.jpt", "aimnet2_b973c_0.jpt"),
}


def pull_range_deg(d: int) -> float:
    """Largest input offset ``FixInternals`` can still satisfy, degrees.

    Measured, not assumed (``reports/conformer_benchmark.md`` section 2):

    ==========  ======================  =============================
    system      offset (deg)            outcome
    ==========  ======================  =============================
    butanol d=2 0 - 45                  converged
    butanol d=2 60                      converged, 0.87 kcal/mol lower
    butanol d=2 90, 120                 ``constraint_shake_failed``
    CCSSCO d=3  0 - 30                  converged
    CCSSCO d=3  45                      ``ref_not_converged``, +62 kcal/mol
    CCSSCO d=3  60, 90, 120             ``constraint_shake_failed``
    ==========  ======================  =============================

    The range shrinks with ``d`` because all ``d`` constraints have to be
    satisfied at once.  ``d >= 4`` is extrapolated from that trend and is
    deliberately no looser than the ``d = 3`` measurement.
    """
    return 45.0 if int(d) <= 2 else 30.0


def normalize_backend(method: str) -> str:
    """Normalize a backend name **the way v1 does** and validate it.

    ``lower()``, ``-`` and spaces to ``_``; then the same
    ``SUPPORTED_METHODS`` membership test v1 performs, so every method string
    that worked in v1 works here.
    """
    name = str(method).lower().replace("-", "_").replace(" ", "_")
    name = _EXTRA_SPELLINGS.get(name, name)
    if name not in SUPPORTED_BACKENDS:
        raise ValueError(
            f"unsupported reference backend {method!r}; supported: "
            + ", ".join(sorted(SUPPORTED_BACKENDS))
        )
    return name


# ==========================================================================
# errors
# ==========================================================================


class ReferenceError(Exception):
    """Base class for reference-side errors."""


class ReferencePullRangeError(ReferenceError):
    """The input geometry is outside the range ``FixInternals`` can satisfy.

    A contract violation by the caller, not a chemistry outcome: the generator
    is required to land on the target (DESIGN.md 4.1).  Raised rather than
    returned so it cannot be mistaken for a hard-to-reach point.
    """


class BackendUnavailableError(ReferenceError):
    """The requested reference backend is not installed or has no model file."""


# ==========================================================================
# AIMNet2 (ported from v1, with the network clone removed)
# ==========================================================================


def _aimnet2_model_path(variant: str, search_dirs: Sequence[str] = ()) -> str:
    """Locate an AIMNet2 ``.jpt`` model file.

    Unlike v1, this **never clones a git repository**: a production run must
    not silently fetch code or weights from the network.  Set
    ``AIMNET2_MODEL`` to a file, or ``AIMNET2_MODELS_DIR`` to a directory.
    """
    candidates = BACKEND_ALIASES.get(variant, ())
    explicit = os.environ.get("AIMNET2_MODEL")
    if explicit:
        if not os.path.isfile(explicit):
            raise BackendUnavailableError(
                f"AIMNET2_MODEL={explicit!r} is not a file"
            )
        return explicit
    dirs: List[str] = [d for d in search_dirs if d]
    env_dir = os.environ.get("AIMNET2_MODELS_DIR")
    if env_dir:
        dirs.append(env_dir)
    dirs += [os.path.join("AIMNet2", "models"), "models", "."]
    for d in dirs:
        for name in candidates:
            path = os.path.join(d, name)
            if os.path.isfile(path) and os.path.getsize(path) > 1_000_000:
                return path
    raise BackendUnavailableError(
        f"no AIMNet2 model file for variant {variant!r} (looked for "
        f"{list(candidates)} in {dirs}). Set AIMNET2_MODEL to the .jpt file or "
        "AIMNET2_MODELS_DIR to the directory holding it; this module does not "
        "download models."
    )


_AIMNET2_IMPL: Any = None


def _aimnet2_calculator_class():  # pragma: no cover - requires torch + a model
    """The ASE-Calculator subclass for AIMNet2, built on first use.

    Defined inside a function so that importing this module never imports ASE
    or torch.  Ported from v1's ``AIMNet2Calculator`` so the backend behaves
    identically; the only changes are that the model file is *located* rather
    than git-cloned, and that the energy unit is explicit (see
    :class:`ReferenceSettings`).
    """
    global _AIMNET2_IMPL
    if _AIMNET2_IMPL is not None:
        return _AIMNET2_IMPL

    import ase.calculators.calculator as ase_calc

    class _AIMNet2(ase_calc.Calculator):
        implemented_properties = ["energy", "forces", "free_energy", "charges"]

        def __init__(self, model, charge: float = 0.0):
            super().__init__()
            self.model = model
            self.charge = float(charge)
            self.device = next(model.parameters()).device
            self._t_numbers = None
            self._t_charge = None

        def set_charge(self, charge: float) -> None:
            self.charge = float(charge)
            self._t_charge = None

        def _make_input(self):
            import torch

            coord = (
                torch.as_tensor(self.atoms.positions)
                .to(torch.float)
                .to(self.device)
                .unsqueeze(0)
            )
            if self._t_numbers is None:
                self._t_numbers = (
                    torch.as_tensor(self.atoms.numbers)
                    .to(torch.long)
                    .to(self.device)
                    .unsqueeze(0)
                )
            if self._t_charge is None:
                self._t_charge = torch.tensor(
                    [self.charge], dtype=torch.float, device=self.device
                )
            return dict(coord=coord, numbers=self._t_numbers, charge=self._t_charge)

        def calculate(self, atoms=None, properties=("energy",), system_changes=None):
            import torch

            if system_changes is None:
                system_changes = ase_calc.all_changes
            super().calculate(atoms, list(properties), system_changes)
            data = self._make_input()
            prev = torch.is_grad_enabled()
            torch._C._set_grad_enabled(True)
            data["coord"].requires_grad_(True)
            out = self.model(data)
            energy = out["energy"]
            if "forces" in out:
                forces = out["forces"][0]
            else:
                forces = -torch.autograd.grad(energy, data["coord"])[0][0]
            torch._C._set_grad_enabled(prev)
            self.results["energy"] = float(energy.item())
            self.results["free_energy"] = float(energy.item())
            self.results["forces"] = forces.detach().cpu().numpy()
            if "charges" in out:
                self.results["charges"] = out["charges"].detach()[0].cpu().numpy()

    _AIMNET2_IMPL = _AIMNet2
    return _AIMNET2_IMPL


def AIMNet2Calculator(model, charge: float = 0.0):  # noqa: N802 - v1's name
    """ASE calculator over a ``torch.jit`` AIMNet2 model (v1's class, ported)."""
    return _aimnet2_calculator_class()(model, charge=charge)


# ==========================================================================
# calculator construction
# ==========================================================================


def make_calculator(
    backend: str = DEFAULT_BACKEND,
    *,
    dtype: str = DEFAULT_DTYPE,
    device: str = "cpu",
    n_threads: int = 1,
    mace_model: str = "medium",
    search_dirs: Sequence[str] = (),
) -> Tuple[Any, str]:
    """Build an ASE calculator for ``backend``; returns ``(calc, energy_unit)``.

    Backends and aliases are v1's (:data:`SUPPORTED_BACKENDS`).  Every one of
    them is an ASE calculator, so every one of them reports **eV**, which is
    the unit returned here.

    Raises
    ------
    BackendUnavailableError
        With the install command, when the backend's package or model file is
        missing.  Never falls back to a different potential: a silent backend
        substitution would change every fitted number.
    """
    name = normalize_backend(backend)
    family = SUPPORTED_BACKENDS[name]

    if family == "torchani":
        try:
            import torch
            import torchani
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise BackendUnavailableError(
                f"backend {backend!r} needs torchani: pip install torchani"
            ) from exc
        torch.set_num_threads(int(n_threads))
        model_name = TORCHANI_MODELS[name]
        try:
            model = getattr(torchani.models, model_name)(periodic_table_index=True)
        except AttributeError as exc:
            raise BackendUnavailableError(
                f"torchani {torchani.__version__} has no model {model_name!r}"
            ) from exc
        if str(dtype) == "float64":
            model = model.double()
        model = model.to(device)
        return model.ase(), "eV"

    if family == "aimnet2":
        try:
            import torch
        except ImportError as exc:  # pragma: no cover
            raise BackendUnavailableError(
                f"backend {backend!r} needs torch"
            ) from exc
        variant = "b97_3c" if name == "b97_3c" else "wb97m_d3"
        path = _aimnet2_model_path(variant, search_dirs)
        logger.info("loading AIMNet2 %s model from %s", variant, path)
        jit_model = torch.jit.load(path, map_location=device)
        return AIMNet2Calculator(jit_model), "eV"

    if family == "mace":
        try:
            from mace.calculators import mace_off
        except ImportError as exc:  # pragma: no cover
            raise BackendUnavailableError(
                "backend 'mace' needs mace-torch: pip install mace-torch"
            ) from exc
        return mace_off(model=mace_model, device=device), "eV"

    if family == "xtb":
        try:
            from xtb.ase.calculator import XTB
        except ImportError as exc:  # pragma: no cover
            raise BackendUnavailableError(
                "backend 'xtb' needs xtb-python: "
                "conda install -c conda-forge xtb-python"
            ) from exc
        return XTB(method="GFN2-xTB"), "eV"

    raise BackendUnavailableError(f"no constructor for backend family {family!r}")


# ==========================================================================
# settings and result
# ==========================================================================


@dataclass
class ReferenceSettings:
    """Every scientific knob of the reference side, explicit and recorded.

    Attributes
    ----------
    backend
        v1's method string; see :data:`SUPPORTED_BACKENDS`.  ``"ani2x"`` by
        default (DESIGN.md 6).
    fmax, steps
        ``0.01`` eV/A and ``500``.  Not varied in Phase 1: the one
        ``ref_not_converged`` row in the pull-range table shows 500 steps is
        sometimes not enough, and whether raising it rescues points or just
        produces worse ones more slowly is untested.
    optimizer
        ``"BFGS"`` (DESIGN.md 6 and the benchmark).  ``"LBFGS"`` is v1's
        choice and is wired for comparison.
    dtype
        Model weight precision.  float32 and float64 differ by
        3.5e-4 kcal/mol; float64 is free at this system size.
    energy_unit
        ``"eV"`` for every backend, because they are all ASE calculators and
        ASE's contract is eV.

        .. note::

           v1's ``_calc_aimnet2`` multiplies ``atoms.get_potential_energy()``
           by ``HARTREE_TO_KCAL``, i.e. it treats an ASE energy as Hartree.
           The released AIMNet2 ``.jpt`` models emit eV, so that looks like a
           v1 unit bug (27x) rather than a convention - but no AIMNet2 model
           file was available here, so it is **flagged and not verified**.
           Set ``energy_unit="hartree"`` to reproduce v1's numbers exactly.
    input_tol_deg
        How far the input geometry may sit from the target.  ``None`` selects
        :data:`DEFAULT_INPUT_TOL_DEG`, or
        :data:`DEFAULT_RING_INPUT_TOL_DEG` when a driven torsion is
        endocyclic.  Always hard-capped at :func:`pull_range_deg`.
    angle_tol_deg
        Tolerance on the achieved angles after the optimization.
    check_structure
        Compare the relaxed geometry against the geometry it started from
        (every 4-coordinate atom, which catches umbrella inversion) and
        against the molecule template (genuine stereocentres only, which
        catches a stereo flip).  Requires a :class:`MoleculeContext`.
    calculator_factory
        Zero-argument callable returning an ASE calculator, bypassing
        ``backend``.  Used by the tests to construct the NaN/non-convergence
        failure modes without an ML potential, and by anyone wiring a backend
        this module does not know.
    cache_size
        Memoized ``(target, positions) -> ReferenceResult`` entries; see the
        module docstring.  ``0`` disables memoization and makes multi-start
        cost one extra reference optimization per point.
    """

    backend: str = DEFAULT_BACKEND
    fmax: float = DEFAULT_FMAX
    steps: int = DEFAULT_STEPS
    optimizer: str = DEFAULT_OPTIMIZER
    dtype: str = DEFAULT_DTYPE
    device: str = "cpu"
    n_threads: int = 1
    mace_model: str = "medium"
    energy_unit: str = "eV"
    input_tol_deg: Optional[float] = None
    angle_tol_deg: float = DEFAULT_ANGLE_TOL_DEG
    check_structure: bool = True
    calculator_factory: Optional[Callable[[], Any]] = None
    cache_size: int = 8
    model_search_dirs: Tuple[str, ...] = ()

    def energy_scale(self) -> float:
        """kcal/mol per unit of the backend's native energy."""
        unit = str(self.energy_unit).lower()
        if unit in ("ev", "electronvolt"):
            return EV_TO_KCAL
        if unit in ("hartree", "au", "ha"):
            return HARTREE_TO_KCAL
        if unit in ("kcal", "kcal/mol", "kcal_per_mol"):
            return 1.0
        raise ValueError(f"unknown energy_unit {self.energy_unit!r}")


@dataclass
class ReferenceResult:
    """Everything one constrained reference optimization produced."""

    ok: bool = False
    reason: str = ""
    #: kcal/mol, absolute
    e_ref: float = float("nan")
    positions: Optional[np.ndarray] = None
    #: achieved angles of the **driven** torsions, degrees
    angles: Tuple[float, ...] = ()
    #: measured angle of **every** torsion instance, ``{instance index: deg}``
    angles_instances: Dict[int, float] = field(default_factory=dict)
    max_err: float = float("nan")
    input_offset_deg: float = float("nan")
    converged: bool = False
    n_steps: int = 0
    fmax_reached: float = float("nan")
    wall_time: float = 0.0
    backend: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)


# ==========================================================================
# the optimizer
# ==========================================================================


class ReferenceOptimizer:
    """Constrained reference optimization holding all ``d`` dihedrals at once.

    Parameters
    ----------
    ctx
        The molecule and its driven torsions.  Supplies the atomic numbers and
        enables the structural checks.  May be omitted if ``dihedrals`` and
        ``numbers`` are given, in which case no structural check is possible.
    dihedrals, numbers
        Explicit alternatives to ``ctx``.
    instances
        Index quartets of **every** torsion instance whose angle the fit needs
        (normally ``[i.indices for i in inventory.instances]``).  Their
        measured angles come back as ``angles_instances``, keyed by position in
        this list - the same keying
        :attr:`parametrizani2.types.SamplePoint.angles_instances` uses.
    settings
        :class:`ReferenceSettings`; keyword overrides are applied on top.
    """

    def __init__(
        self,
        ctx: Optional[MoleculeContext] = None,
        *,
        dihedrals: Optional[Sequence[Sequence[int]]] = None,
        numbers: Optional[Sequence[int]] = None,
        instances: Sequence[Sequence[int]] = (),
        settings: Optional[ReferenceSettings] = None,
        **overrides: Any,
    ) -> None:
        if ctx is None and (dihedrals is None or numbers is None):
            raise ValueError(
                "ReferenceOptimizer needs either a MoleculeContext or both "
                "dihedrals and numbers"
            )
        self.ctx = ctx
        self.dihedrals: Tuple[Tuple[int, int, int, int], ...] = tuple(
            tuple(int(i) for i in q)
            for q in (ctx.dihedrals if dihedrals is None else dihedrals)
        )
        self.numbers: Tuple[int, ...] = tuple(
            int(z) for z in (ctx.numbers if numbers is None else numbers)
        )
        self.instances: Tuple[Tuple[int, int, int, int], ...] = tuple(
            tuple(int(i) for i in q) for q in instances
        )
        self.settings = settings or ReferenceSettings()
        for key, value in overrides.items():
            if not hasattr(self.settings, key):
                raise TypeError(f"unknown ReferenceSettings field {key!r}")
            setattr(self.settings, key, value)
        self.settings.backend = normalize_backend(self.settings.backend)
        self.name = self.settings.backend

        hard = pull_range_deg(len(self.dihedrals))
        if self.settings.input_tol_deg is None:
            self.input_tol_deg = (
                DEFAULT_RING_INPUT_TOL_DEG
                if (ctx is not None and ctx.has_ring_torsion)
                else DEFAULT_INPUT_TOL_DEG
            )
        else:
            self.input_tol_deg = float(self.settings.input_tol_deg)
        if self.input_tol_deg > hard:
            raise ValueError(
                f"input_tol_deg={self.input_tol_deg} exceeds the measured "
                f"FixInternals pull range of {hard} deg at d={len(self.dihedrals)}; "
                "the optimizer cannot satisfy a constraint that far from the "
                "input geometry, so accepting such a point would be meaningless"
            )
        self.pull_range = hard

        self._calc: Any = None
        self._cache: "OrderedDict[Tuple[Any, ...], ReferenceResult]" = OrderedDict()

    # -- pickling: drop the model, keep the configuration ----------------

    def __getstate__(self) -> Dict[str, Any]:
        state = dict(self.__dict__)
        state["_calc"] = None
        state["_cache"] = OrderedDict()
        return state

    # -- the calculator --------------------------------------------------

    @property
    def calc(self):
        """The ASE calculator, built on first use."""
        if self._calc is None:
            if self.settings.calculator_factory is not None:
                self._calc = self.settings.calculator_factory()
            else:
                self._calc, unit = make_calculator(
                    self.settings.backend,
                    dtype=self.settings.dtype,
                    device=self.settings.device,
                    n_threads=self.settings.n_threads,
                    mace_model=self.settings.mace_model,
                    search_dirs=self.settings.model_search_dirs,
                )
                if unit.lower() != str(self.settings.energy_unit).lower():
                    logger.info(
                        "backend %s reports %s; energy_unit is %s",
                        self.settings.backend, unit, self.settings.energy_unit,
                    )
        return self._calc

    def energy(self, positions: np.ndarray) -> float:
        """Single-point energy of ``positions``, kcal/mol.  NaN is not hidden."""
        from ase import Atoms

        atoms = Atoms(numbers=list(self.numbers), positions=np.asarray(positions, float))
        atoms.calc = self.calc
        return float(atoms.get_potential_energy()) * self.settings.energy_scale()

    # -- memoization -----------------------------------------------------

    @staticmethod
    def _key(target: Sequence[float], positions: np.ndarray) -> Tuple[Any, ...]:
        tgt = np.asarray(wrap_deg(np.asarray(target, dtype=float)), dtype=float)
        pos = np.ascontiguousarray(np.asarray(positions, dtype=float))
        return (tgt.tobytes(), pos.shape, pos.tobytes())

    def cached_result(
        self, target: Sequence[float], positions: np.ndarray
    ) -> Optional[ReferenceResult]:
        """The memoized result for exactly this ``(target, positions)``, or None."""
        if self.settings.cache_size <= 0:
            return None
        return self._cache.get(self._key(target, positions))

    def _remember(
        self, target: Sequence[float], positions: np.ndarray, result: ReferenceResult
    ) -> None:
        if self.settings.cache_size <= 0:
            return
        self._cache[self._key(target, positions)] = result
        while len(self._cache) > int(self.settings.cache_size):
            self._cache.popitem(last=False)

    # -- the optimization ------------------------------------------------

    def _build_optimizer(self, atoms):
        from ase.optimize import BFGS, LBFGS

        name = str(self.settings.optimizer).upper()
        if name == "BFGS":
            return BFGS(atoms, logfile=None)
        if name == "LBFGS":
            return LBFGS(atoms, logfile=None)
        raise ValueError(f"optimizer must be BFGS or LBFGS, got {self.settings.optimizer!r}")

    def run(
        self,
        target: Sequence[float],
        positions: np.ndarray,
        *,
        use_cache: bool = True,
    ) -> ReferenceResult:
        """One constrained optimization.  Returns failures as data, never NaN as ok.

        Raises
        ------
        ReferencePullRangeError
            If the input geometry is further from the target than
            :func:`pull_range_deg` allows.  Everything else comes back as
            ``ok=False`` with a ``reason``.
        """
        from ase import Atoms
        from ase.constraints import FixInternals

        if use_cache:
            hit = self.cached_result(target, positions)
            if hit is not None:
                return hit

        t0 = time.time()
        res = ReferenceResult(backend=self.settings.backend)
        scale = self.settings.energy_scale()
        tgt = [float(x) for x in wrap_deg(np.asarray(target, dtype=float))]
        if len(tgt) != len(self.dihedrals):
            raise ValueError(
                f"target has {len(tgt)} values, expected {len(self.dihedrals)}"
            )
        P0 = np.asarray(positions, dtype=float)
        if P0.shape != (len(self.numbers), 3):
            raise ValueError(
                f"positions must be ({len(self.numbers)}, 3), got {P0.shape}"
            )
        if not np.all(np.isfinite(P0)):
            res.reason = "ref_input_not_finite"
            res.wall_time = time.time() - t0
            return res

        # ---- FixInternals cannot drive: the input must already be there ----
        start_angles = measure_quartets(P0, self.dihedrals)
        res.meta["input_angles"] = list(start_angles)
        offset = max_angle_error(start_angles, tgt)
        res.input_offset_deg = offset
        if not np.isfinite(offset):
            res.reason = "ref_input_angle_undefined"
            res.wall_time = time.time() - t0
            return res
        if offset > self.pull_range:
            raise ReferencePullRangeError(
                f"input geometry is {offset:.1f} deg from the target "
                f"{tuple(round(x, 2) for x in tgt)}, outside the measured "
                f"FixInternals pull range of {self.pull_range:.0f} deg at "
                f"d={len(self.dihedrals)}. FixInternals cannot drive: the "
                "conformer generator has to land on the target "
                "(DESIGN.md 4.1, reports/conformer_benchmark.md section 2)."
            )
        if offset > self.input_tol_deg:
            res.reason = (
                f"ref_input_off_target:{offset:.2f}deg>{self.input_tol_deg:g}"
            )
            logger.error(
                "reference input is %.2f deg off target (tolerance %g deg); "
                "the generator did not land on the point",
                offset, self.input_tol_deg,
            )
            res.wall_time = time.time() - t0
            return res

        atoms = Atoms(numbers=list(self.numbers), positions=P0.copy())
        atoms.calc = self.calc
        atoms.set_constraint(
            FixInternals(
                dihedrals_deg=[
                    [float(a), [int(i) for i in q]]
                    for q, a in zip(self.dihedrals, tgt)
                ]
            )
        )
        try:
            opt = self._build_optimizer(atoms)
            res.converged = bool(opt.run(fmax=self.settings.fmax, steps=self.settings.steps))
            res.n_steps = int(opt.get_number_of_steps())
        except ValueError as exc:
            # ASE raises this from FixInternals.adjust_positions on step 1 when
            # the SHAKE iteration cannot satisfy the constraints at all.
            res.reason = (
                "ref_constraint_shake_failed"
                if "did not converge" in str(exc)
                else f"ref_ase_error:{exc}"
            )
            res.wall_time = time.time() - t0
            self._remember(target, positions, res)
            return res
        except Exception as exc:  # noqa: BLE001 - recorded, never swallowed
            res.reason = f"ref_exception:{type(exc).__name__}: {exc}"
            res.wall_time = time.time() - t0
            self._remember(target, positions, res)
            return res

        P = np.asarray(atoms.get_positions(), dtype=float)
        # ---- guard 3: a diverging SHAKE does not raise, it NaNs ----
        if not np.all(np.isfinite(P)):
            res.reason = "ref_geometry_not_finite"
            logger.error(
                "reference optimization returned non-finite coordinates at %s "
                "(a diverging FixInternals SHAKE iteration; ASE only warns)",
                tuple(round(x, 2) for x in tgt),
            )
            res.wall_time = time.time() - t0
            self._remember(target, positions, res)
            return res
        res.positions = P
        res.angles = measure_quartets(P, self.dihedrals)
        res.max_err = max_angle_error(res.angles, tgt)
        if not np.isfinite(res.max_err):
            res.reason = "ref_angle_undefined"
            res.wall_time = time.time() - t0
            self._remember(target, positions, res)
            return res

        try:
            res.e_ref = float(atoms.get_potential_energy()) * scale
            forces = np.asarray(atoms.get_forces(), dtype=float)
            res.fmax_reached = (
                float(np.max(np.linalg.norm(forces, axis=1))) if forces.size else 0.0
            )
        except Exception as exc:  # noqa: BLE001
            res.reason = f"ref_energy_failed:{type(exc).__name__}: {exc}"
            res.wall_time = time.time() - t0
            self._remember(target, positions, res)
            return res
        if not np.isfinite(res.e_ref):
            res.reason = "ref_energy_not_finite"
            logger.error("reference energy is not finite at %s", tuple(tgt))
            res.wall_time = time.time() - t0
            self._remember(target, positions, res)
            return res

        # every torsion instance, for the ``shared`` design matrix
        inst = measure_quartets(P, self.instances)
        res.angles_instances = {i: float(v) for i, v in enumerate(inst)}
        n_bad = sum(1 for v in inst if not math.isfinite(v))
        if n_bad:
            res.reason = f"ref_instance_angle_undefined:{n_bad}"
            logger.error(
                "%d torsion instance angle(s) are undefined on the relaxed "
                "reference geometry; the shared design matrix needs all of them",
                n_bad,
            )
            res.wall_time = time.time() - t0
            self._remember(target, positions, res)
            return res

        # ---- guard 2: non-convergence is a hard failure ----
        if not res.converged:
            res.reason = (
                f"ref_not_converged:fmax={res.fmax_reached:.3g}>"
                f"{self.settings.fmax:g}eV/A in {res.n_steps} steps"
            )
            logger.error(
                "reference optimization did not converge at %s (%d steps, "
                "fmax %.3g eV/A); at a 45 deg offset on d=3 this exact "
                "condition hid an energy 62 kcal/mol too high",
                tuple(round(x, 2) for x in tgt), res.n_steps, res.fmax_reached,
            )
            res.wall_time = time.time() - t0
            self._remember(target, positions, res)
            return res

        if self.settings.check_structure and self.ctx is not None:
            # (i) against the input geometry: same embedding, so *every*
            #     4-coordinate atom is comparable - this is what catches
            #     umbrella inversion through a strained ring
            same = compare_structures(
                self.ctx.mol, P, fingerprint(self.ctx.mol, P0), parity_atoms=None
            )
            # (ii) against the template: different embedding, so only genuine
            #      stereocentres (the 100%-false-positive trap)
            across = self.ctx.check(P)
            res.meta.update(
                bond_strain=same.max_bond_strain,
                ring_bond_strain=same.max_ring_bond_strain,
                clash_ratio=same.clash_ratio,
                parity_flips=same.n_parity_flips,
                stereo_changed=across.stereo_changed,
            )
            problems = same.problems or [
                p for p in across.problems if p in ("stereo_flip",)
            ]
            if problems:
                res.reason = "ref_" + problems[0]
                res.wall_time = time.time() - t0
                self._remember(target, positions, res)
                return res

        if res.max_err > self.settings.angle_tol_deg:
            res.reason = (
                f"ref_target_not_reached:{res.max_err:.3g}deg>"
                f"{self.settings.angle_tol_deg:g}"
            )
            res.wall_time = time.time() - t0
            self._remember(target, positions, res)
            return res

        res.ok = True
        res.wall_time = time.time() - t0
        self._remember(target, positions, res)
        return res

    # -- adapters --------------------------------------------------------

    def optimize(self, target: Sequence[float], positions: np.ndarray):
        """:class:`parametrizani2.driver.ReferenceEngine` adapter.

        ``angles_instances`` travels in ``meta`` because
        :class:`parametrizani2.driver.ReferenceOutcome` has no field for it and
        ``driver.py`` is frozen; the driver copies it to
        ``SamplePoint.meta['ref_angles_instances']``.  It is a **list**, not a
        dict: ``store.py`` JSON-encodes ``meta`` and stringifies dict keys, so
        a list keyed by position is the only form that survives a round trip
        with integer instance indices intact.  Position ``i`` is instance ``i``
        of the list this optimizer was constructed with - the same keying
        :attr:`parametrizani2.types.SamplePoint.angles_instances` uses.
        """
        from .driver import ReferenceOutcome

        res = self.run(target, positions)
        meta = dict(res.meta)
        meta.update(
            backend=res.backend,
            steps=res.n_steps,
            converged=res.converged,
            fmax_reached=res.fmax_reached,
            angle_error_deg=res.max_err,
            input_offset_deg=res.input_offset_deg,
            angles_instances=[
                res.angles_instances[i] for i in sorted(res.angles_instances)
            ],
            wall_time=res.wall_time,
        )
        return ReferenceOutcome(
            ok=res.ok,
            e_ref=None if not math.isfinite(res.e_ref) else res.e_ref,
            positions=res.positions,
            angles=res.angles or None,
            reason=res.reason,
            meta=meta,
        )

    def score(
        self, target: Sequence[float], positions: np.ndarray
    ) -> Optional[float]:
        """Lowest-``E_ref`` selection callable for ``conformers.MultiStartGenerator``.

        Returns the reference energy of a candidate start, or ``None`` when the
        point failed - so a failed candidate can never win the selection.  The
        result is memoized, so the winner's optimization is not repeated.
        """
        res = self.run(target, positions)
        return res.e_ref if res.ok else None


# ==========================================================================
# the CLI stage factory (docs/api/cli.md, "what the CLI expects of the
# chemistry stages")
# ==========================================================================

#: One optimizer per configuration per **process**.  The CLI builds the three
#: stages independently inside each worker, so this is what lets the conformer
#: selector and the reference engine share one memo (and one loaded model).
_SHARED: "OrderedDict[Tuple[Any, ...], ReferenceOptimizer]" = OrderedDict()

#: how many configurations to keep alive in one process.  A loaded ANI model
#: is hundreds of MB, and a worker only ever needs one.
_SHARED_MAX = 2


def shared_reference_optimizer(
    ctx: MoleculeContext,
    *,
    instances: Sequence[Sequence[int]] = (),
    model: str = DEFAULT_BACKEND,
    device: str = "cpu",
    fmax: float = DEFAULT_FMAX,
    steps: int = DEFAULT_STEPS,
    n_starts: int = 1,
    settings: Optional[ReferenceSettings] = None,
) -> "ReferenceOptimizer":
    """The process-wide :class:`ReferenceOptimizer` for this configuration.

    Two callers with the same molecule, instance list and reference settings
    get the **same object**, which matters for cost rather than for
    correctness: ``conformers.make_geometry_source`` scores every start with
    ``optimizer.score`` and the driver then calls ``optimizer.optimize`` on
    the winning start's geometry, so with a shared memo (``cache_size`` is
    raised above ``n_starts`` here) the winner's constrained optimization is
    served from the cache instead of being run twice.

    The cache key includes the molecule, the driven quartets, the instance
    list and every reference setting, so nothing is ever silently reused
    across configurations.
    """
    base = settings or ReferenceSettings(
        backend=str(model),
        device=str(device),
        fmax=float(fmax),
        steps=int(steps),
        cache_size=max(8, 2 * int(n_starts)),
    )
    inst = tuple(tuple(int(i) for i in q) for q in instances)
    key = (
        ctx.molblock,
        tuple(tuple(int(i) for i in q) for q in ctx.dihedrals),
        inst,
        normalize_backend(base.backend),
        base.device,
        base.dtype,
        base.optimizer,
        float(base.fmax),
        int(base.steps),
        float(base.angle_tol_deg),
        base.input_tol_deg,
        bool(base.check_structure),
        int(base.n_threads),
        base.mace_model,
    )
    hit = _SHARED.get(key)
    if hit is not None:
        _SHARED.move_to_end(key)
        return hit
    opt = ReferenceOptimizer(ctx, instances=inst, settings=base)
    _SHARED[key] = opt
    while len(_SHARED) > _SHARED_MAX:
        _SHARED.popitem(last=False)
    return opt


def make_reference_engine(
    *,
    prep: Any = None,
    specs: Optional[Sequence[Any]] = None,
    dihedrals: Optional[Sequence[Sequence[int]]] = None,
    topology: Any = None,
    inventory: Any = None,
    model: str = DEFAULT_BACKEND,
    device: str = "cpu",
    fmax: float = DEFAULT_FMAX,
    steps: int = DEFAULT_STEPS,
    n_starts: int = 1,
    **_unused: Any,
) -> "ReferenceOptimizer":
    """The ``reference`` stage factory the CLI discovers (DESIGN 6).

    Returns the :class:`ReferenceOptimizer` itself: it already satisfies
    :class:`parametrizani2.driver.ReferenceEngine` through
    :meth:`ReferenceOptimizer.optimize`.  The instance list comes from the
    inventory, so ``angles_instances`` is keyed by position in
    ``TorsionInventory.instances`` -- the keying the store records and a later
    ``shared``-mode refit needs (DESIGN 5.2).
    """
    from .conformers import context_from_prep

    ctx = context_from_prep(
        prep, specs=specs, dihedrals=dihedrals, topology=topology
    )
    instances = (
        tuple(tuple(int(i) for i in ins.indices) for ins in inventory.instances)
        if inventory is not None
        else ()
    )
    return shared_reference_optimizer(
        ctx,
        instances=instances,
        model=model,
        device=device,
        fmax=fmax,
        steps=steps,
        n_starts=n_starts,
    )
