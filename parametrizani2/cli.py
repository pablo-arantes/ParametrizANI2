"""
``parametrizani2`` -- command line interface.

The headline command, as in DESIGN section 2::

    parametrizani2 fit --smiles "CCCCO" --dihedrals "0,1,2,3;1,2,3,4" --out run/

Sub-commands
------------
``fit``
    The whole pipeline: prepare the molecule, sample the ``d``-dimensional
    dihedral surface sparsely, compute reference and MM energies at each
    point, refit after every batch until convergence, then export.  With
    ``--full-grid`` it computes every node instead: the ground-truth grid for
    a new molecule.
``refit``
    Re-fit a **stored** results table with different fitting settings.  Costs
    no chemistry at all -- ``store.py`` exists so that this is free.
``ground-truth``
    List, inspect or regenerate the benchmark grids in
    ``benchmarks/ground_truth/``.

Every ``fit`` and ``refit`` reports the **default-GAFF2 RMSE on the same points
as the fitted RMSE** (audit item 10), in the printed report and in
``run.json`` under ``fit.gaff2_baseline``.
``plot``
    Build figures from a store, a ground-truth grid or a convergence JSON.
``info``
    What is installed, which stages are importable, and every resolved
    default.  Run this first if ``fit`` refuses.

Every scientific default is an explicit flag whose default is read from the
dataclass that owns it (:class:`~parametrizani2.types.FitSettings`,
:class:`~parametrizani2.sampling.SamplingSettings`,
:class:`~parametrizani2.driver.ActiveLoopSettings`,
:class:`~parametrizani2.driver.ConvergenceSettings`) rather than retyped here,
so ``--help`` cannot drift from the code.  The fully resolved settings of a run
are written to ``<out>/settings.json`` next to its results.

Relative energies only
----------------------
DESIGN section 3.3: the fitted global constant is not exportable, so every
energy this CLI reports or plots is a **relative** energy.  The frcmod carries
the fitted torsion terms; it does not carry the constant, and the exported
AMBER energy therefore differs from ``E_fit`` by a constant by construction.

Degrading when a stage is missing
---------------------------------
``conformers.py``, ``reference.py`` and ``mm.py`` are imported lazily.  When
one is absent, ``fit`` explains exactly what it looked for and stops; ``refit``,
``plot``, ``ground-truth`` and ``info`` keep working, because none of them
needs new chemistry.  ``fit --dry-run`` also works without them and prints the
plan, the point-count guidelines and the alias check.
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import os
import platform
import sys
import textwrap
import time
from dataclasses import asdict, dataclass, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = ["main", "build_parser", "parse_dihedrals"]

logger = logging.getLogger("parametrizani2.cli")

PROG = "parametrizani2"

#: The three stages that need chemistry, with the module that provides each
#: and the factory names this CLI looks for.  Phase 2.1/2.2 own these modules;
#: the CLI asks for the first name that exists and passes only the keyword
#: arguments the callable actually declares, so a different-but-reasonable
#: signature still works.
STAGE_MODULES: Dict[str, Dict[str, Any]] = {
    "conformers": {
        "what": "starting geometry at a target point in dihedral space",
        "factories": ("make_geometry_source", "geometry_source",
                      "make_source", "GeometrySource", "RDKitGeometrySource"),
    },
    "reference": {
        "what": "constrained reference (ANI-2x / AIMNet2 / MACE / xTB) optimization",
        "factories": ("make_reference_engine", "reference_engine",
                      "make_engine", "ReferenceEngine", "AniReferenceEngine"),
    },
    "mm": {
        "what": "restrained OpenMM minimization with the fitted torsions zeroed",
        "factories": ("make_mm_engine", "mm_engine", "make_engine",
                      "MMEngine", "OpenMMEngine"),
    },
}


# ==========================================================================
# small helpers
# ==========================================================================


def _version() -> str:
    try:
        from . import __version__

        return __version__
    except Exception:  # pragma: no cover - defensive
        return "unknown"


def parse_dihedrals(text: str) -> List[Tuple[int, int, int, int]]:
    """Parse ``"0,1,2,3;1,2,3,4"`` into ``[(0,1,2,3), (1,2,3,4)]``.

    Accepts ``;`` or whitespace between torsions and ``,``, ``-`` or
    whitespace between indices, so ``"8-9-10-15 9-10-15-16"`` works too.
    Within one torsion ``-`` is a separator **unless** commas are also
    present, in which case it is a sign and a negative index is rejected.
    Indices are 0-based, as everywhere else in the package.
    """
    out: List[Tuple[int, int, int, int]] = []
    text = text.replace("\n", " ").strip()
    if ";" in text:
        chunks = [c for c in text.split(";") if c.strip()]
    else:
        parts = text.split()
        # whitespace separates torsions only when each part is itself a
        # complete torsion, so "0 1 2 3" stays one torsion
        if len(parts) > 1 and all(("," in p or "-" in p) for p in parts):
            chunks = parts
        else:
            chunks = [text] if text else []
    for chunk in chunks:
        if "," in chunk:
            # with commas present, '-' is a sign, so a negative index is
            # caught below instead of being read as a separator
            tokens = [t for t in chunk.replace(",", " ").split() if t]
        else:
            tokens = [t for t in chunk.replace("-", " ").split() if t]
        if len(tokens) != 4:
            raise argparse.ArgumentTypeError(
                f"dihedral {chunk.strip()!r} has {len(tokens)} indices, needs 4 "
                '(e.g. --dihedrals "0,1,2,3;1,2,3,4")'
            )
        try:
            idx = tuple(int(t) for t in tokens)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"dihedral {chunk.strip()!r}: indices must be integers ({exc})"
            ) from None
        if min(idx) < 0:
            raise argparse.ArgumentTypeError(
                f"dihedral {chunk.strip()!r}: indices are 0-based and must be >= 0"
            )
        if len(set(idx)) != 4:
            raise argparse.ArgumentTypeError(
                f"dihedral {chunk.strip()!r}: the four atoms must be distinct"
            )
        out.append(idx)  # type: ignore[arg-type]
    if not out:
        raise argparse.ArgumentTypeError("no dihedrals given")
    return out


def _int_tuple(text: str) -> Tuple[int, ...]:
    vals = [t for t in text.replace(",", " ").split() if t]
    try:
        return tuple(int(v) for v in vals)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{text!r}: expected a comma-separated list of integers"
        ) from None


def _str_list(text: str) -> Tuple[str, ...]:
    return tuple(t for t in (s.strip() for s in text.replace(",", " ").split()) if t)


def _load_optional(name: str) -> Tuple[Optional[Any], str]:
    """Import ``parametrizani2.<name>``; return ``(module, reason_if_absent)``."""
    import importlib

    try:
        return importlib.import_module(f"parametrizani2.{name}"), ""
    except Exception as exc:  # noqa: BLE001 - any failure degrades the same way
        return None, f"{type(exc).__name__}: {exc}"


def _resolve_factory(module: Any, names: Sequence[str]) -> Tuple[Optional[Any], str]:
    for n in names:
        obj = getattr(module, n, None)
        if obj is not None and callable(obj):
            return obj, n
    return None, ""


def _call_with_supported(func: Any, **kwargs: Any) -> Any:
    """Call ``func`` with only the keyword arguments it declares.

    The conformers/reference/mm factories are written by other agents; this
    keeps the CLI from breaking on a reasonable signature it did not predict,
    while still failing loudly on a *required* argument it cannot supply.
    """
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):  # pragma: no cover - builtins
        return func(**kwargs)
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return func(**kwargs)
    accepted = {
        name for name, p in sig.parameters.items()
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD,
                      inspect.Parameter.KEYWORD_ONLY)
    }
    missing = [
        name for name, p in sig.parameters.items()
        if p.default is inspect.Parameter.empty
        and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD,
                       inspect.Parameter.KEYWORD_ONLY)
        and name not in kwargs
    ]
    if missing:
        raise SystemExit(
            f"{PROG}: {getattr(func, '__qualname__', func)} requires argument(s) "
            f"{missing}, which this CLI does not know how to supply.\n"
            f"  it was offered: {sorted(kwargs)}\n"
            "  see docs/api/cli.md ('what the CLI expects of the chemistry "
            "stages') and either accept **kwargs or one of those names."
        )
    return func(**{k: v for k, v in kwargs.items() if k in accepted})


def _jsonable(obj: Any) -> Any:
    import numpy as np

    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonable(v) for v in obj]
    return str(obj)


def _write_json(path: str, payload: Any) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w") as fh:
        json.dump(_jsonable(payload), fh, indent=2, sort_keys=True)
        fh.write("\n")
    return path


def _env_report() -> Dict[str, Any]:
    mods: Dict[str, Any] = {}
    for name in ("numpy", "scipy", "matplotlib", "rdkit", "openmm", "parmed",
                 "ase", "torch", "torchani", "pandas"):
        try:
            mod = __import__(name)
            mods[name] = getattr(mod, "__version__", "present")
        except Exception:  # noqa: BLE001
            mods[name] = None
    stages: Dict[str, Any] = {}
    for name, info in STAGE_MODULES.items():
        module, reason = _load_optional(name)
        if module is None:
            stages[name] = {"importable": False, "reason": reason}
            continue
        factory, found = _resolve_factory(module, info["factories"])
        stages[name] = {
            "importable": True,
            "factory": found or None,
            "reason": "" if factory else
            f"imported but none of {list(info['factories'])} is callable",
        }
    tools: Dict[str, Any] = {}
    try:
        from . import topology as _topology

        for tool in ("antechamber", "parmchk2", "tleap"):
            try:
                tools[tool] = _topology.amber_executable(tool)
            except Exception as exc:  # noqa: BLE001
                tools[tool] = f"missing ({type(exc).__name__})"
    except Exception as exc:  # noqa: BLE001  # pragma: no cover
        tools["_error"] = str(exc)
    return {
        "parametrizani2": _version(),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": mods,
        "stages": stages,
        "ambertools": tools,
    }


# ==========================================================================
# argument groups -- defaults are read from the owning dataclasses
# ==========================================================================


def _defaults():
    from .types import FitSettings
    from .sampling import SamplingSettings
    from .driver import ActiveLoopSettings, ConvergenceSettings

    return FitSettings(), SamplingSettings(), ActiveLoopSettings(), ConvergenceSettings()


def _add_molecule_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group(
        "molecule",
        "exactly one input, plus the torsions to fit (0-based atom indices)",
    )
    src = g.add_mutually_exclusive_group(required=True)
    src.add_argument("--smiles", help="SMILES string, e.g. \"CCCCO\" for 1-butanol")
    src.add_argument("--sdf", help="SDF/MOL file with 3-D coordinates")
    src.add_argument("--mol2", help="mol2 file (GAFF atom types are read from it)")
    src.add_argument("--pdb", help="PDB file")
    g.add_argument(
        "--dihedrals", type=parse_dihedrals, required=True, metavar="SPEC",
        help='the torsions to fit simultaneously, e.g. "0,1,2,3;1,2,3,4". '
             "d is the number of torsions given; d=1 is supported and is the "
             "v1-compatible case",
    )
    g.add_argument(
        "--labels", type=_str_list, default=None, metavar="A,B",
        help="human-readable names for the torsions, used in plots and in the "
             "run report (default: C-C-C-O style names from the atom types)",
    )
    g.add_argument("--force-field", default="gaff2", choices=("gaff", "gaff2"),
                   help="antechamber -at / parmchk2 -s / leaprc")
    g.add_argument("--charge-method", default="bcc",
                   choices=("bcc", "gas", "cm1", "cm2", "mul", "rc"),
                   help="antechamber charge model; bcc is AM1-BCC, as v1. "
                        "Charges are NOT refitted, so a charge error is "
                        "absorbed into the torsion terms (DESIGN 11.6)")
    g.add_argument("--charges-file", default=None,
                   help="pre-computed charges for --charge-method rc")
    g.add_argument("--net-charge", type=int, default=None,
                   help="formal charge; inferred from the SMILES when omitted")
    g.add_argument("--residue-name", default="MOL", help="residue name in the mol2")


def _add_fit_args(p: argparse.ArgumentParser) -> None:
    fs, _, _, _ = _defaults()
    g = p.add_argument_group("fitting engine (DESIGN 3)")
    g.add_argument("--basis", default=fs.basis, choices=("gaff", "hopkins", "v1"),
                   help="periodicity set: gaff {1,2,3,4,6} (nmax=5), hopkins "
                        "{1,2,3,4,5}, or v1 compatibility mode (d=1 only)")
    g.add_argument("--periodicities", type=_int_tuple, default=None,
                   metavar="1,2,3,4,6",
                   help="override the basis periodicities explicitly "
                        f"(default: from --basis, i.e. {list(fs.periodicities)})")
    g.add_argument("--phase-mode", default=fs.phase_mode,
                   choices=("asymmetric", "symmetric"),
                   help="asymmetric = cos+sin, free phase (10 params/quartet, "
                        "fits better); symmetric = cos only, PHASE in {0,180} "
                        "(5 params, transfers better across stereoisomers)")
    g.add_argument("--design-mode", default=fs.design_mode,
                   choices=("shared", "nominal"),
                   help="shared sums the basis column over EVERY torsion "
                        "instance carrying the quartet (correct; needs the "
                        "torsion inventory). nominal uses the driven torsion "
                        "only and can export parameters wrong by >1 kcal/mol "
                        "with no sign of it in the training RMSE (DESIGN 3.4)")
    g.add_argument("--angle-source", default=fs.angle_source,
                   choices=("mm", "ref", "target"),
                   help="which geometry the angles are measured on; the series "
                        "corrects E_MM, so mm is the default (DESIGN 3.4)")
    g.add_argument("--weight-mode", default=fs.weight_mode,
                   choices=("uniform", "boltzmann"), help="row weights")
    g.add_argument("--kT", type=float, default=fs.kT, metavar="KCAL",
                   help="kT for --weight-mode boltzmann (298.15 K)")
    g.add_argument("--energy-cap", type=float, default=fs.energy_cap, metavar="KCAL",
                   help="DROP points more than this far above the minimum "
                        "(default: no cap; mandatory for ring torsions, whose "
                        "reachable set spans ~88 kcal/mol -- DESIGN 11.3)")
    g.add_argument("--term-search", default=fs.term_search,
                   choices=("greedy", "ladder", "exhaustive", "none"),
                   help="model selection: greedy = forward stepwise over "
                        "(quartet, periodicity) scored by k-fold CV RMSE "
                        "(default; 70x better than the ladder on a test "
                        "profile); ladder = v1's pre-ordered run sequences; "
                        "none = the full basis")
    g.add_argument("--cv-tol", type=float, default=fs.cv_tol, metavar="KCAL",
                   help="minimum CV-RMSE gain that buys one more parameter. "
                        "THE lever on run length: raising it to 0.05 cut "
                        "certification from 234 to 94 points on butanol at a "
                        "cost of ~0.03 kcal/mol (DESIGN 5.1). The shipped "
                        "default is still the specified one, pending Phase 3")
    g.add_argument("--model-selection", default=fs.model_selection,
                   choices=("kfold", "holdout", "fixed"), help="CV scheme")
    g.add_argument("--n-folds", type=int, default=fs.n_folds, help="k for k-fold CV")
    g.add_argument("--holdout-frac", type=float, default=fs.holdout_frac,
                   help="held-out fraction for --model-selection holdout")
    g.add_argument("--fit-seed", type=int, default=fs.random_state,
                   help="random_state for the CV fold shuffle")
    g.add_argument("--dedup-mode", default=fs.dedup_mode,
                   choices=("first", "mean", "off"),
                   help="what to do with periodic-duplicate points")
    g.add_argument("--dedup-tol-deg", type=float, default=fs.dedup_tol_deg,
                   help="two points are the same point within this many degrees")
    g.add_argument("--no-global-constant", dest="global_constant",
                   action="store_false", default=fs.global_constant,
                   help="drop the single global constant column. Not "
                        "recommended: without it the energy offset is only "
                        "partly fittable (DESIGN 3.1)")
    g.add_argument("--rcond", type=float, default=fs.rcond,
                   help="explicit rcond for lstsq on the COLUMN-SCALED matrix; "
                        "never None, because the NumPy default depends on the "
                        "matrix shape and makes rank decisions irreproducible")
    g.add_argument("--cond-warn", type=float, default=fs.cond_warn,
                   help="warn above this condition number even at full rank")
    g.add_argument("--on-rank-deficient", default=fs.on_rank_deficient,
                   choices=("warn", "raise"),
                   help="what to do when the design matrix is rank deficient")
    g.add_argument("--idivf", type=int, default=fs.idivf,
                   help="IDIVF written to the frcmod; 1 is natural because "
                        "shared mode sums over instances explicitly")
    g.add_argument("--export-pk-tol", type=float, default=fs.export_pk_tol,
                   help="terms with PK below this are not written out")
    # Audit H-8: both knobs change the parameters that ship and used to be
    # reachable only from the Python API.  Neither flag changes a default:
    # with neither given, FitSettings.ridge and .ridge_auto are untouched.
    g.add_argument("--ridge", type=_nonnegative_float, default=None,
                   metavar="LAMBDA",
                   help="a FIXED ridge penalty on the column-scaled cos/sin "
                        "coefficients (never on the constant). Giving it "
                        "turns the automatic selection off: the fit uses "
                        "exactly this value. 0 is plain least squares "
                        f"(default: not fixed; ridge={fs.ridge:g} with "
                        f"ridge_auto={fs.ridge_auto})")
    g.add_argument("--no-ridge-auto", dest="ridge_auto", action="store_false",
                   default=fs.ridge_auto,
                   help="do not escalate the ridge automatically when the "
                        "shared fit's cancellation ratio exceeds "
                        f"cancellation_warn={fs.cancellation_warn:g}. With "
                        "--term-search none this gives the unregularised "
                        "full-basis fit, i.e. the published floor")


def _nonnegative_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
    if not (value >= 0.0) or value == float("inf"):
        raise argparse.ArgumentTypeError(
            f"must be a finite number >= 0, got {text!r}")
    return value


def _ridge_settings(args: argparse.Namespace) -> Dict[str, Any]:
    """``ridge`` / ``ridge_auto`` from the two flags, and only from them.

    The rule, stated once: an explicit ``--ridge`` is a fixed penalty, so it
    implies ``ridge_auto=False`` -- otherwise the value would only be the
    *starting* rung of the automatic ladder and the fit could use a different
    one than the user typed.  ``--no-ridge-auto`` alone keeps ``ridge`` at its
    default (``0.0``: unregularised).  With neither flag both fields keep the
    :class:`~parametrizani2.types.FitSettings` defaults exactly.
    """
    from .types import FitSettings

    defaults = FitSettings()
    fixed = getattr(args, "ridge", None)
    auto = bool(getattr(args, "ridge_auto", defaults.ridge_auto))
    if fixed is None:
        return {"ridge": defaults.ridge, "ridge_auto": auto}
    return {"ridge": float(fixed), "ridge_auto": False}


#: what to tell a command-line user where the fitter's own message names the
#: Python spelling (``fitting.fit`` says "Set ridge_auto=False to disable")
_RIDGE_CLI_HINT = (" (command line: --no-ridge-auto, or a fixed --ridge "
                   "LAMBDA)")


def _cli_message(text: str) -> str:
    """A fitter message with the CLI spelling of any Python-only advice."""
    if "ridge_auto=False" in text and "--no-ridge-auto" not in text:
        return text + _RIDGE_CLI_HINT
    return text


def _add_sampling_args(p: argparse.ArgumentParser) -> None:
    _, ss, _, _ = _defaults()
    g = p.add_argument_group("sampling (DESIGN 5)")
    g.add_argument("--mode", default=ss.mode,
                   choices=("grid-random", "sobol", "continuous-random"),
                   help="sobol (DEFAULT since pre-audit item 8) = the same "
                        "node set in low-discrepancy order, better or equal "
                        "in 41 of 42 measured cells over 5 molecules (all 14 "
                        "at the default cv_tol); "
                        "grid-random = uniform without replacement over the "
                        "d-dimensional grid, the thesis's method and the mode "
                        "the 2/4/6*d*nmax guidelines were measured with; "
                        "continuous-random = uniform on the torus")
    g.add_argument("--grid-step", type=float, default=ss.grid_step_deg,
                   metavar="DEG",
                   help="sampling grid step. 15 deg is alias-free for the gaff "
                        "basis with margin (the floor is 24 deg); 30, 36, 40, "
                        "45 and 60 deg ALL alias and lose identifiability "
                        "(DESIGN 3.9)")
    g.add_argument("--seed", type=int, default=ss.seed,
                   help="sampling seed; the whole point sequence is a pure "
                        "function of it")
    g.add_argument("--batch-size", type=int, default=ss.batch_size,
                   help="points per batch; a batch is one multiprocessing map")
    g.add_argument("--on-alias", default=ss.on_alias, choices=("warn", "raise"),
                   help="what to do when the grid step aliases the basis. "
                        "There is deliberately no silent option")


def _add_loop_args(p: argparse.ArgumentParser) -> None:
    _, _, ls, _ = _defaults()
    g = p.add_argument_group("active loop (DESIGN 5)")
    g.add_argument("--n-min", type=int, default=ls.n_min,
                   help="points required before the first fit "
                        "(default: --n-min-factor x the free parameter count)")
    g.add_argument("--n-min-factor", type=float, default=ls.n_min_factor,
                   help="n_min = this x n_free_params; 2.0 gives ~4*d*nmax, "
                        "the thesis's comfortable threshold")
    g.add_argument("--max-points", type=int, default=ls.max_points,
                   help="hard cap on usable points (default: 30*d*nmax, i.e. "
                        "five times the 6*d*nmax guideline)")
    g.add_argument("--max-attempts", type=int, default=ls.max_attempts,
                   help="hard cap on attempted points, failures included "
                        "(default: 3 x max_points + 50)")
    g.add_argument("--max-consecutive-failures", type=int,
                   default=ls.max_consecutive_failures,
                   help="stop if this many points fail in a row")
    g.add_argument("--refit-every", type=int, default=ls.refit_every,
                   help="refit after every N batches")
    g.add_argument("--nmax", type=int, default=ls.nmax,
                   help="nmax used in the 2/4/6*d*nmax guidelines; 5 for both "
                        "the gaff and hopkins bases")
    g.add_argument("--workers", type=int, default=ls.n_workers,
                   help="worker processes for the reference/MM stages. Points "
                        "in a batch are independent")
    g.add_argument("--mp-context", default=ls.mp_context,
                   choices=("spawn", "fork", "forkserver"),
                   help="multiprocessing start method")
    g.add_argument("--warm-start-hint", dest="use_warm_start_hint",
                   action="store_true", default=ls.use_warm_start_hint,
                   help="hand the geometry source the nearest already-optimized "
                        "point. OFF by default: warm start has near-zero "
                        "hysteresis and is nevertheless 0.37 (acyclic) to 3.16 "
                        "(ring) kcal/mol above the best branch, a consistent, "
                        "invisible error (DESIGN 4.1)")


def _add_convergence_args(p: argparse.ArgumentParser) -> None:
    _, _, _, cs = _defaults()
    g = p.add_argument_group("convergence test (DESIGN 5, 5.1)")
    g.add_argument("--conv-tol", type=float, default=cs.tol_kcal, metavar="KCAL",
                   help="max change of the torsion correction over the full "
                        "grid, over the last --conv-window refits")
    g.add_argument("--conv-window", type=int, default=cs.window,
                   help="how many successive refits must stay inside --conv-tol")
    g.add_argument("--conv-grid-step", type=float, default=cs.grid_step_deg,
                   metavar="DEG",
                   help="grid the correction change is measured on. 5 deg "
                        "regardless of the sampling step: on a coarse grid the "
                        "metric would be blind to the high periodicities the "
                        "fit is still moving (DESIGN 3.9)")
    g.add_argument("--conv-cv-tol", type=float, default=cs.cv_tol_kcal,
                   metavar="KCAL",
                   help="CV RMSE must also stop improving by more than this")
    g.add_argument("--no-require-cv", dest="require_cv", action="store_false",
                   default=cs.require_cv,
                   help="converge on the correction-change test alone")
    g.add_argument("--corr-statistic", default=cs.corr_statistic,
                   choices=("max", "median", "rms"),
                   help="statistic of the correction change over the grid; max "
                        "is the strict default")
    g.add_argument("--no-window-reset", dest="reset_window_on_term_switch",
                   action="store_false", default=cs.reset_window_on_term_switch,
                   help="do NOT reset the window when the selected term set "
                        "changes. The reset is a correctness fix (the window "
                        "must compare refits at a fixed model) that was "
                        "measured to change nothing (DESIGN 5.1)")


def _add_reference_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("reference side (DESIGN 6) -- needs reference.py")
    g.add_argument("--reference", default="ani2x",
                   help="reference backend, default ani2x; supported: "
                        + _supported_backends_text())
    g.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"),
                   help="torch device for the ML backends")
    g.add_argument("--fmax", type=float, default=0.01, metavar="EV_PER_A",
                   help="BFGS force convergence for the constrained reference "
                        "optimization (DESIGN 6)")
    g.add_argument("--opt-steps", type=int, default=500,
                   help="maximum optimizer steps; non-convergence is a LOGGED "
                        "FAILURE, never a silently used point (DESIGN 6)")


def _add_mm_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("MM side (DESIGN 6) -- needs mm.py")
    g.add_argument("--mm-force-constant", type=float, default=1000.0,
                   metavar="KJ_PER_MOL",
                   help="CustomTorsionForce restraint k*(1-cos(theta-theta0)) "
                        "on all d torsions")
    g.add_argument("--mm-tolerance", type=float, default=0.001,
                   metavar="KJ_PER_MOL_NM",
                   help="OpenMM minimization tolerance")
    g.add_argument("--mm-mode", default="relax",
                   choices=("relax", "single_point_at_reference"),
                   help="relax = minimize the MM side independently, v1's "
                        "behaviour and the approved default (DESIGN 11.1); "
                        "single_point_at_reference removes the two-geometry "
                        "inconsistency but leaves E_MM off an MM minimum")
    g.add_argument("--position-constraints", action="store_true", default=False,
                   help="v1's position constraints on non-driven atoms. OFF by "
                        "default: they measurably hurt acyclic systems and are "
                        "for ring torsions only (DESIGN 6)")
    g.add_argument("--zero-scope", default="central_bond",
                   choices=("central_bond", "exact"),
                   help="which quartets are zeroed. central_bond zeroes every "
                        "quartet on the driven central TYPE bond, matching what "
                        "the frcmod does -- the invariant of DESIGN 6.1")


def _add_conformer_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("conformer generation (DESIGN 4) -- needs conformers.py")
    g.add_argument("--n-starts", type=int, default=4,
                   help="multi-start count: RDKit sequential embedding from "
                        "this many genuinely different starts, keeping the "
                        "lowest E_ref. 4 suffices at d=2 (0.001 kcal/mol from "
                        "the best branch); at d=3 it leaves 0.066, so scale it "
                        "with the number of non-driven rotamers (DESIGN 4.1)")
    g.add_argument("--conformer-strategy", default="multistart",
                   choices=("multistart", "single", "warm"),
                   help="multistart = (a)+(c), the measured default; single = "
                        "one start (0.28-0.33 kcal/mol off the best branch); "
                        "warm = warm start alone, which is a TRAP -- near-zero "
                        "hysteresis and consistently off the best branch")
    g.add_argument("--warm-step", type=float, default=15.0, metavar="DEG",
                   help="maximum step when driving to a target from a "
                        "neighbour; FixInternals cannot pull further than "
                        "45 deg at d=2 or 30 deg at d=3 (DESIGN 4.1)")


def _add_export_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("export")
    g.add_argument("--formats", type=_str_list, default=("amber",),
                   metavar="amber,gromacs,openmm",
                   help="topology formats to rebuild from the new frcmod. "
                        "gromacs and openmm go through ParmEd")
    g.add_argument("--export-prefix", default="SYS",
                   help="file name prefix for the rebuilt topologies")
    g.add_argument("--no-export", dest="export", action="store_false", default=True,
                   help="write the frcmod but do not rebuild any topology")


#: ``--zeroing`` choices for ``refit --ground-truth`` and ``plot --ground-truth``
ZEROING_CHOICES = ("auto", "type", "index")


def _add_zeroing_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--zeroing", default="auto", choices=ZEROING_CHOICES,
        help="which E_MM surface and instance list a --ground-truth grid is "
             "fitted with. type: the type-level E_MM (NAME_emm_typelevel.npz) "
             "with every torsion on a driven central TYPE bond -- the set "
             "E_MM zeroes and the frcmod overwrites -- measured on the stored "
             "geometries: the design every published floor uses. index: the "
             "grid's stored index-level e_mm with its stored instance list, "
             "kept for comparison; NOT a floor. auto (default): type when "
             "the grid has the sidecar, its geometries and its topology, "
             "else the grid's own single surface")


def _add_plot_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("figures")
    g.add_argument("--no-plots", dest="plots", action="store_false", default=True,
                   help="skip the figures")
    g.add_argument("--dpi", type=int, default=300, help="raster resolution")
    g.add_argument("--plot-format", default="png",
                   choices=("png", "pdf", "svg"), help="figure file format")


def _add_common_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("output and logging")
    g.add_argument("--out", "-o", default=None, metavar="DIR",
                   help="output directory (default: ./pani2_<command>)")
    g.add_argument("--log-level", default="INFO",
                   choices=("DEBUG", "INFO", "WARNING", "ERROR"),
                   help="logging verbosity")
    g.add_argument("--quiet", "-q", action="store_true",
                   help="only print the final summary")


_EPILOG_FIT = """\
examples
  # the headline case: 1-butanol, two torsions fitted simultaneously
  %(prog)s --smiles "CCCCO" --dihedrals "0,1,2,3;1,2,3,4" --out run_butanol

  # see the plan, the point-count guidelines and the alias check, compute nothing
  %(prog)s --smiles "CCSSCO" --dihedrals "0,1,2,3;1,2,3,4;2,3,4,5" --dry-run

  # resume an interrupted run: no reference calculation is ever repeated
  %(prog)s --smiles "CCCCO" --dihedrals "0,1,2,3;1,2,3,4" --out run_butanol --resume

  # the cheap configuration suggested by DESIGN 5.1 (not yet the default)
  %(prog)s --smiles "CCCCO" --dihedrals "0,1,2,3;1,2,3,4" --cv-tol 0.05

notes
  * d = the number of torsions in --dihedrals.  A full grid scan would cost
    (360/step)^d constrained optimizations; this samples that surface sparsely.
  * Two or more fitted torsions in the SAME ring are refused (DESIGN 11.3).
  * All reported and plotted energies are RELATIVE (DESIGN 3.3).
"""


def build_parser() -> argparse.ArgumentParser:
    """The full argument parser, built fresh (no module-level state)."""
    cls = argparse.RawDescriptionHelpFormatter
    parser = argparse.ArgumentParser(
        prog=PROG,
        formatter_class=cls,
        description=textwrap.dedent(
            """\
            Simultaneous n-dimensional torsion parameterization against an
            ML/QM reference surface, sampled sparsely instead of scanned.

            Fits d >= 1 torsions together on the full d-dimensional dihedral
            surface.  The physics stays the AMBER/GAFF additive torsion form:
            one Fourier series per atom-type quartet, no cross terms.

            All energies are RELATIVE: the fitted global constant is not
            exportable, so an absolute energy from this tool has no meaning
            (DESIGN 3.3).
            """
        ),
        epilog=textwrap.dedent(
            """\
            Credits: Rotational Profiler (Rusu et al.) for the analytic
            least-squares torsion fit; C. Hopkins, PhD thesis, University of
            Florida, Ch. 3 (Roitberg group) for the sparse n-dimensional
            sampling idea and its convergence guidelines; ParametrizANI v1
            (Arantes et al., JCIM 2025, doi:10.1021/acs.jcim.5c01957).

            Run `parametrizani2 info` to see what is installed and which
            stages are available.
            """
        ),
    )
    parser.add_argument("--version", action="version",
                        version=f"{PROG} {_version()}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    # ---------------------------------------------------------------- fit
    p_fit = sub.add_parser(
        "fit", formatter_class=cls,
        help="sample the surface, compute reference and MM energies, fit, export",
        description="Run the whole pipeline on a molecule.",
        epilog=_EPILOG_FIT,
    )
    _add_molecule_args(p_fit)
    _add_sampling_args(p_fit)
    _add_loop_args(p_fit)
    _add_convergence_args(p_fit)
    _add_fit_args(p_fit)
    _add_conformer_args(p_fit)
    _add_reference_args(p_fit)
    _add_mm_args(p_fit)
    _add_export_args(p_fit)
    _add_plot_args(p_fit)
    _add_common_args(p_fit)
    g = p_fit.add_argument_group("run control")
    g.add_argument("--dry-run", action="store_true",
                   help="resolve everything, print the plan, the guidelines and "
                        "the alias check, then stop. Works without "
                        "conformers/reference/mm")
    g.add_argument("--resume", action="store_true",
                   help="resume from the store in --out instead of refusing to "
                        "overwrite it")
    g.add_argument("--overwrite", action="store_true",
                   help="discard an existing store in --out")
    g.add_argument("--full-grid", action="store_true",
                   help="compute EVERY node of the --grid-step grid instead of "
                        "sampling it: the reference ground truth for your "
                        "molecule, built by this same pipeline. Sets --mode "
                        "grid-random, --max-points = --max-attempts = "
                        "(360/step)^d and --n-min above that, so neither an "
                        "in-loop fit nor the convergence test can stop it "
                        "early. Costs (360/step)^d x --n-starts reference "
                        "optimizations. run.json then holds the shipped fit "
                        "and default GAFF2 on the whole grid; `refit --store "
                        "OUT/store --term-search none --no-ridge-auto` gives "
                        "its floor")
    p_fit.set_defaults(func=cmd_fit)

    # -------------------------------------------------------------- refit
    p_re = sub.add_parser(
        "refit", formatter_class=cls,
        help="re-fit a stored results table with different settings (no chemistry)",
        description=textwrap.dedent(
            """\
            Re-fit points that have already been computed.  This is why
            store.py exists: a refit with different fitting settings repeats
            no reference calculation and costs nothing but linear algebra.
            """
        ),
        epilog=textwrap.dedent(
            """\
            examples
              %(prog)s --store run_butanol/store --out refit_symmetric \\
                       --phase-mode symmetric
              %(prog)s --ground-truth butanol --out refit_gt --cv-tol 0.05
              %(prog)s --store run_butanol/store --term-search none --no-plots
            """
        ),
    )
    src = p_re.add_mutually_exclusive_group(required=True)
    src.add_argument("--store", help="a store directory written by `fit`")
    src.add_argument("--npz", help="an NPZ written by PointStore.to_npz")
    src.add_argument("--ground-truth", metavar="NAME",
                     help="a benchmark grid (butane, butanol, ccssco): refit it "
                          "as if it had been sampled")
    p_re.add_argument("--root", default=None, metavar="DIR",
                      help="directory holding NAME_grid.npz for --ground-truth "
                           "(default: benchmarks/ground_truth/ of the checkout; "
                           "the unseen molecules are in its unseen/ subdirectory)")
    _add_zeroing_arg(p_re)
    p_re.add_argument("--dihedrals", type=parse_dihedrals, default=None,
                      help="override the stored dihedral indices (rarely needed)")
    p_re.add_argument("--mol2", default=None,
                      help="mol2 for the torsion inventory that --design-mode "
                           "shared needs; taken from the store metadata when "
                           "it is recorded there")
    p_re.add_argument("--baseline-frcmod", default=None,
                      help="parmchk2 frcmod to update on export; from the store "
                           "metadata when recorded")
    _add_fit_args(p_re)
    _add_export_args(p_re)
    _add_plot_args(p_re)
    _add_common_args(p_re)
    p_re.set_defaults(func=cmd_refit)

    # --------------------------------------------------------- ground-truth
    p_gt = sub.add_parser(
        "ground-truth", formatter_class=cls,
        help="list, inspect or regenerate the benchmark grids",
        description=textwrap.dedent(
            """\
            The full reference grids a sparse fit is scored against:
            butane (d=1, 10 deg, 36 nodes), butanol (d=2, 15 deg, 576) and
            ccssco (d=3, 20 deg, 5,832 -- the thesis's 18x18x18).
            """
        ),
        epilog=textwrap.dedent(
            """\
            examples
              %(prog)s --list
              %(prog)s --info butanol
              %(prog)s --generate butanol --workers 8     # hours of chemistry

            a grid for YOUR molecule is not built here: --generate knows only
            the three development grids. Use
              parametrizani2 fit --smiles ... --dihedrals ... --full-grid \\
                  --grid-step 24 --out mygrid
            whose run.json holds the shipped fit and default GAFF2 on every
            node, and
              parametrizani2 refit --store mygrid/store --term-search none \\
                  --no-ridge-auto --out myfloor
            for its floor (docs/quickstart.md section 9).
            """
        ),
    )
    act = p_gt.add_mutually_exclusive_group(required=True)
    act.add_argument("--list", action="store_true", help="grids present on disk")
    act.add_argument("--info", metavar="NAME",
                     help="summary of one grid: nodes, usable points, energy "
                          "spans, the default-GAFF2 RMSE a fit has to beat")
    act.add_argument("--generate", metavar="NAME",
                     help="(re)generate one of the three development grids "
                          "(butane, butanol, ccssco). This runs the full "
                          "constrained scan and is expensive. For a new "
                          "molecule use `fit --full-grid`")
    p_gt.add_argument("--root", default=None,
                      help="directory holding the *_grid.npz files. Pointing "
                           "it at a checkout's benchmarks/ground_truth also "
                           "lets a non-editable install find the loader")
    p_gt.add_argument("--workers", type=int, default=8,
                      help="worker processes for --generate")
    p_gt.add_argument("--limit", type=int, default=None,
                      help="compute only the first N nodes (smoke test)")
    p_gt.add_argument("--gt-dry-run", dest="gt_dry_run", action="store_true",
                      help="pass --dry-run through to the generator")
    _add_common_args(p_gt)
    p_gt.set_defaults(func=cmd_ground_truth)

    # --------------------------------------------------------------- plot
    p_pl = sub.add_parser(
        "plot", formatter_class=cls,
        help="build figures from a store, a ground-truth grid or a convergence JSON",
        description=textwrap.dedent(
            """\
            Every figure is built from data already on disk, so this command
            runs no chemistry.  Energies are relative throughout (DESIGN 3.3).
            """
        ),
        epilog=textwrap.dedent(
            """\
            figures
              surfaces    reference / MM / fit / residual heatmaps (or profiles at d=1)
              sampled     the sampled points on the surface, and the surface they recover
              slices      2-D slices through a d >= 3 surface
              surface3d   a 3-D relief of the reference surface
              params      the fitted series per atom-type quartet, PK/phase and curve
              convergence RMSE vs N, mean +- SD over repeats, with the full-grid
                          and default-GAFF2 markers

            examples
              %(prog)s --ground-truth butanol --out figs
              %(prog)s --store run_butanol/store --mol2 run_butanol/prep/SYS.mol2
              %(prog)s --convergence study.json --which convergence --out figs
            """
        ),
    )
    p_pl.add_argument("--store", default=None, help="a store directory")
    p_pl.add_argument("--ground-truth", metavar="NAME", default=None,
                      help="a benchmark grid to draw the full surface from")
    p_pl.add_argument("--convergence", metavar="JSON", default=None,
                      help="a convergence study JSON "
                           "(benchmarks/preliminary_convergence.py --json)")
    p_pl.add_argument("--root", default=None, help="ground-truth directory")
    _add_zeroing_arg(p_pl)
    p_pl.add_argument("--mol2", default=None,
                      help="mol2 for the torsion inventory, so the fit used for "
                           "the figures can run in shared design mode")
    p_pl.add_argument("--which", type=_str_list, default=("all",),
                      metavar="surfaces,sampled,...",
                      help="which figures to build (default: all that the input "
                           "supports)")
    p_pl.add_argument("--slice-dim", type=int, default=2,
                      help="dihedral held fixed by the slices figure")
    p_pl.add_argument("--n-slices", type=int, default=5,
                      help="number of slices")
    _add_fit_args(p_pl)
    _add_plot_args(p_pl)
    _add_common_args(p_pl)
    p_pl.set_defaults(func=cmd_plot)

    # --------------------------------------------------------------- info
    p_in = sub.add_parser(
        "info", formatter_class=cls,
        help="what is installed, which stages are available, the resolved defaults",
        description="Print the environment, the optional stages and every default.",
    )
    p_in.add_argument("--json", action="store_true", help="machine-readable output")
    p_in.add_argument("--defaults", action="store_true",
                      help="also dump every scientific default and its source")
    p_in.set_defaults(func=cmd_info)

    return parser


# ==========================================================================
# shared plumbing
# ==========================================================================


def _setup_logging(args: argparse.Namespace) -> None:
    level = getattr(logging, getattr(args, "log_level", "INFO"))
    if getattr(args, "quiet", False):
        level = logging.WARNING
    logging.basicConfig(
        level=level, format="%(levelname)s %(name)s: %(message)s", stream=sys.stderr,
    )
    for handler in logging.getLogger().handlers:
        if not any(isinstance(f, _CliHintFilter) for f in handler.filters):
            handler.addFilter(_CliHintFilter())


class _CliHintFilter(logging.Filter):
    """Add the command-line spelling to log lines that give only the Python one.

    ``fitting.fit`` logs *"... Set ridge_auto=False to disable"*, which a CLI
    user cannot act on.  The fitter's text is left alone (``fitting.py`` is
    not the CLI's to change); the line is completed on its way out.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            text = record.getMessage()
        except Exception:  # noqa: BLE001 - never break logging
            return True
        hinted = _cli_message(text)
        if hinted != text:
            record.msg, record.args = hinted, ()
        return True


def _out_dir(args: argparse.Namespace, default_name: str) -> str:
    path = getattr(args, "out", None) or os.path.join(os.getcwd(), default_name)
    os.makedirs(path, exist_ok=True)
    return os.path.abspath(path)


def _fit_settings(args: argparse.Namespace):
    """Build :class:`FitSettings` from the parsed flags, nothing implicit."""
    from .types import FitSettings
    from .basis import basis_periodicities

    periodicities = args.periodicities or basis_periodicities(args.basis)
    return FitSettings(
        basis=args.basis,
        periodicities=tuple(int(n) for n in periodicities),
        phase_mode=args.phase_mode,
        design_mode=args.design_mode,
        angle_source=args.angle_source,
        weight_mode=args.weight_mode,
        kT=args.kT,
        energy_cap=args.energy_cap,
        global_constant=args.global_constant,
        model_selection=args.model_selection,
        n_folds=args.n_folds,
        random_state=args.fit_seed,
        dedup_tol_deg=args.dedup_tol_deg,
        rcond=args.rcond,
        cond_warn=args.cond_warn,
        on_rank_deficient=args.on_rank_deficient,
        term_search=args.term_search,
        cv_tol=args.cv_tol,
        holdout_frac=args.holdout_frac,
        dedup_mode=args.dedup_mode,
        export_pk_tol=args.export_pk_tol,
        idivf=args.idivf,
        **_ridge_settings(args),
    )


def _sampling_settings(args: argparse.Namespace, periodicities):
    from .sampling import SamplingSettings

    return SamplingSettings(
        mode=args.mode,
        grid_step_deg=args.grid_step,
        seed=args.seed,
        batch_size=args.batch_size,
        dedup_tol_deg=args.dedup_tol_deg,
        basis_periodicities=tuple(int(n) for n in periodicities),
        on_alias=args.on_alias,
    )


def _loop_settings(args: argparse.Namespace):
    from .driver import ActiveLoopSettings

    return ActiveLoopSettings(
        batch_size=args.batch_size,
        n_workers=args.workers,
        mp_context=args.mp_context,
        n_min_factor=args.n_min_factor,
        n_min=args.n_min,
        max_points=args.max_points,
        max_attempts=args.max_attempts,
        max_consecutive_failures=args.max_consecutive_failures,
        refit_every=args.refit_every,
        use_warm_start_hint=args.use_warm_start_hint,
        nmax=args.nmax,
    )


def _convergence_settings(args: argparse.Namespace, periodicities):
    from .driver import ConvergenceSettings

    return ConvergenceSettings(
        tol_kcal=args.conv_tol,
        window=args.conv_window,
        grid_step_deg=args.conv_grid_step,
        basis_periodicities=tuple(int(n) for n in periodicities),
        cv_tol_kcal=args.conv_cv_tol,
        require_cv=args.require_cv,
        on_alias=args.on_alias,
        seed=args.seed,
        corr_statistic=args.corr_statistic,
        reset_window_on_term_switch=args.reset_window_on_term_switch,
    )


def _resolved_settings(args: argparse.Namespace, **extra: Any) -> Dict[str, Any]:
    """Everything that decided this run, for ``<out>/settings.json``."""
    payload: Dict[str, Any] = {
        "command": getattr(args, "command", None),
        "argv": list(sys.argv),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "cwd": os.getcwd(),
        "environment": _env_report(),
        "flags": {k: _jsonable(v) for k, v in vars(args).items() if k != "func"},
    }
    payload.update({k: _jsonable(v) for k, v in extra.items()})
    return payload


def _molecule_source(args: argparse.Namespace) -> Tuple[str, str]:
    for attr in ("smiles", "sdf", "mol2", "pdb"):
        value = getattr(args, attr, None)
        if value:
            return attr, value
    raise SystemExit(f"{PROG}: no molecule given")  # pragma: no cover


#: Median points at which this project's own runs first beat default GAFF2,
#: by ``d``, in the shipped design (type-level ``shared``, sobol): the
#: ``consistent|shared|sobol`` cells' first-passage medians of
#: ``reports/data/remeasure_crossing_*.json``, re-measured on the current
#: grids (``reports/SUMMARY.md`` section 2).  Printed beside the thesis
#: guidelines because those guidelines are higher than what was measured
#: here (audit H-5).  Until 2026-12-10 this was {1: 12.0, 2: 14.5, 3: 21.0},
#: the ``nominal`` cells of the superseded ``linearity_*.json``.
MEASURED_CROSSING_MEDIAN = {1: 15.0, 2: 15.0, 3: 19.0}

#: The tokens ``plot --which`` accepts, i.e. the names ``wanted()`` tests.
FIGURE_NAMES = (
    "all", "convergence", "params", "sampled", "slices", "surface3d",
    "surfaces",
)

#: Names a reader could reasonably type for a figure, mapped to its token.
#: ``parameters`` is here because ``docs/quickstart.md`` printed it in the
#: figure table (audit H-11) while the token is ``params`` and the *output
#: file* is ``parameters.png`` -- which is exactly how the doc went wrong.
FIGURE_ALIASES = {
    "parameters": "params",
    "parameter": "params",
    "surface": "surfaces",
    "3d": "surface3d",
}


def _validated_figure_names(which) -> set:
    """``--which`` tokens, validated and de-aliased.

    Audit H-11: ``--which`` had no ``choices`` and no unknown-figure error,
    so ``--which parameters`` (the spelling the docs printed) exited 1 with
    "nothing to plot ... add --ground-truth" -- advice to add a flag that
    *was* supplied. An unknown token is now named as such.
    """
    want = set()
    unknown = []
    for raw in which:
        name = str(raw).strip().lower()
        name = FIGURE_ALIASES.get(name, name)
        if name not in FIGURE_NAMES:
            unknown.append(str(raw))
        else:
            want.add(name)
    if unknown:
        raise SystemExit(
            f"{PROG}: unknown figure name(s) {', '.join(sorted(unknown))} for "
            f"--which; choose from {', '.join(FIGURE_NAMES)}"
        )
    return want


#: Fallback for ``--reference``'s help when ``reference`` cannot be imported.
#: `test_cli_backend_help.py` pins it against ``SUPPORTED_BACKENDS``.
_BACKENDS_FALLBACK = (
    "aimnet2, ani1ccx, ani1x, ani2dr, ani2x, ani2xr, ani2xr_snn, ani_mbis, "
    "b97_3c, gfn2xtb, mace, torchani, wb97m_d3, xtb"
)


def _supported_backends_text() -> str:
    """The real backend list, for ``--help``.

    Audit H-12: the three places that named backends disagreed -- the help
    listed 8, ``docs/methods.md`` listed 4 that the help did not have, and
    the runtime error revealed 14 including two in neither. Generating the
    help from ``reference.SUPPORTED_BACKENDS`` removes one of the three
    sources rather than re-synchronising it by hand.
    """
    try:
        from .reference import SUPPORTED_BACKENDS

        return ", ".join(sorted(SUPPORTED_BACKENDS))
    except Exception:  # pragma: no cover - optional dependency
        return _BACKENDS_FALLBACK


def _early_backend_check(args) -> None:
    """Reject an unknown ``--reference`` **before** any chemistry runs.

    Audit H-6a / H-12: ``--reference`` is a free string with no argparse
    ``choices``, so ``--reference totally_bogus_backend`` passed
    ``--dry-run`` with "stage reference ok" and failed the real run only
    *after* antechamber, parmchk2 and tleap -- against a documented promise
    that "a configuration error costs a second rather than an hour"
    (``docs/quickstart.md``, ``docs/installation.md``).

    ``reference.normalize_backend`` is the authority and already raises with
    the supported list; this just calls it first. It stays quiet if
    ``reference`` cannot be imported, because a missing optional dependency
    is a different error with its own message.
    """
    name = getattr(args, "reference", None)
    if not name:
        return
    try:
        from . import reference as _reference
    except Exception:  # pragma: no cover - optional dependency
        return
    try:
        _reference.normalize_backend(name)
    except ValueError as exc:
        raise SystemExit(f"{PROG}: {exc}") from exc


def _early_ring_refusal(args, d: int) -> None:
    """Refuse a ring pair **before** antechamber, parmchk2 and tleap run.

    Audit finding G-6: ``docs/limitations.md`` says the ring refusal is
    enforced by "the CLI, the Python API and the notebook", and it was
    enforced by none of them -- ``_check_ring_refusal`` reads
    ``DihedralSpec.in_ring``, which nothing derived. That is now fixed in
    ``topology.resolve_dihedral_specs``, but the check there runs *after*
    molecule preparation, so a user still paid minutes of ``sqm`` time to be
    told no, and ``--dry-run`` never said anything at all.

    This fires first, straight off the input structure. It is best-effort by
    design: it needs RDKit and a structure RDKit can read, and when either is
    missing it stays silent and leaves the authoritative check downstream.
    """
    quartets = [tuple(int(i) for i in q) for q in getattr(args, "dihedrals", ())]
    if len(quartets) < 2:
        return
    mol = None
    try:
        from rdkit import Chem

        smiles = getattr(args, "smiles", None)
        if smiles:
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                mol = Chem.AddHs(mol)
        else:
            for attr, reader in (
                ("sdf", Chem.MolFromMolFile),
                ("mol2", Chem.MolFromMol2File),
                ("pdb", Chem.MolFromPDBFile),
            ):
                path = getattr(args, attr, None)
                if path:
                    mol = reader(path, removeHs=False)
                    break
    except Exception:  # noqa: BLE001 - best effort only
        return
    if mol is None:
        return
    n = mol.GetNumAtoms()
    in_ring = []
    for q in quartets:
        if len(q) != 4 or any(not 0 <= i < n for i in q):
            return  # indices do not match this reading; let the real check speak
        bond = mol.GetBondBetweenAtoms(int(q[1]), int(q[2]))
        in_ring.append(bool(bond is not None and bond.IsInRing()))
    if sum(in_ring) >= 2:
        names = ", ".join(
            "-".join(str(i) for i in q)
            for q, flag in zip(quartets, in_ring) if flag
        )
        raise SystemExit(
            f"{PROG}: refusing to fit {sum(in_ring)} torsions that lie in a "
            f"ring ({names}).\n"
            "  Two fitted torsions in one ring do not span a 2-D surface: "
            "unrestrained, the pair occupies 5-17% of the torus in isolated "
            "clusters, and under forcing the reachable set spans 54-70 "
            "kcal/mol (DESIGN 11.3).\n"
            "  ONE endocyclic torsion per ring is supported, and needs warm "
            "start, a reachability pre-scan and --energy-cap.\n"
            "  (Refused from the input structure, before any chemistry ran.)"
        )
    del d


def _check_ring_refusal(specs) -> None:
    """DESIGN 11.3: two fitted torsions in one ring are refused.

    Reads ``DihedralSpec.in_ring``, which
    ``topology.resolve_dihedral_specs`` now derives from the bond graph; see
    :func:`_early_ring_refusal` for the pre-chemistry version and audit
    finding G-6 for why both exist.
    """
    ring = [s for s in specs if getattr(s, "in_ring", False)]
    if len(ring) < 2:
        return
    names = [f"{'-'.join(str(i) for i in s.indices)}" for s in ring]
    raise SystemExit(
        f"{PROG}: refusing to fit {len(ring)} torsions that lie in a ring "
        f"({', '.join(names)}).\n"
        "  Two fitted torsions in one ring do not span a 2-D surface: "
        "unrestrained, the pair occupies 5-17% of the torus in isolated "
        "clusters, and under forcing the reachable set spans 54-70 kcal/mol "
        "(DESIGN 11.3).\n"
        "  ONE endocyclic torsion per ring is supported, and needs warm start, "
        "a reachability pre-scan and --energy-cap."
    )


def _print(args: argparse.Namespace, *parts: Any) -> None:
    if not getattr(args, "quiet", False):
        print(*parts)


# ==========================================================================
# the chemistry stages
# ==========================================================================


def _stage_status() -> Dict[str, Dict[str, Any]]:
    return _env_report()["stages"]


def _missing_stage_message(status: Dict[str, Dict[str, Any]]) -> str:
    lines = [
        f"{PROG}: `fit` needs the three chemistry stages, and "
        "the following are not usable yet:",
    ]
    for name, info in status.items():
        if info.get("factory"):
            continue
        lines.append(
            f"  parametrizani2.{name}  --  {STAGE_MODULES[name]['what']}\n"
            f"      {info.get('reason') or 'not importable'}\n"
            f"      looked for: {', '.join(STAGE_MODULES[name]['factories'])}"
        )
    lines += [
        "",
        "These modules are Phase 2.1 / 2.2 work and are written by other "
        "agents; nothing else in the CLI depends on them.",
        "What still works right now:",
        f"  {PROG} fit ... --dry-run     resolve and print the whole plan",
        f"  {PROG} refit --ground-truth butanol",
        f"  {PROG} plot  --ground-truth butanol",
        f"  {PROG} ground-truth --list",
        f"  {PROG} info",
    ]
    return "\n".join(lines)


class _StageFactory:
    """Picklable ``PointComputer`` factory: a context dict and nothing else.

    **Module level on purpose.** A class defined inside a function cannot be
    pickled (``Can't get local object``), and this object is shipped to every
    worker process by :func:`parametrizani2.driver.compute_points`, so any
    ``--workers > 1`` run died at the first batch while ``--workers 1`` -- the
    default -- worked, because the single-process path never pickles it.

    The stage factories are resolved **inside the worker**, in ``__call__``,
    rather than captured: a module-level function from a lazily imported
    module is picklable by reference, but resolving by name keeps the "first
    callable from :data:`STAGE_MODULES`" contract in one place and keeps the
    payload to the plain context.
    """

    def __init__(self, context: Dict[str, Any]) -> None:
        self.context = context

    def __call__(self) -> Any:
        from .driver import PointComputer

        chosen = {}
        for name in STAGE_MODULES:
            module, reason = _load_optional(name)
            factory = (
                None if module is None
                else _resolve_factory(module, STAGE_MODULES[name]["factories"])[0]
            )
            if factory is None:
                raise SystemExit(
                    f"{PROG}: stage parametrizani2.{name} is not usable in this "
                    f"worker process ({reason or 'no factory found'}); looked "
                    f"for {list(STAGE_MODULES[name]['factories'])}"
                )
            chosen[name] = factory
        geometry = _call_with_supported(chosen["conformers"], **self.context)
        reference = _call_with_supported(chosen["reference"], **self.context)
        # under mm_starts="all_available" E_GAFF2 is computed here, from the
        # same starts as E_MM (_MMWithGaff2Twin); with "single" the engine
        # is returned untouched
        mm = _with_gaff2_twin(_call_with_supported(chosen["mm"], **self.context))
        return PointComputer(
            geometry, reference, mm, strategy=self.context.get("strategy")
        )


def _build_computer_factory(args: argparse.Namespace, ctx: Dict[str, Any]):
    """Assemble a picklable ``PointComputer`` factory from the three stages.

    The three modules are owned by other agents, so the factory name and
    signature are discovered rather than assumed: the first callable from
    :data:`STAGE_MODULES` is used, and it is handed only the keyword
    arguments it declares.  A stage that cannot be built stops the run with a
    message naming what was looked for.
    """
    status = _stage_status()
    if any(not info.get("factory") for info in status.values()):
        raise SystemExit(_missing_stage_message(status))
    return _StageFactory(ctx)


# ==========================================================================
# command: fit
# ==========================================================================


def _apply_full_grid(args: argparse.Namespace) -> int:
    """Turn ``fit`` into a full-grid ground-truth build; returns the node count.

    **Audit item 10.**  This is the recipe ``benchmarks/unseen/export_grid.py``
    documents for the two unseen molecules -- ``--mode grid-random`` (draws
    without replacement), a point cap equal to the node count, and an
    ``n_min`` above it so no in-loop fit, and therefore no convergence test,
    can stop the loop early -- as one flag, so that a user does not have to
    know it.  It changes **which points** are computed and nothing about how
    any point is computed: the chemistry is ``fit``'s own.

    The four loop/sampling flags it sets are refused if given explicitly with
    a different value, rather than silently overridden.
    """
    _, ss, ls, _ = _defaults()
    step = float(args.grid_step)
    per_dim = int(round(360.0 / step))
    if abs(per_dim * step - 360.0) > 1e-6:
        raise SystemExit(
            f"{PROG}: --full-grid needs a --grid-step that divides 360 "
            f"(got {step:g})")
    n_nodes = per_dim ** len(args.dihedrals)
    clashes = []
    if args.mode not in (ss.mode, "grid-random"):
        clashes.append(f"--mode {args.mode}")
    if args.n_min is not None:
        clashes.append(f"--n-min {args.n_min}")
    if args.max_points != ls.max_points and args.max_points != n_nodes:
        clashes.append(f"--max-points {args.max_points}")
    if args.max_attempts != ls.max_attempts and args.max_attempts != n_nodes:
        clashes.append(f"--max-attempts {args.max_attempts}")
    if clashes:
        raise SystemExit(
            f"{PROG}: --full-grid sets --mode grid-random, --max-points "
            f"{n_nodes}, --max-attempts {n_nodes} and --n-min {n_nodes + 1} "
            "itself; drop " + ", ".join(clashes))
    args.mode = "grid-random"
    args.max_points = n_nodes
    args.max_attempts = n_nodes
    args.n_min = n_nodes + 1
    return n_nodes


def cmd_fit(args: argparse.Namespace) -> int:
    from . import topology as topo
    from .sampling import Sampler, alias_report
    from .store import PointStore
    from .driver import ActiveLoop, make_fitter
    from .types import DihedralSpec

    out = _out_dir(args, "pani2_fit")
    full_grid_nodes = _apply_full_grid(args) if getattr(
        args, "full_grid", False) else None
    fs = _fit_settings(args)
    ss = _sampling_settings(args, fs.periodicities)
    ls = _loop_settings(args)
    cs = _convergence_settings(args, fs.periodicities)
    kind, source = _molecule_source(args)
    d = len(args.dihedrals)

    _print(args, f"{PROG} {_version()}  --  fit, d = {d}")
    _print(args, f"  molecule   {kind} = {source}")
    _print(args, "  torsions   " + "; ".join(
        ",".join(str(i) for i in q) for q in args.dihedrals))
    _print(args, f"  output     {out}")
    if full_grid_nodes is not None:
        _print(args, f"  full grid  every one of the {full_grid_nodes} nodes "
                     f"({full_grid_nodes} x {args.n_starts} start(s) = "
                     f"{full_grid_nodes * args.n_starts} reference "
                     "optimizations); no early stop")

    # --- the alias check: which periodicities this grid can identify at all
    report = alias_report(ss.grid_step_deg, fs.periodicities)
    _print(args, f"  grid       {ss.grid_step_deg:g} deg, "
                 f"{int(round(360.0 / ss.grid_step_deg)) ** d} full-grid nodes "
                 f"({'alias-free' if report.clean else 'ALIASED'})")
    if not report.clean:
        _print(args, "  " + report.message())

    nmax = len(fs.periodicities)
    guide = {f"{k}*d*nmax": k * d * nmax for k in (2, 4, 6)}
    # Audit H-5: this line used to label these "hard minimum / beats GAFF /
    # reliable", which the project's own results contradict and which the
    # engine in the same run ignores -- it prints `n_min (first fit)` from
    # `n_min_factor * n_free_params`, well above the "hard minimum" it just
    # printed. The thesis guidelines are reported as what they are.
    _print(args, "  guidelines " + ", ".join(
        f"{k} = {v}" for k, v in guide.items())
        + "   (thesis rules of thumb, not measured here)")
    crossed = MEASURED_CROSSING_MEDIAN.get(d)
    if crossed is not None:
        _print(args, f"  measured   beat default GAFF2 at a median of "
                     f"{crossed:g} points at d={d} "
                     f"(shipped design, first passage; "
                     f"reports/SUMMARY.md section 2)")

    _early_backend_check(args)
    _early_ring_refusal(args, d)

    settings_payload = _resolved_settings(
        args,
        d=d,
        dihedrals=[list(q) for q in args.dihedrals],
        fit_settings=asdict(fs),
        sampling_settings=asdict(ss),
        loop_settings=asdict(ls),
        convergence_settings=asdict(cs),
        alias_report={"clean": report.clean, "message": report.message()},
        guidelines=guide,
        stages=_stage_status(),
        full_grid=(None if full_grid_nodes is None
                   else {"n_nodes": full_grid_nodes,
                         "set": {"mode": args.mode, "n_min": args.n_min,
                                 "max_points": args.max_points,
                                 "max_attempts": args.max_attempts}}),
    )
    _write_json(os.path.join(out, "settings.json"), settings_payload)
    _print(args, f"  settings   {os.path.join(out, 'settings.json')}")

    if args.dry_run:
        _print(args, "")
        _print(args, "dry run: nothing was computed.")
        if full_grid_nodes is not None:
            _print(args, f"  --full-grid: mode {args.mode}, max_points "
                         f"{args.max_points}, max_attempts {args.max_attempts}, "
                         f"n_min {args.n_min}")
        status = _stage_status()
        for name, info in status.items():
            mark = "ok  " if info.get("factory") else "MISSING"
            _print(args, f"  stage {name:<11s} {mark} "
                         f"{info.get('factory') or info.get('reason', '')}")
        _print(args, f"  store would be   {os.path.join(out, 'store')}")
        _print(args, f"  frcmod would be  {os.path.join(out, 'fitted.frcmod')}")
        return 0

    # --- molecule preparation (antechamber / parmchk2 / tleap)
    prep_dir = os.path.join(out, "prep")
    _print(args, "  preparing the molecule (antechamber, parmchk2, tleap) ...")
    prep = topo.prepare_molecule(
        source, prep_dir,
        force_field=args.force_field,
        charge_method=args.charge_method,
        charges_file=args.charges_file,
        net_charge=args.net_charge,
        residue_name=args.residue_name,
    )

    raw_specs = [
        DihedralSpec(indices=q,
                     name=(args.labels[i] if args.labels and i < len(args.labels)
                           else ""))
        for i, q in enumerate(args.dihedrals)
    ]
    specs = topo.resolve_dihedral_specs(prep.topology, raw_specs)
    _check_ring_refusal(specs)
    inventory = topo.build_torsion_inventory(prep.topology, specs, idivf=fs.idivf)
    quartet_keys = [s.quartet_key for s in specs]
    labels = list(args.labels) if args.labels else [
        "-".join(s.atom_types) if s.atom_types else s.quartet_key for s in specs
    ]
    _print(args, "  parameter sets " + ", ".join(dict.fromkeys(quartet_keys)))
    _print(args, f"  torsion instances {inventory.n_instances} "
                 f"(the shared design matrix sums over all of them)")

    # --- store (resume-aware)
    store_root = os.path.join(out, "store")
    meta = {
        "molecule": {"kind": kind, "source": source, "smiles": args.smiles},
        "d": d,
        "dihedrals": [list(q) for q in args.dihedrals],
        "dihedral_labels": labels,
        "quartet_keys": quartet_keys,
        "atom_types": {s.quartet_key: list(s.atom_types or ()) for s in specs},
        "instances": [list(i.indices) for i in inventory.instances],
        "instance_quartets": [i.quartet_key for i in inventory.instances],
        "mol2": prep.mol2,
        "baseline_frcmod": prep.frcmod,
        "prmtop": prep.prmtop,
        "settings": _jsonable({"fit": asdict(fs), "sampling": asdict(ss),
                               "loop": asdict(ls), "convergence": asdict(cs)}),
    }
    if args.overwrite:
        store = PointStore.create(store_root, meta=meta,
                                  natoms=prep.topology.n_atoms, overwrite=True)
    elif args.resume or not os.path.exists(os.path.join(store_root, "meta.json")):
        store = PointStore.open_or_create(store_root, meta=meta,
                                          natoms=prep.topology.n_atoms)
    else:
        raise SystemExit(
            f"{PROG}: a store already exists at {store_root}.\n"
            "  --resume continues it (no reference calculation is repeated), "
            "--overwrite discards it."
        )

    # --- the three chemistry stages
    ctx = {
        "prep": prep, "mol2": prep.mol2, "frcmod": prep.frcmod,
        "prmtop": prep.prmtop, "inpcrd": prep.inpcrd, "pdb": prep.pdb,
        "topology": prep.topology, "specs": specs, "dihedrals": specs,
        "inventory": inventory, "d": d, "work_dir": prep_dir,
        "n_starts": args.n_starts, "strategy": args.conformer_strategy,
        "warm_step_deg": args.warm_step,
        "model": args.reference, "device": args.device,
        "fmax": args.fmax, "steps": args.opt_steps,
        "force_constant": args.mm_force_constant, "tolerance": args.mm_tolerance,
        "mm_mode": args.mm_mode,
        "position_constraints": args.position_constraints,
        "zero_scope": args.zero_scope,
        "settings": fs,
    }
    factory = _build_computer_factory(args, ctx)

    fitter = make_fitter(d, quartet_keys=quartet_keys, settings=fs,
                         prefer="production")
    loop = ActiveLoop(
        d,
        fitter=fitter,
        computer_factory=factory,
        computer=None if ls.n_workers > 1 else factory(),
        sampler=Sampler(d, ss),
        store=store,
        settings=ls,
        convergence=cs,
    )
    _print(args, f"  n_min {loop.n_min}, max_points {loop.max_points}, "
                 f"workers {ls.n_workers}")
    _print(args, "  running the active loop ...")
    try:
        result = loop.run()
    finally:
        loop.close()

    _print(args, "")
    _print(args, result.report())
    outcome = _loop_outcome(result)
    if outcome["full_grid_computed"]:
        # right under "converged : False", so it cannot be read as a failure
        _print(args, f"  outcome            : {outcome['message']}")

    # --- the default-GAFF2 baseline at every usable point (audit item 10)
    points = store.ok_points()
    _print(args, "")
    _print(args, f"  default-GAFF2 baseline at {len(points)} usable point(s) "
                 "(MM only: the run's E_MM minimizer with GAFF2 left intact) ...")
    gaff2 = _compute_gaff2_baseline(points, ctx,
                                    existing=store.meta.get(GAFF2_META_KEY))
    store.update_meta({GAFF2_META_KEY: gaff2})
    if gaff2.get("unavailable"):
        _print(args, f"    not computed: {gaff2['unavailable']}")
    else:
        _print(args, f"    {len(gaff2['by_point_id'])} evaluated, "
                     f"{len(gaff2['failed'])} failed"
                     + (f", {gaff2['wall_time_s']:.1f} s"
                        if "wall_time_s" in gaff2 else ""))

    return _finish(
        args, out, fs, specs, inventory, points,
        loop_result=result, prep=prep, labels=labels,
        settings_payload=settings_payload, gaff2=gaff2,
    )


# ==========================================================================
# command: refit
# ==========================================================================


def cmd_refit(args: argparse.Namespace) -> int:
    from . import topology as topo
    from .types import DihedralSpec

    out = _out_dir(args, "pani2_refit")
    fs = _fit_settings(args)
    points, meta, origin, source = _load_points(
        args, need_geometries=(fs.design_mode == "shared")
    )
    _print(args, f"{PROG} {_version()}  --  refit from {origin}")
    _print(args, f"  {len(points)} stored point(s), "
                 f"{sum(1 for p in points if p.ok)} usable")
    _print(args, "  no chemistry is repeated: this is linear algebra only")
    if source is not None:
        for line in source.lines():
            _print(args, line)

    dihedrals = args.dihedrals or [tuple(q) for q in meta.get("dihedrals", [])]
    if not dihedrals:
        raise SystemExit(
            f"{PROG}: {origin} records no dihedral indices; pass --dihedrals"
        )
    d = len(dihedrals)
    labels = list(meta.get("dihedral_labels") or [])
    specs, inventory, fit_instances, mol2 = _design_inputs(
        args, fs, meta, dihedrals, labels, source)
    if not labels:
        labels = ["-".join(s.atom_types) if s.atom_types else s.quartet_key
                  for s in specs]

    design = source.describe() if source is not None else None
    settings_payload = _resolved_settings(
        args, d=d, origin=origin, dihedrals=[list(q) for q in dihedrals],
        fit_settings=asdict(fs), source_meta=_jsonable(meta),
        ground_truth_design=design,
    )
    _write_json(os.path.join(out, "settings.json"), settings_payload)

    return _finish(
        args, out, fs, specs, inventory, points,
        loop_result=None,
        prep=None,
        labels=labels,
        settings_payload=settings_payload,
        baseline_frcmod=args.baseline_frcmod or meta.get("baseline_frcmod"),
        mol2=mol2,
        fit_instances=fit_instances,
        gaff2=meta.get(GAFF2_META_KEY),
        design=design,
    )


def _design_inputs(args, fs, meta, dihedrals, labels, source=None):
    """``(specs, inventory, fit_instances, mol2)`` for a refit or a figure's fit.

    A ground-truth grid on its type-level design (``source.is_floor_design``)
    uses the specs and instance list ``consistent_design`` built -- the
    published floor's -- and nothing else: the list is already the set
    ``mm.py`` zeroes, so there is nothing to rebuild or reduce.  Every other
    source (a store, an NPZ, a grid on its index level) resolves them from its
    stored metadata or ``--mol2``, exactly as before.
    """
    from . import topology as topo
    from .types import DihedralSpec

    if source is not None and source.is_floor_design:
        if getattr(args, "mol2", None) or getattr(args, "dihedrals", None):
            _print(args, "  --mol2/--dihedrals are not used by the type-level "
                         "design (its specs and instance list come from the "
                         "grid and its topology); --zeroing index uses them")
        instances = list(source.instances)
        return (list(source.specs),
                _InventoryView(instances, consistent_set=True),
                instances, getattr(args, "mol2", None))

    # the instance list the stored angles_instances were keyed by: this is
    # what the fit needs for shared design mode
    meta_specs, meta_instances = _specs_and_instances_from_meta(
        meta, dihedrals, labels, fs.idivf)
    if meta_instances:
        _print(args, f"  stored instance list: {len(meta_instances)} torsions")

    mol2 = getattr(args, "mol2", None) or meta.get("mol2")
    if mol2 and os.path.exists(mol2):
        mol2_top = topo.read_mol2(mol2)
        specs = topo.resolve_dihedral_specs(
            mol2_top,
            [DihedralSpec(indices=tuple(q),
                          name=labels[i] if i < len(labels) else "")
             for i, q in enumerate(dihedrals)],
        )
        inventory = topo.build_torsion_inventory(mol2_top, specs, idivf=fs.idivf)
        _print(args, f"  torsion inventory from {mol2}: "
                     f"{inventory.n_instances} instances")
    else:
        specs = meta_specs
        inventory = _InventoryView(meta_instances) if meta_instances else None
        if inventory is None and fs.design_mode == "shared":
            _print(args, "  no mol2 and no stored instance list: shared design "
                         "mode needs the torsion instances, so the refit will "
                         "fall back to nominal. Pass --mol2 to avoid that")
    return specs, inventory, meta_instances, mol2


class _InventoryView:
    """The slice of ``TorsionInventory`` the fit and the export need.

    A refit from a stored table (or from a benchmark grid) has the instance
    list in its metadata but no mol2 to rebuild the real inventory from.  This
    carries the instances in the **stored order**, which is what
    ``SamplePoint.angles_instances`` is keyed by, so ``shared`` design mode
    works without re-running antechamber.

    ``consistent_set=True`` says the list already **is** every proper torsion
    on a driven central type bond -- built by
    ``benchmarks.ground_truth.consistent`` for a grid's type-level design --
    so :func:`_final_fit` fits it as it stands instead of trying (and, with no
    topology here, failing) to reduce it.
    """

    def __init__(self, instances, consistent_set: bool = False) -> None:
        self.instances = list(instances)
        self.consistent_set = bool(consistent_set)

    @property
    def n_instances(self) -> int:
        return len(self.instances)

    def instances_for(self, quartet_key: str):
        return [i for i in self.instances if i.quartet_key == quartet_key]


def _specs_and_instances_from_meta(meta, dihedrals, labels, idivf: int):
    """Rebuild specs and the instance list from stored metadata.

    Handles both metadata shapes in the repository: ``atom_types`` as the
    molecule's per-atom type list (what ``benchmarks/ground_truth`` writes) and
    as ``{quartet_key: types}`` (what ``fit`` writes).
    """
    from . import topology as topo
    from .types import DihedralSpec, TorsionInstance

    raw_types = meta.get("atom_types")
    per_atom: Optional[List[str]] = None
    by_key: Dict[str, Sequence[str]] = {}
    if isinstance(raw_types, (list, tuple)):
        per_atom = [str(t) for t in raw_types]
    elif isinstance(raw_types, dict):
        by_key = {str(k): v for k, v in raw_types.items() if v}

    keys = [str(k) for k in (meta.get("quartet_keys") or [])]

    def types_of(indices) -> Optional[Tuple[str, str, str, str]]:
        if per_atom is not None and max(indices) < len(per_atom):
            return tuple(per_atom[i] for i in indices)  # type: ignore[return-value]
        return None

    specs = []
    for i, q in enumerate(dihedrals):
        q = tuple(int(x) for x in q)
        at = types_of(q)
        if at is None:
            key = keys[i] if i < len(keys) else None
            vals = by_key.get(key) if key else None
            at = tuple(str(t) for t in vals) if vals else None
        specs.append(DihedralSpec(
            indices=q, atom_types=at,
            name=labels[i] if i < len(labels) else "",
        ))

    driven = {tuple(int(x) for x in q) for q in dihedrals}
    instances: List[TorsionInstance] = []
    stored_quartets = [str(k) for k in (meta.get("instance_quartets") or [])]
    for j, inst in enumerate(meta.get("instances") or []):
        idx = tuple(int(x) for x in inst)
        if j < len(stored_quartets):
            key = stored_quartets[j]
        else:
            at = types_of(idx)
            if at is None:
                return specs, []   # cannot key the instances: give up cleanly
            key = topo.canonical_quartet_key(at)
        instances.append(TorsionInstance(
            indices=idx, quartet_key=key, idivf=idivf,
            is_driven=idx in driven,
        ))
    return specs, instances


def _load_points(args: argparse.Namespace, *, need_geometries: bool = False):
    """Load SamplePoints from a store, an NPZ or a ground-truth grid.

    Returns ``(points, meta, origin, source)``; ``source`` is the
    :class:`_GroundTruthSource` of a ``--ground-truth`` grid (which surface and
    instance list ``--zeroing`` resolved to) and ``None`` otherwise.  A grid's
    type-level design always carries its geometries.

    ``need_geometries`` keeps ``geom_ref``/``geom_mm``.  A ``shared``-mode
    refit wants them: they are what lets
    ``fitting.build_fit_data`` re-measure **every** torsion instance from its
    own atom indices and so verify the whole position-keyed
    ``angles_instances`` dict instead of only the driven entries.  Without
    them a permutation of the non-driven instances is undetectable, and on
    1-butanol that is worth 24 kcal/mol of true error (DESIGN 5.2).
    """
    if getattr(args, "store", None):
        from .store import PointStore

        store = PointStore.open(args.store, load_geometries=bool(need_geometries))
        try:
            return (list(store.points), dict(store.meta),
                    f"store {args.store}", None)
        finally:
            store.close()
    if getattr(args, "npz", None):
        from .store import load_npz

        bundle = load_npz(args.npz)
        return (list(bundle["points"]), dict(bundle.get("meta") or {}),
                f"npz {args.npz}", None)
    name = getattr(args, "ground_truth", None)
    if name:
        # --zeroing picks the surface and the instance list; the default
        # (auto) is the published floors' type-level design wherever the grid
        # carries it (reports/changes/cli_floor_consistency.md)
        source = _ground_truth_design(name, getattr(args, "root", None),
                                      getattr(args, "zeroing", "auto"))
        gt = source.gt
        meta = dict(gt.meta)
        # the grid's own default-GAFF2 column, so a refit reports the
        # headline comparison on the same points (audit item 10)
        meta[GAFF2_META_KEY] = _gaff2_from_grid(gt)
        return source.points, meta, f"ground-truth grid {name}", source
    raise SystemExit(f"{PROG}: pass --store, --npz or --ground-truth")


def _benchmarks_candidates(root: Optional[str] = None) -> List[str]:
    """Directories that might contain an importable ``benchmarks`` package.

    In order: the checkout that ``root`` (a ``--root`` grid directory) sits in,
    found by walking up from it; the parent of the installed ``parametrizani2``
    package (which is the repository root for ``pip install -e .``); the
    current working directory, and then each of its parents.  The walk is what
    lets the command work from a subdirectory of a checkout.

    **Audit item 10, "fails from every directory".**  The first entry is what
    makes a *non-editable* install (a wheel, ``pip install .``) work from any
    working directory without shadowing the installed package: pointing
    ``--root`` at a checkout's ``benchmarks/ground_truth`` is enough for the
    loader next to the grids to be found.
    """
    out: List[str] = []
    if root:
        here = os.path.abspath(root)
        for _ in range(4):
            out.append(here)
            nxt = os.path.dirname(here)
            if nxt == here:
                break
            here = nxt
    pkg_parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out.append(pkg_parent)
    cwd = os.path.abspath(os.getcwd())
    out.append(cwd)
    parent = cwd
    for _ in range(6):
        nxt = os.path.dirname(parent)
        if nxt == parent:
            break
        parent = nxt
        out.append(parent)
    seen: set = set()
    unique: List[str] = []
    for path in out:
        if path not in seen:
            seen.add(path)
            unique.append(path)
    return unique


def _ensure_benchmarks_importable(root: Optional[str] = None) -> Optional[str]:
    """Make ``import benchmarks`` work, or return ``None``.

    **Audit finding 14.**  A console script sets ``sys.path[0]`` to the
    directory of the script itself, so neither the current working directory
    nor the repository is importable -- and ``benchmarks/`` is a repository
    directory, not part of the installed package.  The result was that
    ``parametrizani2 ground-truth --list``, ``--info``, ``refit
    --ground-truth`` and ``plot --ground-truth`` **all failed from a clean
    checkout's own root**, which is a third of ``docs/quickstart.md``, while
    telling the user to "run this from a repository checkout" -- which is
    exactly where they were.

    ``python -m parametrizani2`` happened to work because ``-m`` puts the
    working directory on ``sys.path``.  Rather than document that asymmetry,
    this resolves it: the repository root is found and prepended, so both
    spellings behave the same.

    Returns the directory that was made importable, or ``None`` when no
    candidate holds ``benchmarks/ground_truth``.
    """
    try:
        import benchmarks.ground_truth  # noqa: F401

        already = os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(
                sys.modules["benchmarks.ground_truth"].__file__ or "."
            )))
        )
        # Validate before returning.  This branch used to return `already`
        # unconditionally, which is wrong whenever the cached module's
        # ``__file__`` is *relative*: ``abspath`` then resolves it against the
        # current working directory, and a caller that has chdir-ed (a test, or
        # a user running from elsewhere) gets a root three levels above the
        # wrong place -- observed returning "/Users".  The fallback loop below
        # already checks its candidates; this one must too.
        if os.path.isdir(os.path.join(already, "benchmarks", "ground_truth")):
            return already
    except Exception:  # noqa: BLE001
        pass
    for candidate in _benchmarks_candidates(root):
        marker = os.path.join(candidate, "benchmarks", "ground_truth")
        if not os.path.isdir(marker):
            continue
        if candidate not in sys.path:
            sys.path.insert(0, candidate)
        try:
            import benchmarks.ground_truth  # noqa: F401

            logger.debug("made benchmarks importable from %s", candidate)
            return candidate
        except Exception:  # noqa: BLE001
            continue
    return None


def _benchmarks_unavailable(exc: object, root: Optional[str] = None) -> SystemExit:
    """The honest version of the message audit finding 14 faulted."""
    tried = "\n".join(f"    {p}" for p in _benchmarks_candidates(root))
    return SystemExit(
        f"{PROG}: the ground-truth grids live in benchmarks/ground_truth/, "
        "which is part of the repository rather than the installed package, "
        f"and it could not be imported ({exc}).\n"
        "  Looked for a 'benchmarks/ground_truth' directory in:\n"
        f"{tried}\n"
        "  An editable install (pip install -e .) finds them from any "
        "directory. Otherwise point --root at a checkout's grids:\n"
        f"    {PROG} ... --root /path/to/ParametrizANI2/benchmarks/ground_truth\n"
        "  or run from inside a checkout, or put one on PYTHONPATH (which then "
        "also runs that checkout's copy of the package):\n"
        f"    PYTHONPATH=/path/to/ParametrizANI2 {PROG} ...\n"
        "  (A checkout also ships the grids, so no download is needed.)"
    )


def _load_ground_truth(name: str, root: Optional[str] = None, **load_kw: Any):
    """Import the benchmark loader, which lives outside the package.

    ``load_kw`` goes to ``load_ground_truth`` (``zeroing``,
    ``with_geometries``); without it the grid's own index-level surface is
    loaded, as before.
    """
    _ensure_benchmarks_importable(root)
    try:
        from benchmarks.ground_truth.loader import load_ground_truth
    except Exception as exc:  # noqa: BLE001
        raise _benchmarks_unavailable(exc, root) from None
    try:
        return load_ground_truth(name, root=root, **load_kw)
    except FileNotFoundError as exc:
        raise SystemExit(f"{PROG}: {exc}") from None


# ==========================================================================
# which E_MM surface, and which instance list, a ground-truth grid is fitted on
# ==========================================================================
#
# The published floor (``gtfit.consistent_full_grid_fit``) is a ``shared`` fit
# on the TYPE-level E_MM with every torsion on a driven central TYPE bond --
# the set E_MM zeroes and the frcmod overwrites -- measured on the stored
# geometries (DESIGN 6.1, pre-audit item 5).  Until 2026-12-09 the CLI fitted
# the grid's stored INDEX-level e_mm with its stored index-level list instead,
# so `refit --ground-truth butanol --term-search none --no-ridge-auto` gave
# 0.1919 against the published 0.1877.  Swapping only the surface was worse
# (0.2117): type-level zeroing with the 18-instance list leaves nine zeroed
# torsions with no column.  The repair is to build the design through the
# SAME functions the floor uses (``benchmarks/ground_truth/consistent.py``),
# not a copy of them.  See reports/changes/cli_floor_consistency.md.


@dataclass
class _GroundTruthSource:
    """A grid, loaded on the surface a refit or a figure fits it on."""

    gt: Any
    zeroing: str                       # "type" or "index", what was USED
    requested: str                     # what --zeroing asked for
    points: List[Any]
    specs: Optional[List[Any]] = None          # type: the floor's specs
    instances: Optional[List[Any]] = None      # type: the floor's list
    blocks: Optional[Dict[str, Any]] = None    # type: angles on every node
    fallback: str = ""                 # why auto did not use the type level

    @property
    def is_floor_design(self) -> bool:
        return self.zeroing == "type"

    def describe(self) -> Dict[str, Any]:
        """The run.json / settings.json record of what was fitted."""
        name = self.gt.name
        if self.zeroing == "type":
            surface = (f"type-level E_MM ({name}_emm_typelevel.npz): every "
                       "torsion on a driven central TYPE bond zeroed, as "
                       "mm.py and the exported frcmod do")
            listing = ("every proper torsion on a driven central type bond, "
                       "measured on the stored geom_mm "
                       "(benchmarks/ground_truth/consistent.py, the published "
                       "floor's list)")
            n_inst = len(self.instances or ())
        else:
            surface = ("index-level E_MM (the grid's stored e_mm): every "
                       "torsion on a driven central atom-INDEX bond zeroed")
            listing = "the grid's stored index-level list (meta['instances'])"
            n_inst = len(self.gt.meta.get("instances") or ())
        return {
            "grid": name,
            "zeroing_requested": self.requested,
            "zeroing_used": self.zeroing,
            "e_mm_surface": surface,
            "instance_list": listing,
            "n_instances": n_inst,
            "is_published_floor_design": self.is_floor_design,
            "auto_fallback_reason": self.fallback or None,
        }

    def lines(self) -> List[str]:
        """What the command prints about it."""
        info = self.describe()
        out = [f"  E_MM surface      {info['zeroing_used']}-level"
               + (" (the published floors' design: "
                  "gtfit.consistent_full_grid_fit)" if self.is_floor_design
                  else " (the grid's stored e_mm; NOT the published floors' "
                       "design -- for comparison only)"),
               f"  instance list     {info['n_instances']} torsions, "
               + ("every proper torsion on a driven central type bond"
                  if self.is_floor_design
                  else "the grid's stored index-level list")]
        if self.fallback:
            out.append(f"  (--zeroing auto used the index level: {self.fallback})")
        return out


def _ground_truth_design(name: str, root: Optional[str] = None,
                         zeroing: str = "auto") -> _GroundTruthSource:
    """Load grid ``name`` on the surface ``--zeroing`` resolves to.

    ``type`` builds the published floor's design through
    ``benchmarks.ground_truth.consistent.consistent_design`` -- the function
    ``gtfit.consistent_full_grid_fit`` itself calls -- and refuses when the
    grid has no type-level sidecar, geometries or topology.  ``auto`` does the
    same when it can and otherwise falls back to the grid's own single
    surface, saying why.  ``index`` is the grid's stored ``e_mm`` with its
    stored instance list, unchanged from before 2026-12-09.
    """
    zeroing = str(zeroing or "auto")
    if zeroing not in ZEROING_CHOICES:
        raise SystemExit(f"{PROG}: --zeroing must be one of {ZEROING_CHOICES}")
    fallback = ""
    if zeroing in ("auto", "type"):
        _ensure_benchmarks_importable(root)
        try:
            from benchmarks.ground_truth import consistent as gtc
        except Exception as exc:  # noqa: BLE001
            raise _benchmarks_unavailable(exc, root) from None
        ok, why = gtc.typelevel_files(name, root)
        sysinfo = None
        if ok:
            try:
                sysinfo = gtc.grid_system(name)
            except Exception as exc:  # noqa: BLE001 - said, never swallowed
                why = ("its topology could not be built "
                       f"({type(exc).__name__}: {exc})")
            else:
                if sysinfo is None:
                    why = ("no topology for it is on disk (benchmarks/"
                           "ground_truth/work/ or topology/), so the type-level "
                           "instance list cannot be enumerated")
        if sysinfo is not None:
            gt = _load_ground_truth(name, root, zeroing="type",
                                    with_geometries=True)
            design = gtc.consistent_design(gt, sysinfo,
                                           include_geometries=True)
            return _GroundTruthSource(
                gt=gt, zeroing="type", requested=zeroing,
                points=design.points, specs=design.specs,
                instances=design.instances, blocks=design.blocks,
            )
        if zeroing == "type":
            raise SystemExit(
                f"{PROG}: --zeroing type needs the type-level design of "
                f"{name!r} and it is not available: {why}. --zeroing index "
                "fits the grid's own surface (not a floor)."
            )
        fallback = why
    gt = _load_ground_truth(name, root)
    return _GroundTruthSource(gt=gt, zeroing="index", requested=zeroing,
                              points=gt.as_points(), fallback=fallback)


# ==========================================================================
# the shared tail: final fit, export, figures, report
# ==========================================================================


def _points_rekeyed_to(points, stored_order, wanted):
    """Copies of ``points`` whose instance angles are keyed to ``wanted``.

    ``SamplePoint.angles_instances`` maps **position in the instance list** to
    a measured angle (DESIGN 5.2), and the position is relative to the list
    the MM engine was built with.  Reducing the instance list therefore has to
    re-key those columns; truncating the list alone makes the fit assign the
    wrong angle to each parameter set, and ``build_fit_data`` refuses the
    length mismatch rather than guessing.

    Returns ``None`` -- never a partially-remapped point -- when the stored
    order does not contain every wanted instance, or when the points carry no
    instance angles to re-key.  The caller then keeps the stored list, and
    ``update_frcmod``'s own check reports any unfaithful export.

    Same operation as ``benchmarks/unseen/export_grid._remap_instances``,
    which has done it for the grid exports since item 7; this is it done
    without mutating the caller's points.
    """
    from copy import copy

    if not stored_order or not wanted:
        return None
    pos = {}
    for j, ins in enumerate(stored_order):
        q = tuple(int(i) for i in getattr(ins, "indices", ins))
        pos[q] = j
        pos[tuple(reversed(q))] = j
    picks = []
    for ins in wanted:
        q = tuple(int(i) for i in ins.indices)
        j = pos.get(q)
        if j is None:
            return None
        picks.append(j)
    out = []
    saw_any = False
    for p in points:
        old = dict(getattr(p, "angles_instances", None) or {})
        if not old:
            out.append(p)
            continue
        if any(src not in old for src in picks):
            return None
        saw_any = True
        q = copy(p)
        q.angles_instances = {
            new: float(old[src]) for new, src in enumerate(picks)
        }
        out.append(q)
    return out if saw_any else None


def _final_fit(args, fs, specs, inventory, points, fit_instances=None):
    """The fit the parameters are exported from.

    The driver's in-loop fitter forces ``design_mode="nominal"`` because it
    only knows the driven torsions.  DESIGN 3.4 and the Phase 1 measurement
    (``nominal`` exported parameters wrong by 1.33 kcal/mol on a symmetric
    system, with an indistinguishable training RMSE) say the export must come
    from a ``shared``-mode fit, so the final fit is done here, with the
    torsion instances in hand, and any substitution is reported rather than
    made quietly.

    ``SamplePoint.angles_instances`` is keyed by **position in the instance
    list that measured it**, so a refit can only use ``shared`` mode with the
    same list.  The candidates are therefore tried in order: the list stored
    alongside the points, then the one rebuilt from the mol2.
    """
    from . import fitting

    notes: List[str] = []
    candidates: List[Tuple[str, List[Any]]] = []

    # Audit finding 11, fix (A).  The correct `shared` instance list is every
    # proper torsion on a driven central TYPE bond -- exactly the set mm.py
    # zeroes and update_frcmod overwrites.  The benchmark harness has always
    # used it and every published floor comes from it; the CLI fitted the
    # whole inventory instead, so a fresh `fit` run wrote frcmod records for
    # quartets mm.py never zeroed (2 on 1-butanol, 4 on CH3CH2SSCH2OH, 7 on
    # acetanilide including every benzene-ring torsion type -- a flat ring).
    # Reducing to the consistent set here makes the fit and the export
    # describe the same torsions, and makes the CLI agree with the harness.
    consistent: List[Any] = []
    if getattr(inventory, "consistent_set", False):
        # A ground-truth grid on its type-level design: the list IS the
        # consistent set, built by benchmarks.ground_truth.consistent -- the
        # function the published floor uses -- and the points are already
        # keyed to it.  Fitted as it stands, so this refit and
        # gtfit.consistent_full_grid_fit are one computation.
        candidates.append((
            "every proper torsion on a driven central type bond, built by "
            "benchmarks.ground_truth.consistent (the published floor's "
            "list)", list(inventory.instances),
        ))
    elif inventory is not None and specs:
        try:
            topo = getattr(inventory, "topology", None)
            atom_types = list(getattr(topo, "atom_types", None) or [])
            if not atom_types:
                raise ValueError(
                    "the inventory carries no topology, so the driven central "
                    "type bonds cannot be identified"
                )
            consistent = inventory.instances_on_driven_type_bonds(
                [tuple(int(i) for i in s.indices) for s in specs], atom_types
            )
        except Exception as exc:  # noqa: BLE001
            notes.append(
                "could not reduce the instance list to the driven central "
                f"type bonds ({exc}); using the stored list instead. That is "
                "usually fine -- a grid's own stored list is already the "
                "consistent set on every molecule measured -- and "
                "update_frcmod's own check reports it at export time if it "
                "is not (audit finding 11)"
            )
            consistent = []
    if consistent:
        # DESIGN 5.2: `SamplePoint.angles_instances` is keyed by POSITION in
        # the instance list the MM engine was built with -- the whole
        # inventory. Reducing the list therefore requires re-keying those
        # columns, or the fit silently assigns the wrong measured angle to
        # each parameter set. `build_fit_data` refuses the mismatch rather
        # than guessing, which is how the first attempt at this fix was
        # caught; this remaps instead.
        stored_order = list(fit_instances) if fit_instances else list(
            getattr(inventory, "instances", []) or []
        )
        remapped = _points_rekeyed_to(points, stored_order, consistent)
        if remapped is not None:
            candidates.append((
                "every proper torsion on a driven central type bond (the set "
                "mm.py zeroes; audit finding 11)", list(consistent),
            ))
            points = remapped
        else:
            notes.append(
                "the stored instance angles could not be re-keyed to the "
                "driven central type bonds, so the fit uses the stored list; "
                "update_frcmod reports at export time if that list writes "
                "torsions mm.py never zeroed (audit finding 11)"
            )
            consistent = []
    if fit_instances and not any(len(c[1]) == len(list(fit_instances))
                                 for c in candidates):
        candidates.append(("the instance list stored with the points",
                           list(fit_instances)))
    inv = list(getattr(inventory, "instances", []) or [])
    if inv and not any(len(c[1]) == len(inv) for c in candidates):
        candidates.append(("the torsion inventory rebuilt from the mol2", inv))

    if fs.design_mode == "shared":
        for label, instances in candidates:
            try:
                data = fitting.build_fit_data(points, specs, instances, fs)
            except ValueError as exc:
                notes.append(f"shared design mode could not use {label}: {exc}")
                continue
            result = fitting.fit(data, fs, specs=specs)
            result.warnings.extend(notes)
            return result, data, fs
        if not candidates:
            notes.append(
                "no torsion instance list was available (pass --mol2, or use a "
                "store written by `fit`, which records one)"
            )
        notes.append(
            "design_mode fell back to 'nominal'. In nominal mode the exported "
            "parameters can be wrong by more than 1 kcal/mol once applied to "
            "every instance, with no sign of it in the training RMSE "
            "(DESIGN 3.4)"
        )
        settings = replace(fs, design_mode="nominal")
    else:
        settings = fs
    data = fitting.build_fit_data(points, specs, None, settings)
    result = fitting.fit(data, settings, specs=specs)
    # audit G-4: a nominal export applies each parameter to every instance of
    # its quartet, while the fit saw the driven torsion once
    multiplicity = fitting.nominal_multiplicity_warning(
        result.parameter_sets, inventory, settings.design_mode
    )
    if multiplicity:
        notes.append(multiplicity)
        logger.warning("%s", multiplicity)
    result.warnings.extend(notes)
    return result, data, settings


# ==========================================================================
# the default-GAFF2 baseline, on exactly the points the fit is scored on
# ==========================================================================
#
# Audit item 10: the headline is "beats default GAFF2", and no run output
# contained the GAFF2 number, so a user could not check it on their own
# molecule.  Every fit/refit now records it next to the fitted RMSE.
#
# One definition, three sources:
#
# * ``fit`` computes it with the run's own E_MM minimizer rebuilt with
#   ``zero_driven=False`` -- the same prmtop, restraint, tolerance, mm_mode
#   and checks as E_MM, only the GAFF2 torsions left intact.  Nothing about
#   the minimizer is re-implemented here; ``mm.RestrainedMinimizer`` is the
#   one implementation and ``zero_driven=False`` is its public switch.
# * ``refit --ground-truth`` reads the grid's own ``e_gaff2`` column, which is
#   what ``GroundTruthGrid.gaff2_baseline_rmse`` uses.
# * ``refit --store`` reads what ``fit`` stored in the store's metadata.
#
# Both RMSEs are mean-centred (DESIGN 3.3) and taken over the SAME points --
# the fit's own scored set after the energy cap and periodic de-duplication.

#: the key under which ``fit`` keeps per-point GAFF2 energies in a store's
#: ``meta.json``, so ``refit --store`` can report the same comparison
GAFF2_META_KEY = "gaff2_baseline"

GAFF2_PROTOCOL = (
    "E_GAFF2: the run's own E_MM minimizer (mm.RestrainedMinimizer, same "
    "prmtop, restraint, tolerance and mm_mode) rebuilt with "
    "zero_driven=False, i.e. with every GAFF2 torsion intact. relaxed mode: "
    "restrained minimization at the same target, started from geom_mm (the "
    "zeroed-surface minimum; the generator's own start is not stored), the "
    "protocol of benchmarks/unseen/export_grid.py. single_point_at_reference: "
    "a single point at geom_ref, as E_MM is. Restraint energy removed, as for "
    "E_MM."
)

#: the protocol when the MM side multi-starts (``mm_starts="all_available"``)
GAFF2_PROTOCOL_ALL_STARTS = (
    "E_GAFF2: the run's own E_MM minimizer (mm.RestrainedMinimizer, same "
    "prmtop, restraint, tolerance, mm_mode and mm_starts) rebuilt with "
    "zero_driven=False, run IN THE SAME CALL as E_MM on exactly the starts "
    "E_MM was minimised from -- the generator's chosen start, the "
    "reference-relaxed geometry and every usable generator candidate -- with "
    "the same lowest-restrained-objective selection "
    "(cli._MMWithGaff2Twin). Restraint energy removed, as for E_MM."
)


def _gaff2_twin(ctx: Dict[str, Any]):
    """The run's E_MM engine with GAFF2 left intact, or ``(None, reason)``."""
    module, reason = _load_optional("mm")
    if module is None:
        return None, f"the mm stage is not importable ({reason})"
    factory, _ = _resolve_factory(module, STAGE_MODULES["mm"]["factories"])
    if factory is None:
        return None, "no mm stage factory found"
    zeroed = _call_with_supported(factory, **ctx)
    return _twin_of(zeroed)


def _twin_of(zeroed):
    """``zeroed`` rebuilt with ``zero_driven=False``, or ``(None, reason)``.

    Nothing about the minimizer is re-implemented: the same class, prmtop,
    inventory, context, settings (``mm_mode`` and ``mm_starts`` included) and
    reference, with only the public switch flipped.
    """
    from dataclasses import replace as _replace

    module, reason = _load_optional("mm")
    if module is None:
        return None, f"the mm stage is not importable ({reason})"
    cls = getattr(module, "RestrainedMinimizer", None)
    if cls is None or not isinstance(zeroed, cls):
        return None, (f"the mm stage returned a {type(zeroed).__name__}, not a "
                      "RestrainedMinimizer, so it has no zero_driven=False twin")
    twin = cls(
        zeroed.prmtop_path,
        inventory=zeroed.inventory,
        ctx=zeroed.ctx,
        dihedrals=None if zeroed.inventory is not None else zeroed.dihedrals,
        instances=None if zeroed.inventory is not None else zeroed.instances,
        settings=_replace(zeroed.settings),
        zero_driven=False,
        reference=zeroed.reference,
    )
    return twin, ""


#: the point-meta key (``mm_`` + this, as ``PointComputer`` prefixes every
#: MM outcome key) under which a multi-start run records ``E_GAFF2``
GAFF2_POINT_META_KEY = "gaff2"


def _gaff2_record(twin, target, positions, extra_starts) -> Dict[str, Any]:
    """``E_GAFF2`` from exactly the starts ``E_MM`` was minimised from.

    ``twin.run(target, positions, extra_starts=extra_starts)`` is the call
    ``E_MM`` made through ``RestrainedMinimizer.minimize``, with the same
    arguments: same primary start, same extra starts in the same order, same
    de-duplication and the same lowest-restrained-objective selection.
    """
    import math

    import numpy as np

    try:
        res = twin.run(target, np.asarray(positions, dtype=float),
                       extra_starts=extra_starts)
    except Exception as exc:  # noqa: BLE001 - recorded, never swallowed
        return {"ok": False, "e_gaff2": None,
                "reason": f"{type(exc).__name__}: {exc}"}
    meta = dict(res.meta or {})
    ok = bool(res.ok) and math.isfinite(res.e_mm)
    return {
        "ok": ok,
        "e_gaff2": float(res.e_mm) if ok else None,
        "reason": "" if ok else str(res.reason or "not ok"),
        "mm_starts": meta.get("mm_starts"),
        "n_starts_tried": meta.get("n_starts_tried", 1),
        "selected_start": meta.get("selected_start", "generator"),
        "start_labels": sorted((meta.get("start_objectives") or
                                {"generator": None}).keys()),
    }


class _MMWithGaff2Twin:
    """The ``E_MM`` engine, plus ``E_GAFF2`` from the same starts in the same call.

    **Why (2026-12-09).**  ``E_GAFF2`` used to be computed after the loop from
    one start (the point's ``geom_mm``), while under ``mm_starts =
    "all_available"`` ``E_MM`` is the lowest of several starts -- the
    generator's, the reference-relaxed geometry and every usable candidate --
    so the default-GAFF2 surface did not get the branch selection ``E_MM``
    got, and "improvement over GAFF2" was biased upward.  Those starts exist
    only while the point is being computed (the store keeps ``geom_mm`` and
    ``geom_ref``, not the generator's candidates), so the twin is run here,
    on the arguments ``PointComputer`` hands the ``E_MM`` engine, and its
    result rides along in the outcome's ``meta``.

    Used only when the engine multi-starts (``accepts_extra_starts``); with
    the default ``mm_starts = "single"`` the engine is not wrapped and nothing
    changes.  Every other attribute is the wrapped engine's.
    """

    def __init__(self, engine, twin) -> None:
        self.engine = engine
        self.twin = twin

    def __getattr__(self, item):
        # only reached for names not set in __init__; guarded so that a
        # half-built instance (copy, pickle) cannot recurse
        if item in ("engine", "twin"):
            raise AttributeError(item)
        return getattr(self.engine, item)

    @property
    def accepts_extra_starts(self) -> bool:
        return bool(getattr(self.engine, "accepts_extra_starts", False))

    def minimize(self, target, positions, extra_starts=None):
        out = self.engine.minimize(target, positions, extra_starts=extra_starts)
        if getattr(out, "ok", False):
            meta = dict(getattr(out, "meta", None) or {})
            meta[GAFF2_POINT_META_KEY] = _gaff2_record(
                self.twin, target, positions, extra_starts)
            out.meta = meta
        return out


def _with_gaff2_twin(mm):
    """``mm`` wrapped by :class:`_MMWithGaff2Twin` when it multi-starts."""
    if not getattr(mm, "accepts_extra_starts", False):
        return mm
    twin, reason = _twin_of(mm)
    if twin is None:
        logger.warning("E_GAFF2 cannot follow E_MM's starts: %s", reason)
        return mm
    return _MMWithGaff2Twin(mm, twin)


def _compute_gaff2_baseline(points, ctx: Dict[str, Any],
                            existing: Optional[Dict[str, Any]] = None
                            ) -> Dict[str, Any]:
    """``E_GAFF2`` at every usable point, reusing ``existing`` on a resume."""
    import math

    import numpy as np

    prior = dict((existing or {}).get("by_point_id") or {})
    failed = dict((existing or {}).get("failed") or {})
    if (existing or {}).get("protocol") != GAFF2_PROTOCOL:
        prior, failed = {}, {}
    todo = [p for p in points if p.ok and str(p.point_id) not in prior
            and str(p.point_id) not in failed]
    payload: Dict[str, Any] = {
        "protocol": GAFF2_PROTOCOL,
        "by_point_id": prior,
        "failed": failed,
    }
    if not todo:
        return payload
    t0 = time.time()
    try:
        twin, reason = _gaff2_twin(ctx)
    except Exception as exc:  # noqa: BLE001 - recorded, never swallowed
        twin, reason = None, f"{type(exc).__name__}: {exc}"
    if twin is None:
        payload["unavailable"] = reason
        return payload
    mode = twin.settings.mm_mode
    if getattr(twin, "accepts_extra_starts", False):
        # mm_starts = "all_available": E_MM is the lowest of several starts,
        # and E_GAFF2 was computed from exactly those starts, in the same
        # call, by _MMWithGaff2Twin.  A single-start E_GAFF2 here would not
        # be comparable, so a point without that record is a failure, said.
        _gaff2_from_point_records(todo, prior, failed)
        payload["protocol"] = GAFF2_PROTOCOL_ALL_STARTS
        payload["mm_mode"] = mode
        payload["mm_starts"] = twin.settings.mm_starts
        payload["wall_time_s"] = time.time() - t0
        return payload
    for p in todo:
        key = str(p.point_id)
        start = p.geom_ref if mode == "single_point_at_reference" else p.geom_mm
        if start is None:
            failed[key] = ("no stored geom_ref" if mode ==
                           "single_point_at_reference" else "no stored geom_mm")
            continue
        start = np.asarray(start, dtype=float)
        try:
            res = twin.run(p.target, start, reference_positions=(
                start if mode == "single_point_at_reference" else None))
        except Exception as exc:  # noqa: BLE001
            failed[key] = f"{type(exc).__name__}: {exc}"
            continue
        if res.ok and math.isfinite(res.e_mm):
            prior[key] = float(res.e_mm)
        else:
            failed[key] = str(res.reason or "not ok")
    payload["mm_mode"] = mode
    payload["wall_time_s"] = time.time() - t0
    return payload


def _gaff2_from_point_records(todo, prior, failed) -> None:
    """Fill ``prior``/``failed`` from the records :class:`_MMWithGaff2Twin` left.

    A record is accepted only when its starts are ``E_MM``'s: the start labels
    the twin minimised from must be the ones ``E_MM`` recorded
    (``mm_start_objectives``), so parity is checked, not assumed.
    """
    import math

    key_meta = "mm_" + GAFF2_POINT_META_KEY
    for p in todo:
        key = str(p.point_id)
        meta = dict(getattr(p, "meta", None) or {})
        rec = meta.get(key_meta)
        if not isinstance(rec, dict):
            failed[key] = (
                "E_MM was minimised from several starts (mm_starts="
                "'all_available') but no E_GAFF2 from the same starts was "
                "recorded with this point; a single-start E_GAFF2 would not "
                "be comparable")
            continue
        mm_labels = sorted((meta.get("mm_start_objectives") or
                            {"generator": None}).keys())
        if list(rec.get("start_labels") or []) != mm_labels:
            failed[key] = (f"E_GAFF2 starts {rec.get('start_labels')} are not "
                           f"E_MM's {mm_labels}")
            continue
        e = rec.get("e_gaff2")
        if rec.get("ok") and e is not None and math.isfinite(float(e)):
            prior[key] = float(e)
        else:
            failed[key] = str(rec.get("reason") or "not ok")


def _gaff2_from_grid(gt) -> Dict[str, Any]:
    """The grid's own ``e_gaff2`` column in the shape ``fit`` stores."""
    import numpy as np

    ids = np.asarray(gt.arrays["point_id"]).astype(int)
    vals = np.asarray(gt.arrays.get("e_gaff2", np.full(ids.shape, np.nan)),
                      dtype=float)
    return {
        "protocol": "the grid's own e_gaff2 column ("
                    + str((gt.meta.get("mm") or {}).get("gaff2_baseline", ""))
                    + ")",
        "by_point_id": {str(int(i)): float(v)
                        for i, v in zip(ids, vals) if np.isfinite(v)},
        "failed": {str(int(i)): "no e_gaff2 at this node"
                   for i, v in zip(ids, vals) if not np.isfinite(v)},
    }


def _scored_set(data, used_settings):
    """The fit's own scored points: ``data`` after the cap and de-duplication.

    ``fitting.fit`` runs :func:`fitting.preprocess` before it fits, so the
    points ``rmse_train`` is taken over are the *preprocessed* set.  Run again
    here, quietly, to learn which ``point_id``\\ s those are.  ``basis="v1"``
    fits ``data`` as given.
    """
    import warnings

    from . import fitting

    if used_settings.basis == "v1":
        return data
    log = logging.getLogger("parametrizani2.fitting")
    old = log.level
    log.setLevel(logging.ERROR)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return fitting.preprocess(data, used_settings)
    finally:
        log.setLevel(old)


def _gaff2_comparison(result, data, used_settings,
                      baseline: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Fitted and default-GAFF2 RMSE on the same points, for ``run.json``."""
    import numpy as np

    from .fitting import rmse_relative

    if not baseline or not baseline.get("by_point_id"):
        reason = (baseline or {}).get("unavailable") or (
            "no GAFF2 energies for these points: a store written before this "
            "was recorded, an NPZ, or a grid without e_gaff2"
            if baseline is None else "every GAFF2 evaluation failed")
        return {"available": False, "reason": reason}
    scored = _scored_set(data, used_settings)
    ids = scored.point_ids
    fitted = getattr(result, "fitted", None)
    if ids is None or fitted is None or len(fitted) != scored.n_points \
            or result.n_points != scored.n_points:
        return {"available": False,
                "reason": "the fit's scored points could not be identified "
                          "(no point ids, or no fitted energies)"}
    by_id = baseline["by_point_id"]
    e_g = np.array([by_id.get(str(int(i)), np.nan) for i in ids], dtype=float)
    have = np.isfinite(e_g)
    n = int(scored.n_points)
    k = int(np.sum(have))
    if k < 2:
        return {"available": False,
                "reason": f"GAFF2 energies for only {k} of the {n} scored "
                          "points"}
    e_ref = np.asarray(scored.e_ref, dtype=float)
    fitted = np.asarray(fitted, dtype=float)
    rmse_fit = rmse_relative(e_ref[have], fitted[have])
    rmse_gaff2 = rmse_relative(e_ref[have], e_g[have])
    out: Dict[str, Any] = {
        "available": True,
        "rmse_gaff2_kcal_relative": rmse_gaff2,
        "rmse_fit_kcal_relative": rmse_fit,
        "improvement_kcal": rmse_gaff2 - rmse_fit,
        "fit_beats_gaff2": bool(rmse_fit < rmse_gaff2),
        "n_points": k,
        "n_points_scored_by_fit": n,
        "same_points_as_fit": k == n,
        "metric": "RMSE against the reference, mean-centred (DESIGN 3.3), "
                  "over the fit's own scored points; in-sample for the fit",
        "protocol": baseline.get("protocol"),
    }
    if k < n:
        missing = [int(i) for i, h in zip(ids, have) if not h]
        out["note"] = (
            f"GAFF2 could not be evaluated at {n - k} of the {n} scored "
            "points, so BOTH RMSEs above are taken over the remaining "
            f"{k}; the fit's own rmse_train (all {n}) is not comparable")
        out["missing_point_ids"] = missing
        failed = baseline.get("failed") or {}
        out["missing_reasons"] = {str(i): failed.get(str(i), "not computed")
                                  for i in missing}
    return out


def _print_gaff2_line(args, cmp: Dict[str, Any]) -> None:
    if cmp.get("available"):
        where = (f"the same {cmp['n_points']} points"
                 if cmp["same_points_as_fit"]
                 else f"{cmp['n_points']} of the fit's "
                      f"{cmp['n_points_scored_by_fit']} points")
        _print(args, f"    default GAFF2     {cmp['rmse_gaff2_kcal_relative']:.4f} "
                     f"kcal/mol on {where} "
                     f"(fit {cmp['rmse_fit_kcal_relative']:.4f}, improvement "
                     f"{cmp['improvement_kcal']:+.4f})")
    else:
        _print(args, f"    default GAFF2     not available: {cmp.get('reason')}")


def _finish(
    args: argparse.Namespace,
    out: str,
    fs,
    specs,
    inventory,
    points,
    *,
    loop_result,
    prep,
    labels: Sequence[str],
    settings_payload: Dict[str, Any],
    baseline_frcmod: Optional[str] = None,
    mol2: Optional[str] = None,
    fit_instances=None,
    gaff2: Optional[Dict[str, Any]] = None,
    design: Optional[Dict[str, Any]] = None,
) -> int:
    """Final fit, frcmod, topologies, figures and the run report.

    ``design`` is a ground-truth refit's record of which ``E_MM`` surface and
    instance list it fitted (:meth:`_GroundTruthSource.describe`); it goes to
    ``run.json`` under ``fit.ground_truth_design``.
    """
    from . import fitting

    usable = [p for p in points if p.ok]
    if not usable:
        raise SystemExit(
            f"{PROG}: no usable points. Every computed point failed; their "
            "reasons are in the store and nothing was fitted."
        )

    result, data, used_settings = _final_fit(
        args, fs, specs, inventory, usable, fit_instances=fit_instances)
    _print(args, "")
    if loop_result is not None and _loop_outcome(loop_result)["full_grid_computed"]:
        # repeated next to the fit it qualifies (the loop report is long)
        _print(args, "  " + _loop_outcome(loop_result)["message"])
    _print(args, f"  final fit ({used_settings.design_mode} design mode)")
    _print(args, f"    points            {result.n_points}")
    _print(args, f"    free parameters   {result.n_params}")
    _print(args, f"    rank / cond       {result.rank} / "
                 f"{result.condition_number:.3g}")
    _print(args, f"    training RMSE     {result.rmse_train:.4f} kcal/mol "
                 "(relative energies)")
    if result.rmse_cv is not None:
        _print(args, f"    CV RMSE           {result.rmse_cv:.4f} kcal/mol")
    gaff2_cmp = _gaff2_comparison(result, data, used_settings, gaff2)
    _print_gaff2_line(args, gaff2_cmp)
    _print(args, f"    terms kept        " + ", ".join(
        f"{k}: {sorted(v)}" for k, v in sorted(result.term_sets.items())))
    _print(args, f"    fitted constant   {result.constant:.4f} kcal/mol "
                 "-- NOT exportable (DESIGN 3.3)")
    for w in result.warnings:
        _print(args, f"    warning: {_cli_message(w)}")

    # ---- frcmod
    frcmod_path = os.path.join(out, "fitted.frcmod")
    with open(frcmod_path, "w") as fh:
        fh.write(fitting.to_frcmod(result, idivf=used_settings.idivf))
    _print(args, f"  frcmod (fitted terms only) {frcmod_path}")

    exported: Dict[str, Any] = {"fitted_frcmod": frcmod_path}
    baseline = baseline_frcmod or (prep.frcmod if prep is not None else None)
    mol2_path = mol2 or (prep.mol2 if prep is not None else None)
    if baseline and os.path.exists(baseline):
        from . import topology as topo

        updated = os.path.join(out, "updated.frcmod")
        update = topo.update_frcmod(
            baseline, result.parameter_sets, updated,
            inventory=inventory, mol2_file=mol2_path,
            dihedrals=specs, zero_scope=getattr(args, "zero_scope",
                                                "central_bond"),
        )
        exported["updated_frcmod"] = updated
        exported["zeroed_quartets"] = list(update.zeroed_quartets)
        exported["fitted_quartets"] = list(update.fitted_quartets)
        for w in update.warnings:
            _print(args, f"    frcmod warning: {w}")
        _print(args, f"  frcmod (full, zeroes applied) {updated}")

        if getattr(args, "export", True) and mol2_path and args.formats:
            try:
                files = topo.generate_all(
                    mol2_path, updated, os.path.join(out, "topology"),
                    formats=tuple(args.formats),
                    prefix=getattr(args, "export_prefix", "SYS"),
                    force_field=getattr(args, "force_field", "gaff2"),
                )
                exported["topologies"] = files
                for fmt, paths in files.items():
                    _print(args, f"  {fmt:<8s} " + ", ".join(sorted(paths.values())))
            except Exception as exc:  # noqa: BLE001
                _print(args, f"  export failed ({type(exc).__name__}: {exc}); "
                             "the frcmod is still written")
                exported["export_error"] = f"{type(exc).__name__}: {exc}"
    else:
        _print(args, "  no baseline frcmod available, so only the fitted terms "
                     "were written (pass --baseline-frcmod to get a full, "
                     "zeroed frcmod and rebuilt topologies)")

    # ---- figures
    figures: Dict[str, str] = {}
    if getattr(args, "plots", True):
        figures = _figures_for_fit(args, out, result, used_settings, specs,
                                   usable, labels, data=data)
        for name, path in sorted(figures.items()):
            _print(args, f"  figure {name:<12s} {path}")

    # ---- run report
    report: Dict[str, Any] = {
        "settings": settings_payload,
        "fit": {
            "design_mode": used_settings.design_mode,
            "n_points": result.n_points,
            "n_params": result.n_params,
            "rank": result.rank,
            "condition_number": result.condition_number,
            "rank_deficient": result.rank_deficient,
            "rmse_train_kcal_relative": result.rmse_train,
            "rmse_cv_kcal_relative": result.rmse_cv,
            # audit item 10: the headline comparison, on the same points
            "gaff2_baseline": gaff2_cmp,
            # docs/methods.md and docs/limitations.md tell the user to read
            # these two from run.json before trusting an export for
            # dynamics; until now they were not written to it
            "ridge_used": getattr(result, "ridge_used", None),
            "ridge_failed": getattr(result, "ridge_failed", None),
            "ridge_auto": bool(used_settings.ridge_auto),
            "cancellation_ratio": getattr(result, "cancellation_ratio", None),
            "max_abs_pk": getattr(result, "max_abs_pk", None),
            "fitted_constant_not_exportable": result.constant,
            "term_sets": {k: sorted(v) for k, v in result.term_sets.items()},
            "warnings": list(result.warnings),
            "ground_truth_design": design,
            "n_dropped": dict(result.n_dropped),
            "parameters": {
                key: {
                    "atom_types": list(ps.atom_types or ()),
                    "terms": [
                        {"periodicity": t.periodicity, "pk": t.pk,
                         "phase": t.phase, "idivf": t.idivf}
                        for t in ps.terms
                    ],
                    "sum_pk_over_idivf_not_exportable": sum(
                        t.pk / max(t.idivf, 1) for t in ps.terms),
                }
                for key, ps in result.parameter_sets.items()
            },
        },
        "exports": exported,
        "figures": figures,
        "energy_convention": (
            "All energies are RELATIVE. The fitted global constant is not "
            "exportable: AMBER's sum PK(1+cos(PN phi - PHASE)) differs from "
            "E_fit by a constant by construction (DESIGN 3.3)."
        ),
    }
    if loop_result is not None:
        report["loop"] = {
            "converged": loop_result.converged,
            "stop_reason": loop_result.stop_reason,
            "n_attempted": loop_result.n_attempted,
            "n_ok": loop_result.n_ok,
            "n_failed": loop_result.n_failed,
            "failure_reasons": dict(loop_result.failure_reasons),
            "guidelines": _jsonable(loop_result.guidelines),
            "sampler_state": _jsonable(loop_result.sampler_state),
            "wall_time_s": loop_result.wall_time,
            "history": [r.as_dict() for r in loop_result.history],
        }
        # say plainly when the sampler ran out of grid: `converged: False`
        # alone reads as a failure (see _loop_outcome)
        outcome = _loop_outcome(loop_result)
        outcome.pop("message")
        report["loop"].update(outcome)
        report["point_counts"] = {
            "note": (
                "DESIGN 5.1: the number of points needed to REACH a good "
                "surface and the number needed to CERTIFY convergence are "
                "different numbers and are reported separately, never "
                "conflated."
            ),
            "n_usable": loop_result.n_ok,
            "certified": loop_result.converged,
        }
    path = _write_json(os.path.join(out, "run.json"), report)
    _print(args, f"  report {path}")
    return 0


def _loop_outcome(result) -> Dict[str, Any]:
    """What the loop's end means, in words a user cannot misread.

    **Why (2026-12-09).**  At ``d = 1`` the defaults are a 15 deg grid (24
    nodes) and ``n_min = 22``, so a default ``fit`` computes the whole grid
    with one fit at the end, and the run reported ``converged: False`` and
    "sampler exhausted" -- which reads as a failure, when the run did the most
    it could: every node is computed and the fit uses all of them.  The
    convergence rule needs a window of refits (DESIGN 5) that the grid ran out
    before, so it was never *tested*.  ``fit --full-grid`` ends the same way
    on purpose.  No default changes; this only says so.

    ``full_grid_computed`` is read off the sampler: every node of a
    without-replacement grid drawn (``remaining == 0``).  ``convergence_tested``
    is whether either stopping rule reached a windowed decision -- the
    correction-change window filled, or the held-out plateau had a window.
    """
    st = dict(getattr(result, "sampler_state", None) or {})
    remaining = st.get("remaining")
    n_nodes = st.get("n_nodes")
    full = remaining is not None and n_nodes is not None and int(remaining) <= 0
    conv = getattr(result, "final_convergence", None)
    held = getattr(result, "final_heldout", None)
    # The correction rule decided only if its window was full at the last
    # refit: ConvergenceMonitor leaves corr_change_window None on a first fit
    # or a window reset, and notes "only k of W refit changes seen" while it
    # is filling (driver.ConvergenceMonitor.update).  The held-out rule
    # decided only if its plateau had a window (best_in_window set).
    corr_decided = bool(
        conv is not None and conv.corr_change_window is not None
        and not any("refit changes seen" in str(n) for n in conv.notes)
    )
    tested = bool(
        corr_decided or (held is not None and held.best_in_window is not None)
    )
    converged = bool(getattr(result, "converged", False))
    n_ok = getattr(result, "n_ok", None)
    step = st.get("grid_step_deg")
    if converged:
        message = "converged"
    elif full:
        grid = (f"all {int(n_nodes)} nodes of the {float(step):g} deg grid"
                if step is not None else f"all {int(n_nodes)} grid nodes")
        message = (
            f"full grid computed ({grid} attempted, {n_ok} usable); "
            + ("convergence not tested: the stopping rule needs a window of "
               "refits and the grid ran out first"
               if not tested else
               "convergence was tested and the rule did not fire before the "
               "grid ran out")
            + ". Not a failure: there is nothing left to sample, and the "
              "final fit uses every usable node"
        )
    else:
        message = "not converged: " + str(getattr(result, "stop_reason", ""))
    return {
        "full_grid_computed": bool(full),
        "convergence_tested": tested,
        "outcome": message,
        "message": message,
    }


def _figures_for_fit(args, out, result, settings, specs, points, labels,
                     data=None):
    """Figures a fit can make from its own points, with no extra chemistry.

    ``data`` is the :class:`~parametrizani2.fitting.FitData` the fit was made
    from.  **Audit finding G-5:** without it the plotted ``e_fit`` was rebuilt
    from the *driven* specs only, so in ``shared`` design mode
    ``amber_correction`` saw 2 of 11 parameter sets and one instance of each
    instead of several -- and the residual panel of a shipped-default run was
    titled ``RMS 10.556 kcal/mol`` for a fit whose ``rmse_train`` was 1.3353,
    a 7.9x misreport in the figure a user is most likely to look at. With
    ``data`` the figure evaluates the model that was actually fitted.
    """
    import numpy as np

    from . import fitting, plots
    from .driver import angles_for_point

    fig_dir = os.path.join(out, "figures")
    ext = getattr(args, "plot_format", "png")
    dpi = getattr(args, "dpi", 300)
    made: Dict[str, str] = {}
    d = len(specs)

    rows = []
    e_ref = []
    e_mm = []
    for p in points:
        ang = angles_for_point(p, d, settings.angle_source)
        if ang is None or p.e_ref is None or p.e_mm is None:
            continue
        rows.append(ang)
        e_ref.append(float(p.e_ref))
        e_mm.append(float(p.e_mm))
    if not rows:
        return made
    angles = np.asarray(rows, dtype=float)
    e_ref = np.asarray(e_ref)
    e_mm = np.asarray(e_mm)

    # Audit finding G-5: prefer the fit's OWN angle blocks. Rebuilding them
    # from the driven specs drops every parameter set that is not a driven
    # quartet and collapses each set's instance axis to one column, which is a
    # different model from the one that was fitted -- and the figure then
    # reports its RMS as if it were the fit's.
    e_fit = None
    fit_blocks = getattr(data, "angles", None) if data is not None else None
    if fit_blocks:
        try:
            n_fit = len(np.asarray(data.e_mm, dtype=float).ravel())
            if n_fit == angles.shape[0]:
                e_fit = fitting.fitted_energies(
                    result, fit_blocks, np.asarray(data.e_mm, dtype=float)
                )
            else:
                logger.debug(
                    "figure: %d fitted points against %d plotted; falling back",
                    n_fit, angles.shape[0],
                )
        except Exception as exc:  # noqa: BLE001
            logger.debug("figure: could not use the fit's own blocks (%s)", exc)
    if e_fit is None:
        keys = [s.quartet_key for s in specs]
        blocks = {}
        for key in dict.fromkeys(keys):
            cols = [i for i, k in enumerate(keys) if k == key]
            blocks[key] = angles[:, cols]
        present = {k: v for k, v in blocks.items() if k in result.parameter_sets}
        corr = (fitting.amber_correction(result.parameter_sets, present)
                if present else np.zeros(angles.shape[0]))
        e_fit = e_mm + np.asarray(corr, dtype=float)
        if settings.design_mode == "shared" and len(result.parameter_sets) > len(
            set(s.quartet_key for s in specs)
        ):
            # not added to `made`: that dict is printed as "figure <name>
            # <path>" and a warning there would read as a file
            logger.warning(
                "the residual panel was drawn from the driven quartets only "
                "and does NOT describe the fitted model (audit G-5); pass the "
                "fit's FitData to _figures_for_fit to fix it"
            )
    e_fit = np.asarray(e_fit, dtype=float)

    try:
        fig = plots.parameter_series(
            result.parameter_sets,
            title=f"fitted series  (design mode: {settings.design_mode})")
        made["params"] = plots.save_figure(
            fig, os.path.join(fig_dir, f"parameters.{ext}"), dpi=dpi)
    except Exception as exc:  # noqa: BLE001
        logger.warning("parameter_series failed: %s", exc)

    try:
        fig = plots.surface_panels(
            angles,
            {"reference": e_ref, "MM (torsions zeroed)": e_mm, "fit": e_fit},
            labels=labels,
            title=f"the {len(e_ref)} sampled points "
                  f"(RMSE {result.rmse_train:.3f} kcal/mol, relative)",
        )
        made["surfaces"] = plots.save_figure(
            fig, os.path.join(fig_dir, f"surfaces.{ext}"), dpi=dpi)
    except Exception as exc:  # noqa: BLE001
        logger.warning("surface_panels failed: %s", exc)

    return made


# ==========================================================================
# command: ground-truth
# ==========================================================================


def cmd_ground_truth(args: argparse.Namespace) -> int:
    if args.list:
        _ensure_benchmarks_importable(args.root)
        try:
            from benchmarks.ground_truth.loader import available
        except Exception as exc:  # noqa: BLE001
            raise _benchmarks_unavailable(exc, args.root) from None
        names = available(args.root)
        if not names:
            print("no ground-truth grids on disk; generate one with "
                  f"`{PROG} ground-truth --generate butanol`")
            return 0
        # Every column here is independent of the E_MM surface (e_gaff2 has
        # no torsion zeroed), so the grids are read on their stored level;
        # which surface refit/plot fit is what --info reports.
        from benchmarks.ground_truth.consistent import typelevel_files

        print("ground-truth grids:")
        n_type = 0
        for name in names:
            gt = _load_ground_truth(name, args.root)
            n_type += int(typelevel_files(name, args.root)[0])
            print(f"  {name:<10s} d={gt.d}  step={gt.step_deg:g} deg  "
                  f"{gt.n_points} nodes  "
                  f"GAFF2 RMSE {gt.gaff2_baseline_rmse():.4f} kcal/mol")
        print(f"  ({n_type} of {len(names)} carry the type-level E_MM that "
              "refit/plot --ground-truth fit by default, the published floors' "
              "design; `ground-truth --info NAME` shows which surface is used)")
        return 0

    if args.info:
        # the surface refit/plot use by default (--zeroing auto), so the
        # spans printed are the ones a refit fits
        source = _ground_truth_design(args.info, args.root, "auto")
        gt = source.gt
        print(gt.summary())
        print()
        print("  quartet keys:   " + ", ".join(gt.quartet_keys))
        print(f"  instances:      {len(gt.meta.get('instances', []))} stored "
              "with the grid (index-level list)")
        print("  refit / plot --ground-truth default (--zeroing auto); the "
              "E_MM span above is this surface:")
        for line in source.lines():
            print("  " + line)
        print("  energies above are RELATIVE (DESIGN 3.3); the GAFF2 baseline "
              "RMSE is mean-centred,")
        print("  i.e. the optimal constant has been removed before comparing.")
        return 0

    name = args.generate
    _ensure_benchmarks_importable(args.root)
    try:
        from benchmarks.ground_truth import generate as gen
    except Exception as exc:  # noqa: BLE001
        raise _benchmarks_unavailable(exc, args.root) from None
    argv = ["--molecule", name, "--workers", str(args.workers)]
    if args.root:
        argv += ["--out-dir", args.root]
    if args.limit is not None:
        argv += ["--limit", str(args.limit)]
    if args.gt_dry_run:
        argv += ["--dry-run"]
    print(f"{PROG}: delegating to benchmarks.ground_truth.generate {argv}")
    print("  this runs the full constrained scan and is expensive.")
    return int(gen.main(argv) or 0)


# ==========================================================================
# command: plot
# ==========================================================================


def cmd_plot(args: argparse.Namespace) -> int:
    import numpy as np

    from . import plots

    if not (args.store or args.ground_truth or args.convergence):
        raise SystemExit(
            f"{PROG}: pass at least one of --store, --ground-truth, --convergence"
        )
    out = _out_dir(args, "pani2_plots")
    ext = args.plot_format
    want = _validated_figure_names(args.which)
    everything = "all" in want
    made: Dict[str, str] = {}

    def wanted(name: str) -> bool:
        return everything or name in want

    if args.convergence:
        with open(args.convergence) as fh:
            study = json.load(fh)
        curves = {
            mode: {"n": c["n"], "rmse_mean": c["rmse_mean"],
                   "rmse_sd": c.get("rmse_sd", [])}
            for mode, c in (study.get("modes") or {}).items()
        }
        if curves and wanted("convergence"):
            fig = plots.convergence_curves(
                curves,
                rmse_full_grid=study.get("rmse_full_grid_fit"),
                rmse_gaff2=study.get("rmse_gaff2_baseline"),
                guidelines=study.get("guidelines"),
                d=study.get("d"), nmax=study.get("nmax", 5),
                n_grid_nodes=study.get("n_grid_nodes"),
                title=f"{study.get('molecule', '')} convergence, "
                      f"{study.get('runs', '?')} runs",
            )
            made["convergence"] = plots.save_figure(
                fig, os.path.join(out, f"convergence.{ext}"), dpi=args.dpi)

    # the same surface and instance list `refit --ground-truth` would use
    # with these flags (--zeroing; reports/changes/cli_floor_consistency.md)
    source = (_ground_truth_design(args.ground_truth, args.root,
                                   getattr(args, "zeroing", "auto"))
              if args.ground_truth else None)
    gt = source.gt if source is not None else None
    fit_record: Optional[Dict[str, Any]] = None
    sampled = None
    labels: Optional[List[str]] = None
    if args.store:
        from .store import PointStore

        store = PointStore.open(args.store, load_geometries=False)
        try:
            sampled = np.asarray([p.target for p in store.ok_points()], dtype=float)
            labels = list(store.meta.get("dihedral_labels") or []) or None
        finally:
            store.close()

    if gt is not None:
        labels = labels or list(gt.meta.get("dihedral_labels") or [])
        fs = _fit_settings(args)
        for line in source.lines():
            _print(args, line)
        fit, model = _fit_ground_truth(args, source, fs)
        fit_record = {
            "design": source.describe(),
            "n_points": int(fit.n_points),
            "n_params": int(fit.n_params),
            "rmse_train_kcal_relative": float(fit.rmse_train),
            "rmse_full_grid_kcal_relative": float(
                gt.rmse_against_reference(model)),
        }
        surfaces = {"reference (ANI-2x)": gt.e_ref,
                    "MM (torsions zeroed)": gt.e_mm,
                    "fit": model}
        if wanted("surfaces"):
            fig = plots.surface_panels(gt.target, surfaces, labels=labels,
                                       mask=gt.mask(),
                                       title=f"{gt.name}, d={gt.d}, "
                                             f"{gt.n_points} grid nodes")
            made["surfaces"] = plots.save_figure(
                fig, os.path.join(out, f"surfaces.{ext}"), dpi=args.dpi)
        if wanted("sampled") and gt.d >= 2:
            pts = sampled if sampled is not None and sampled.size else gt.target
            fig = plots.sampled_points(
                gt.target, gt.e_ref, pts, fitted=model, labels=labels,
                mask=gt.mask(), n_grid_nodes=gt.n_points,
                rmse=gt.rmse_against_reference(model),
                slice_at=({args.slice_dim: 0.0} if gt.d >= 3 else None),
                title=f"{gt.name}: the sampled points and the surface they recover",
            )
            made["sampled"] = plots.save_figure(
                fig, os.path.join(out, f"sampled.{ext}"), dpi=args.dpi)
        if wanted("slices") and gt.d >= 3:
            fig = plots.slice_panels(
                gt.target, surfaces, fixed_dim=args.slice_dim,
                n_slices=args.n_slices, labels=labels, mask=gt.mask(),
                title=f"{gt.name}: slices through the d={gt.d} surface")
            made["slices"] = plots.save_figure(
                fig, os.path.join(out, f"slices.{ext}"), dpi=args.dpi)
        if wanted("surface3d") and gt.d >= 2:
            fig = plots.surface_3d(gt.target, gt.e_ref, labels=labels,
                                   title=f"{gt.name}: reference surface")
            made["surface3d"] = plots.save_figure(
                fig, os.path.join(out, f"surface3d.{ext}"), dpi=args.dpi)
        if wanted("params"):
            fig = plots.parameter_series(
                fit.parameter_sets, title=f"{gt.name}: fitted series")
            made["params"] = plots.save_figure(
                fig, os.path.join(out, f"parameters.{ext}"), dpi=args.dpi)

    if not made:
        raise SystemExit(
            f"{PROG}: nothing to plot. --which was {sorted(want)}; a d=1 or d=2 "
            "surface has no slices figure, and a store alone has no full "
            "surface to draw -- add --ground-truth."
        )
    for name, path in sorted(made.items()):
        print(f"{name:<12s} {path}")
    _write_json(os.path.join(out, "settings.json"),
                _resolved_settings(args, figures=made, ground_truth_fit=fit_record))
    return 0


def _fit_ground_truth(args, source: _GroundTruthSource, fs):
    """Fit a whole ground-truth grid as ``refit`` does; ``(FitResult, model)``.

    The same design (:func:`_design_inputs`) and the same final fit
    (:func:`_final_fit`) as ``refit --ground-truth`` with the same flags, so
    the figure draws the fit the refit reports.  Until 2026-12-09 this used
    the driver's in-loop fitter, which has no instance list and so fitted
    ``nominal`` on the index-level ``E_MM`` whatever ``--design-mode`` said:
    the figure and the refit were two different fits of one grid.

    ``model`` is ``E_MM`` plus the exported AMBER correction on every usable
    node (NaN elsewhere), evaluated on exactly the angle blocks the fit was
    built from -- relative energies, as everywhere (DESIGN 3.3).
    """
    import numpy as np

    from . import fitting

    gt = source.gt
    meta = dict(gt.meta)
    dihedrals = [tuple(int(i) for i in q) for q in meta.get("dihedrals", [])]
    labels = list(meta.get("dihedral_labels") or [])
    specs, inventory, fit_instances, _mol2 = _design_inputs(
        args, fs, meta, dihedrals, labels, source)
    usable = [p for p in source.points if p.ok]
    result, data, _used = _final_fit(args, fs, specs, inventory, usable,
                                     fit_instances=fit_instances)
    corr = fitting.amber_correction(result.parameter_sets, data.angles)
    model = np.full(gt.n_points, np.nan)
    row = {int(pid): i for i, pid in enumerate(gt.arrays["point_id"])}
    e_mm = np.asarray(gt.e_mm, dtype=float)
    for pid, c in zip(np.asarray(data.point_ids, dtype=int), corr):
        i = row[int(pid)]
        model[i] = e_mm[i] + float(c)
    return result, model


# ==========================================================================
# command: info
# ==========================================================================


def cmd_info(args: argparse.Namespace) -> int:
    env = _env_report()
    payload: Dict[str, Any] = {"environment": env}
    if args.defaults:
        fs, ss, ls, cs = _defaults()
        payload["defaults"] = {
            "FitSettings (DESIGN 3)": asdict(fs),
            "SamplingSettings (DESIGN 5)": asdict(ss),
            "ActiveLoopSettings (DESIGN 5)": asdict(ls),
            "ConvergenceSettings (DESIGN 5)": asdict(cs),
            "conformers (DESIGN 4.1)": {
                "n_starts": 4, "strategy": "multistart", "warm_step_deg": 15.0},
            "reference (DESIGN 6)": {
                "model": "ani2x", "device": "cpu", "fmax_eV_per_A": 0.01,
                "steps": 500},
            "mm (DESIGN 6)": {
                "force_constant_kJ_per_mol": 1000.0,
                "tolerance_kJ_per_mol_nm": 0.001, "mode": "relax",
                "position_constraints": False, "zero_scope": "central_bond"},
        }
    if args.json:
        print(json.dumps(_jsonable(payload), indent=2, sort_keys=True))
        return 0

    print(f"{PROG} {env['parametrizani2']}")
    print(f"  python     {env['python']}  ({env['executable']})")
    print(f"  platform   {env['platform']}")
    print("  packages")
    for name, ver in env["packages"].items():
        print(f"    {name:<12s} {ver if ver else '-- not installed'}")
    print("  AmberTools")
    for tool, path in env["ambertools"].items():
        print(f"    {tool:<12s} {path}")
    print("  chemistry stages (needed by `fit` only)")
    for name, info in env["stages"].items():
        if info.get("factory"):
            print(f"    {name:<12s} ok    via {info['factory']}()")
        else:
            print(f"    {name:<12s} MISSING  {info.get('reason', '')}")
            print(f"    {'':<12s}          {STAGE_MODULES[name]['what']}")
    if any(not i.get("factory") for i in env["stages"].values()):
        print()
        print("  `fit --dry-run`, `refit`, `plot` and `ground-truth` do not "
              "need those modules.")
    if args.defaults:
        print()
        print("  resolved defaults")
        for group, values in payload["defaults"].items():
            print(f"    {group}")
            for key, value in sorted(values.items()):
                print(f"      {key:<32s} {value}")
    return 0


# ==========================================================================
# entry point
# ==========================================================================


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point for the ``parametrizani2`` console script."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if getattr(args, "command", None) is None:
        parser.print_help()
        return 2
    _setup_logging(args)
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:  # pragma: no cover
        print(f"\n{PROG}: interrupted. A store in the output directory can be "
              "resumed with --resume; no point is ever recomputed.",
              file=sys.stderr)
        return 130
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.debug("unhandled error", exc_info=True)
        print(f"{PROG}: {type(exc).__name__}: {exc}", file=sys.stderr)
        print(f"  re-run with --log-level DEBUG for the traceback.",
              file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
