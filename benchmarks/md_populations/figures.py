#!/usr/bin/env python
"""Pre-audit item 9: the figures.

    python benchmarks/md_populations/figures.py --tag T300

Every map goes through :func:`parametrizani2.plots.surface_heatmap`, which
builds a bare ``Figure`` and never imports pyplot, so this runs headless.
The population maps are passed as scattered ``(angle, angle, value)`` triples
on the 15 degree bin centres, which is exactly the shape that function's
``grid_from_points`` expects -- the same call that draws an energy surface
draws a population map, only the colour-bar label changes.

Figures written:

``md_populations_<mol>_<tag>_map_<potential>.png``
    the 2-D population map of one potential, % per bin.
``md_populations_<mol>_<tag>_diff_<potential>.png``
    that map minus the ANI-2x map, diverging scale about zero.
``md_populations_<mol>_<tag>_grid_<potential>.png`` / ``_griddiff_``
    the same two, from the exact Boltzmann populations on the relaxed scan,
    i.e. with no sampling error.
``md_populations_<mol>_sampling.png``
    the sampling diagnostic: block convergence against the same-potential
    nulls and the cross-potential distances, on one axis, so whether the
    comparison is resolved can be read off.
``md_populations_<mol>_blowup.png``
    the first 60 fs of the reference-fit leg: kinetic temperature and the
    C-C-C bond angles, which is what "not integrable" looks like.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

DATA_DIR = os.path.join(REPO, "reports", "data")
FIG_DIR = os.path.join(REPO, "reports", "figures")

__all__ = ["population_figures", "sampling_figure", "blowup_figure", "main"]

#: pretty names for titles
PRETTY = {
    "ani2x": "ANI-2x",
    "gaff2": "default GAFF2",
    "fitted": "fitted (reference `shared`)",
    "fitted_nominal": "fitted (`nominal`)",
}


def _triples(centres: Sequence[float], Z: np.ndarray):
    """``(angles (N,2), values (N,))`` from a ``(n_y, n_x)`` map on ``centres``."""
    c = np.asarray(centres, dtype=float)
    X, Y = np.meshgrid(c, c)
    return np.column_stack([X.ravel(), Y.ravel()]), np.asarray(Z, float).ravel()


def population_figures(
    analysis: Dict[str, Any], out_dir: str = FIG_DIR, prefix: str = ""
) -> List[str]:
    """One map per potential, plus one difference map per non-reference leg."""
    from parametrizani2.plots import surface_heatmap

    centres = analysis["bin_centres_deg"]
    labels = analysis["dihedral_labels"]
    written: List[str] = []
    T = analysis["temperature_K"]

    groups = [("md", analysis.get("maps", {}), f"{T:.0f} K MD")]
    if "grid_boltzmann" in analysis:
        groups.append(
            ("grid", analysis["grid_boltzmann"]["maps"],
             f"{T:.0f} K Boltzmann on the relaxed scan")
        )

    for kind, maps, what in groups:
        if not maps:
            continue
        ref = np.asarray(maps.get("ani2x"), dtype=float) if "ani2x" in maps else None
        vmax = max(
            float(np.max(np.asarray(m, dtype=float))) for m in maps.values()
        ) * 100.0
        for pot, m in maps.items():
            Z = np.asarray(m, dtype=float) * 100.0
            angles, vals = _triples(centres, Z)
            tag = "map" if kind == "md" else "grid"
            path = os.path.join(out_dir, f"{prefix}{tag}_{pot}.png")
            surface_heatmap(
                angles, vals,
                title=f"{PRETTY.get(pot, pot)}  --  {what}",
                labels=labels, vmin=0.0, vmax=vmax,
                colorbar_label="Population (% per 15 deg x 15 deg bin)",
                save=path,
            )
            written.append(path)
            if ref is None or pot == "ani2x":
                continue
            diff = (np.asarray(m, dtype=float) - ref) * 100.0
            angles, vals = _triples(centres, diff)
            dtag = "diff" if kind == "md" else "griddiff"
            path = os.path.join(out_dir, f"{prefix}{dtag}_{pot}.png")
            surface_heatmap(
                angles, vals, diverging=True,
                title=f"{PRETTY.get(pot, pot)} - ANI-2x  --  {what}",
                labels=labels,
                colorbar_label="Population difference (percentage points)",
                save=path,
            )
            written.append(path)
    return written


def sampling_figure(
    analyses: Sequence[Dict[str, Any]], out_path: str
) -> str:
    """Block convergence against the nulls and the cross-potential distances.

    The point of the figure is a single comparison: is any cross-potential
    distance larger than the distance the *same* potential shows between its
    own two independent halves?  If not, the comparison is not resolved.
    """
    from parametrizani2.plots import SERIES, _style, save_figure

    with _style() as Figure:
        fig = Figure(figsize=(5.6 * len(analyses), 4.2))
        axes = fig.subplots(1, len(analyses), squeeze=False)[0]
        for ax, an in zip(axes, analyses):
            T = an["temperature_K"]
            production_ps = float(an["settings"]["production_ps"])
            # the right edge of the plotted data, so an annotation anchored
            # there is inside the axes (the largest block fraction is < 1)
            x_right = production_ps * max(
                (b["fraction"] for conv in an.get("convergence", {}).values()
                 for b in conv["blocks"]),
                default=production_ps,
            )
            for i, (pot, conv) in enumerate(sorted(an.get("convergence", {}).items())):
                blocks = conv["blocks"]
                x = [b["fraction"] * production_ps for b in blocks]
                y = [b["jsd_bits_vs_full"] for b in blocks]
                ax.plot(x, y, marker="o", ms=4, color=SERIES[i % len(SERIES)],
                        label=f"{PRETTY.get(pot, pot)}: block vs full")
            for i, (pot, null) in enumerate(sorted(an.get("nulls", {}).items())):
                ax.axhline(null["jsd_bits"], ls=":", lw=1.2,
                           color=SERIES[i % len(SERIES)])
            for key, d in sorted(an.get("map_distances", {}).items()):
                pot = key.replace("_vs_ani2x", "")
                ax.axhline(d["jsd_bits"], ls="--", lw=1.6, color="#333333")
                ax.annotate(
                    f"{PRETTY.get(pot, pot)} vs ANI-2x = {d['jsd_bits']:.3f}",
                    xy=(x_right, d["jsd_bits"]), xytext=(-4, 3),
                    textcoords="offset points", ha="right", fontsize=7,
                )
            ax.set_yscale("log")
            ax.set_xlabel("Production time used per replica (ps)")
            ax.set_ylabel("Jensen-Shannon divergence (bits)")
            ax.set_title(
                f"{T:.0f} K   dotted: same-potential split-half null\n"
                "dashed: cross-potential distance",
            )
            ax.legend(fontsize=7, loc="lower left")
        fig.tight_layout()
    return save_figure(fig, out_path)


def blowup_figure(
    runs_json: str, out_path: str, molecule: str = "butanol"
) -> Optional[str]:
    """What "not integrable" looks like: the first 60 fs of the fitted leg.

    Re-runs 60 fs of the reference-fit leg with a per-step trace, because the
    production run aborts at the first recorded frame and therefore stores
    nothing to plot.  Cheap: 60 force evaluations.
    """
    from ase import Atoms, units
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

    from parametrizani2.plots import SERIES, _style, save_figure

    from benchmarks.md_populations import engine
    from benchmarks.md_populations.forcefield import build_force_fields
    from benchmarks.validation.systems import cached_only

    with open(runs_json) as fh:
        meta = json.load(fh)
    if "fitted" not in meta["potentials"]:
        return None
    sysinfo = cached_only(molecule)
    ffs = build_force_fields(molecule, check_grid=False)
    rep = meta["replicas"][0]
    pos, _ = engine.rotamer_start(
        sysinfo, (180.0, 180.0), seed=1700, rotamer_presets=(180.0,)
    )

    triples = [(0, 1, 2), (1, 2, 3), (2, 3, 4)]
    tri_names = ("C-C-C", "C-C-C", "C-C-O")

    def bond_angle(p, i, j, k):
        a, b = p[i] - p[j], p[k] - p[j]
        c = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
        return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))

    traces: Dict[str, Dict[str, List[float]]] = {}
    for pot in ("fitted", "gaff2"):
        calc, _ = engine.make_potential(pot, prmtop=ffs[pot].prmtop)
        at = Atoms(numbers=[int(z) for z in sysinfo.numbers], positions=pos.copy())
        at.calc = calc
        calc.atoms = at
        rng = np.random.RandomState(int(rep["seed"]))
        MaxwellBoltzmannDistribution(at, temperature_K=300.0, rng=rng)
        dyn = Langevin(at, timestep=1.0 * units.fs, temperature_K=300.0,
                       friction=engine._friction_ase(1.0), fixcm=False,
                       rng=rng, logfile=None)
        t, temp, maxf, angs = [], [], [], []
        for step in range(61):
            p = at.get_positions()
            f = at.get_forces() * engine.EV_TO_KCAL
            t.append(float(step))
            temp.append(float(at.get_temperature()))
            maxf.append(float(np.abs(f).max()))
            angs.append([bond_angle(p, *tr) for tr in triples])
            if not np.isfinite(temp[-1]) or temp[-1] > 1e14:
                break
            dyn.run(1)
        traces[pot] = {
            "t": t, "T": temp, "maxf": maxf,
            "angles": np.asarray(angs, dtype=float),
        }

    with _style() as Figure:
        fig = Figure(figsize=(10.5, 3.6))
        ax1, ax2, ax3 = fig.subplots(1, 3)
        for i, pot in enumerate(("fitted", "gaff2")):
            tr = traces[pot]
            ax1.plot(tr["t"], tr["T"], color=SERIES[i], lw=1.4,
                     label=PRETTY.get(pot, pot))
            ax2.plot(tr["t"], tr["maxf"], color=SERIES[i], lw=1.4,
                     label=PRETTY.get(pot, pot))
        ax1.set_yscale("log")
        ax1.axhline(300.0, ls=":", color="#777777", lw=1.0)
        ax1.set_xlabel("Time (fs)")
        ax1.set_ylabel("Kinetic temperature (K)")
        ax1.set_title("Langevin at 300 K, dt = 1 fs")
        ax1.legend(fontsize=7)
        ax2.set_yscale("log")
        ax2.set_xlabel("Time (fs)")
        ax2.set_ylabel("max |force| (kcal/mol/A)")
        ax2.set_title("Largest atomic force")
        ax2.legend(fontsize=7)
        tr = traces["fitted"]["angles"]
        for k, nm in enumerate(tri_names):
            ax3.plot(traces["fitted"]["t"][: tr.shape[0]], tr[:, k],
                     color=SERIES[k], lw=1.4, label=f"{nm} {triples[k]}")
        ax3.axhspan(100.0, 120.0, color="#dddddd", zorder=0)
        ax3.set_xlabel("Time (fs)")
        ax3.set_ylabel("Bond angle (deg)")
        ax3.set_title("Reference fit: the angles that carry\nthe dihedral singularity")
        ax3.legend(fontsize=7)
        fig.tight_layout()
    return save_figure(fig, out_path)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecule", default="butanol")
    ap.add_argument("--tags", nargs="+", default=["T300", "T500"])
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--fig-dir", default=FIG_DIR)
    ap.add_argument("--no-blowup", action="store_true")
    args = ap.parse_args(argv)

    analyses = []
    written: List[str] = []
    for tag in args.tags:
        path = os.path.join(
            args.data_dir, f"md_populations_{args.molecule}_{tag}_analysis.json"
        )
        if not os.path.exists(path):
            print(f"  skipping {tag}: no {path}")
            continue
        with open(path) as fh:
            an = json.load(fh)
        analyses.append(an)
        written += population_figures(
            an, args.fig_dir, prefix=f"md_populations_{args.molecule}_{tag}_"
        )
    if analyses:
        written.append(
            sampling_figure(
                analyses,
                os.path.join(
                    args.fig_dir, f"md_populations_{args.molecule}_sampling.png"
                ),
            )
        )
    if not args.no_blowup:
        runs = os.path.join(
            args.data_dir, f"md_populations_{args.molecule}_{args.tags[0]}_runs.json"
        )
        if os.path.exists(runs):
            p = blowup_figure(
                runs,
                os.path.join(
                    args.fig_dir, f"md_populations_{args.molecule}_blowup.png"
                ),
                args.molecule,
            )
            if p:
                written.append(p)
    for p in written:
        print(f"  wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
