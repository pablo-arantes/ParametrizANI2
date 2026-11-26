"""The two molecules of pre-audit item 7, and why they were chosen.

Neither appears anywhere in the project's development: the ground-truth grids,
the conformer benchmark, the v1 regression and the Phase 3 validation use
butane, 1-butanol, CH3CH2SSCH2OH, N-methylformamide, H-S-S-H and vinyl
acetate, and nothing else.

**acetanilide** (N-phenylacetamide, ``CC(=O)Nc1ccccc1``), ``d = 2``
    The drug-like fragment the item asks for: an **amide** torsion (the
    omega rotation about the C-N bond, 0-1-3-4) plus an **aromatic-adjacent**
    one (the anilide twist about N-C(aryl), 1-3-4-5).  It is the acetamido
    head of paracetamol with the ring hydroxyl removed, so it is a genuine
    fragment of a marketed drug rather than a model compound.  It stresses
    three things the project's own molecules do not: a conjugated, high
    barrier torsion (GAFF2 gives the amide a stiff 2-fold term), an aromatic
    carbon type (``ca``) in a driven quartet, and 19 atoms instead of 10-15.
    The two driven central bonds (C-N and N-C(aryl)) **share the nitrogen**,
    which is a coupling topology neither butanol nor CH3CH2SSCH2OH has.
    No driven torsion lies *in* the ring, so the DESIGN 11.3 refusal does not
    apply.

**ethylene glycol** (1,2-ethanediol, ``OCCO``), ``d = 3``
    The heteroatom-rich case: two of its four heavy atoms are oxygen, all
    three rotatable torsions are driven (H-O-C-C, O-C-C-O, C-C-O-H) and the
    surface is dominated by an intramolecular O-H...O hydrogen bond, i.e. by
    exactly the non-bonded physics an additive torsion series cannot see and
    must absorb.  It is also small enough (10 atoms) that the full
    ``12^3 = 1728`` node grid is affordable at ``n_starts = 4``, which is what
    makes a *second* ``d = 3`` data point possible at all -- the project's
    entire d=3 evidence currently rests on one molecule whose grid is
    "improved but NOT clean".

Both are **achiral with no stereocentre**, so ``E(-phi) = E(phi)`` holds
node-for-node and the mirror-symmetry guard of
``tests/test_ground_truth_quality.py`` -- the cheapest detector of a bad
relaxed scan, and the one that needs no reference recomputation -- applies to
both grids.

**acetanilide24** (pre-audit item 9c), ``d = 2``, 24 deg
    A third entry, and the same molecule as ``acetanilide`` in every field
    but ``step_deg``.  Item 7 recommended rebuilding at 24 deg -- the
    coarsest step that aliases none of the ``gaff`` basis -- and did not do
    it; item 9b then found acetanilide to be the one molecule of four whose
    exported force field is thermally unfaithful in MD.  This grid is that
    rebuild.  It is a separate entry rather than a change to the first so
    that every published 30 deg number stays reproducible and the pair is a
    controlled experiment: the two runs produced bit-identical GAFF2
    topologies (same atom order, ``max |dq| = 0``, identical frcmod), so the
    grid step is the only difference between them.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Dict, Tuple

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

#: where the item 7 grids live.  **A subdirectory on purpose**: the guards in
#: ``tests/test_ground_truth_quality.py`` are parametrized over
#: ``loader.available()``, which scans only the top level of
#: ``benchmarks/ground_truth/``, and two of them
#: (``test_shipped_grid_is_multi_start_and_the_old_one_is_kept``) require every
#: grid found there to also have a superseded *single-start* twin in
#: ``singlestart/``.  A new grid dropped next to the three shipped ones would
#: therefore fail a test for a reason that has nothing to do with its quality.
#: ``load_ground_truth(name, root=UNSEEN_DIR)`` reads these, and
#: ``tests/test_unseen_grids.py`` applies the same guards explicitly.
UNSEEN_DIR = os.path.join(REPO, "benchmarks", "ground_truth", "unseen")

#: The ETKDG seed ``topology.prepare_molecule`` embeds a SMILES with, and the
#: seed ``MoleculeContext.from_smiles`` must be given to reproduce that atom
#: order.
TEMPLATE_SEED = 0xF00D


@dataclass(frozen=True)
class UnseenMolecule:
    """One item 7 molecule: what to hand the CLI, verbatim."""

    name: str
    smiles: str
    dihedrals: Tuple[Tuple[int, int, int, int], ...]
    labels: Tuple[str, ...]
    step_deg: float
    note: str = ""

    @property
    def d(self) -> int:
        return len(self.dihedrals)

    @property
    def n_nodes(self) -> int:
        return int(round(360.0 / self.step_deg)) ** self.d

    @property
    def cli_dihedrals(self) -> str:
        """The ``--dihedrals`` string, as typed."""
        return ";".join(",".join(str(i) for i in q) for q in self.dihedrals)

    @property
    def cli_labels(self) -> str:
        return ",".join(self.labels)


MOLECULES: Dict[str, UnseenMolecule] = {
    "acetanilide": UnseenMolecule(
        name="acetanilide",
        smiles="CC(=O)Nc1ccccc1",
        dihedrals=((0, 1, 3, 4), (1, 3, 4, 5)),
        labels=("C-C-N-C", "C-N-C-C"),
        step_deg=30.0,
        note="N-phenylacetamide: amide omega (C-N) + anilide twist (N-Car). "
             "19 atoms, aromatic ca type in a driven quartet, both central "
             "bonds share the nitrogen.",
    ),
    # The same molecule, the same torsions, the same atom order -- only the
    # grid step differs.  **A second entry instead of a mutation of the first**
    # so that every published 30 deg number stays reproducible and the two
    # grids can be compared node-blind.
    #
    # Why it exists (pre-audit item 9c): the 30 deg grid aliases ``n = 6``
    # (``6 * 30 = 180``, so ``sin(6 phi) = 0`` at every node), the exported
    # ``shared`` model carries 10-16 kcal/mol of ``n = 6`` amplitude across
    # four quartets, and acetanilide is the one molecule of four whose fitted
    # force field is thermally **unfaithful** in MD -- 354 K sustained mean at
    # a 300 K target, ridge or no ridge.  24 deg is the coarsest alias-free
    # step for the ``gaff`` basis ``{1,2,3,4,6}`` (DESIGN 3.9: 5, 10, 12, 15,
    # 18, 20, 24 are clean; 30, 36, 40, 45, 60 alias), so this grid tests
    # whether the alias is the cause.  ``15^2 = 225`` nodes against ``12^2 =
    # 144``.
    "acetanilide24": UnseenMolecule(
        name="acetanilide24",
        smiles="CC(=O)Nc1ccccc1",
        dihedrals=((0, 1, 3, 4), (1, 3, 4, 5)),
        labels=("C-C-N-C", "C-N-C-C"),
        step_deg=24.0,
        note="acetanilide again at the coarsest ALIAS-FREE step for the gaff "
             "basis (DESIGN 3.9: 24 deg, 15^2 = 225 nodes). Same SMILES, same "
             "driven quartets and same atom order as `acetanilide`; only the "
             "step differs, so the pair isolates what the n=6 alias of a 30 "
             "deg grid costs.",
    ),
    # Item 9c, second half.  24 deg removed the alias but did NOT fix the
    # grid: ``acetanilide24`` fails the mirror guard at 1.0049 kcal/mol RMS
    # from 5 of 225 nodes, worse than the 30 deg grid's 0.4805 from 2 of 144,
    # so the alias and the branch error stayed confounded.  The worst node is
    # 9.756 kcal/mol above its mirror while the largest branch gap the
    # generator recorded anywhere is 4.126 -- i.e. at that node all four
    # starts landed on the upper branch and the generator had no signal.  The
    # obvious response is more starts, which is what this entry is: the same
    # molecule, the same alias-free step, ``n_starts = 8``.  A third entry
    # again, so that the 4-start grid stays on disk and the pair isolates the
    # start count.
    "acetanilide24s8": UnseenMolecule(
        name="acetanilide24s8",
        smiles="CC(=O)Nc1ccccc1",
        dihedrals=((0, 1, 3, 4), (1, 3, 4, 5)),
        labels=("C-C-N-C", "C-N-C-C"),
        step_deg=24.0,
        note="acetanilide at the alias-free 24 deg step with n_starts=8 "
             "instead of the shipped 4. Same SMILES, same driven quartets, "
             "same atom order and same step as `acetanilide24`; only the "
             "number of conformer starts differs, so the pair measures what "
             "DESIGN 4.1's start count buys on the one molecule whose branch "
             "selection fails.",
    ),
    "glycol": UnseenMolecule(
        name="glycol",
        smiles="OCCO",
        dihedrals=((4, 0, 1, 2), (0, 1, 2, 3), (1, 2, 3, 9)),
        labels=("H-O-C-C", "O-C-C-O", "C-C-O-H"),
        step_deg=30.0,
        note="1,2-ethanediol: every rotatable torsion is driven, so the "
             "surface is a genuine d=3 projection with no hidden rotamer; "
             "dominated by the intramolecular O-H...O hydrogen bond.",
    ),
}
