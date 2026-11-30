#!/bin/sh
# Auditor H -- "does the documentation work?"  Every command below was actually run
# on 2026-11-30. Re-run top to bottom to reproduce audit/findings_H.md.
#
# NOTE ON THE SHELL: this script is /bin/sh on purpose. The interactive session was
# zsh, where an unquoted "$flags" does NOT word-split; two early loop-driven results
# were false failures for that reason and were re-run individually. Keep flags literal.

set -u

# ---------------------------------------------------------------- 0. environment
# A private env, cloned so that `pip install -e .` cannot shadow parametrizani2
# for the other eight auditors running against the shared env.
/Users/pabloarantes/miniforge3/bin/conda create -y -n pani2-audit-h --clone pani2-audit

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENMM_CPU_THREADS=1
export AMBERHOME=/Users/pabloarantes/miniforge3/envs/pani2-audit-h
export PATH="$AMBERHOME/bin:$PATH"
export PYTHONHASHSEED=0

LOG=/tmp/pani2_h/logs
mkdir -p "$LOG"

# Two clean checkouts: one to install into, one never installed (for the tip-box claim).
mkdir -p /tmp/pani2_h
git clone -b audit /Users/pabloarantes/Downloads/ParametrizANI2 /tmp/pani2_h/checkout
git clone -b audit /Users/pabloarantes/Downloads/ParametrizANI2 /tmp/pani2_h/bare_clone

# ------------------------------------------- 1. BEFORE installing: the tip-box claim
# docs/quickstart.md:49-52 -- "In a bare checkout that was never installed, every
# command on this page also works as `python -m parametrizani2 ...`".
cd /tmp && "$AMBERHOME/bin/python" -c "import parametrizani2" 2>&1 | tail -1   # must be ModuleNotFoundError
cd /tmp/pani2_h/bare_clone && "$AMBERHOME/bin/python" -m parametrizani2 info

# ------------------------------------------------------- 2. docs/installation.md
cd /tmp/pani2_h/checkout
pip install -e .                      # Step 2, installation.md:28
which parametrizani2                  # installation.md:31 -- the console script
# Confirm the SHARED env was not touched:
ls /Users/pabloarantes/miniforge3/envs/pani2-audit/bin/ | grep -i parametriz || echo "shared env clean"
pip install -e ".[plots]"             # installation.md:59
pip install -e ".[test]"              # installation.md:60 / :111
# pip install -e ".[docs]"            # installation.md:61 -- NOT RUN (must not install mkdocs)
parametrizani2 info                   # installation.md:70 / quickstart.md:10
parametrizani2 info --defaults        # installation.md:75
parametrizani2 info --defaults --json # methods.md:303
pytest -q -m "not slow"               # installation.md:120
pytest -q                             # installation.md:112
# mkdocs serve / mkdocs build         # installation.md:137-138 -- NOT RUN, mkdocs absent

# ----------------------------------------------------------- 3. docs/quickstart.md
cd /tmp/pani2_h/work 2>/dev/null || { mkdir -p /tmp/pani2_h/work; cd /tmp/pani2_h/work; }

# quickstart.md:30 -- the dry run
parametrizani2 fit --smiles "CCCCO" --dihedrals "0,1,2,3;1,2,3,4" --dry-run

# quickstart.md:25 -- the alternate --dihedrals spelling
parametrizani2 fit --smiles "CCCCO" --dihedrals "0-1-2-3 1-2-3-4" --dry-run --out /tmp/pani2_h/work/alt_syntax

# quickstart.md:18-22 -- THE HEADLINE COMMAND, every default. 1135 s, 300 points,
# stop reason "hard cap on points reached", converged: False.
parametrizani2 fit --smiles "CCCCO" --dihedrals "0,1,2,3;1,2,3,4" --out run_butanol

# quickstart.md:79-81 -- resume (12 s, 300 -> 300 points, no chemistry repeated)
parametrizani2 fit --smiles "CCCCO" --dihedrals "0,1,2,3;1,2,3,4" --out run_butanol --resume

# quickstart.md:88-97 -- the three refit spellings
parametrizani2 refit --store run_butanol/store --out refit_symmetric --phase-mode symmetric
parametrizani2 refit --store run_butanol/store --out refit_cheap --cv-tol 0.05
parametrizani2 refit --store run_butanol/store --out refit_full --term-search none

# quickstart.md:105 -- FAILS via the console script, from ANY directory including the repo root
parametrizani2 ground-truth --list ; echo "exit=$?"
cd /tmp/pani2_h/checkout && parametrizani2 ground-truth --list ; echo "exit=$? (still 1, in the repo root)"
# the two undocumented workarounds:
PYTHONPATH=. parametrizani2 ground-truth --list
python -m parametrizani2 ground-truth --list

# quickstart.md:116-117 and :140-142 -- via python -m, from the repo root
python -m parametrizani2 refit --ground-truth butanol --out /tmp/pani2_h/work/refit_gt
python -m parametrizani2 plot  --ground-truth butanol --out /tmp/pani2_h/work/figs
python -m parametrizani2 plot  --ground-truth ccssco  --out /tmp/pani2_h/work/figs3 --slice-dim 2 --n-slices 5
python -m parametrizani2 plot  --convergence study.json --which convergence --out /tmp/pani2_h/work/figs ; echo "exit=$? -- study.json is never produced by any documented command"

# quickstart.md:133-135 -- the nominal-mode claim (0.3951 kcal/mol / 15 params)
python -m parametrizani2 refit --ground-truth butanol --design-mode nominal --out /tmp/pani2_h/work/refit_nominal --no-plots

# quickstart.md:151 figure table says "parameters"; the real --which name is "params"
python -m parametrizani2 plot --ground-truth butanol --which parameters --out /tmp/pani2_h/work/figs_pn ; echo "exit=$?"
python -m parametrizani2 plot --ground-truth butanol --which params     --out /tmp/pani2_h/work/figs_pn2 ; echo "exit=$?"

# quickstart.md:156-199 and index.md:79-97 -- the documented Python blocks, verbatim
sed -n '/^import numpy as np/,/^plots.save_figure/p' docs/quickstart.md > "$LOG/qs7_block.py"
python -I "$LOG/qs7_block.py" ; echo "exit=$? -- NameError: my_factory"
sed -n '/^from parametrizani2 import fitting, plots, topology/,/^fig = plots.surface_panels/p' docs/index.md > "$LOG/idx_block.py"
python -I "$LOG/idx_block.py" ; echo "exit=$? -- NameError: points"

# ------------------------------------------- 4. claims the docs make about behaviour
# docs/limitations.md:8-11 -- the ring refusal. dry-run misses it; the real run enforces it.
parametrizani2 fit --smiles "C1CCCCC1" --dihedrals "0,1,2,3;1,2,3,4" --dry-run --out /tmp/pani2_h/work/ring_dry ; echo "exit=$? (0 -- not caught)"
parametrizani2 fit --smiles "C1CCCCC1" --dihedrals "0,1,2,3;1,2,3,4" --max-points 2 --n-min 2 --out /tmp/pani2_h/work/ring_real ; echo "exit=$? (1 -- RingPolicyError, after tleap)"

# quickstart.md:42-47 -- "a configuration error costs a second rather than an hour"
parametrizani2 fit --smiles "CCCCO" --dihedrals "0,1,2,3;1,2,3,4" --reference totally_bogus_backend --dry-run --out /tmp/pani2_h/work/dr_bogus ; echo "exit=$? (0 -- stage reference reported ok)"
parametrizani2 fit --smiles "CCCCO" --dihedrals "0,1,2,3;1,2,3,4" --reference totally_bogus_backend --max-points 1 --n-min 1 --out /tmp/pani2_h/work/bogus_real ; echo "exit=$? (1 -- only after antechamber/parmchk2/tleap)"

# re-running into an existing --out without --resume
parametrizani2 fit --smiles "CCCCO" --dihedrals "0,1,2,3;1,2,3,4" --out run_butanol ; echo "exit=$?"

# ground-truth --info for all three grids (the current GAFF2 baselines)
cd /tmp/pani2_h/checkout
python -m parametrizani2 ground-truth --info butane  --out /tmp/pani2_h/work/gt_butane
python -m parametrizani2 ground-truth --info butanol --out /tmp/pani2_h/work/gt_butanol
python -m parametrizani2 ground-truth --info ccssco  --out /tmp/pani2_h/work/gt_ccssco

# --------------------------------------------------- 5. static checks on the docs
# the real default sampling mode and cv_tol
python -c "from parametrizani2.sampling import SamplingSettings; from parametrizani2.types import FitSettings; print(SamplingSettings().mode, FitSettings().cv_tol)"

# sampling.md:97-103 -- the documented alias snippet
python -c "
from parametrizani2 import sampling
r = sampling.alias_report(30.0, (1,2,3,4,6)); print(r.clean); print(r.message())
print(sampling.coarsest_alias_free_step((1,2,3,4,6)), sampling.coarsest_alias_free_step((1,2,3,4,5)))"

# every option the docs name, against every option the CLI has
for s in info fit refit plot ground-truth; do parametrizani2 $s --help > "$LOG/help_$s.txt" 2>&1; done
parametrizani2 --help > "$LOG/help_main.txt" 2>&1
grep -rhoE '\-\-[a-z0-9][a-z0-9-]+' docs/ README.md | sort -u > "$LOG/doc_opts.txt"
cat "$LOG"/help_*.txt | grep -ohE '\-\-[a-z0-9][a-z0-9-]+' | sort -u > "$LOG/cli_opts.txt"
echo "--- documented but absent from the CLI (expect none) ---"; comm -23 "$LOG/doc_opts.txt" "$LOG/cli_opts.txt"
echo "--- in the CLI, never in the docs ---";                     comm -13 "$LOG/doc_opts.txt" "$LOG/cli_opts.txt"

# superseded numbers still printed in the docs
for v in 0.0705 0.7538 3.1982 0.3938 0.3254 0.3483 0.3951 146583.3330 1e8 "N = 22"; do
  echo "--- $v ---"; grep -rn -- "$v" docs/ README.md
done

# mkdocs.yml nav vs the files that exist; mkdocstrings refs vs the modules
grep -rhn '^:::' docs/api/*.md | sed 's/^[0-9]*://;s/^::: *//' | sort
for f in docs/api/*.md; do echo "$(grep -c '^:::' "$f")  $f"; done

# every API name and keyword the docs use (see audit/H_api_names.py)
python /Users/pabloarantes/Downloads/ParametrizANI2/audit/H_api_names.py

# ------------------------------------------------------------------- 6. clean up
rm -rf /tmp/pani2_h
# the conda env pani2-audit-h is deliberately LEFT IN PLACE for the owner.
