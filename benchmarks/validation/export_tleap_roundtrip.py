"""Does AMBER's own reader accept the wider PK/PHASE fields? (DESIGN 3.8h)

Run:
    /Users/pabloarantes/miniforge3/envs/parametrizani2/bin/python \
        benchmarks/validation/export_tleap_roundtrip.py

CPU only, no seeds (deterministic). Expected, 2026-12-01: tleap exit 0 with
Errors = 0; 26/26 DIHE records recovered; worst PK delta 4.6e-08 kcal/mol,
worst PHASE delta 1.5e-04 deg -> format-safe.

`tleap` is NOT on PATH unless the env is activated; this calls the env's
binary by absolute path, which is why an earlier agent reported it as
unavailable.


The precision *gain* of 7 decimals was already measured without tleap
(reference config 1.27e-03 -> 8.08e-06). What was never checked is whether
tleap -- not our parser -- still reads the record. This drives the real
shipping writer, `topology.format_dihe_line`, at the proposed setting and
hands the result to the real tleap.
"""
import os, re, subprocess, sys, tempfile

REPO = "/Users/pabloarantes/Downloads/ParametrizANI2"
sys.path.insert(0, REPO)
from parametrizani2.topology import format_dihe_line

HERE = os.environ.get("PANI2_SCRATCH") or tempfile.mkdtemp(prefix="pani2_tleap_")
ENV = "/Users/pabloarantes/miniforge3/envs/parametrizani2"
SRC = f"{REPO}/benchmarks/md_populations/exported/butanol_fitted_ridge.frcmod"
LIB = f"{REPO}/benchmarks/md_populations/work/butanol/amber_fitted_ridge/butanol_fitted_ridge.lib"
MOL2 = f"{REPO}/benchmarks/ground_truth/work/butanol/butanol.mol2"

PK_DEC, PHASE_DEC = 7, 6

# ---- 1. read the shipped frcmod, widen every DIHE record deterministically
lines = open(SRC).read().splitlines()
out, expect, in_dihe = [], [], False
for ln in lines:
    if ln.strip() == "DIHE":
        in_dihe = True; out.append(ln); continue
    if in_dihe and (not ln.strip() or ln.strip() in ("IMPROPER", "NONBON")):
        in_dihe = False
    if in_dihe and "-" in ln[:11]:
        types = ln[:11]
        rest = ln[11:].split()
        idivf, pk, phase, pn = int(rest[0]), float(rest[1]), float(rest[2]), float(rest[3])
        # put real digits in the places 4 decimals cannot hold
        pk_w = pk + 1.234567e-5
        ph_w = phase + 5.4321e-5
        quartet = [t.strip() for t in re.split(r"-", types.strip())]
        new = format_dihe_line(quartet, idivf, pk_w, ph_w, pn,
                               comment="roundtrip probe",
                               pk_decimals=PK_DEC, phase_decimals=PHASE_DEC)
        out.append(new)
        expect.append((tuple(quartet), idivf, pk_w, ph_w, pn))
    else:
        out.append(ln)

frc = os.path.join(HERE, "wide.frcmod")
open(frc, "w").write("\n".join(out) + "\n")
print(f"wrote {len(expect)} widened DIHE records at {PK_DEC}/{PHASE_DEC} decimals")
print("sample:\n  " + "\n  ".join(out[7:10]))

# ---- 2. real tleap
prm = os.path.join(HERE, "wide.prmtop")
inp = os.path.join(HERE, "wide.inpcrd")
leapin = os.path.join(HERE, "wide.in")
open(leapin, "w").write(f"""source leaprc.gaff2
loadamberparams {frc}
loadoff {LIB}
SYS = loadmol2 {MOL2}
check SYS
saveamberparm SYS {prm} {inp}
quit
""")
r = subprocess.run([f"{ENV}/bin/tleap", "-f", leapin], cwd=HERE,
                   capture_output=True, text=True)
log = r.stdout + r.stderr
bad = [l for l in log.splitlines()
       if re.search(r"error|fatal|could not|not found|warning", l, re.I)]
print(f"\ntleap exit={r.returncode}  prmtop written={os.path.exists(prm)}")
print("tleap complaints:", len(bad))
for l in bad[:12]:
    print("   ", l.strip())

if not os.path.exists(prm):
    sys.exit("FAIL: tleap did not write a prmtop")

# ---- 3. read it back with ParmEd and compare
import parmed
p = parmed.load_file(prm)
got = {}
for d in p.dihedrals:
    key = tuple(str(a.type) for a in (d.atom1, d.atom2, d.atom3, d.atom4))
    got.setdefault((key, abs(round(d.type.per))), []).append((d.type.phi_k, d.type.phase))

worst_pk = worst_ph = 0.0
checked = 0
for quartet, idivf, pk_w, ph_w, pn in expect:
    for key in ((quartet, abs(round(pn))), (tuple(reversed(quartet)), abs(round(pn)))):
        if key in got:
            for (phi_k, phase) in got[key]:
                # prmtop stores PK already divided by IDIVF
                dpk = abs(phi_k - pk_w / idivf)
                dph = abs(((phase - ph_w) + 180) % 360 - 180)
                if dpk < 1e-3 and dph < 1e-3:
                    worst_pk = max(worst_pk, dpk); worst_ph = max(worst_ph, dph)
                    checked += 1
                    break
            break

print(f"\nmatched {checked}/{len(expect)} records in the prmtop")
print(f"worst |PK  written - PK  in prmtop| = {worst_pk:.3e} kcal/mol")
print(f"worst |PHASE written - PHASE prmtop| = {worst_ph:.3e} deg")
tol = 10 ** (-(PK_DEC - 1))
print(f"\nVERDICT: {'format-safe' if worst_pk < tol and checked else 'NOT SAFE'}"
      f" (tolerance {tol:.0e})")
