# topology -- molecule prep, inventory and export

Everything downstream and upstream of the fit: molecule preparation, the
torsion inventory the `shared` design matrix consumes, writing an frcmod for
**several** fitted quartets at once, rebuilding AMBER/GROMACS/OpenMM
topologies, and verifying that what AMBER ends up assigning is what was fitted.

**The usual sequence**

```python
prep = topology.prepare_molecule("CCCCO", "work/")          # antechamber, parmchk2, tleap
specs = topology.resolve_dihedral_specs(prep.topology, raw)  # atom types, ring flags
inventory = topology.build_torsion_inventory(prep.topology, specs)
update = topology.update_frcmod(prep.frcmod, result.parameter_sets,
                                "updated.frcmod", inventory=inventory,
                                mol2_file=prep.mol2, dihedrals=specs)
files = topology.generate_all(prep.mol2, "updated.frcmod", "topology/")
```

**Things that bite, all handled here**

* **`PN` signs.** A multi-term series written with all-**positive** `PN` is read
  as several terms by `tleap` but as **one** by ParmEd -- and the GROMACS and
  OpenMM exports both go *through* ParmEd, so a wrong sign silently truncates
  them while the prmtop looks correct. All but the last term of a type carries a
  negative `PN`.
* **Wildcards do not override `gaff2.dat`.** A wildcard zero can be *appended*
  as an extra term rather than replacing one, so zeroing needs an explicit
  specific zero line per molecular quartet. Without a torsion inventory that set
  is unknowable, which is why `update_frcmod` **warns loudly** when called
  without one.
* **`tleap` can exit 0 after a `Fatal Error`.** The log banner, `Errors = N`
  and the expected output files are all checked.
* **`PK = 0` records survive into the prmtop, and must** -- AMBER builds its
  1-4 pair list from the dihedral list.

**The zeroing invariant.** `FrcmodUpdate.zeroed_quartets` and
`TorsionInventory.zero_targets()` exist so that the set of quartets the MM side
zeroes can be compared, **as sets**, with the set the frcmod zeroes. If they
differ, the fitted series silently absorbs the difference. See
[Methods](../methods.md#the-type-level-zeroing-invariant).

**Verification.** `verify_frcmod_round_trip`, `amber_torsion_parameter_sets`,
`prmtop_torsion_energy`, `analytic_torsion_energy` and
`torsion_energy_at_angles` close the loop. Compare **relative** energies: the
measured agreement between OpenMM's torsion force and the analytic series is
1.02e-06 kcal/mol on relative energies against a 1e-4 target.

## API reference

::: parametrizani2.topology
    options:
      show_root_heading: true
      heading_level: 2
      members_order: source
      show_signature_annotations: true
      separate_signature: true
      docstring_style: numpy
