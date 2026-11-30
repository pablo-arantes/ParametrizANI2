"""Auditor H: does every API name and keyword argument the docs use actually exist?

Checks the identifiers written in docs/quickstart.md section 7, docs/index.md's
quick example, docs/sampling.md's snippet and the objects named in methods.md /
limitations.md.  Introspection only -- it imports nothing from tests/ or
benchmarks/.  Result: 24 of 24 resolve, every documented keyword present.
"""
import inspect, json

from parametrizani2 import driver, fitting, plots, sampling, store, topology, types

results = {}


def check(label, obj, kwargs=()):
    sig = inspect.signature(obj)
    missing = [k for k in kwargs if k not in sig.parameters]
    print(("  OK      " if not missing else "  KWMISS  ") + label +
          (f"  missing_kw={missing}" if missing else ""))
    results[label] = {"exists": True, "missing_kw": missing, "sig": str(sig)}


def has(label, mod, name, kwargs=()):
    if not hasattr(mod, name):
        print("  MISSING " + label)
        results[label] = {"exists": False}
        return
    check(label, getattr(mod, name), kwargs)


print("--- docs/quickstart.md section 7 ---")
has("topology.prepare_molecule", topology, "prepare_molecule")
has("topology.resolve_dihedral_specs", topology, "resolve_dihedral_specs")
has("topology.build_torsion_inventory", topology, "build_torsion_inventory")
has("topology.update_frcmod", topology, "update_frcmod", ("inventory", "mol2_file", "dihedrals"))
has("topology.generate_all", topology, "generate_all", ("formats",))
has("types.DihedralSpec", types, "DihedralSpec", ("indices",))
has("types.FitSettings", types, "FitSettings")
has("driver.ActiveLoop", driver, "ActiveLoop")
has("driver.ActiveLoopSettings", driver, "ActiveLoopSettings", ("n_workers",))
has("driver.make_fitter", driver, "make_fitter", ("quartet_keys", "settings"))
has("sampling.Sampler", sampling, "Sampler")
has("sampling.SamplingSettings", sampling, "SamplingSettings")
has("store.PointStore.open_or_create", store.PointStore, "open_or_create", ("meta", "natoms"))
has("fitting.build_fit_data", fitting, "build_fit_data")
has("fitting.fit", fitting, "fit", ("specs",))
has("plots.parameter_series", plots, "parameter_series")
has("plots.save_figure", plots, "save_figure")

print("--- docs/index.md quick example ---")
has("fitting.to_frcmod", fitting, "to_frcmod")
has("plots.surface_panels", plots, "surface_panels")

print("--- docs/sampling.md ---")
has("sampling.alias_report", sampling, "alias_report")
has("sampling.coarsest_alias_free_step", sampling, "coarsest_alias_free_step")

print("--- objects named in methods.md / limitations.md ---")
has("topology.TorsionInventory", topology, "TorsionInventory")
has("topology.FrcmodUpdate", topology, "FrcmodUpdate")
has("types.wrap_deg", types, "wrap_deg")

print("ActiveLoop.__init__ params:", sorted(inspect.signature(driver.ActiveLoop.__init__).parameters))
print("TorsionInventory.zero_targets:", hasattr(topology.TorsionInventory, "zero_targets"))
print("FrcmodUpdate.zeroed_quartets:", "zeroed_quartets" in getattr(topology.FrcmodUpdate, "__annotations__", {}))
print("DihedralSpec.quartet_key:", hasattr(types.DihedralSpec, "quartet_key")
      or "quartet_key" in getattr(types.DihedralSpec, "__annotations__", {}))

print(json.dumps({"n_checked": len(results),
                  "n_resolved": sum(1 for v in results.values() if v["exists"]),
                  "n_with_missing_kw": sum(1 for v in results.values() if v.get("missing_kw"))},
                 indent=1))
