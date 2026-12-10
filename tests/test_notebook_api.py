"""Every name the notebook and the docs use must exist in the code.

``tests/test_notebook.py`` checks that the Colab notebook is a well-formed
notebook whose cells parse. It cannot see a renamed function, a dropped
keyword or a removed result attribute: the notebook is never executed in CI
(it needs a Colab runtime and the published repository), so drift between it
and the package is silent until a user hits it.

This file resolves the notebook statically against the installed code:

* every ``import`` / ``from ... import`` of ``parametrizani2`` names something
  that exists;
* every ``module.attr`` and ``Class.attr`` chain resolves;
* every keyword argument passed to a package function or class is one it
  declares (``**kwargs`` excepted), and no call passes too many positionals;
* every attribute read off a package object whose type is known -- from a
  constructor, or from a return / field annotation -- exists on that type;
* the engine context the notebook hands the three chemistry factories is the
  one ``parametrizani2 fit`` hands them, and every user-facing knob in it is a
  parameter some factory actually names (the factories take ``**_unused``, so
  a misspelt knob would otherwise be dropped without a word);
* every ``parametrizani2`` command line in the notebook, ``README.md`` and
  ``docs/`` names a real subcommand and only flags that subcommand accepts,
  and a fenced command with no placeholder parses in full.

The same resolver is run over the Python block of ``docs/quickstart.md``.
"""

from __future__ import annotations

import ast
import collections.abc
import dataclasses
import functools
import glob
import importlib
import inspect
import json
import os
import re
import shlex
import sys
import textwrap
import typing

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOTEBOOK = os.path.join(REPO, "notebooks", "ParametrizANI2.ipynb")
QUICKSTART = os.path.join(REPO, "docs", "quickstart.md")
PKG = "parametrizani2"
PUBLISHED_URL = "git+https://github.com/pablo-arantes/ParametrizANI2.git"

pytestmark = pytest.mark.skipif(
    not os.path.exists(NOTEBOOK), reason=f"{NOTEBOOK} is not in this checkout"
)


# --------------------------------------------------------------------------
# sources
# --------------------------------------------------------------------------


def _strip_magics(source: str) -> str:
    return "\n".join("pass  # magic" if l.lstrip().startswith(("!", "%")) else l
                     for l in source.splitlines())


@functools.lru_cache(maxsize=None)
def _notebook() -> dict:
    with open(NOTEBOOK) as fh:
        return json.load(fh)


def _code_cells():
    return [(i, "".join(c["source"])) for i, c in enumerate(_notebook()["cells"])
            if c["cell_type"] == "code"]


def _doc_files():
    out = [os.path.join(REPO, "README.md")]
    out += sorted(glob.glob(os.path.join(REPO, "docs", "**", "*.md"),
                            recursive=True))
    return [p for p in out if os.path.isfile(p)]


def _fenced(text: str, langs) -> typing.List[str]:
    blocks = re.findall(r"^\s*```(\w*)[^\n]*\n(.*?)^\s*```", text,
                        flags=re.S | re.M)
    return [textwrap.dedent(body) for lang, body in blocks if lang in langs]


# --------------------------------------------------------------------------
# a small static resolver
# --------------------------------------------------------------------------


def _is_ours(obj) -> bool:
    mod = getattr(obj, "__module__", None) or getattr(obj, "__name__", "") or ""
    return mod == PKG or mod.startswith(PKG + ".")


def _name(obj) -> str:
    return getattr(obj, "__qualname__", None) or getattr(obj, "__name__", repr(obj))


def _eval_hint(hint, namespace):
    if isinstance(hint, str):
        try:
            return eval(hint, dict(namespace))  # noqa: S307 - annotations only
        except Exception:  # noqa: BLE001
            return None
    return hint


def _return_hint(func):
    target = getattr(func, "__func__", func)
    ann = getattr(target, "__annotations__", {}).get("return")
    return _eval_hint(ann, getattr(target, "__globals__", {}))


def _field_hint(cls, attr):
    for klass in cls.__mro__:
        ann = klass.__dict__.get("__annotations__", {})
        if attr in ann:
            return _eval_hint(ann[attr], vars(sys.modules[klass.__module__]))
    return None


def _unwrap(hint):
    if typing.get_origin(hint) is typing.Union:
        args = [a for a in typing.get_args(hint) if a is not type(None)]
        return _unwrap(args[0]) if len(args) == 1 else None
    return hint


def _as_class(hint):
    hint = _unwrap(hint)
    return hint if inspect.isclass(hint) and _is_ours(hint) else None


_SEQUENCES = (list, tuple, set, frozenset, collections.abc.Sequence,
              collections.abc.Iterable, collections.abc.Iterator)


def _element_class(hint):
    hint = _unwrap(hint)
    if typing.get_origin(hint) in _SEQUENCES and typing.get_args(hint):
        return _as_class(typing.get_args(hint)[0])
    return None


@functools.lru_cache(maxsize=None)
def _self_assigned(klass) -> frozenset:
    """``self.X`` targets anywhere in a class body: its instance attributes."""
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(klass)))
    except (OSError, TypeError, SyntaxError):
        return frozenset()
    names = set()
    for node in ast.walk(tree):
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            targets = [node.target]
        for t in targets:
            for sub in ast.walk(t):
                if (isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name)
                        and sub.value.id == "self"):
                    names.add(sub.attr)
    return frozenset(names)


def _instance_has(cls, attr) -> bool:
    if hasattr(cls, attr):
        return True
    if dataclasses.is_dataclass(cls) and attr in {f.name for f in dataclasses.fields(cls)}:
        return True
    for klass in cls.__mro__:
        if "__getattr__" in klass.__dict__ and klass is not object:
            return True
        if attr in klass.__dict__.get("__annotations__", {}):
            return True
        if attr in getattr(klass, "__slots__", ()):
            return True
        if _is_ours(klass) and attr in _self_assigned(klass):
            return True
    return False


class Resolver(ast.NodeVisitor):
    """Walks source in order, tracking what each name is bound to.

    ``env`` maps a name to a package object (module, class, function); ``types``
    maps a name to ``("inst", cls)`` or ``("hint", typing-hint)`` for values
    whose type is known. Anything else is left alone: the check is on what can
    be resolved, never a guess.
    """

    def __init__(self, where: str):
        self.where = where
        self.env: dict = {}
        self.types: dict = {}
        self.errors: dict = {}           # ordered, de-duplicated
        self.checked: set = set()
        self.line_offset = 0

    # -- bookkeeping
    def err(self, node, msg):
        self.errors.setdefault(
            f"{self.where} line {getattr(node, 'lineno', 0) + self.line_offset}: {msg}")

    def run(self, source: str, label: str = ""):
        tree = ast.parse(source)
        self.where_saved, self.where = self.where, (label or self.where)
        self.visit(tree)
        self.where = self.where_saved

    # -- imports
    def visit_Import(self, node):
        for a in node.names:
            if a.name.split(".")[0] != PKG:
                continue
            try:
                mod = importlib.import_module(a.name)
            except ImportError as exc:
                self.err(node, f"import {a.name}: {exc}")
                continue
            self.checked.add(a.name)
            key = a.asname or PKG
            self.env[key] = mod if a.asname else importlib.import_module(PKG)
            self.types.pop(key, None)

    def visit_ImportFrom(self, node):
        if node.level or not node.module or node.module.split(".")[0] != PKG:
            return
        try:
            mod = importlib.import_module(node.module)
        except ImportError as exc:
            self.err(node, f"from {node.module} import ...: {exc}")
            return
        for a in node.names:
            if hasattr(mod, a.name):
                obj = getattr(mod, a.name)
            else:
                try:
                    obj = importlib.import_module(f"{node.module}.{a.name}")
                except ImportError:
                    self.err(node, f"`from {node.module} import {a.name}`: "
                                   "no such name")
                    continue
            key = a.asname or a.name
            self.env[key] = obj
            self.types.pop(key, None)
            self.checked.add(f"{node.module}.{a.name}")

    # -- expressions
    def resolve(self, node):
        if isinstance(node, ast.Name):
            if node.id in self.types:
                return self.types[node.id]
            if node.id in self.env:
                return ("obj", self.env[node.id])
            return None
        if isinstance(node, ast.IfExp):
            return self.resolve(node.body) or self.resolve(node.orelse)
        if isinstance(node, ast.Call):
            return self._resolve_call(node)
        if isinstance(node, ast.Attribute):
            return self._resolve_attr(node)
        return None

    def _resolve_attr(self, node):
        base = self.resolve(node.value)
        if base is None:
            return None
        kind, val = base
        if kind == "obj" and (inspect.ismodule(val)
                              or (inspect.isclass(val) and _is_ours(val))):
            if not hasattr(val, node.attr):
                if inspect.ismodule(val):
                    try:
                        return ("obj", importlib.import_module(
                            f"{val.__name__}.{node.attr}"))
                    except ImportError:
                        pass
                self.err(node, f"{_name(val)} has no attribute {node.attr!r}")
                return None
            self.checked.add(f"{_name(val)}.{node.attr}")
            return ("obj", getattr(val, node.attr))
        if kind == "inst":
            cls = val
            if not _instance_has(cls, node.attr):
                self.err(node, f"a {cls.__name__} has no attribute {node.attr!r}")
                return None
            self.checked.add(f"{cls.__name__}.{node.attr}")
            member = inspect.getattr_static(cls, node.attr, None)
            if isinstance(member, property):
                c = _as_class(_return_hint(member.fget))
                return ("inst", c) if c else None
            if callable(member) and not inspect.isclass(member):
                return ("bound", getattr(cls, node.attr))
            hint = _field_hint(cls, node.attr)
            c = _as_class(hint)
            if c:
                return ("inst", c)
            return ("hint", hint) if hint is not None else None
        return None

    def _resolve_call(self, node):
        fn = self.resolve(node.func)
        if fn is None:
            return None
        kind, val = fn
        if kind == "obj" and inspect.isclass(val) and _is_ours(val):
            self._check_call(node, val)
            return ("inst", val)
        if kind in ("obj", "bound") and callable(val) and _is_ours(val):
            self._check_call(node, val, bound=(kind == "bound"))
            hint = _return_hint(val)
            c = _as_class(hint)
            if c:
                return ("inst", c)
            return ("hint", hint) if hint is not None else None
        return None

    def _check_call(self, node, func, bound=False):
        try:
            sig = inspect.signature(func)
        except (TypeError, ValueError):
            return
        params = list(sig.parameters.values())
        if bound and params and params[0].name in ("self", "cls"):
            params = params[1:]
        self.checked.add(f"{_name(func)}()")
        if not any(p.kind is p.VAR_KEYWORD for p in params):
            names = {p.name for p in params
                     if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}
            for kw in node.keywords:
                if kw.arg is not None and kw.arg not in names:
                    self.err(node, f"{_name(func)}() takes no keyword {kw.arg!r}")
                elif kw.arg is not None:
                    self.checked.add(f"{_name(func)}({kw.arg}=)")
        if not any(p.kind is p.VAR_POSITIONAL for p in params) and \
                not any(isinstance(a, ast.Starred) for a in node.args):
            n_pos = sum(p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
                        for p in params)
            if len(node.args) > n_pos:
                self.err(node, f"{_name(func)}() takes at most {n_pos} positional "
                               f"argument(s); {len(node.args)} given")

    # -- visiting
    def visit_Attribute(self, node):
        self.resolve(node)
        self.generic_visit(node)

    def visit_Call(self, node):
        self.resolve(node)
        self.generic_visit(node)

    def _bind(self, target, res):
        if isinstance(target, ast.Name):
            self.env.pop(target.id, None)
            self.types.pop(target.id, None)
            if res and res[0] in ("inst", "hint"):
                self.types[target.id] = res
            elif res and res[0] == "obj":
                self.env[target.id] = res[1]
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                self._bind(elt, None)

    def _element(self, iter_node):
        res = self.resolve(iter_node)
        if res and res[0] == "hint":
            c = _element_class(res[1])
            return ("inst", c) if c else None
        return None

    def visit_Assign(self, node):
        self.visit(node.value)
        res = self.resolve(node.value)
        for t in node.targets:
            self._bind(t, res)

    def visit_For(self, node):
        self.visit(node.iter)
        self._bind(node.target, self._element(node.iter))
        for stmt in node.body + node.orelse:
            self.visit(stmt)

    def _comprehension(self, node, parts):
        saved = (dict(self.env), dict(self.types))
        for gen in node.generators:
            self.visit(gen.iter)
            self._bind(gen.target, self._element(gen.iter))
            for cond in gen.ifs:
                self.visit(cond)
        for part in parts:
            self.visit(part)
        self.env, self.types = saved

    def visit_ListComp(self, node):
        self._comprehension(node, [node.elt])

    visit_SetComp = visit_GeneratorExp = visit_ListComp

    def visit_DictComp(self, node):
        self._comprehension(node, [node.key, node.value])

    def visit_FunctionDef(self, node):
        saved = (dict(self.env), dict(self.types))
        for a in node.args.args + node.args.kwonlyargs:
            self.env.pop(a.arg, None)
            self.types.pop(a.arg, None)
        for stmt in node.body:
            self.visit(stmt)
        self.env, self.types = saved


def _run_notebook() -> Resolver:
    r = Resolver("notebook")
    for i, source in _code_cells():
        r.run(_strip_magics(source), label=f"notebook cell {i}")
    return r


# --------------------------------------------------------------------------
# the notebook's Python
# --------------------------------------------------------------------------


def test_every_package_name_the_notebook_uses_exists():
    r = _run_notebook()
    assert not r.errors, "\n".join(r.errors)
    # the check is not vacuous: these were all actually resolved
    for must in (
        "parametrizani2.cli._env_report", "parametrizani2.cli._load_ground_truth",
        "parametrizani2.cli._gaff2_comparison",
        "parametrizani2.cli._compute_gaff2_baseline",
        "topology.prepare_molecule", "topology.resolve_dihedral_specs",
        "topology.build_torsion_inventory", "topology.update_frcmod",
        "topology.generate_all", "fitting.build_fit_data", "fitting.fit",
        "fitting.to_frcmod", "sampling.SamplingSettings", "sampling.alias_report",
        "driver.ActiveLoop", "driver.make_fitter", "PointStore.open_or_create",
        "plots.surface_panels", "plots.sampled_points",
        "plots.parameter_series",
    ):
        assert any(c.endswith(must) for c in r.checked), f"{must} was never resolved"


def test_the_notebook_attribute_reads_were_actually_typed():
    """The attribute half is only as good as the types it could infer."""
    r = _run_notebook()
    typed = {c.split(".")[0] for c in r.checked
             if "." in c and c.split(".")[0][:1].isupper()}
    for cls in ("FitResult", "SamplingSettings", "ActiveLoopSettings",
                "ActiveLoop", "DriverResult", "IterationRecord",
                "TorsionInventory", "FitSettings", "MoleculePrep",
                "FrcmodUpdate", "DihedralSpec"):
        assert cls in typed, f"no attribute of a {cls} was resolved"
    for attr in ("FitResult.rmse_train", "FitResult.condition_number",
                 "DriverResult.history", "IterationRecord.rmse_cv",
                 "MoleculePrep.prmtop", "FrcmodUpdate.zeroed_quartets"):
        assert attr in r.checked, attr


PLANTED = '''
from parametrizani2 import fitting, topology, store
from parametrizani2.types import FitSettings, NoSuchThing
from parametrizani2 import driver as pani_driver
FIT = FitSettings(cv_toll=1.0)
fitting.fitt(1)
RESULT = fitting.fit(None, FIT, specz=None)
print(RESULT.rmse_trian)
PREP = topology.prepare_molecule("C", "x")
print(PREP.mol22)
S = store.PointStore.open_or_create("r", meta={}, natoms=3, bogus=1)
loop = pani_driver.ActiveLoop(2, fitter=None, computer_factory=None)
for rec in loop.run().history:
    print(rec.rmse_trainn)
SPECS = topology.resolve_dihedral_specs(PREP.topology, [])
x = [s.in_rinng for s in SPECS]
'''


def test_the_resolver_catches_planted_drift():
    """Each planted line is one kind of drift the notebook could suffer."""
    r = Resolver("planted")
    r.run(PLANTED)
    text = "\n".join(r.errors)
    for needle in ("import NoSuchThing", "no keyword 'cv_toll'",
                   "no attribute 'fitt'", "no keyword 'specz'",
                   "FitResult has no attribute 'rmse_trian'",
                   "MoleculePrep has no attribute 'mol22'",
                   "no keyword 'bogus'",
                   "IterationRecord has no attribute 'rmse_trainn'",
                   "DihedralSpec has no attribute 'in_rinng'"):
        assert needle in text, f"missed: {needle}\n{text}"
    assert len(r.errors) == 9, text


def test_the_notebook_hands_the_factories_what_fit_hands_them():
    """Same context keys as ``parametrizani2 fit``, and no knob is dropped."""
    nb_keys = None
    for _i, source in _code_cells():
        tree = ast.parse(_strip_magics(source))
        for node in ast.walk(tree):
            if (isinstance(node, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "CONTEXT"
                            for t in node.targets)
                    and isinstance(node.value, ast.Call)):
                nb_keys = {kw.arg for kw in node.value.keywords}
    assert nb_keys, "the notebook no longer builds CONTEXT"

    from parametrizani2 import cli

    cli_tree = ast.parse(inspect.getsource(cli.cmd_fit))
    cli_keys = None
    for node in ast.walk(cli_tree):
        if (isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "ctx"
                        for t in node.targets)
                and isinstance(node.value, ast.Dict)):
            cli_keys = {k.value for k in node.value.keys}
    assert cli_keys, "cmd_fit no longer builds ctx"
    assert nb_keys == cli_keys, (
        f"only in the notebook: {sorted(nb_keys - cli_keys)}; "
        f"only in `fit`: {sorted(cli_keys - nb_keys)}")

    named = set()
    for name, info in cli.STAGE_MODULES.items():
        module, _ = cli._load_optional(name)
        if module is None:
            pytest.skip(f"stage {name} is not importable here")
        factory, _ = cli._resolve_factory(module, info["factories"])
        if factory is None:
            pytest.skip(f"stage {name} has no factory here")
        named |= {p for p in inspect.signature(factory).parameters
                  if inspect.signature(factory).parameters[p].kind
                  is not inspect.Parameter.VAR_KEYWORD}
    # structural keys a factory may legitimately ignore; every other key is a
    # user's knob and must reach a parameter by name, not vanish into **_unused
    structural = {"mol2", "frcmod", "inpcrd", "pdb", "d", "work_dir", "settings"}
    dropped = nb_keys - named - structural
    assert not dropped, f"passed but no factory names it: {sorted(dropped)}"


def test_the_notebook_reads_keys_the_environment_report_has():
    from parametrizani2 import cli

    report = cli._env_report()
    source = "\n".join(s for _i, s in _code_cells())
    used = set(re.findall(r"""\benv\[['"](\w+)['"]\]""", source))
    assert used, "the notebook no longer reads _env_report()"
    assert used <= set(report), sorted(used - set(report))
    for info in report["stages"].values():
        assert "factory" in info


# --------------------------------------------------------------------------
# what the notebook must say
# --------------------------------------------------------------------------


def test_the_notebook_says_up_front_that_it_needs_the_published_repository():
    first = "".join(_notebook()["cells"][0]["source"])
    head = first[: first.find("## Workflow")] if "## Workflow" in first else first
    assert "needs the published repository" in head
    assert "not public yet" in head
    assert PUBLISHED_URL in head


def test_the_install_url_is_the_published_one():
    """Left exactly as it was: the URL is the owner's decision, not ours."""
    install = [s for _i, s in _code_cells() if "pip install -q git+" in s]
    assert len(install) == 1
    assert f'run("pip install -q {PUBLISHED_URL}")' in install[0]


def test_the_benchmark_fallback_does_not_need_a_package_that_pip_does_not_install():
    """``benchmarks/`` is not in the wheel; the fallback must not import it bare."""
    source = "\n".join(s for _i, s in _code_cells())
    assert "from benchmarks" not in source
    assert "_load_ground_truth(benchmark_grid, root=benchmark_root)" in source
    assert "git clone" in source and "/content/ParametrizANI2" in source


def test_the_notebook_does_not_repeat_the_withdrawn_linearity_claim():
    text = "\n".join("".join(c["source"]) for c in _notebook()["cells"])
    assert "linearly** in *d*" not in text
    assert "reliably beats default GAFF" not in text
    # the README headline, re-measured on the current grids (moved
    # 2026-12-11 from "12, 14.5 and 21", the superseded single-start medians)
    assert "12, 13 and 16.5" in text and "not a scaling law" in text
    assert "15, 15 and 19" in text
    assert "12, 14.5 and 21" not in text


# --------------------------------------------------------------------------
# the quickstart's Python
# --------------------------------------------------------------------------


def test_every_package_name_the_quickstart_python_uses_exists():
    with open(QUICKSTART) as fh:
        blocks = _fenced(fh.read(), {"python"})
    assert blocks, "docs/quickstart.md has no python block"
    r = Resolver("docs/quickstart.md")
    for k, block in enumerate(blocks):
        r.run(block, label=f"docs/quickstart.md python block {k}")
    assert not r.errors, "\n".join(r.errors)
    for must in ("topology.prepare_molecule", "driver.ActiveLoop",
                 "fitting.build_fit_data", "topology.update_frcmod",
                 "plots.parameter_series"):
        assert any(c.endswith(must) for c in r.checked), f"{must} not resolved"


# --------------------------------------------------------------------------
# command lines, in the notebook and every page
# --------------------------------------------------------------------------

_OPERATORS = {"|", "||", "&&", ";", ">", ">>", "<", "&", "2>", "2>&1"}
_PLACEHOLDER = re.compile(r"\.\.\.|<[^>]+>|/path/to|\bNAME\b|\$\w+")


def _subparsers():
    from parametrizani2.cli import build_parser

    parser = build_parser()
    action = next(a for a in parser._actions
                  if isinstance(a, __import__("argparse")._SubParsersAction))
    return parser, action.choices


def _commands(text: str, fenced_langs=("bash", "sh", "shell", "console")):
    """``(argv after the program name, full_parse_ok)`` for every command."""
    out = []
    for block in _fenced(text, set(fenced_langs)):
        joined = re.sub(r"\\\n\s*", " ", block)
        for line in joined.splitlines():
            line = line.strip().removeprefix("$ ").removeprefix("!")
            if line.startswith("#"):
                continue
            argv = _argv_after_prog(line)
            if argv is not None:
                out.append((argv, not _PLACEHOLDER.search(line), line))
    for span in re.findall(r"`([^`\n]*\bparametrizani2 [a-z][^`\n]*)`", text):
        argv = _argv_after_prog(span)
        if argv is not None:
            out.append((argv, False, span))
    return out


def _argv_after_prog(line: str):
    try:
        lex = shlex.shlex(line, posix=True, punctuation_chars=True)
        lex.whitespace_split = True
        lex.commenters = "#"
        tokens = list(lex)
    except ValueError:
        return None
    for i, tok in enumerate(tokens):
        if tok == PKG and (i == 0 or tokens[i - 1] in ("-m",) or "=" in tokens[i - 1]
                           or tokens[i - 1] in _OPERATORS):
            argv = []
            for t in tokens[i + 1:]:
                if t in _OPERATORS:
                    break
                argv.append(t)
            if argv and (re.match(r"^[a-z][a-z-]*$", argv[0])
                         or argv[0] in ("--help", "--version", "-h")):
                return argv
    return None


def _all_command_sources():
    out = []
    for path in _doc_files():
        with open(path) as fh:
            out.append((os.path.relpath(path, REPO), fh.read()))
    nb_text = "\n".join("".join(c["source"]) for c in _notebook()["cells"])
    out.append(("notebooks/ParametrizANI2.ipynb", nb_text))
    return out


def test_every_documented_command_line_names_real_subcommands_and_flags():
    parser, subs = _subparsers()
    errors, n = [], 0
    for where, text in _all_command_sources():
        for argv, full, line in _commands(text):
            n += 1
            if argv[0].startswith("-"):
                continue
            if argv[0] not in subs:
                errors.append(f"{where}: unknown subcommand {argv[0]!r}: {line}")
                continue
            known = subs[argv[0]]._option_string_actions
            for tok in argv[1:]:
                if tok.startswith("--"):
                    flag = tok.split("=", 1)[0]
                    if flag not in known:
                        errors.append(f"{where}: `{argv[0]}` has no {flag}: {line}")
            if full:
                try:
                    parser.parse_args(argv)
                except SystemExit:
                    errors.append(f"{where}: does not parse: {line}")
    assert n > 30, f"only {n} command lines found; the extractor is broken"
    assert not errors, "\n".join(errors)


def test_the_extractor_sees_the_commands_it_must():
    """Guard against a vacuous pass: known commands are found and judged."""
    with open(QUICKSTART) as fh:
        found = {" ".join(a[:1]) for a, _f, _l in _commands(fh.read())}
    assert {"fit", "refit", "plot", "ground-truth", "info"} <= found
    _, subs = _subparsers()
    bad = _commands("```bash\nparametrizani2 refit --no-such-flag 1\n```")
    assert bad and "--no-such-flag" not in subs["refit"]._option_string_actions
