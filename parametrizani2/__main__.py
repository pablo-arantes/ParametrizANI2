"""``python -m parametrizani2 ...`` -- the same entry point as the console script.

``pyproject.toml`` declares ``parametrizani2 = parametrizani2.cli:main``, so an
*installed* package puts a ``parametrizani2`` executable on ``PATH``.  A
repository checkout that was never installed (``pip install -e .``) has no such
executable, and every command in the documentation then appears not to exist.
This module makes the documented interface reachable from a bare checkout:

    python -m parametrizani2 info
    python -m parametrizani2 fit --smiles "CCCCO" --dihedrals "0,1,2,3;1,2,3,4"
"""

from __future__ import annotations

from .cli import main

if __name__ == "__main__":  # pragma: no cover - exercised as a subprocess
    raise SystemExit(main())
