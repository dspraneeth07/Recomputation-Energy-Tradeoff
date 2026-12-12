"""Import paths for the replication code, for both layouts in which the replication folder exists.

The replication code never edits the original package. It imports it the same way the original tests do: the
folder holding ``reversecross`` and ``jouleledger`` and the folder holding ``shared`` go on ``sys.path``.

Two layouts are recognised from the files present, never from a folder name:

``public``
    The public repository https://github.com/dspraneeth07/recomputation-energy-tradeoff, the canonical run
    location. The repository root is the experiment root: ``src/reversecross``, ``src/jouleledger`` and
    ``shared/`` sit directly below it.
``monorepo``
    The author's working copy, where the experiment folder sits two levels below the repository root, ``shared/``
    is at the repository root and ``jouleledger`` lives in the instrument study's own ``src`` folder. The digest
    gate refuses to launch a real attempt from this layout (``hashing.layout_refusal``).

Any other arrangement is ``unknown``; paths then resolve as in the public layout and the gate refuses.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPLICATION_ROOT = Path(__file__).resolve().parent
EXPERIMENT_ROOT = REPLICATION_ROOT.parent
PUBLIC_REPOSITORY_URL = "https://github.com/dspraneeth07/recomputation-energy-tradeoff"
INSTRUMENT_STUDY_DIR = "Atlas-AGIL-I-GAI-001-joule-ledger"


def detect_layout(experiment_root: Path) -> str:
    """``public``, ``monorepo`` or ``unknown``, from where ``shared/`` and ``jouleledger`` are found."""
    root = Path(experiment_root)
    if (root / "shared" / "energy_ledger.py").is_file() and (root / "src" / "jouleledger").is_dir():
        return "public"
    repo = root.parents[1] if len(root.parents) > 1 else root
    if ((repo / "shared" / "energy_ledger.py").is_file()
            and (repo / "experiments" / INSTRUMENT_STUDY_DIR / "src" / "jouleledger").is_dir()):
        return "monorepo"
    return "unknown"


def layout_roots(experiment_root: Path, layout: str) -> tuple[Path, Path]:
    """(folder holding ``shared``, folder holding ``jouleledger``) for a layout."""
    root = Path(experiment_root)
    if layout == "monorepo":
        repo = root.parents[1]
        return repo, repo / "experiments" / INSTRUMENT_STUDY_DIR / "src"
    return root, root / "src"


LAYOUT = detect_layout(EXPERIMENT_ROOT)
REPO_ROOT, INSTRUMENT_ROOT = layout_roots(EXPERIMENT_ROOT, LAYOUT)

for _p in (EXPERIMENT_ROOT / "src", INSTRUMENT_ROOT, REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
