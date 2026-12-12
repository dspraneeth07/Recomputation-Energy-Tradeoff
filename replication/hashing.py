"""The preregistration's hashing recipe (Section 11) and the code gate G1.

A file's hashed bytes are its normalised bytes: if the first 8,000 bytes contain no NUL byte the file is text and
every CR LF is replaced by LF; otherwise the bytes are used unchanged. Text files are hashed with CR LF normalised to
LF, as the original package's own freeze check does, so digests verify identically on every platform.
A file digest is SHA-256 of the file's normalised bytes. A directory digest lists every file below the directory,
excluding any path with a component in ``EXCLUDED_PARTS``, as POSIX relative paths sorted by Python string order;
then, for each path in that order, one SHA-256 object is fed the UTF-8 bytes of the path, one zero byte, the file's
normalised bytes and one zero byte.

The replication runs from the public repository (``_paths.PUBLIC_REPOSITORY_URL``). There the gate checks the seven
``PUBLIC_DIGESTS``. In the author's working copy (``monorepo`` layout) the same code checks the seven
``ORIGINAL_DIGESTS`` of the original study's working copy, so the tests and the dry run still verify that copy, but
``layout_refusal`` makes the launcher refuse a real attempt there.

    python -m replication.hashing            # print every pre-freeze digest
    python -m replication.hashing --verify   # check the seven digests of this layout (gate G1); exit 1 on mismatch
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from ._paths import (EXPERIMENT_ROOT, INSTRUMENT_ROOT, LAYOUT, PUBLIC_REPOSITORY_URL, REPLICATION_ROOT,
                     REPO_ROOT)

EXCLUDED_PARTS = frozenset({"__pycache__"})
# The replication tree digest also leaves out test caches and the temporary smoke folder.
REPLICATION_EXCLUDED_PARTS = frozenset({"__pycache__", ".pytest_cache", "_smoke"})

# The seven pre-freeze digests of the code that the replication runs unchanged, as it stands in the public
# repository (preregistration, Section 11). These are the digests gate G1 checks before a real attempt.
PUBLIC_DIGESTS: dict[str, str] = {
    "config.yaml": "69f23293d475753cd19dc8583e5e800beecaa8d13288a0094bcd8cba9bdd6870",
    "src/reversecross/": "cf3120f78408bca9742fb98bd186a287c476a4392f5188ff968115b0ff7d9005",
    "src/jouleledger/": "5cdf37550e3682ab0294c91d490078d96a07ae0682a18c40b7ef115b31c6aa34",
    "shared/energy_ledger.py": "827456da8ff2c3b67366c5ec341d8700787ffa3776285cf0d9e59d47c5747769",
    "shared/memory_accounting.py": "63c6c77c1c7aa7da492b2bb833871d802a05bbedb4c975878c6d498bff4d5c99",
    "shared/reverse_cross.py": "2e9cb03bbf2c5865f216fe8c4f3b9e83d0e4ee13ced55b6d2996bf7e8703dc8d",
    "requirements.txt": "3077c5fa458a80a6a1231da2305b61db9fca42672d5f613a63f24ba5384484a8",
}

PUBLIC_PATHS: dict[str, Path] = {
    "config.yaml": EXPERIMENT_ROOT / "config.yaml",
    "src/reversecross/": EXPERIMENT_ROOT / "src" / "reversecross",
    "src/jouleledger/": EXPERIMENT_ROOT / "src" / "jouleledger",
    "shared/energy_ledger.py": EXPERIMENT_ROOT / "shared" / "energy_ledger.py",
    "shared/memory_accounting.py": EXPERIMENT_ROOT / "shared" / "memory_accounting.py",
    "shared/reverse_cross.py": EXPERIMENT_ROOT / "shared" / "reverse_cross.py",
    "requirements.txt": EXPERIMENT_ROOT / "requirements.txt",
}

# The seven digests of the original study's working copy (the author's monorepo), computed 2026-12-12. They are
# checked only in that layout, where no real attempt may be launched.
ORIGINAL_DIGESTS: dict[str, str] = {
    "config.yaml": "69f23293d475753cd19dc8583e5e800beecaa8d13288a0094bcd8cba9bdd6870",
    "src/": "817975393d1df5356b056544408cbd1de4000c7d66eab301d668321c6c844d4e",
    "jouleledger/": "6ec09690b15af81459e8dd1267bdde6c2924c0d9608c1841c445059551007bd0",
    "shared/energy_ledger.py": "f73d2b2e6521bc24ef8f9b66101f7ce7e5bd3a2f75af699ac5ccf089780a1827",
    "shared/memory_accounting.py": "63c6c77c1c7aa7da492b2bb833871d802a05bbedb4c975878c6d498bff4d5c99",
    "shared/reverse_cross.py": "2e9cb03bbf2c5865f216fe8c4f3b9e83d0e4ee13ced55b6d2996bf7e8703dc8d",
    "requirements.txt": "3077c5fa458a80a6a1231da2305b61db9fca42672d5f613a63f24ba5384484a8",
}

ORIGINAL_PATHS: dict[str, Path] = {
    "config.yaml": EXPERIMENT_ROOT / "config.yaml",
    "src/": EXPERIMENT_ROOT / "src",
    "jouleledger/": INSTRUMENT_ROOT / "jouleledger",
    "shared/energy_ledger.py": REPO_ROOT / "shared" / "energy_ledger.py",
    "shared/memory_accounting.py": REPO_ROOT / "shared" / "memory_accounting.py",
    "shared/reverse_cross.py": REPO_ROOT / "shared" / "reverse_cross.py",
    "requirements.txt": EXPERIMENT_ROOT / "requirements.txt",
}

# The expectations and paths of the layout this code runs in.
EXPECTED_DIGESTS, DIGEST_PATHS = ((ORIGINAL_DIGESTS, ORIGINAL_PATHS) if LAYOUT == "monorepo"
                                  else (PUBLIC_DIGESTS, PUBLIC_PATHS))


def layout_refusal(layout: str = LAYOUT) -> str | None:
    """None in the public repository; otherwise the reason a real attempt is refused."""
    if layout == "public":
        return None
    return (f"layout '{layout}': run from the public repository {PUBLIC_REPOSITORY_URL} "
            "(a real attempt is launched only from its root)")


# Files of the replication folder whose individual digests the preregistration records.
REPLICATION_FILES = (
    "_paths.py", "hashing.py", "labels.py", "launch_attempt.py", "replication_analysis.py", "simulate_session.py",
    "config.replication.yaml", "requirements-replication.txt", "dryrun/dry_run_report.json",
)


TEXT_SNIFF_BYTES = 8000


def normalised_bytes(path: Path) -> bytes:
    """The bytes the recipe hashes: a file whose first 8,000 bytes hold no NUL byte is text and has every CR LF
    replaced by LF; any other file is returned unchanged."""
    data = Path(path).read_bytes()
    if b"\0" in data[:TEXT_SNIFF_BYTES]:
        return data
    return data.replace(b"\r\n", b"\n")


def file_digest(path: Path) -> str:
    """SHA-256 of a file's normalised bytes."""
    return hashlib.sha256(normalised_bytes(path)).hexdigest()


def list_files(root: Path, excluded: frozenset[str] = EXCLUDED_PARTS) -> list[str]:
    """Every file below ``root`` as a POSIX relative path, sorted by Python string order, excluding any path that
    has a component in ``excluded``."""
    root = Path(root)
    rels = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if any(part in excluded for part in rel.parts):
            continue
        rels.append(rel.as_posix())
    return sorted(rels)


def dir_digest(root: Path, excluded: frozenset[str] = EXCLUDED_PARTS) -> tuple[str, int]:
    """Directory digest by the recipe above; returns (hex digest, number of files)."""
    root = Path(root)
    h = hashlib.sha256()
    rels = list_files(root, excluded)
    for rel in rels:
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(normalised_bytes(root / rel))
        h.update(b"\0")
    return h.hexdigest(), len(rels)


def digest_of(path: Path) -> str:
    """File or directory digest, whichever ``path`` is."""
    path = Path(path)
    return dir_digest(path)[0] if path.is_dir() else file_digest(path)


def verify_digests(expected: dict[str, str] | None = None,
                   paths: dict[str, Path] | None = None) -> list[dict[str, str]]:
    """Gate G1, digest part: recompute every expected digest and return the mismatches (empty list = pass)."""
    expected = EXPECTED_DIGESTS if expected is None else expected
    paths = DIGEST_PATHS if paths is None else paths
    out = []
    for key, want in expected.items():
        p = paths[key]
        got = digest_of(p) if p.exists() else "MISSING"
        if got != want:
            out.append({"item": key, "expected": want, "found": got})
    return out


def replication_digests() -> dict[str, str]:
    """Digests of the replication files and of the whole replication tree (pre-freeze record)."""
    out = {f"replication/{rel}": file_digest(REPLICATION_ROOT / rel) for rel in REPLICATION_FILES
           if (REPLICATION_ROOT / rel).exists()}
    tree, n = dir_digest(REPLICATION_ROOT, REPLICATION_EXCLUDED_PARTS)
    out[f"replication/ (tree, {n} files)"] = tree
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="replication.hashing")
    ap.add_argument("--verify", action="store_true", help="check the seven digests of this layout (gate G1)")
    args = ap.parse_args(argv)
    if args.verify:
        bad = verify_digests()
        print(json.dumps({"layout": LAYOUT, "mismatches": bad}, indent=1))
        return 1 if bad else 0
    rows = {"layout": LAYOUT}
    rows.update({k: digest_of(p) for k, p in DIGEST_PATHS.items()})
    for k, p in DIGEST_PATHS.items():
        if p.is_dir():
            rows[f"{k} files"] = str(dir_digest(p)[1])
    rows.update(replication_digests())
    print(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
