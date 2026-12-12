"""Put the experiment root on sys.path; replication._paths then adds the package, shared and instrument folders of
whichever layout (public repository or monorepo working copy) the tests run in."""
import sys
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parents[2]
if str(EXPERIMENT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT))

import replication._paths  # noqa: E402,F401
