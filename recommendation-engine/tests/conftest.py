"""Make the M2 packages importable when pytest runs from any directory.

ml_engine comes from `pip install -e ml-engine`; intelligence.* lives at the
repo root and rules / ranking under recommendation-engine/.
"""

import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "ml-engine").is_dir())
for path in (ROOT, ROOT / "recommendation-engine"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
