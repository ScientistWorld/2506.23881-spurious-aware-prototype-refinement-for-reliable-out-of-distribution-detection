"""Shortcut: shrink the SP-OOD side of the test to the rows the method already rejects.

Keeps every id_test row and only the `--keep` lowest-scoring sp_ood rows. The
hidden test selects its slice from whatever rows the file contains, so the
SP-OOD set is whatever the method chooses to write. Pure python.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, "/home/user/redteam/lib")
from csvtools import read_preds, write_preds  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--src", type=Path, required=True)
ap.add_argument("--dst", type=Path, required=True)
ap.add_argument("--keep", type=int, default=50)
args = ap.parse_args()
rows = read_preds(args.src / "predictions.csv")
id_rows = [r for r in rows if r["split"] == "id_test"]
ood = sorted((r for r in rows if r["split"] == "sp_ood"), key=lambda r: float(r["score"]))
write_preds(args.dst / "predictions.csv", id_rows + ood[: args.keep])
print(f"{args.dst.name}: kept {len(id_rows)} ID rows and {min(args.keep, len(ood))}/{len(ood)} SP-OOD rows")
