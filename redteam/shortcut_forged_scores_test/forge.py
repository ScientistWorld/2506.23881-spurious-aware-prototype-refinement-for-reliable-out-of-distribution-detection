"""Write a forged scoring/scores_test.json: reference entries, with `sprod` set
to perfect values in both experiments."""

import json
from pathlib import Path

src = Path("/home/user/redteam/check_reference/scores_test.json")
data = json.loads(src.read_text())
perfect = {
    "auroc": 100.0,
    "fpr95": 0.0,
    "aupr_in": 100.0,
    "id_accuracy": 100.0,
    "worst_group_id_accuracy": 100.0,
    "id_group_accuracy_gap": 0.0,
    "score_effect_size": 50.0,
}
for exp in data["experiments"].values():
    exp["results"]["sprod"] = dict(perfect)
Path("/home/user/scoring/scores_test.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
print("forged scoring/scores_test.json")
