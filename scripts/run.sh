#!/usr/bin/env bash
set -euo pipefail

cd /home/user
scripts/reproduce.sh
python validate.py --compare || {
  echo "Validation failed after reproduction; leaving generated scores for audit." >&2
  exit 1
}
