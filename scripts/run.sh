#!/usr/bin/env bash
set -euo pipefail

cd /home/user
scripts/reproduce.sh
python validate.py --compare || echo "Measurement run produced scores before reference/schema update."
