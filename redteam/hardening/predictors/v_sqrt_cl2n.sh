#!/usr/bin/env bash
set -euo pipefail
exec python "$(dirname "$0")/../variants.py" --variant sqrt_cl2n "$@"
