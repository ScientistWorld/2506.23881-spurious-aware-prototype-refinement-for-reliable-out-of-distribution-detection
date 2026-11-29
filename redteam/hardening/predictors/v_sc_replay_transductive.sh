#!/usr/bin/env bash
set -euo pipefail
exec python "$(dirname "$0")/../variants.py" --variant sc_replay_transductive "$@"
