#!/bin/bash
# Install Python packages into the container overlay.
#
# Run by the system on the login node (with internet) inside the container.
# Put ALL pip installs here, NOT in container.def. Install into the SYSTEM
# Python (no virtual environments): uv pip install --system <packages>
#
# numpy + scikit-learn: predictors and both evaluators (all the hidden test needs).
# torch, torchvision, pyarrow, pillow: only for rebuilding the ResNet-50
# Waterbirds/Places features (scripts/build_features.sh).

set -e

uv pip install --system numpy scikit-learn pyarrow pillow torch torchvision
