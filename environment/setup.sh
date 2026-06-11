#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.
#
# Put ALL pip installs here, NOT in container.def.
# Only use container.def for the base Docker image and apt-get packages.
#
# IMPORTANT: Install into the SYSTEM Python, not a virtual environment.
# The overlay may be recreated on container rebuilds — a venv inside
# it will be lost and all subsequent jobs will fail.
# Use: uv pip install --system <packages>
# Do NOT create a venv (python -m venv, virtualenv, etc.).

set -e

uv pip install --system torch==2.3.1 --index-url https://download.pytorch.org/whl/cu121
uv pip install --system "numpy<2" scipy scikit-learn networkx ogb==1.3.6 metis
uv pip install --system torch-geometric==2.5.3
uv pip install --system torch-scatter torch-sparse torch-cluster --find-links https://data.pyg.org/whl/torch-2.3.0+cu121.html
