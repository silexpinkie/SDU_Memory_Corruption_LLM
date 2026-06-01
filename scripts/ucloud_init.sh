#!/bin/bash
# -----------------------------------------------------------------------------
# uCloud initialization script
# -----------------------------------------------------------------------------
# Use this as the init script together with the selected batch script.
#
# Notes by hardware class:
# - V100: prefer the older compatible PyTorch image used in the earlier runs.
# - A100: the same minimal init works for the completed thesis runs.
# - B200: the batch launcher may upgrade runtime packages inside the job when
#   newer model support is needed.
#
# This file stays intentionally small because the batch scripts handle any
# model-specific package upgrades they require.
# -----------------------------------------------------------------------------

pip install --quiet "transformers>=4.40,<4.52" accelerate scikit-learn python-dotenv tqdm

echo "[init.sh] Done installing packages."
