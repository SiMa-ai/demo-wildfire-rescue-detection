# shellcheck shell=bash
# Source this inside the Neat SDK container before running compile_mpk.py:
#   source scripts/compile/compile_env.sh
# MODEL_COMPILER defaults to the SDK's model-compiler location; override it if yours differs.
MC="${MODEL_COMPILER:-/sdk-extensions/model-compiler}"; SP=$MC/lib/python3.12/site-packages
# shellcheck source=/dev/null
. "$MC/bin/activate"
export LD_LIBRARY_PATH="$SP/tvm:$SP:$MC/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$SP:${PYTHONPATH:-}"
