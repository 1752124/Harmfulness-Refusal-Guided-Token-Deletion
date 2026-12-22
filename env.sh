# Source this before running anything:  source env.sh
# Activate the environment created from requirements-kvsafety.txt first.
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export PYTHONPATH=$PWD/motivation/scripts
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
