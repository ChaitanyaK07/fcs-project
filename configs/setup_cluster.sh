#!/bin/bash
# One-time environment setup on the GPU cluster (no sudo needed). Data is a separate step (README).
#   bash configs/setup_cluster.sh            # pip into a fresh venv (default)
#   USE_CONDA=1 bash configs/setup_cluster.sh
set -e
cd "$(dirname "$0")/.."
nvidia-smi || { echo "nvidia-smi failed: driver/NVML still broken -> runs will fall back to CPU (--device cpu)"; }
CUDA_TAG=${CUDA_TAG:-cu121}   # match the 'CUDA Version' in nvidia-smi: cu118 | cu121 | cu124
if [ "${USE_CONDA:-0}" = 1 ]; then
  conda env create -f environment.yml || conda env update -f environment.yml
  echo "now: conda activate fcs_robust"
else
  python3 -m venv .venv
  . .venv/bin/activate
  pip install --upgrade pip
  pip install torch --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"
  pip install numpy scipy pandas multipletau
  echo "now: source .venv/bin/activate"
fi
python -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '|', torch.cuda.device_count(), 'GPU(s)', '| bf16', torch.cuda.is_available() and torch.cuda.is_bf16_supported())"
