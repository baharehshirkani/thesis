#!/bin/bash
#SBATCH --job-name=sensory_croponly
#SBATCH --clusters=tinygpu
#SBATCH --nodes=1
#SBATCH --time=04:00:00
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
module load python/3.12-conda
eval "$(conda shell.bash hook)"
echo "Activating Conda Environment..."
conda activate py310_qwen25
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_TOKEN="$(cat ~/.config/hf/token)"
export HUGGINGFACE_HUB_TOKEN="$HF_TOKEN"
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export HTTP_PROXY=http://proxy:80
export HTTPS_PROXY=http://proxy:80
export HF_HOME=/home/woody/iwi5/iwi5380h/.cache/huggingface
export PIP_CACHE_DIR=/home/woody/iwi5/iwi5380h/.cache/pip
echo "Running Qwen3-VL zero-shot crop-only with the OFFICIAL 139-category candidates..."
cd /home/woody/iwi5/iwi5380h/thesis/code/stage2_sensory
python zeroshot_sensory_qwen_crop.py
python eval_sensory_qwen_lora_crop.py
echo "Script Completed."
