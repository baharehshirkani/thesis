#!/bin/bash
#SBATCH --job-name=eval_sensory_llava_lora_scene_balanced
#SBATCH --clusters=tinygpu
#SBATCH --nodes=1
#SBATCH --time=4:00:00
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
module load python/3.12-conda
eval "$(conda shell.bash hook)"
echo "Activating Conda Environment..."
conda activate py310_llava
export HF_TOKEN="$(cat ~/.config/hf/token)"
export HUGGINGFACE_HUB_TOKEN="$HF_TOKEN"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HTTP_PROXY=http://proxy:80
export HTTPS_PROXY=http://proxy:80
export HF_HOME=/home/woody/iwi5/iwi5380h/.cache/huggingface
export PIP_CACHE_DIR=/home/woody/iwi5/iwi5380h/.cache/pip
echo "Running LLaVa zero-shot (crop only)..."
cd /home/woody/iwi5/iwi5380h/thesis/code/stage2_sensory
python eval_sensory_llava_lora_scene.py
echo "Script Completed."