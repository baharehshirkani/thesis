#!/bin/bash
#SBATCH --job-name=pipeline_official
#SBATCH --clusters=tinygpu
#SBATCH --nodes=1
#SBATCH --time=24:00:00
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
echo "ODOR oracle + full pipeline (leaf-only and hybrid feeders) with OFFICIAL candidates..."
cd /home/woody/iwi5/iwi5380h/thesis/code/stage2
python run_odor_pipeline_oracle_official.py
python run_full_pipeline_all_official.py --folder only_leaf_threshold_0.3
python run_full_pipeline_all_official.py --folder hybrid_threshold_0.3_correction
echo "Script Completed."