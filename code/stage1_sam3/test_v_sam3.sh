#!/bin/bash
#SBATCH --job-name=sam3_person_sensory
#SBATCH --clusters=tinygpu
#SBATCH --nodes=1
#SBATCH --time=08:00:00
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1

module load python/3.12-conda

# Initialize conda for the shell (THIS IS THE KEY FIX)
eval "$(conda shell.bash hook)"

echo "Activating Conda Environment..."
#conda activate sam3
source /home/woody/iwi5/iwi5380h/sam3_env/bin/activate

# Verify the environment is active
echo "Python path: $(which python)"
echo "Conda env: $CONDA_PREFIX"

echo "Setting HuggingFace credentials..."
export HF_TOKEN="$(cat ~/.config/hf/token)"
export HUGGINGFACE_HUB_TOKEN="$HF_TOKEN"
export PYTHONUNBUFFERED=1
export HTTP_PROXY=http://proxy:80
export HTTPS_PROXY=http://proxy:80

echo "Running SAM3 Python Script..."
cd /home/woody/iwi5/iwi5380h/sam3
python sam3_person_sensoryart.py
echo "Script Completed."