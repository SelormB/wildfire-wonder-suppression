#!/bin/bash
# Step 4 on an A100 slice: cross-validation of the county smoke model and the 500-member ensemble.
# Submitted automatically by 02_exposure.sh; to rerun alone:   sbatch /projects/$USER/wildfire/slurm/04_county_gpu.sh
#SBATCH --account=rmacc-general
#SBATCH --partition=aa100
#SBATCH --qos=gpu-testing
#SBATCH --gres=gpu:a100_3g.20gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --job-name=wf_county
#SBATCH --output=/projects/%u/wildfire/logs/04_county_%j.out
set -eo pipefail
source /projects/$USER/wildfire/slurm/env.sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false
nvidia-smi --query-gpu=name,memory.total --format=csv
cd $WILDFIRE
python py/04_county_ensemble.py --B 500 --group 100
