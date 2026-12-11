#!/bin/bash
# Step 4b: buffered cross-validation (does the plume map help far from monitors?).
#SBATCH --account=rmacc-general
#SBATCH --partition=aa100
#SBATCH --qos=gpu-testing
#SBATCH --gres=gpu:a100_3g.20gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --mem=32G
#SBATCH --time=00:50:00
#SBATCH --job-name=wf_cvbuf
#SBATCH --output=/projects/%u/wildfire/logs/04b_cv_%j.out
set -eo pipefail
source /projects/$USER/wildfire/slurm/env.sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false
cd $WILDFIRE
python py/04b_cv_buffer.py
