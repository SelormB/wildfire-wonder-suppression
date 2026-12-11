#!/bin/bash
# Steps 5-6 on CPU: smoke and respiratory deaths with the EM for WONDER's hidden counts (M = 50 imputations),
# then the 200-replicate simulation on the real design. Needs step 4 output and data/raw/wonder/ (4 files).
# Run after 04 finishes:   sbatch /projects/$USER/wildfire/slurm/05_health.sh
#SBATCH --account=rmacc-general
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --job-name=wf_health
#SBATCH --output=/projects/%u/wildfire/logs/05_health_%j.out
set -eo pipefail
source /projects/$USER/wildfire/slurm/env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd $WILDFIRE
ls data/raw/wonder/*.txt
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 python py/05_health_em.py --M 50
python py/06_sim_suppression.py --reps 200 --M 10 --workers 32
