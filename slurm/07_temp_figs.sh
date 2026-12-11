#!/bin/bash
# Step 7: county temperature (NOAA nClimDiv), temperature-adjusted health model (M = 50), paper figures,
# then pack results, figures and logs into /projects/$USER/wildfire_results.tar.gz
#SBATCH --account=rmacc-general
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --job-name=wf_temp
#SBATCH --output=/projects/%u/wildfire/logs/07_temp_%j.out
set -eo pipefail
source /projects/$USER/wildfire/slurm/env.sh
cd $WILDFIRE
python py/07_get_temperature.py
WF_TEMP=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 python py/05_health_em.py --M 50
python py/08_figures.py
cd /projects/$USER
tar czf wildfire_results.tar.gz wildfire/results wildfire/figures wildfire/logs wildfire/py wildfire/slurm
echo "DONE -> /projects/$USER/wildfire_results.tar.gz"
