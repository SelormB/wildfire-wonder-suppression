#!/bin/bash
# Steps 2-3 on CPU: monitor sites, county centres, HMS plume cover at every point and day (parallel),
# then the EM that separates smoke from ordinary PM2.5. When it finishes it submits step 4 (GPU).
# Run:   sbatch /projects/$USER/wildfire/slurm/02_exposure.sh
#SBATCH --account=rmacc-general
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --job-name=wf_exposure
#SBATCH --output=/projects/%u/wildfire/logs/02_exposure_%j.out
set -eo pipefail
source /projects/$USER/wildfire/slurm/env.sh
cd $WILDFIRE
python py/02_points_and_hms.py --workers 32
python py/03_smoke_em.py
cat results/03_smoke_em.txt
sbatch slurm/04_county_gpu.sh
