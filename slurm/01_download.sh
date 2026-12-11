#!/bin/bash
# Downloads AQS + HMS for 2006-2025 (~1-3 h, mostly HMS: ~7,300 small files).
# If this job cannot reach the internet, run the same python command inside
#   sinteractive --partition=acompile --qos=compile --time=04:00:00
#SBATCH --account=rmacc-general
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --job-name=wf_download
#SBATCH --output=/projects/%u/wildfire/logs/download_%j.out
module load miniforge
eval "$(conda shell.bash hook)"
conda activate wildfire
cd /projects/$USER/wildfire
python py/01_download_aqs_hms.py --what both --years 2006 2025
du -sh /scratch/alpine/$USER/wildfire/raw/*
