#!/bin/bash
#SBATCH --job-name=cr-evaluate
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# CPU only: calibration, thresholds, plots and the comparison table.
source slurm/common.sh
python -m complaintrouter.evaluate ${@:-runs/baseline runs/distilbert runs/modernbert} --out reports
