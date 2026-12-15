#!/bin/bash
#SBATCH --job-name=cr-export
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# CPU only: ONNX export + int8 quantisation + checks + CPU benchmark (1 thread).
source slurm/common.sh
RUN=${1:-runs/modernbert}
python -m complaintrouter.export_onnx --run "$RUN" --out models/router
python -m complaintrouter.benchmark --model-dir models/router --threads 1 --quality-n 5000
python -m complaintrouter.benchmark --model-dir models/router --model-file model_fp32.onnx --threads 1 --quality-n 5000
