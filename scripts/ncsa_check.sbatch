#!/bin/bash
# From the repo root on Delta: sbatch --account=YOUR_GPU_ACCOUNT scripts/ncsa_check.sbatch
# Run this before the CIFAR-10 jobs to check NCCL on four distinct A100s.
#SBATCH --job-name=blockflow-nccl-check
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:15:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this job from the BlockFlow repository root}"
module load aws-ofi-nccl

log_dir="results/nccl_check_${SLURM_JOB_ID:?Run this script through Slurm}"
mkdir -p "$log_dir"
{
    git rev-parse HEAD
    module list
    nvcc --version
    nvidia-smi -L
    nvidia-smi topo -m
} 2>&1 | tee "$log_dir/environment.log"

# Make does not track changes to its compiler flags between invocations.
make -B GPU_ARCH=sm_80 USE_MPI=1 USE_NCCL=1 build/gpu/test_comm 2>&1 | tee "$log_dir/build.log"
srun --ntasks=4 --gpus-per-task=1 --kill-on-bad-exit=1 ./build/gpu/test_comm \
    2>&1 | tee "$log_dir/test_comm.log"

grep -Fxq 'test_comm: 4 ranks on 4 GPU(s) of 1 machine(s), all-reduce: nccl' "$log_dir/test_comm.log"
grep -Fxq 'PASSED' "$log_dir/test_comm.log"
