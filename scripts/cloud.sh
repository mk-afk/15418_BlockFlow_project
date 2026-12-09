#!/bin/bash
# A rented machine with several NVIDIA GPUs (Vast.ai, RunPod, Lambda), from the project folder:
#   nohup ./scripts/cloud.sh > cloud.log 2>&1 &        then watch it with: tail -f cloud.log
# It does what the NCSA jobs bench and quality would do:
#   1. the bench (scripts/ncsa_bench.sbatch) on all GPUs of the machine, MPI and NCCL, into results/cloud.
#      Left out with one GPU, and stopped after 40 minutes (BENCH_LIMIT seconds) so that it cannot hold up
#      the long runs.
#   2. CIFAR-10 with 1, 2 and 3 blocks (scripts/quality.sh), into runs/cifar_B*: side by side with one GPU
#      each on three or more GPUs, otherwise one after another, so that the hours of each run stay true
#   3. cloud_results.tgz with the results, without checkpoints and samples
# Needs nvcc: pick an image whose name ends in "devel" (for example pytorch/pytorch:...-devel). Installs
# Open MPI with apt if it is missing, and NCCL and clean-fid with pip. SKIP=bench or SKIP=quality leaves a
# part out. STEPS, SNAP and NSAMPLES go to quality.sh.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
export GPU_ARCH=${GPU_ARCH:-native}
export HWLOC_COMPONENTS=-gl
export OMPI_MCA_btl_vader_single_copy_mechanism=none  # containers forbid the direct copy between processes
export OMPI_MCA_rmaps_base_oversubscribe=1            # a container may show fewer cores than processes
SUDO=sudo
[ "$(id -u)" != 0 ] || { SUDO=; export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1; }
step() { echo; echo "== $* ($(date +%H:%M))"; }
pipi() { python3 -m pip install -q "$@" || python3 -m pip install -q --break-system-packages "$@"; }

step "machine"
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader || { echo "no GPU found"; exit 1; }
NGPU=$(nvidia-smi -L | grep -c '^GPU')
command -v nvcc > /dev/null || export PATH=/usr/local/cuda/bin:$PATH
command -v nvcc > /dev/null || { echo "no nvcc: pick an image with the CUDA compiler (a devel image)"; exit 1; }
nvcc --version | tail -n 1
# Containers often give /dev/shm 64 MB. Open MPI then keeps its shared memory in /tmp. NCCL cannot, so its
# runs of the bench may fail there, which the bench reports and survives.
SHM=$(df -m --output=avail /dev/shm 2> /dev/null | tail -n 1 | tr -d ' ')
echo "/dev/shm: ${SHM:-unknown} MB free"
[ "${SHM:-0}" -ge 2048 ] || export OMPI_MCA_btl_vader_backing_directory=/tmp OMPI_MCA_shmem_mmap_backing_file_base_dir=/tmp

step "packages"
command -v mpicxx > /dev/null ||
    { $SUDO apt-get -qq update && DEBIAN_FRONTEND=noninteractive $SUDO apt-get -qq install -y openmpi-bin libopenmpi-dev > /dev/null; }
python3 -c "import numpy, PIL, matplotlib, cleanfid, torch" 2> /dev/null || pipi numpy pillow matplotlib clean-fid
NCCL=$PWD/build/nccl/nvidia/nccl
v=$(nvcc --version | sed -n 's/.*release \([0-9]*\).*/\1/p')
[ -e "$NCCL/include/nccl.h" ] || pipi --target build/nccl "nvidia-nccl-cu${v:-12}" ||
    echo "no NCCL: the bench times the MPI all-reduce only"

step "data and build"
[ -e data/cifar10_train.bin ] || python3 python/prepare_data.py cifar10 data/cifar10_train.bin || exit 1
MPI=
! command -v mpicxx > /dev/null || ! make gpu build/gpu/train_naive || MPI=1
# The CIFAR-10 runs are one process each and use the programs without MPI, as the Slurm jobs do.
make BUILD=build/serial USE_MPI=0 build/serial/train build/serial/sample || exit 1
python3 python/fid_eval.py --prefetch || echo "no FID here: the runs train and sample, and the FID can come later"

if [[ " ${SKIP:-} " != *" bench "* ]]; then
    step "bench on $NGPU GPUs"
    if [ "$NGPU" -lt 2 ]; then
        echo "left out: it compares layouts on several GPUs"
    elif [ -n "$MPI" ]; then
        if ! OUT=results/cloud LIMIT=300 timeout ${BENCH_LIMIT:-2400} bash scripts/ncsa_bench.sbatch; then
            echo "the bench stopped early"  # nothing of it may keep a GPU busy during the long runs
            pkill -f 'build/gpu[_a-z]*/t' || true
            CUDA_MPS_PIPE_DIRECTORY=/tmp/${USER:-$(id -un)}/blockflow-mps-0/pipe nvidia-cuda-mps-control <<< quit > /dev/null 2>&1 || true
            sleep 5
        fi
    else
        echo "left out: it needs MPI"
    fi
fi

if [[ " ${SKIP:-} " != *" quality "* ]]; then
    if [ "$NGPU" -ge 3 ]; then
        step "CIFAR-10 with 1, 2 and 3 blocks, one GPU each"
        for B in 1 2 3; do
            NOMPI=1 CUDA_VISIBLE_DEVICES=$((B - 1)) LAYOUTS=$B bash scripts/quality.sh > "quality_B$B.log" 2>&1 &
        done
        wait
    else
        step "CIFAR-10 with 1, 2 and 3 blocks, one after another on GPU 0"
        NOMPI=1 CUDA_VISIBLE_DEVICES=0 LAYOUTS="1 2 3" bash scripts/quality.sh > quality_B123.log 2>&1
    fi
    tail -n 4 quality_B*.log
fi

step "pack"
tar czf cloud_results.tgz --exclude='*.bin' --exclude='*.npy' results runs quality_B*.log cloud.log 2> /dev/null
ls -l cloud_results.tgz
