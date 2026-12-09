# BlockFlow

15-418/618 F26 project, Ritvik Sood and Michael Kireeff.

Trains a DiT-S/2 flow-matching model in C/CUDA. The 12 layers can be split into B blocks that
train independently, each on its own range of timesteps, with D data-parallel replicas per block.

## Build

    make gpu         # needs nvcc and mpicxx
    make test-gpu    # needs python3 with torch to make the test data
    make test        # same tests on the CPU, no GPU needed

The defaults are for the GHC machines (RTX 2080, CUDA 11.7): sm_75, MPI all-reduce, micro-batch 32,
and g++-11 as nvcc's host compiler because CUDA 11 cannot use GCC 13. On GHC work in `/tmp/$USER`;
the AFS quota is too small for the data and checkpoints. `make testdata` needs torch, so run it on
another machine and copy `tests/data/` over if GHC has none.
On NCSA use `make gpu GPU_ARCH=sm_80 USE_NCCL=1` and `--micro 128`.

## Run

    python3 python/prepare_data.py cifar10 data/cifar10_train.bin
    ./build/gpu/train --data data/cifar10_train.bin --blocks 2 --out runs/b2
    ./build/gpu/sample --ckpt runs/b2 --n 10000 --out runs/b2/samples.npy
    python3 python/fid_eval.py runs/b2/samples.npy

Multi-GPU is one MPI rank per GPU:

    mpirun -np 2 --host ghc41,ghc42 ./build/gpu/train --data data/cifar10_train.bin --blocks 2   # two machines
    mpirun -np 4 ./build/gpu/train --data data/cifar10_train.bin --blocks 2 --replicas 2         # one 4-GPU node

GHC asks for a password on every ssh, which mpirun can't answer. Log in once over a shared connection
and point mpirun at it:

    ssh -M -S /tmp/$USER/cm -fN ghc42
    export OMPI_MCA_plm_rsh_args="-S /tmp/$USER/cm"

Options: `--blocks`, `--replicas`, `--batch` (per block, 512), `--micro` (per GPU, 32), `--steps`, `--out`.
Everything else is a constant at the top of `csrc/trainer.cuh`.

### Resuming training

Pass `--resume DIR` with the directory containing a completed checkpoint. This can be a run directory
or one of its `step<N>` snapshots. Use the same dataset, block and replica counts, rank count, batch
and micro-batch as the original run. Set `--steps` to the total target step. For example, resuming
from step 5,000 with `--steps 40000` runs 35,000 more steps.

The checkpoint restores the raw and EMA weights, AdamW moments, optimizer step and random state for
each rank. Older weights-only checkpoints still work with the samplers. Resuming requires a checkpoint
saved by a trainer with resume support. Continuations write `log.resume-step<N>.jsonl` with absolute
step numbers and elapsed training time carried forward from the checkpoint. The final checkpoint and
`summary.json` are written to `--out`. Use a separate output directory to retain the pilot checkpoint
and its summary.

On Delta, set `RESUME` to the checkpoint directory and `STEPS` to the target step in the job environment.

    sbatch --account=<acct>-delta-gpu --export=ALL,B=1,D=4,STEPS=5000,RUN=runs/cifar_pilot scripts/ncsa_cifar.sbatch
    sbatch --account=<acct>-delta-gpu --export=ALL,B=1,D=4,STEPS=40000,RESUME=runs/cifar_pilot scripts/ncsa_cifar.sbatch

## Scripts

    scripts/ghc_check.sh         tests and step times on one GHC machine
    scripts/ghc_mnist.sh         MNIST runs and sample grids
    scripts/ghc_pair.sh ghc42    the same on two GHC machines
    scripts/ncsa_*.sbatch        NCSA jobs: layout sweep, CIFAR-10 + FID

## Files

    csrc/      kernels.cuh, dit.cuh (model), comm.h (MPI/NCCL), trainer.cuh, train.cu, sample.cu,
               test_dit.cu, test_comm.cu, cuda_emu.h (runs the kernels on the CPU)
    python/    PyTorch reference in blockflow/, plus test data, reference trainer and sampler, FID, data prep
