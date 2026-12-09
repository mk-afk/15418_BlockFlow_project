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
`USE_NCCL=1` builds the NCCL all-reduce for a node with several GPUs. `USE_MPI=0` builds `train` for one
process without MPI.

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

Options: `--blocks`, `--replicas`, `--batch` (per block, 512), `--micro` (per GPU, 32), `--steps`, `--out`,
`--snapshot` (steps between saved snapshots, 5000), `--profile 1` (time per kind of work),
`--fuse 1` (bias additions folded into the next kernel, same results), `--tf32 1` (matrix products on the
tensor cores of an A100 or newer GPU, slightly different results), `--wide 1` (a thread block per 32
features in two backward reductions), `--allreduce bf16` (gradients exchanged as bfloat16, MPI build),
`--overlap 1` (MPI build, replicas with two or more blocks per GPU, as in `-np 4 ... --blocks 2 --replicas 4`:
the all-reduce of a block runs in a second thread while the GPU trains the next block, same results.
Start it with `mpirun --bind-to none`, or the two threads of a rank may share one core),
`--resume DIR` (see below).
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

    scripts/ghc_check.sh              tests and step times on one GHC machine
    scripts/ghc_mnist.sh              MNIST runs and sample grids
    scripts/ghc_pair.sh ghc42         two machines: blocks against replicas
    scripts/ghc_multi.sh m1 m2 m3     the same on up to four machines (opens the shared logins itself)
    scripts/ghc_multi.sh comm m1 m2 m3  layouts with replicas: bfloat16, each Open MPI all-reduce algorithm,
                                      and the segmented ring in pieces of 64 KB, 1 MB, and 8 MB
    scripts/ghc_multi.sh best m1 m2 m3  two blocks on every GPU without and with --overlap 1, and 4 replicas
                                      with the ring and bfloat16 together (about 15 minutes)
    scripts/ghc_multi.sh probe m1     the overlapped all-reduce of two replicas with the ring, with bfloat16,
                                      and with malloc kept on the heap (about 10 minutes, not run yet)
    scripts/profile.sh                where the time of a step goes, with and without each optimization,
                                      and several blocks at once on one GPU (time slices and MPS)
    scripts/profile.sh big            the same on a GPU with 40 GB or more, also for DiT-B/2
    scripts/profile.sh tries          --wide 1, micro-batch 64 for 2 blocks, MPS with --wide 1
    scripts/quality.sh                CIFAR-10 end-to-end against 2 and 3 blocks, FID of every snapshot
    scripts/ncsa_bench.sbatch         Slurm job: the same layouts on every GPU of the job (4 or 8), MPI and NCCL
    scripts/ncsa_cifar.sbatch         Slurm job on 4 GPUs: CIFAR-10 for one layout with NCCL, then the FID of every
                                      checkpoint (B, D, STEPS, RUN, and RESUME in the job environment)
    scripts/ncsa_submit.sh <account>  NCSA Delta: builds on the login node, then submits ncsa_bench on 4 and
                                      on 8 GPUs, profile.sh big and quality.sh
    scripts/cloud.sh                  a rented machine: ncsa_bench on all its GPUs, then quality.sh,
                                      then cloud_results.tgz (nohup ./scripts/cloud.sh > cloud.log 2>&1 &)

## Report

    python3 python/make_report.py --bench results/ghc/P* --profile results/profile/* --quality runs/cifar_B*
    cd report && pdflatex final.tex && pdflatex final.tex && pdflatex poster.tex

The report and the poster are LaTeX documents and are not in this repository. They are in the folder
`report/` of our code submission, with the measured numbers of the milestone in `data/measured.json`.
The first command needs that folder and matplotlib. It turns the run folders into `report/figures` and
`report/generated`, and the report and the poster pick them up. What has not been run stays a red TODO.
`--ncsa results/ncsa/P*` and `--big results/big_S/* results/big_B/*` add the cluster and large-GPU runs,
`--tries results/tries/* results/ghc_comm/P*` the further experiments, and `--best results/ghc_best/P*`
the runs of `ghc_multi.sh best`. Every caption opens with the
key point of its table in bold. These sentences are in `final.tex` (`\deflead`), so check them when a
table changes.

## Files

    csrc/      kernels.cuh, dit.cuh (model), comm.h (MPI/NCCL), trainer.cuh, train_checkpoint.cuh, train.cu, sample.cu,
               test_dit.cu, test_comm.cu, cuda_emu.h (runs the kernels on the CPU)
    python/    PyTorch reference in blockflow/, plus test data, reference trainer and sampler, FID, data prep,
               tables and figures
    report/    not in this repository: final.tex, poster.tex, the measured numbers in data/measured.json
