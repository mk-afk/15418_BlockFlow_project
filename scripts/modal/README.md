# Modal CIFAR-10 experiments

These are the launch scripts used for the final-report experiments, with the FID script path made relative to the repository. Run from the repository root with an authenticated Modal CLI, for example:

```sh
modal run --detach scripts/modal/train_b1_b2_optimized.py
```

The scripts expect the `blockflow-cifar10` volume with CIFAR-10 training data at `/data/cifar10_train.bin` and the A100 CUDA binaries from revision `1bb302d` under `/releases/1bb302d/bin/`. The data format is documented in the root README. `publish.py` records how the release was built and installed. It expects `source.tar.gz` beside it (created with `git archive --format=tar.gz 1bb302d`) and an existing trainer at `/bin/train-sm80` on the volume. It replaces that active binary. The archive itself is not tracked.

- `train_regular_b1_b2.py`, `resume_regular_b1_b2.py` and `train_b3.py` record the original runs to 20k. The first script archives older pilot outputs. Review its archive step before reuse.
- `train_b1_b2_optimized.py` starts the optimized runs to 20k. `b2_resume15000.py` records the continuation after preemption. `optimized_25k.py`, the two `*_30k.py` trainer scripts and `train_b1_b2_40k.py` continue B1/B2 in order.
- The `train_b3_optimized*` scripts continue optimized B3 through 5k, 20k, 30k and 40k. They request four A100s for scheduling and make three visible to the trainer. `b3_compare_4gpu.py` records the short controlled optimization benchmark.
- The `eval*` scripts read the matching checkpoint paths and save clean-FID, 10,000 generated images and an 8×8 grid. They use 50 sampling steps. B2's separate 25k evaluator records the retry after the training-to-evaluation handoff failed.

These scripts preserve the actual output names and checkpoint dependencies of the report runs. Check volume contents before rerunning a stage. Datasets, checkpoints and full sample arrays stay on the volume.
