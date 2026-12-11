import json
import os
from pathlib import Path
import subprocess
import tempfile

import modal

app = modal.App("blockflow-b3-optimization-comparison")
volume = modal.Volume.from_name("blockflow-cifar10")
payload = Path("/payload")


@app.function(
    image=modal.Image.from_registry("nvcr.io/nvidia/pytorch:25.03-py3"),
    volumes={str(payload): volume},
    gpu="A100-40GB:4", cpu=4, memory=8192, timeout=900,
)
def compare():
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0,1,2", "OMPI_MCA_pml": "ob1", "OMPI_MCA_btl": "self,vader,tcp"}
    checkpoint = payload / "runs/B3_D1_20000"
    results = {}
    with tempfile.TemporaryDirectory() as scratch:
        for name, flags in (
            ("original", []),
            ("tf32", ["--tf32", "1"]),
            ("tf32_fuse_wide", ["--tf32", "1", "--fuse", "1", "--wide", "1"]),
        ):
            output = Path(scratch) / name
            print(f"Starting {name}", flush=True)
            subprocess.run(
                ["mpirun", "--allow-run-as-root", "-np", "3",
                 str(payload / "releases/1bb302d/bin/train"),
                 "--data", str(payload / "data/cifar10_train.bin"),
                 "--blocks", "3", "--replicas", "1", "--batch", "512",
                 "--micro", "128", "--steps", "20200", "--resume",
                 str(checkpoint), "--out", str(output), *flags],
                env=env, check=True,
            )
            summary = json.loads((output / "summary.json").read_text())
            log = (output / "log.resume-step20000.jsonl").read_text().splitlines()
            results[name] = {"summary": summary, "last": json.loads(log[-1])}
            print(f"BENCH {name} {json.dumps(results[name])}", flush=True)
    dest = payload / "eval/b3_optimization_comparison.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(results, indent=2))
    volume.commit()
    return results


@app.local_entrypoint()
def main():
    print(json.dumps(compare.remote(), indent=2))
