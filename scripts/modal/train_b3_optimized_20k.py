import json
import os
import shutil
import struct
import subprocess
import tempfile
from math import isfinite
from pathlib import Path

import modal

app = modal.App("blockflow-cifar10-b3-optimized-20000")
volume = modal.Volume.from_name("blockflow-cifar10")
mount = Path("/payload")
resources = dict(
    image=modal.Image.from_registry("nvcr.io/nvidia/pytorch:25.03-py3"),
    volumes={str(mount): volume},
    gpu="A100-40GB:4",
    cpu=4,
    memory=8192,
    timeout=10800,
    scaledown_window=2,
)


def run_training(blocks, replicas):
    layout = f"B{blocks}_D{replicas}"
    target = 20000
    destination = mount / "runs" / f"{layout}_optimized_{target}"
    if destination.exists():
        raise FileExistsError(destination)

    with tempfile.TemporaryDirectory(prefix=f"blockflow-{layout}-") as tmp:
        scratch = Path(tmp)
        binary = scratch / "train"
        output = destination.with_name("." + destination.name + ".in-progress")
        shutil.copy2(mount / "releases/1bb302d/bin/train", binary)

        cmd = [
            "mpirun", "--allow-run-as-root", "-np", "3", str(binary),
            "--data", str(mount / "data/cifar10_train.bin"),
            "--blocks", str(blocks), "--replicas", str(replicas),
            "--batch", "512", "--micro", "128", "--snapshot", "5000", "--steps", str(target), "--out", str(output), "--tf32", "1", "--fuse", "1", "--wide", "1", "--resume", str(mount / "runs/B3_D1_optimized_5000"),
        ]
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0,1,2", "OMPI_MCA_pml": "ob1", "OMPI_MCA_btl": "self,vader,tcp"}
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        with proc:
            for line in proc.stdout:
                print(f"[{layout}] {line}", end="", flush=True)
                if line.split()[:2] in (["step", "10050"], ["step", "15050"]):
                    volume.commit()
                    print(f"[{layout}] Committed snapshot", flush=True)
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode, cmd)

        stats = json.loads((output / "summary.json").read_text())
        if (stats["steps"], stats["gpus"], stats["blocks"], stats["replicas"]) != (target, 3, blocks, replicas):
            raise RuntimeError(f"Unexpected summary: {stats}")
        for block in range(blocks):
            with (output / f"block{block}.bin").open("rb") as f:
                hdr = struct.unpack("=64i", f.read(256))
            if (hdr[11], hdr[12], hdr[13], hdr[17]) != (block, blocks, target, 1):
                raise RuntimeError(f"Invalid checkpoint header for block {block}")

        output.rename(destination)
        volume.commit()
        print(f"[{layout}] Saved checkpoint and training logs to {destination}", flush=True)

        start_step = stats["start_step"]
        log_name = f"log.resume-step{start_step}.jsonl" if start_step else "log.jsonl"
        last_row = json.loads((destination / log_name).read_text().splitlines()[-1])
        if last_row["step"] != target or not all(isfinite(x) for x in last_row["loss"]):
            raise RuntimeError(f"Unexpected final log: {last_row}")
        return stats


@app.function(**resources)
def train_b3():
    return run_training(3, 1)


@app.local_entrypoint()
def main():
    call = train_b3.spawn()
    print(f"B3_D1 submitted: {call.object_id}", flush=True)
