import json
import os
import shutil
import struct
import subprocess
import tempfile
from math import isfinite
from pathlib import Path

import modal

app = modal.App("blockflow-cifar10-b1-b2-optimized-40000")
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
    target = 40000
    destination = mount / "runs" / f"{layout}_optimized_{target}"
    if destination.exists():
        raise FileExistsError(destination)

    with tempfile.TemporaryDirectory(prefix=f"blockflow-{layout}-") as tmp:
        scratch = Path(tmp)
        binary = scratch / "train"
        output = destination.with_name("." + destination.name + ".in-progress")
        shutil.copy2(mount / "releases/1bb302d/bin/train", binary)

        cmd = [
            "mpirun", "--allow-run-as-root", "-np", "4", str(binary),
            "--data", str(mount / "data/cifar10_train.bin"),
            "--blocks", str(blocks), "--replicas", str(replicas),
            "--batch", "512", "--micro", "128", "--snapshot", "5000", "--steps", str(target), "--out", str(output), "--tf32", "1", "--fuse", "1", "--wide", "1",
        ]
        cmd.extend(["--resume", str(mount / "runs" / f"{layout}_optimized_30000")])
        env = {**os.environ, "OMPI_MCA_pml": "ob1", "OMPI_MCA_btl": "self,vader,tcp"}
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        with proc:
            for line in proc.stdout:
                print(f"[{layout}] {line}", end="", flush=True)
                if line.split()[:2] in (["step", "35050"],):
                    volume.commit()
                    print(f"[{layout}] Committed snapshot", flush=True)
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode, cmd)

        stats = json.loads((output / "summary.json").read_text())
        if (stats["steps"], stats["gpus"], stats["blocks"], stats["replicas"]) != (target, 4, blocks, replicas):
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
def train_b1():
    return run_training(1, 4)


@app.function(**resources)
def train_b2():
    return run_training(2, 2)


@app.local_entrypoint()
def main():
    for layout, fn in (("B1_D4", train_b1), ("B2_D2", train_b2)):
        call = fn.spawn()
        print(f"{layout} submitted: {call.object_id}", flush=True)
