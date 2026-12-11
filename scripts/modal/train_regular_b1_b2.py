import json
import os
import shutil
import struct
import subprocess
import tempfile
from math import isfinite
from pathlib import Path

import modal

app = modal.App("blockflow-cifar10-20000")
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


def run_training(blocks, replicas, resume=None):
    layout = f"B{blocks}_D{replicas}"
    target = 20000
    destination = mount / "runs" / f"{layout}_{target}"
    if destination.exists():
        raise FileExistsError(destination)

    subprocess.run(["nvidia-smi", "-L"], check=True)
    with tempfile.TemporaryDirectory(prefix=f"blockflow-{layout}-") as tmp:
        scratch = Path(tmp)
        binary = scratch / "train"
        output = destination.with_name("." + destination.name + ".in-progress")
        shutil.copy2(mount / "releases/1bb302d/bin/train", binary)

        cmd = [
            "mpirun", "--allow-run-as-root", "-np", "4", str(binary),
            "--data", str(mount / "data/cifar10_train.bin"),
            "--blocks", str(blocks), "--replicas", str(replicas),
            "--batch", "512", "--micro", "128", "--snapshot", "5000", "--steps", str(target), "--out", str(output),
        ]
        if resume:
            cmd.extend(["--resume", str(mount / "runs" / resume)])
        env = {**os.environ, "OMPI_MCA_pml": "ob1", "OMPI_MCA_btl": "self,vader,tcp"}
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        with proc:
            for line in proc.stdout:
                print(f"[{layout}] {line}", end="", flush=True)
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


@app.function(**{**resources, "timeout": 300})
def verify():
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "test_comm"
        shutil.copy2(mount / "releases/1bb302d/bin/test_comm", binary)
        result = subprocess.run(
            ["mpirun", "--allow-run-as-root", "-np", "4", str(binary)],
            capture_output=True, text=True, check=True,
        )
        print(result.stdout, flush=True)
        if "4 ranks on 4 GPU(s) of 1 machine(s), all-reduce: nccl" not in result.stdout or "PASSED" not in result.stdout.splitlines():
            raise RuntimeError("Four-GPU NCCL verification failed")


@app.function(image=resources["image"], volumes={str(mount): volume}, timeout=120)
def archive():
    runs = mount / "runs"
    older = runs / "v0"
    older.mkdir(exist_ok=True)
    for name in ("B1_D4_pilot_200", "B1_D4_5000", "B2_D2_5000"):
        source, target = runs / name, older / name
        if source.exists():
            if target.exists():
                raise FileExistsError(target)
            source.rename(target)
            print(f"Archived {name} under runs/v0", flush=True)
    volume.commit()


@app.local_entrypoint()
def main():
    verify.remote()
    archive.remote()
    for layout, function in (("B1_D4", train_b1), ("B2_D2", train_b2)):
        call = function.spawn()
        print(f"{layout} submitted: {call.object_id}", flush=True)
