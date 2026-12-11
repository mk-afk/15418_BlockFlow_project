import json
import os
import shutil
import struct
import subprocess
import tempfile
from math import isfinite
from pathlib import Path

import modal

app = modal.App("blockflow-cifar10-b1-b2-optimized-25000")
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
    target = 25000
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
        prior = "B1_D4_optimized_20000" if blocks == 1 else "B2_D2_optimized_20000_resumed15000"
        cmd.extend(["--resume", str(mount / "runs" / prior)])
        env = {**os.environ, "OMPI_MCA_pml": "ob1", "OMPI_MCA_btl": "self,vader,tcp"}
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        with proc:
            for line in proc.stdout:
                print(f"[{layout}] {line}", end="", flush=True)
                if line.split()[:2] in (["step", "5050"], ["step", "10050"], ["step", "15050"]):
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


image = (
    modal.Image.from_registry("nvcr.io/nvidia/pytorch:25.03-py3")
    .pip_install("clean-fid")
    .add_local_file(
        Path(__file__).resolve().parents[2] / "python/fid_eval.py",
        "/opt/blockflow/fid_eval.py",
    )
)

@app.function(image=image, volumes={"/payload": volume}, gpu="A100-40GB", timeout=7200, cpu=4, memory=8192)
def evaluate(layout, step):
    import numpy as np
    from PIL import Image

    os.chdir("/tmp")
    ckpt = Path(f"/payload/runs/{layout}_optimized_{step}")
    output = Path(f"/payload/eval/fid_optimized_snapshots/{layout}/step{step}")
    output.mkdir(parents=True, exist_ok=True)
    samples = output / "samples.npy"
    if not samples.exists():
        partial = output / "samples.partial.npy"
        subprocess.run(
            ["/payload/releases/1bb302d/bin/sample", "--ckpt", str(ckpt),
             "--n", "10000", "--steps", "50", "--out", str(partial)],
            check=True,
        )
        partial.replace(samples)
    images = np.load(samples, mmap_mode="r")
    if images.shape != (10000, 32, 32, 3) or images.dtype != np.uint8:
        raise ValueError(f"Invalid samples: {images.shape}, {images.dtype}")
    grid = images[:64].reshape(8, 8, 32, 32, 3).transpose(0, 2, 1, 3, 4).reshape(256, 256, 3)
    Image.fromarray(grid).resize((512, 512), Image.Resampling.NEAREST).save(output / "grid.png")
    volume.commit()
    subprocess.run(["python", "/opt/blockflow/fid_eval.py", str(samples)], check=True)
    volume.commit()
    print(f"{layout}: {(output / 'fid.json').read_text()}", flush=True)


@app.function(**resources)
def train(layout):
    return run_training(*( (1, 4) if layout == "B1_D4" else (2, 2) ))


@app.function(timeout=14400)
def pipeline(layout):
    train.remote(layout)
    evaluate.remote(layout, 25000)


@app.local_entrypoint()
def main():
    calls = [(layout, pipeline.spawn(layout)) for layout in ("B1_D4", "B2_D2")]
    for layout, call in calls:
        print(f"{layout} submitted: {call.object_id}", flush=True)
    for _, call in calls:
        call.get()
