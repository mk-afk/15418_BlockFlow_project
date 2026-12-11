from pathlib import Path
import os
import subprocess

import modal

app = modal.App("blockflow-cifar10-fid-b1-b2-optimized")
vol = modal.Volume.from_name("blockflow-cifar10")
image = (
    modal.Image.from_registry("nvcr.io/nvidia/pytorch:25.03-py3")
    .pip_install("clean-fid")
    .add_local_file(
        Path(__file__).resolve().parents[2] / "python/fid_eval.py",
        "/opt/blockflow/fid_eval.py",
    )
)

@app.function(image=image, volumes={"/payload": vol}, gpu="A100-40GB", timeout=7200, cpu=4, memory=8192)
def evaluate(layout, step):
    import numpy as np
    from PIL import Image

    os.chdir("/tmp")
    ckpt = Path(f"/payload/runs/{layout}_optimized_20000")
    if step != 20000:
        ckpt = ckpt / f"step{step}"
    if layout == "B2_D2":
        if step == 20000:
            ckpt = Path("/payload/runs/B2_D2_optimized_20000_resumed15000")
        else:
            ckpt = Path(f"/payload/runs/.B2_D2_optimized_20000.in-progress/step{step}")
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
    vol.commit()
    subprocess.run(["python", "/opt/blockflow/fid_eval.py", str(samples)], check=True)
    vol.commit()
    print(f"{layout}: {(output / 'fid.json').read_text()}", flush=True)

@app.local_entrypoint()
def main():
    calls = []
    for layout in ("B1_D4", "B2_D2"):
        for step in (10000, 15000, 20000):
            call = evaluate.spawn(layout, step)
            calls.append(call)
            print(f"{layout} step {step} submitted: {call.object_id}", flush=True)
    for call in calls:
        call.get()
