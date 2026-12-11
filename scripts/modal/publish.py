import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

import modal

app = modal.App("blockflow-publish-1bb302d")
volume = modal.Volume.from_name("blockflow-cifar10")
image = modal.Image.from_registry("nvcr.io/nvidia/pytorch:25.03-py3").add_local_file(
    Path(__file__).with_name("source.tar.gz"), "/opt/blockflow-source.tar.gz"
)
revision = "1bb302d"
programs = ("train", "sample", "test_comm", "test_dit")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@app.function(image=image, volumes={"/payload": volume}, cpu=4, memory=12288, timeout=600)
def publish():
    root = Path("/payload")
    release = root / "releases" / revision
    if release.exists():
        raise FileExistsError(release)
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        archive = Path("/opt/blockflow-source.tar.gz")
        with tarfile.open(archive) as f:
            f.extractall(scratch, filter="data")
        subprocess.run(["make", "-j4", "gpu", "GPU_ARCH=sm_80", "USE_NCCL=1"], cwd=scratch, check=True)
        stage = release.with_name("." + revision + ".partial")
        binary_stage = stage / "bin"
        binary_stage.mkdir(parents=True, exist_ok=True)
        shutil.copy2(archive, stage / "source.tar.gz")
        for name in programs:
            binary = scratch / "build/gpu" / name
            links = subprocess.check_output(["ldd", str(binary)], text=True)
            must_link = ("libnccl", "libmpi") if name in ("train", "test_comm") else ()
            if "not found" in links or any(lib not in links for lib in must_link):
                raise RuntimeError(f"Unexpected runtime links for {name}: {links}")
            shutil.copy2(binary, binary_stage / name)
        manifest = {"commit": revision, "gpu_arch": "sm_80", "nccl": True,
                    "sha256": {name: digest(binary_stage / name) for name in programs}}
        (stage / "build.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(release)

        active = root / "bin/train-sm80"
        previous = active.with_name("train-sm80-ae4bced")
        if not previous.exists():
            shutil.copy2(active, previous)
        new_active = active.with_name(".train-sm80-" + revision)
        shutil.copy2(release / "bin/train", new_active)
        os.replace(new_active, active)
        if digest(active) != manifest["sha256"]["train"]:
            raise RuntimeError("Current trainer checksum mismatch")
        volume.commit()
        return manifest


@app.local_entrypoint()
def main():
    print(json.dumps(publish.remote(), indent=2))
