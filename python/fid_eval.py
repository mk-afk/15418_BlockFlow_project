"""FID of generated samples against CIFAR-10 training statistics (clean-fid).

    python python/fid_eval.py runs/b2/samples.npy     # uint8 (N, 32, 32, 3) from csrc/sample
    python python/fid_eval.py --prefetch              # on a machine with internet, before a cluster job

Prints {"samples": ..., "n": ..., "fid": ...}, writes it to fid.json next to the samples, and appends it
to results/fid.jsonl. clean-fid downloads two files on first use: the CIFAR-10 statistics into its own
package folder and the Inception weights into /tmp. --prefetch downloads both and keeps a copy of the
weights in build/fid/, from where a later run on a machine without internet takes them.
The features are computed on the GPU if torch can use one, otherwise on the CPU, which takes longer. The
image loader uses processes only where /dev/shm has room for them (containers often give it 64 MB).
"""
import json
import os
import shutil
import sys
import tempfile

WEIGHTS = "inception-2015-12-05.pt"
CACHE = "build/fid"


def prefetch() -> None:
    from cleanfid.downloads_helper import check_download_inception
    from cleanfid.features import get_reference_statistics

    get_reference_statistics("cifar10", 32, mode="clean", split="train")
    os.makedirs(CACHE, exist_ok=True)
    shutil.copy(check_download_inception(fpath="/tmp"), os.path.join(CACHE, WEIGHTS))
    print(f"clean-fid files are in place, with a copy of the Inception weights in {CACHE}/")


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    if sys.argv[1] == "--prefetch":
        return prefetch()
    import numpy as np
    import torch
    from cleanfid import fid
    from PIL import Image

    if os.path.exists(os.path.join(CACHE, WEIGHTS)) and not os.path.exists(os.path.join("/tmp", WEIGHTS)):
        part = os.path.join("/tmp", f"{WEIGHTS}.{os.getpid()}.part")  # two jobs on one node may do this at once
        shutil.copy(os.path.join(CACHE, WEIGHTS), part)
        os.replace(part, os.path.join("/tmp", WEIGHTS))
    path = sys.argv[1]
    images = np.load(path)
    with tempfile.TemporaryDirectory() as tmp:
        for i, im in enumerate(images):
            Image.fromarray(im).save(f"{tmp}/{i:06d}.png")
        shm = shutil.disk_usage("/dev/shm").free if os.path.isdir("/dev/shm") else 0
        score = fid.compute_fid(tmp, dataset_name="cifar10", dataset_res=32, dataset_split="train", mode="clean",
                                device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
                                num_workers=min(8, os.cpu_count() or 1) if shm > 2 << 30 else 0)
    rec = dict(samples=path, n=int(len(images)), fid=float(score))
    print(json.dumps(rec))
    with open(os.path.join(os.path.dirname(os.path.abspath(path)), "fid.json"), "w") as f:
        f.write(json.dumps(rec) + "\n")
    os.makedirs("results", exist_ok=True)
    with open("results/fid.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
