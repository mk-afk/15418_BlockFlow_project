"""Dataset files read by both trainers:

    int32 header[16]   magic, version, N, C, H, W, num_classes, 0...
    uint8 labels[N]
    uint8 images[N*C*H*W]   (NCHW)
"""
from __future__ import annotations

import numpy as np

DATA_MAGIC = 4180001


def write_dataset(path: str, images: np.ndarray, labels: np.ndarray, num_classes: int) -> None:
    hdr = np.zeros(16, dtype=np.int32)
    hdr[:7] = [DATA_MAGIC, 1, *images.shape, num_classes]
    with open(path, "wb") as f:
        f.write(hdr.tobytes())
        f.write(np.ascontiguousarray(labels, dtype=np.uint8).tobytes())
        f.write(np.ascontiguousarray(images, dtype=np.uint8).tobytes())


def read_dataset(path: str):
    with open(path, "rb") as f:
        hdr = np.frombuffer(f.read(64), dtype=np.int32)
        assert hdr[0] == DATA_MAGIC, f"{path}: not a BlockFlow dataset file"
        N, C, H, W, nc = (int(v) for v in hdr[2:7])
        labels = np.frombuffer(f.read(N), dtype=np.uint8).copy()
        images = np.frombuffer(f.read(N * C * H * W), dtype=np.uint8).reshape(N, C, H, W).copy()
    return images, labels, nc


CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR_MD5 = "c58f30108f718f92721af3b95e74349a"


def cifar10_arrays(root: str, train: bool):
    """CIFAR-10 as (N, 3, 32, 32) uint8 and labels, from the archive of its authors. Needs numpy only and
    gives the same images in the same order as torchvision."""
    import hashlib
    import os
    import pickle
    import shutil
    import tarfile
    import urllib.request

    os.makedirs(root, exist_ok=True)
    tgz = os.path.join(root, "cifar-10-python.tar.gz")
    if not os.path.exists(tgz):
        print(f"downloading {CIFAR_URL}", flush=True)
        # With a timeout, a stalled connection ends in an error (run again) instead of waiting forever.
        with urllib.request.urlopen(CIFAR_URL, timeout=60) as r, open(tgz + ".part", "wb") as f:
            shutil.copyfileobj(r, f)
        os.replace(tgz + ".part", tgz)
    with open(tgz, "rb") as f:
        assert hashlib.md5(f.read()).hexdigest() == CIFAR_MD5, f"{tgz} is damaged: delete it and run again"
    names = [f"data_batch_{i}" for i in range(1, 6)] if train else ["test_batch"]
    images, labels = [], []
    with tarfile.open(tgz) as tar:
        for name in names:
            batch = pickle.load(tar.extractfile(f"cifar-10-batches-py/{name}"), encoding="latin1")
            images.append(np.asarray(batch["data"], dtype=np.uint8).reshape(-1, 3, 32, 32))
            labels.extend(batch["labels"])
    return np.concatenate(images), np.asarray(labels)


def prepare(name: str, out: str, split: str = "train", root: str = "data/raw") -> None:
    """Downloads MNIST (zero-padded to 32x32, needs torchvision) or CIFAR-10 and writes a dataset file."""
    train = split == "train"
    if name == "mnist":
        import torchvision

        ds = torchvision.datasets.MNIST(root, train=train, download=True)
        images = np.pad(ds.data.numpy()[:, None], ((0, 0), (0, 0), (2, 2), (2, 2)))
        labels = ds.targets.numpy()
    else:
        images, labels = cifar10_arrays(root, train)
    write_dataset(out, images, labels, 10)
    print(f"wrote {out}: {images.shape[0]} images of shape {images.shape[1:]}")
