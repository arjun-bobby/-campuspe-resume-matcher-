"""Download the public resume/JD fit dataset from the Hugging Face Hub (no login needed).

Source: https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit
The files are NOT committed to git (the dataset card declares no licence), so
anyone reproducing the project runs this script first.
"""
import hashlib
import os
import urllib.request

BASE = "https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit/resolve/main/"
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
# SHA-256 of the files used for every number in this repo (downloaded 27 Nov 2026).
EXPECTED = {
    "train.csv": "b86fa488a21258015de1750633a9ac410f701ff96bf533f68978dbe3adec6d40",
    "test.csv": "f3c48f4cc3559bf192ebb9c241a30c601b5b8b3eee6f1656dd4d26dfd4b0887a",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, expected in EXPECTED.items():
        path = os.path.join(OUT, name)
        if not os.path.exists(path):
            print("downloading", name)
            urllib.request.urlretrieve(BASE + name, path)
        digest = sha256(path)
        status = "OK" if expected in (None, digest) else "MISMATCH (dataset changed upstream!)"
        print(f"{name}: sha256={digest} {status}")


if __name__ == "__main__":
    main()
