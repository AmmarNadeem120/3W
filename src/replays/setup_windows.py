"""Install the pinned Windows notebook runtimes inside the checkout.

AI assistance: OpenAI Codex implemented this bootstrap.
"""

import argparse
from hashlib import file_digest, sha256
from pathlib import Path
import shutil
import subprocess
import tarfile
from urllib.request import urlopen
from zipfile import ZipFile


CPYTHON = "https://www.python.org/ftp/python/3.6.8"
ANACONDA = "https://repo.anaconda.com/pkgs/main/win-64"
ASSETS = {
    "python-3.6.8-embed-amd64.zip": (CPYTHON, "efadf25a090c8438b3cbe27574fb36bd40c80e20a03939188a1d5051685495dd"),
    "python-3.8.11-h6244533_1.tar.bz2": (ANACONDA, "363909e20351e030c32174dd16153967da55e941b01d4918ff21c119cd500a37"),
    "openssl-1.1.1w-h2bbff1b_0.tar.bz2": (ANACONDA, "0474e14823c734edc088bef98b829149a47ed8b4654f9638926c2fe4bbc40f38"),
    "sqlite-3.45.3-h2bbff1b_0.tar.bz2": (ANACONDA, "7f445822dbed4137e0e405d5a889e0322d1b8cfdceaf745c334c80ad4ff9488d"),
    "pip-21.3.1-py3-none-any.whl": (
        "https://files.pythonhosted.org/packages/a4/6d/6463d49a933f547439d6b5b98b46af8742cc03ae83543e4d7688c2420f8b",
        "deaf32dcd9ab821e359cd8330786bcd077604b5c5730c0b096eda46f95c24a2d",
    ),
    "future-0.17.1.tar.gz": (
        "https://files.pythonhosted.org/packages/90/52/e20466b85000a181e1e144fd8305caf2cf475e2f9674e797b222f8105f5f",
        "67045236dcfd6816dc439556d009594abf643e5eb48992e36beac09c2ca659b8",
    ),
}


def verified_asset(cache, name):
    base, expected = ASSETS[name]
    path = cache / name
    if not path.is_file():
        url = f"{base}/{name}"
        print(f"Downloading {url}", flush=True)
        pending = path.with_suffix(".download")
        with urlopen(url, timeout=90) as source, pending.open("wb") as target:
            shutil.copyfileobj(source, target)
        pending.replace(path)
    with path.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected SHA-256 for {path}. Remove this archive to retry the download.")
    return path


def run(*args):
    subprocess.run(args, check=True)


def vargas_python(cache, runtime):
    with ZipFile(verified_asset(cache, "python-3.6.8-embed-amd64.zip")) as archive:
        archive.extractall(runtime)
    (runtime / "python36._pth").write_text("python36.zip\n.\nLib/site-packages\nimport site\n", encoding="ascii")
    with ZipFile(verified_asset(cache, "pip-21.3.1-py3-none-any.whl")) as archive:
        archive.extractall(runtime / "Lib/site-packages")
    run(runtime / "python.exe", "-m", "pip", "install", "--disable-pip-version-check",
        "setuptools==59.6.0", "wheel==0.37.1")
    if not (cache / "future-0.17.1-py3-none-any.whl").exists():
        with tarfile.open(verified_asset(cache, "future-0.17.1.tar.gz")) as archive:
            archive.extractall(cache, filter="data")
        # The embedded interpreter skips the working directory. This sdist imports
        # its own source at build time, so expose its directory only while building.
        subprocess.run([
            runtime / "python.exe", "-c",
            "import os, runpy, sys; sys.path.insert(0, os.getcwd()); "
            "sys.argv = ['setup.py', 'bdist_wheel', '--dist-dir', sys.argv[1]]; "
            "runpy.run_path('setup.py', run_name='__main__')",
            cache,
        ], cwd=cache / "future-0.17.1", check=True)


def fernandes_python(cache, runtime):
    with tarfile.open(verified_asset(cache, "python-3.8.11-h6244533_1.tar.bz2")) as archive:
        archive.extractall(runtime, filter="data")
    for asset, names in (
        ("openssl-1.1.1w-h2bbff1b_0.tar.bz2", ("libcrypto-1_1-x64.dll", "libssl-1_1-x64.dll")),
        ("sqlite-3.45.3-h2bbff1b_0.tar.bz2", ("sqlite3.dll",)),
    ):
        with tarfile.open(verified_asset(cache, asset)) as archive:
            for name in names:
                with archive.extractfile(f"Library/bin/{name}") as source, (runtime / "DLLs" / name).open("wb") as target:
                    shutil.copyfileobj(source, target)
    run(runtime / "python.exe", "-m", "ensurepip", "--upgrade")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper", choices=("vargas", "fernandes"))
    parser.add_argument("runtime", type=Path)
    args = parser.parse_args()
    runtime = args.runtime.resolve()
    python = runtime / "python.exe"
    cache = Path("external/replay-downloads").resolve()
    requirements = Path(__file__).with_name({
        "vargas": "3w_benchmark2_legacy_requirements.txt",
        "fernandes": "3w_fernandes_replay_requirements.txt",
    }[args.paper])
    lock = sha256(requirements.read_bytes()).hexdigest()
    ready = runtime / ".ready"
    if python.is_file() and ready.is_file() and ready.read_text() == lock:
        return
    cache.mkdir(parents=True, exist_ok=True)
    installer = vargas_python if args.paper == "vargas" else fernandes_python
    installer(cache, runtime)
    run(python, "-c", "import ssl, sqlite3; print(ssl.OPENSSL_VERSION)")
    run(python, "-m", "pip", "install", "--disable-pip-version-check",
        "--find-links", cache, "-r", requirements)
    ready.write_text(lock, encoding="ascii")


if __name__ == "__main__":
    main()
