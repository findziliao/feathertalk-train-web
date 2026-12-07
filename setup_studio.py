"""Fetch the pinned upstream dependencies and prepare the shared audio model."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
UPSTREAM = HERE.parent/"FeatherTalk"
FEATHER_COMMIT = "7a8bb0439eb5da5e10601168df329a7052b7edf3"
SYNCNET = "https://raw.githubusercontent.com/joonson/syncnet_python/907c0b579c2e2d83f0eae1b2ac9e720cde4e5623/"
WEIGHTS = "https://huggingface.co/lithiumice/syncnet/resolve/16abbb51f33a0f34acd9add2ad0741bce6496531/syncnet_v2.model"
WEIGHTS_SHA = "961e8696f888fce4f3f3a6c3d5b3267cf5b343100b238e79b2659bff2c605442"


def download(url, target, sha=None):
    if target.is_file():
        if not sha or hashlib.sha256(target.read_bytes()).hexdigest() == sha:
            return
        raise ValueError(f"File checksum differs from the pinned download: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    staged = target.with_suffix(".download")
    try:
        with urlopen(url, timeout=90) as source, staged.open("wb") as output:
            shutil.copyfileobj(source, output)
        if sha and hashlib.sha256(staged.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Download checksum mismatch: {target}")
        staged.replace(target)
    finally:
        staged.unlink(missing_ok=True)


def install():
    if not UPSTREAM.exists():
        UPSTREAM.mkdir()
        subprocess.run(["git", "init", "-q", str(UPSTREAM)], check=True)
    git = ["git", "-C", str(UPSTREAM)]
    if not (UPSTREAM/".git").exists():
        raise SystemExit(f"Expected FeatherTalk Git checkout at {UPSTREAM}")
    head = subprocess.run([*git, "rev-parse", "--verify", "HEAD"], capture_output=True, text=True)
    if head.returncode:
        subprocess.run([*git, "fetch", "--depth", "1", "https://github.com/anliyuan/FeatherTalk.git",
                        FEATHER_COMMIT], check=True)
        subprocess.run([*git, "checkout", "--detach", "FETCH_HEAD"], check=True)
    elif head.stdout.strip() != FEATHER_COMMIT:
        raise SystemExit(f"Existing FeatherTalk checkout must be at {FEATHER_COMMIT}: {UPSTREAM}")
    patch = HERE/"feathertalk-windows-paths.patch"
    if subprocess.run([*git, "apply", "--reverse", "--check", str(patch)], capture_output=True).returncode:
        subprocess.run([*git, "apply", str(patch)], check=True)

    sync = HERE/"work/syncnet"
    download(SYNCNET+"SyncNetModel.py", sync/"SyncNetModel.py")
    download(SYNCNET+"LICENSE.md", sync/"LICENSE.md")
    download(WEIGHTS, sync/"syncnet-hf.model", WEIGHTS_SHA)

    from studio_engine import Network, convert_mnn
    import numpy as np

    models = HERE/"work/mnn-models"
    models.mkdir(parents=True, exist_ok=True)
    audio = models/"feather_hubert.mnn"
    if not audio.is_file():
        sys.path.insert(0, str(UPSTREAM/"FeatherTalk-CPP/tools"))
        from export_models import export_feather
        onnx = models/"feather_hubert.onnx"
        export_feather(UPSTREAM/"feather_hubert.pth", onnx, 17)
        convert_mnn(onnx, audio)
    hidden = Network(audio).run("hidden", waveform=np.zeros((1,16080), dtype=np.float32))
    if hidden.shape != (1,50,1024) or not np.isfinite(hidden).all():
        raise RuntimeError("FeatherHuBERT MNN output did not pass validation")
    print("Studio assets are ready. Start with Start FeatherTalk Studio.cmd.")


if __name__ == "__main__":
    install()
