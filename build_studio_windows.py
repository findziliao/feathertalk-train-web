"""Assemble a relocatable Windows distribution using the working training interpreter."""
import argparse
from pathlib import Path
import shutil
import sys

from guide_data import HERE, UPSTREAM, WORK, ffmpeg_executable

IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", ".git", ".pytest_cache")


def copy(src, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, target, dirs_exist_ok=True, ignore=IGNORE)
    else:
        shutil.copy2(src, target)


def build(dest):
    dest.mkdir(parents=True, exist_ok=False)
    copy(HERE/"STUDIO-WEB.md", dest/"STUDIO-WEB.md")
    copy(HERE/"Start FeatherTalk Studio.cmd", dest/"Start FeatherTalk Studio.cmd")
    runtime = dest/"runtime"
    base = Path(sys.base_prefix)
    for name in ("python.exe", "pythonw.exe", "DLLs", "LICENSE.txt"):
        copy(base/name, runtime/name)
    for dll in base.glob("*.dll"):
        copy(dll, runtime/dll.name)
    shutil.copytree(base/"Lib", runtime/"Lib", ignore=shutil.ignore_patterns("site-packages", "__pycache__", "*.pyc"))
    packages = runtime/"Lib/site-packages"
    installed = Path(sys.prefix)/"Lib/site-packages"
    for item in installed.iterdir():
        if item.name not in ("duix-media.pth", "__pycache__"):
            copy(item, packages/item.name)
    # The development environment supplies these wheels via an external .pth.
    import cv2
    media = Path(cv2.__file__).parents[1]
    for pattern in ("cv2", "opencv*.dist-info", "numpy*", "PIL", "pillow*.dist-info", "sounddevice*",
                    "_sounddevice*", "cffi*", "_cffi*", "pycparser*", "packaging*"):
        for item in media.glob(pattern):
            copy(item, packages/item.name)
    guide = dest/"feathertalk-guide"
    copy(HERE/"studio_web", guide/"studio_web")
    for name in ("studio_server", "studio_engine", "studio_build", "studio_speech", "studio_mouth_detail", "studio_refine_hd", "guide_data", "review_guide",
                 "audit_sync", "guide_detail", "train_guide", "pack_android"):
        copy(HERE/(name+".py"), guide/(name+".py"))
    for name in ("SyncNetModel.py", "syncnet-hf.model"):
        copy(WORK/"syncnet"/name, guide/"work/syncnet"/name)
    copy(WORK/"mnn-models/feather_hubert.mnn", guide/"work/mnn-models/feather_hubert.mnn")
    demo = WORK/"mobile-bundle/ocean"
    if demo.is_dir():
        copy(demo, guide/"work/mobile-bundle/ocean")
    copy(Path(ffmpeg_executable()), guide/"bin/ffmpeg.exe")
    for item in [*UPSTREAM.glob("*.py"), UPSTREAM/"LICENSE", UPSTREAM/"feather_hubert.pth",
                 UPSTREAM/"data_utils", UPSTREAM/"FeatherTalk-CPP/tools/export_models.py"]:
        copy(item, dest/"FeatherTalk"/item.relative_to(UPSTREAM))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    build(parser.parse_args().destination.resolve())
