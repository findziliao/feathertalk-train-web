"""Prepare the Ocean Park source clips with the pinned FeatherTalk checkout."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import wave

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
UPSTREAM = ROOT / "FeatherTalk"
WORK = HERE / "work"
FPS = 25
SAMPLES_PER_FRAME = 640
TRAIN_IDS = range(1, 7)
sys.path[:0] = [str(UPSTREAM), str(UPSTREAM / "data_utils")]

from face_utils import FACE_BORDER, FACE_CROP_SIZE, FACE_INNER_SIZE, compute_face_bbox, read_image
from feather_hubert.feather_hubert import (
    HUBERT_KERNEL, HUBERT_STRIDE, get_best_device,
    get_feather_hubert_from_16k_speech, load_feather_hubert,
)


def ffmpeg_executable():
    bundled = HERE / "bin/ffmpeg.exe"
    if bundled.is_file():
        return str(bundled)
    installed = shutil.which("ffmpeg")
    if installed:
        return installed
    legacy = ROOT / "lily-training/clip1-frame-pilot/deps/imageio_ffmpeg/binaries"
    existing = next(legacy.glob("ffmpeg*.exe"), None)
    if existing:
        return str(existing)
    from imageio_ffmpeg import get_ffmpeg_exe
    return get_ffmpeg_exe()


def ffmpeg(*args, stdout=None):
    return subprocess.run(
        [ffmpeg_executable(), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
         *map(str, args)],
        stdout=stdout, check=True,
    )


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def oral_region(landmarks):
    x1, y1, x2, _ = compute_face_bbox(landmarks)
    scale = FACE_CROP_SIZE / (x2 - x1)
    contour = np.rint((landmarks[102:110] - (x1, y1)) * scale - FACE_BORDER).astype(np.int32)
    mask = np.zeros((FACE_INNER_SIZE, FACE_INNER_SIZE), np.uint8)
    cv2.fillPoly(mask, [contour], 1)
    area = float(cv2.contourArea(contour))
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    return mask[None].astype(np.float32), area


def read_wave(path):
    with wave.open(str(path), "rb") as source:
        if (source.getnchannels(), source.getsampwidth(), source.getframerate()) != (1, 2, 16000):
            raise ValueError(f"Expected 16 kHz mono PCM16: {path}")
        return np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").astype(np.float32) / 32768


def source_clips():
    source = ROOT / "訓練視頻2"
    report = ROOT / "guide6-work/01-materials/materials.json"
    return {
        item["index"]: (source / item["file"], item["sha256"])
        for item in json.loads(report.read_text(encoding="utf-8"))["clips"]
    }


@torch.inference_mode()
def prepare_clip(index, source, expected_hash, detector, *, work=WORK):
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != expected_hash:
        raise ValueError(f"Source differs from the materials audit: {source}")
    directory = work / f"clip-{index:02d}"
    directory.mkdir(parents=True, exist_ok=True)
    metadata = directory / "prepared.json"
    if metadata.exists():
        stored = json.loads(metadata.read_text(encoding="utf-8"))
        if stored["sha256"] == digest and stored.get("frames", 0) > 0:
            return stored
    images = directory / "full_body_img"
    landmarks = directory / "landmarks"
    images.mkdir(exist_ok=True)
    landmarks.mkdir(exist_ok=True)
    # Build frames and audio on the same presentation timeline.
    if index:
        ffmpeg("-i", source, "-vn", "-af", "aresample=async=1:first_pts=0",
               "-ar", 16000, "-ac", 1, "-c:a", "pcm_s16le", directory / "speech.wav")
    if index != 8 or work != WORK or not (images / "0.jpg").exists():
        ffmpeg("-i", source, "-an", "-vf", "fps=25:start_time=0",
               "-q:v", 2, "-start_number", 0, images / "%d.jpg")
    frame_count = len(list(images.glob("*.jpg")))
    if not frame_count:
        raise ValueError(f"No frames in {source}")
    height, width = read_image(images / "0.jpg").shape[:2]
    boxes = []
    for frame in range(frame_count):
        image = str(images / f"{frame}.jpg")
        points, x, y = detector.detect(image)
        points = points + (x, y)
        x1, y1, x2, y2 = compute_face_bbox(points)
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"Face crop out of bounds in clip {index}, frame {frame}")
        np.savetxt(landmarks / f"{frame}.lms", points, fmt="%d")
        boxes.append([x1, y1, x2, y2])
    save_json(metadata, info := {"index": index, "source": source.name, "sha256": digest,
                                 "frames": frame_count, "boxes": boxes})
    print(f"Clip {index:02d}: {frame_count} tracked frames", flush=True)
    return info


def audio_features(waveform, frame_count, model, device, stats=None):
    target = frame_count * SAMPLES_PER_FRAME + HUBERT_KERNEL - HUBERT_STRIDE
    waveform = np.pad(waveform[:target], (0, max(0, target - len(waveform))))
    if stats is not None:
        waveform = (waveform - stats[0]) / stats[1]
    encoded = get_feather_hubert_from_16k_speech(waveform, model, device, normalize=stats is None)
    return encoded.reshape(frame_count, 2, model.config.output_dim).numpy()


def shift_waveform(waveform, offset_frames):
    """Advance audio that was recorded after the matching visual event."""
    samples = offset_frames * SAMPLES_PER_FRAME
    if abs(samples) >= len(waveform):
        raise ValueError(f"Audio offset {offset_frames} exceeds clip duration")
    if samples > 0:
        return np.pad(waveform[samples:], (0, samples))
    if samples < 0:
        return np.pad(waveform[:samples], (-samples, 0))
    return waveform


def build_dataset(clips, dataset, offsets, *, work=WORK, locations=None):
    locations = locations or {i: work / f"clip-{i:02d}" for i in TRAIN_IDS}
    for name in ("full_body_img", "landmarks"):
        (dataset / name).mkdir(parents=True, exist_ok=True)
    device = get_best_device()
    encoder = load_feather_hubert(UPSTREAM / "feather_hubert.pth", device)
    waves = [
        shift_waveform(read_wave(locations[index] / "speech.wav"), offsets.get(index, 0))
        for index in TRAIN_IDS
    ]
    combined = np.concatenate(waves)
    stats = (float(combined.mean()), float(np.sqrt(combined.var() + 1e-7)))
    start, ranges, features = 0, [], []
    for index, waveform in zip(TRAIN_IDS, waves, strict=True):
        count = clips[index]["frames"]
        clip = locations[index]
        features.append(audio_features(waveform, count, encoder, device, stats))
        for frame in range(count):
            for folder, extension in (("full_body_img", "jpg"), ("landmarks", "lms")):
                output = dataset / folder / f"{start + frame}.{extension}"
                if not output.exists():
                    os.link(clip / folder / f"{frame}.{extension}", output)
        end = start + count
        ranges.append({"clip": index, "start": start, "end": end,
                       "audio_advance_frames": offsets.get(index, 0)})
        start = end
    np.save(dataset / "aud_hu.npy", np.concatenate(features))
    save_json(dataset / "clip_ranges.json", {"ranges": ranges, "fps": FPS, "normalization": stats})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sync-audit", type=Path, help="apply the audited dominant offset per source")
    args = parser.parse_args()
    default_output = WORK / ("train-aligned" if args.sync_audit else "train")
    dataset = (args.output or default_output).resolve()
    offsets = {}
    if args.sync_audit:
        records = json.loads(args.sync_audit.read_text(encoding="utf-8"))["clips"]
        offsets = {item["clip"]: item["whole"]["audio_lags_video_frames"] for item in records
                   if item["clip"] in TRAIN_IDS and item["whole"]["confidence"] >= 5}
        if set(offsets) != set(TRAIN_IDS):
            raise ValueError("A confident offset is required for every training clip")
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    from get_landmark import Landmark
    os.chdir(UPSTREAM / "data_utils")
    detector = Landmark()
    clips = {i: prepare_clip(i, *entry, detector) for i, entry in sorted(source_clips().items())}
    build_dataset(clips, dataset, offsets)


if __name__ == "__main__":
    main()
