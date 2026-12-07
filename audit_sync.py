"""Measure source A/V offset with Oxford SyncNet's audio/visual embeddings."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import torch
from python_speech_features import mfcc
from scipy.ndimage import median_filter

from guide_data import WORK, ffmpeg, read_image, read_wave, save_json

SYNCNET = WORK / "syncnet"
sys.path.insert(0, str(SYNCNET))
from SyncNetModel import S


def stable_bounds(points):
    lower, upper = points.min(axis=1), points.max(axis=1)
    widths = upper[:, 0] - lower[:, 0]
    lower[:, 1] -= widths * 0.18
    return median_filter(np.concatenate([lower, upper], axis=1), size=(13, 1))


def crop(image, bounds):
    x1, y1, x2, y2 = bounds
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    scale = max(x2 - x1, y2 - y1) * 0.5
    sx, sy = int(cx - scale * 1.4), int(cy - scale)
    ex, ey = int(cx + scale * 1.4), int(cy + scale * 1.8)
    return cv2.resize(image[sy:ey, sx:ex], (224, 224))


def source_frames(directory):
    images = sorted((directory / "full_body_img").glob("*.jpg"), key=lambda path: int(path.stem))
    points = np.array([
        np.loadtxt(directory / "landmarks" / f"{image.stem}.lms") for image in images
    ])
    return np.stack([
        crop(read_image(image), bounds)
        for image, bounds in zip(images, stable_bounds(points), strict=True)
    ])


def rendered_inputs(path):
    reports = [path.parent / name for name in ("final-selection.json", "pilot-selection.json")]
    reports.insert(0, path.with_suffix(".json"))
    report = next(candidate for candidate in reports if candidate.exists())
    loop = json.loads(report.read_text(encoding="utf-8"))["loop"]
    indices = range(loop["start"], loop["end_inclusive"] + 1)
    points = np.array([np.loadtxt(WORK / f"clip-00/landmarks/{i}.lms") for i in indices])
    bounds = stable_bounds(points)
    capture = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            ok, image = capture.read()
            if not ok:
                break
            frames.append(crop(image, bounds[len(frames) % len(bounds)]))
    finally:
        capture.release()
    audio = ffmpeg("-i", path, "-map", "0:a:0", "-ac", 1, "-ar", 16000, "-f", "s16le", "-",
                   stdout=subprocess.PIPE).stdout
    return np.stack(frames), np.frombuffer(audio, dtype="<i2").astype(np.float32)


@torch.inference_mode()
def embeddings(video, waveform, model, stride):
    features = mfcc(waveform, 16000).astype(np.float32)
    count = min(len(video) - 4, (len(features) - 20) // 4 + 1)
    indices = np.arange(0, count, stride)
    video_embeddings = []
    audio_embeddings = []
    for start in range(0, len(indices), 8):
        positions = indices[start:start + 8]
        windows = np.stack([video[i:i + 5] for i in positions])
        windows = torch.from_numpy(windows.transpose(0, 4, 1, 2, 3).copy()).float()
        video_embeddings.append(model.forward_lip(windows))
    for start in range(0, count, 32):
        audio = np.stack([features[i * 4:i * 4 + 20].T for i in range(start, min(start + 32, count))])
        audio_embeddings.append(model.forward_aud(torch.from_numpy(audio[:, None])))
    energies = np.array([np.mean(waveform[i * 640:(i + 5) * 640] ** 2) for i in range(count)])
    return indices, torch.cat(video_embeddings), torch.cat(audio_embeddings), energies


def score(indices, video, audio, energies, start, end):
    # Exclude quiet five-frame windows and restrict each shift to identical video samples.
    margin = 12
    loud = np.array([energies[max(0, i-margin):i+margin+1].max() > energies.max() * 0.025
                     for i in indices])
    active = loud & (indices >= max(start, margin)) & (indices < min(end, len(audio) - margin))
    frames = indices[active]
    if len(frames) < 12:
        return None
    scores = [
        (video[active] - audio[frames + i]).norm(dim=1).mean().item()
        for i in range(-margin, margin + 1)
    ]
    winner = int(np.argmin(scores))
    return {
        "frames": len(frames),
        "audio_lags_video_frames": winner - margin,
        "confidence": round(float(np.median(scores)) - scores[winner], 3),
        "gain_over_zero_offset": round(scores[margin] - scores[winner], 3),
        "distances": [round(value, 3) for value in scores],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=SYNCNET / "syncnet-hf.model")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--clips", type=int, nargs="+", default=list(range(1, 8)))
    parser.add_argument("--render", type=Path, nargs="+", help="audit rendered portrait videos")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    model = S().eval()
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    if args.render:
        for path in args.render:
            data = embeddings(*rendered_inputs(path), model, args.stride)
            record = {"video": path.name, "whole": score(*data, 0, len(data[2]))}
            print(record, flush=True)
            save_json(path.parent / f"syncnet-{path.stem}.json", record)
        return
    records = []
    for index in args.clips:
        directory = WORK / f"clip-{index:02d}"
        data = embeddings(source_frames(directory), read_wave(directory / "speech.wav") * 32768,
                          model, args.stride)
        record = {"clip": index, "whole": score(*data, 0, len(data[2])),
                  "windows": [score(*data, a, b) for a, b in ((0, 100), (75, 175), (150, 250))]}
        records.append(record)
        print(record, flush=True)
        save_json(WORK / "syncnet-source-audit.json", {"clips": records})


if __name__ == "__main__":
    main()
