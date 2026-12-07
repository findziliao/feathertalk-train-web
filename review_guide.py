"""Compare speech on a shared idle loop and measure held-out audio conditioning."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import numpy as np
import torch

from guide_data import (
    FPS, SAMPLES_PER_FRAME, UPSTREAM, WORK, audio_features, ffmpeg,
    get_best_device, load_feather_hubert, oral_region, read_wave, save_json, shift_waveform, source_clips,
)
from dataset_mouth_roi import MouthRoiConfig, mouth_roi_from_landmarks
from face_utils import FACE_BORDER, gather_audio_window, read_image, read_landmarks, reshape_audio_feat
from inference import load_model, paste_prediction, prepare_model_input

ROI = MouthRoiConfig()
GUIDE_TEXT = "歡迎嚟到海洋公園。前面就係大熊貓之旅。睇完熊貓，可以慢慢行去海濱樂園。"


@lru_cache(maxsize=12)
def tracked_points(clip, index):
    return read_landmarks(str(clip / f"landmarks/{index}.lms"))


def resources(clip, index, device):
    image = read_image(clip / f"full_body_img/{index}.jpg")
    lms = str(clip / f"landmarks/{index}.lms")
    return image, prepare_model_input(image, lms, device)


def inputs(features, indices, model, device):
    return torch.stack([
        reshape_audio_feat(
            gather_audio_window(features, i, half_window=model.audio_half_window),
            raw_hubert=model.raw_hubert_audio,
        )
        for i in indices
    ]).to(device)


def features_for(wav, encoder, device, frame_count=None):
    waveform = read_wave(wav)
    frames = frame_count or int(np.ceil(len(waveform) / SAMPLES_PER_FRAME))
    return audio_features(waveform, frames, encoder, device)


def opening(points):
    width = max(1, int(points[96, 0] - points[90, 0]))
    return float(np.maximum(0, points[[109, 108, 107], 1] - points[[103, 104, 105], 1]).mean() / width)


def lag_sweep(envelope, aperture, begin, finish):
    results = {}
    for shift in range(-12, 13):
        start = max(begin, -shift)
        end = min(finish, len(aperture) - shift)
        pair = (envelope[start:end], aperture[start + shift:end + shift])
        results[shift] = float(np.corrcoef(*pair)[0, 1])
    best = max(results, key=results.get)
    return {"start_frame": begin, "end_frame_exclusive": finish,
            "zero_lag_correlation": round(results[0], 3),
            "best_lag_ms_aperture_after_audio": best * 40,
            "best_correlation": round(results[best], 3)}


def alignment_audit():
    records = []
    for index in range(1, 8):
        clip = WORK / f"clip-{index:02d}"
        count = json.loads((clip / "prepared.json").read_text(encoding="utf-8"))["frames"]
        wave = read_wave(clip / "speech.wav")[:count * SAMPLES_PER_FRAME]
        wave = np.pad(wave, (0, count * SAMPLES_PER_FRAME - len(wave)))
        envelope = np.sqrt(np.mean(wave.reshape(count, SAMPLES_PER_FRAME) ** 2, axis=1))
        aperture = np.array([opening(tracked_points(clip, i)) for i in range(count)])
        windows = [(0, 100), (75, 175), (150, count)]
        records.append({"clip": index, **lag_sweep(envelope, aperture, 0, count),
                        "windows": [lag_sweep(envelope, aperture, lo, hi) for lo, hi in windows]})
    return records


def choose_loop(clip, *, preroll=0, max_frames=None):
    count = json.loads((clip / "prepared.json").read_text(encoding="utf-8"))["frames"]
    landmarks = np.stack([tracked_points(clip, i) for i in range(count)])
    # Compare the whole frame as well as the landmarks, so a similar face pose
    # cannot hide a jump in the eyes, background or shoulders.
    aperture = np.array([opening(points) for points in landmarks])
    stable = landmarks[:, [1, 31, 52, 90, 96]]
    previews = np.stack([
        cv2.resize(read_image(clip / f"full_body_img/{i}.jpg"), (44, 80),
                   interpolation=cv2.INTER_AREA)
        for i in range(count)
    ]).astype(np.float32)
    candidates = []
    for start in range(preroll, count - 125):
        for end in range(start + 125, min(count, start + max_frames) if max_frames else count):
            pose_error = np.linalg.norm(stable[start] - stable[end], axis=-1).mean()
            pixel_error = np.abs(previews[start] - previews[end]).mean()
            lip_penalty = 50 * float(aperture[start:end + 1].mean()) + 30 * (
                aperture[start] + aperture[end]
            )
            candidates.append((pose_error + pixel_error + lip_penalty, start, end))
    if not candidates:
        raise ValueError("Idle video needs at least five seconds plus the transition preroll")
    score, start, end = min(candidates)
    return {"start": start, "end_inclusive": end, "score": round(float(score), 3)}


def batches(count, size=8):
    for start in range(0, count, size):
        yield range(start, min(start + size, count))


@torch.inference_mode()
def validation_score(model, features, device, clip=None):
    clip = clip or WORK / "clip-07"
    fixed_reference = resources(clip, 0, device)[1][0][:, :3]
    total_aligned = total_shifted = total_change = 0.0
    gradient_error = gradient_prediction = gradient_target = 0.0
    oral_gradient_error = oral_prediction = oral_target = 0.0
    count = 0
    # Skip the boundaries so a shifted control always has a complete window.
    samples = list(range(16, min(len(features) - 24, 208), 4))
    if not samples:
        raise ValueError("Validation clip is too short")
    for batch in batches(len(samples)):
        frames = [samples[i] for i in batch]
        records = [resources(clip, i, device)[1] for i in frames]
        images = torch.cat([torch.cat((fixed_reference, row[0][:, 3:]), dim=1) for row in records])
        aligned = model(images, inputs(features, frames, model, device)).cpu().numpy()
        shifted = model(images, inputs(features, [i + 13 for i in frames], model, device)).cpu().numpy()
        for i, row, correct, wrong in zip(frames, records, aligned, shifted, strict=True):
            landmarks = tracked_points(clip, i)
            x1, y1, x2, y2 = mouth_roi_from_landmarks(landmarks, ROI)
            oral_mask, _ = oral_region(landmarks)
            oral_mask = oral_mask[0, y1:y2, x1:x2].astype(bool)
            target = row[1][y1 + FACE_BORDER:y2 + FACE_BORDER, x1 + FACE_BORDER:x2 + FACE_BORDER]
            target = target.transpose(2, 0, 1) / 255
            a, b = correct[:, y1:y2, x1:x2], wrong[:, y1:y2, x1:x2]
            total_aligned += np.abs(a - target).mean()
            total_shifted += np.abs(b - target).mean()
            total_change += np.abs(a - b).mean()
            for axis in (1, 2):
                pred_gradient = np.diff(a, axis=axis)
                target_gradient = np.diff(target, axis=axis)
                gradient_error += np.abs(pred_gradient - target_gradient).mean() * 0.5
                gradient_prediction += np.abs(pred_gradient).mean() * 0.5
                gradient_target += np.abs(target_gradient).mean() * 0.5
                if axis == 1:
                    valid = oral_mask[:-1] & oral_mask[1:]
                else:
                    valid = oral_mask[:, :-1] & oral_mask[:, 1:]
                if valid.any():
                    oral_gradient_error += np.abs(pred_gradient[:, valid] - target_gradient[:, valid]).mean() * 0.5
                    oral_prediction += np.abs(pred_gradient[:, valid]).mean() * 0.5
                    oral_target += np.abs(target_gradient[:, valid]).mean() * 0.5
            count += 1
    metrics = {name: round(float(value) / count * 255, 3) for name, value in (
        ("aligned_mouth_mae_8bit", total_aligned), ("shifted_mouth_mae_8bit", total_shifted),
        ("audio_change_mouth_mae_8bit", total_change), ("mouth_gradient_mae_8bit", gradient_error),
        ("oral_gradient_mae_8bit", oral_gradient_error),
    )}
    metrics["predicted_to_target_gradient_ratio"] = round(float(gradient_prediction / gradient_target), 3)
    metrics["oral_gradient_ratio"] = round(float(oral_prediction / oral_target), 3)
    return metrics


def blend(model_input, prediction, frame, alpha):
    face = model_input[1]
    inner = face[FACE_BORDER:-FACE_BORDER, FACE_BORDER:-FACE_BORDER]
    # Feather the crop boundary; only the central mouth/cheek area is replaced.
    y, x = np.ogrid[:144, :144]
    radius = ((x - 72) / 68) ** 2 + ((y - 72) / 69) ** 2
    weight = np.clip((1 - radius) * 4, 0, 1)[..., None] * alpha
    patch = (inner * (1 - weight) + prediction * 255 * weight).clip(0, 255).astype(np.uint8)
    paste_prediction(frame, patch, face, model_input[2], model_input[3])


def directml_visual(checkpoint, output):
    subprocess.run(
        [sys.executable, str(UPSTREAM / "FeatherTalk-CPP/tools/export_models.py"),
         "--feather-checkpoint", str(UPSTREAM / "feather_hubert.pth"),
         "--visual-checkpoint", checkpoint, "--output-dir", str(output)],
        check=True,
    )
    return load_directml_visual(output / "feathertalk_144.onnx")


def load_directml_visual(path):
    import onnxruntime as ort

    if "DmlExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("DirectML requires onnxruntime-directml in the review environment")
    options = ort.SessionOptions()
    options.enable_mem_pattern = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(str(path), options, providers=["DmlExecutionProvider"])
    if session.get_providers()[0] != "DmlExecutionProvider":
        raise RuntimeError("ONNX Runtime could not activate DirectML")

    def predict(images, audio):
        return torch.from_numpy(np.concatenate([
            session.run(["output"], {"input": image[None], "audio": tokens[None]})[0]
            for image, tokens in zip(images.cpu().numpy(), audio.cpu().numpy(), strict=True)
        ]))

    return predict


@torch.inference_mode()
def render(model, features, wav, loop, device, stem, predictor=None, detail_enhancer=None):
    idle = WORK / "clip-00"
    low, high = loop["start"], loop["end_inclusive"]
    length = high - low + 1
    size = (704, 1280)
    wave = read_wave(wav)
    is_silent = not np.any(wave)
    predict = predictor or model
    stem.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=stem.parent) as temporary:
        raw = Path(temporary) / "frames.avi"
        detail = Path(temporary) / "mouth.avi"
        writers = [
            cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, dimensions)
            for path, dimensions in ((raw, size), (detail, (540, 270)))
        ]
        try:
            if not all(writer.isOpened() for writer in writers):
                raise RuntimeError("Unable to create intermediate videos")
            for batch in batches(len(features)):
                indices = [low + i % length for i in batch]
                frames, model_inputs = zip(*(resources(idle, i, device) for i in indices), strict=True)
                if is_silent:
                    predictions = [None] * len(batch)
                else:
                    predictions = predict(
                        torch.cat([row[0] for row in model_inputs]), inputs(features, batch, model, device)
                    ).cpu().numpy().transpose(0, 2, 3, 1)
                for i, index, frame, row, prediction in zip(
                    batch, indices, frames, model_inputs, predictions, strict=True
                ):
                    points = tracked_points(idle, index)
                    cx, cy = points[90:110].mean(axis=0).astype(int)
                    nose_and_mouth = np.s_[cy - 34:cy + 34, cx - 34:cx + 34]
                    before = frame[nose_and_mouth].copy()
                    alpha = min(1.0, i / 3, (len(features) - 1 - i) / 3)
                    if is_silent:
                        alpha = 0
                    if alpha > 0:
                        blend(row, prediction, frame, alpha)
                        if detail_enhancer is not None:
                            frame = detail_enhancer(frame, i, alpha)
                    after = frame[nose_and_mouth]
                    tile = cv2.resize(np.concatenate((before, after), axis=1), (540, 270))
                    writers[0].write(frame)
                    writers[1].write(tile)
        finally:
            for writer in writers:
                writer.release()
        for input_path, output in ((raw, stem.with_name(stem.name + ".mp4")),
                                   (detail, stem.with_name(stem.name + "-mouth.mp4"))):
            ffmpeg("-i", input_path, "-i", wav, "-af", "apad", "-shortest",
                   "-c:v", "libx264", "-preset", "fast", "-crf", 17, "-pix_fmt", "yuv420p",
                   "-c:a", "aac", "-movflags", "+faststart", output)
    print(stem, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--final", action="store_true", help="include the untouched clip 8 audio")
    parser.add_argument("--output", type=Path, default=WORK / "review")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--directml", action="store_true", help="render visual ONNX with Windows DirectML")
    parser.add_argument("--validation-offset", type=int, default=0)
    parser.add_argument("--detail-selection", action="store_true",
                        help="include oral gradient error in the checkpoint ranking")
    parser.add_argument("--extra-tts", type=Path, help="16 kHz mono PCM16 WAV for another unseen sentence")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    device = get_best_device()
    review = args.output.resolve()
    review.mkdir(parents=True, exist_ok=True)
    encoder = load_feather_hubert(UPSTREAM / "feather_hubert.pth", device)
    validation = WORK / "clip-07/speech.wav"
    feature_count = json.loads((validation.parent / "prepared.json").read_text(encoding="utf-8"))["frames"]
    val_features = audio_features(shift_waveform(read_wave(validation), args.validation_offset),
                                  feature_count, encoder, device)
    results = []
    for checkpoint in args.checkpoints:
        metrics = validation_score(load_model(str(checkpoint), device), val_features, device)
        results.append({"checkpoint": str(checkpoint.resolve()), **metrics})
        print(results[-1], flush=True)
    best = min(results, key=lambda row: (
        row["aligned_mouth_mae_8bit"] >= row["shifted_mouth_mae_8bit"],
        row["aligned_mouth_mae_8bit"] + (0.5 * row["oral_gradient_mae_8bit"] if args.detail_selection else 0),
    ))
    selection = review / ("final-selection.json" if args.final else "pilot-selection.json")
    loop = choose_loop(WORK / "clip-00")
    save_json(selection, {"selection": best, "validation": results, "loop": loop,
                          "source_audio_alignment_screen": alignment_audit(),
                          "visual_render_backend": "directml" if args.directml else str(device),
                          "validation_audio_advance_frames": args.validation_offset,
                          "detail_selection": args.detail_selection,
                          "tts_voice": "zh-HK-HiuMaanNeural", "tts_text": GUIDE_TEXT})
    model = load_model(best["checkpoint"], device)
    predictor = directml_visual(best["checkpoint"], review / "onnx") if args.directml else None
    tts = WORK / "tts/new-guide.wav"
    ffmpeg("-i", tts.with_suffix(".mp3"), "-af", "adelay=240,apad=pad_dur=0.40",
           "-ar", 16000, "-ac", 1, "-c:a", "pcm_s16le", tts)
    silence = review / "silence.wav"
    ffmpeg("-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t",
           len(read_wave(tts)) / 16000, "-c:a", "pcm_s16le", silence)
    wavs = {"clip-07": validation, "new-guide": tts, "silence": silence}
    if args.extra_tts:
        wavs["extra-tts"] = args.extra_tts
    if args.final:
        wavs["clip-08"] = WORK / "clip-08/speech.wav"
    for label, wav in wavs.items():
        render(model, features_for(wav, encoder, device), wav, loop, device, review / label, predictor)
    if args.final:
        ffmpeg("-i", source_clips()[8][0], "-i", review / "clip-08.mp4",
               "-filter_complex",
               "[0:v]fps=25:start_time=0,scale=352:640,setsar=1[left];"
               "[1:v]scale=352:640,setsar=1[right];[left][right]hstack=shortest=1[video]",
               "-map", "[video]", "-map", "1:a", "-c:a", "copy", "-c:v", "libx264",
               "-preset", "fast", "-crf", 17, "-pix_fmt", "yuv420p", "-movflags", "+faststart",
               "-shortest", review / "clip-08-reference.mp4")


if __name__ == "__main__":
    main()
