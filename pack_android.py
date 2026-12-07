"""Bundle the tested FeatherTalk assets for the Android demo."""
import argparse
import hashlib
import json
import os
import shutil
import struct
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch

from guide_data import UPSTREAM, WORK, ffmpeg, read_image
from review_guide import choose_loop, prepare_model_input, resources, tracked_points
from detect_face import SCRFD
from face_utils import compute_face_bbox
from guide_detail import FACE_TEMPLATE

DEFAULT_IDLE_VIDEO = WORK.parent.parent / "訓練視頻2/完整手臂・居中版海洋公園導賞員無聲待機影片.mp4"


def mouth_window_covers_poses(pose_path):
    rows = np.fromfile(pose_path, dtype="<f4", offset=16).reshape(-1, 14)
    x, y, w, sigma = rows[:, -4:].T
    blur = np.ceil(3 * sigma)
    # Match the native high-pass bounds including the bilinear interpolation endpoint.
    return bool(np.all(
        (np.floor(x - 0.67 * w) - blur >= 168)
        & (np.ceil(x + 0.67 * w) + blur < 344)
        & (np.floor(y - 0.47 * w) - blur >= 300)
        & (np.ceil(y + 0.47 * w) + blur < 440)
    ))


def transition_frame(idle, outgoing, incoming, weight):
    source = read_image(idle / "full_body_img" / f"{outgoing}.jpg")
    preroll = read_image(idle / "full_body_img" / f"{incoming}.jpg")
    left = tracked_points(idle, outgoing).astype(np.float32)
    right = tracked_points(idle, incoming).astype(np.float32)
    if weight >= 1:
        return preroll, right
    stable = [1, 31, 52, 90, 96]
    alignment, _ = cv2.estimateAffinePartial2D(left[stable], right[stable], method=cv2.LMEDS)
    if alignment is None:
        raise ValueError(f"Cannot align idle transition at {outgoing}")
    identity = np.eye(2, 3)
    toward = (1 - weight) * identity + weight * alignment
    from_preroll = toward @ np.vstack((cv2.invertAffineTransform(alignment), [0, 0, 1]))
    height, width = source.shape[:2]
    points = (1 - weight) * cv2.transform(left[None], toward)[0] + weight * cv2.transform(right[None], from_preroll)[0]
    # Align the actor's face while both aquarium exposures move forward in their original coordinates.
    center = points[90:110].mean(axis=0)
    span = np.linalg.norm(points[90] - points[96])
    y, x = np.ogrid[:height, :width]
    distance = ((x - center[0]) / (2.25 * span)) ** 2 + ((y - center[1] + .55 * span) / (3.0 * span)) ** 2
    cover = np.clip((1.0 - distance) * 2, 0, 1).astype(np.float32)[..., None]
    cover = cover * cover * (3 - 2 * cover)
    unaligned = cv2.addWeighted(source, 1 - weight, preroll, weight, 0)
    aligned = cv2.addWeighted(
        cv2.warpAffine(source, toward, (width, height), borderMode=cv2.BORDER_REFLECT_101), 1 - weight,
        cv2.warpAffine(preroll, from_preroll, (width, height), borderMode=cv2.BORDER_REFLECT_101), weight, 0)
    result = np.rint(unaligned + (aligned.astype(np.float32) - unaligned) * cover).astype(np.uint8)
    return result, points


@torch.inference_mode()
def prepare_idle_video(source, idle):
    from get_landmark import Landmark

    images = idle / "full_body_img"
    landmarks = idle / "landmarks"
    images.mkdir()
    landmarks.mkdir()
    ffmpeg("-i", source, "-an", "-vf", "fps=25:start_time=0",
           "-q:v", 2, "-start_number", 0, images / "%d.jpg")
    count = len(list(images.glob("*.jpg")))
    first = read_image(images / "0.jpg")
    if first is None:
        raise ValueError(f"No decoded video frames: {source}")
    height, width = first.shape[:2]
    cwd = Path.cwd()
    try:
        os.chdir(UPSTREAM / "data_utils")
        detector = Landmark()
        for i in range(count):
            points, x, y = detector.detect(str(images / f"{i}.jpg"))
            points += (x, y)
            x1, y1, x2, y2 = compute_face_bbox(points)
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise ValueError(f"Face crop outside the idle video at frame {i}")
            np.savetxt(landmarks / f"{i}.lms", points, fmt="%d")
    finally:
        os.chdir(cwd)
    info = {"source": source.name, "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "frames": count, "width": width, "height": height}
    (idle / "prepared.json").write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    frames = parser.add_mutually_exclusive_group()
    frames.add_argument("--native-frames", dest="native_frames", action="store_true",
                        help="Keep the idle video's dimensions (default)")
    frames.add_argument("--compact-frames", dest="native_frames", action="store_false",
                        help="Downscale the idle frames to 75 percent of the source dimensions")
    parser.set_defaults(native_frames=True)
    parser.add_argument("--loop-transition-frames", type=int, default=8,
                        help="Dissolve to the original forward preroll over this many tail frames")
    parser.add_argument("--idle-video", type=Path,
                        help="Extract and track a replacement idle video")
    parser.add_argument("--output", type=Path, default=WORK / "mobile-bundle/ocean",
                        help="Destination for the avatar assets")
    parser.add_argument("--zip", type=Path, help="Also export an Android-importable FeatherTalk ZIP")
    args = parser.parse_args()
    if args.loop_transition_frames < 0:
        parser.error("--loop-transition-frames must be nonnegative")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    source = args.idle_video or (DEFAULT_IDLE_VIDEO if DEFAULT_IDLE_VIDEO.is_file() else None)
    if source is not None:
        with tempfile.TemporaryDirectory(prefix="pack-idle-", dir=WORK) as folder:
            idle = Path(folder)
            info = prepare_idle_video(source.resolve(strict=True), idle)
            loop = choose_loop(idle, preroll=args.loop_transition_frames)
            pack_bundle(args, idle, info, loop)
    else:
        selection = json.loads((WORK / "refined-review/final-selection.json").read_text(encoding="utf-8"))
        idle = WORK / "clip-00"
        info = json.loads((idle / "prepared.json").read_text(encoding="utf-8"))
        pack_bundle(args, idle, info, selection["loop"])
    if args.zip:
        export_avatar_zip(args.output.resolve(), args.zip.resolve())


def export_avatar_zip(bundle, output):
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    names = ["manifest.json", *sorted(manifest)]
    if (bundle / "idle.json").is_file():
        names.append("idle.json")
    names.extend(frame.relative_to(bundle).as_posix()
                 for frame in sorted((bundle / "frames").glob("*.jpg")))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".zip", delete=False) as scratch:
        pending = Path(scratch.name)
    try:
        with zipfile.ZipFile(pending, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            for name in names:
                archive.write(bundle / name, name)
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)


def pack_bundle(args, idle, source_info, loop):
    bundle = args.output.resolve()
    (bundle / "frames").mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    detector = SCRFD(str(UPSTREAM / "data_utils/scrfd_2.5g_kps.onnx"), 0.25, 0.5)
    source_width = source_info.get("width", 704)
    source_height = source_info.get("height", 1280)
    width, height = (source_width, source_height) if args.native_frames else (
        round(source_width * .75), round(source_height * .75))
    indices = range(loop["start"], loop["end_inclusive"] + 1)
    transition = args.loop_transition_frames
    if not 0 <= transition <= min(loop["start"], len(indices) // 4):
        raise ValueError("Idle transition needs enough original frames before the selected loop")
    with (bundle / "pose.bin").open("wb") as poses, (bundle / "input.bin").open("wb") as model_inputs, tempfile.TemporaryDirectory() as scratch:
        poses.write(struct.pack("<4i", 0x4f434541, len(indices), width, height))
        lms = Path(scratch) / "transition.lms"
        for position, index in enumerate(indices):
            image_path = bundle / "frames" / f"{position:03}.jpg"
            overlap = position - (len(indices) - transition)
            if overlap >= 0:
                t = (overlap + 1) / transition
                image, points = transition_frame(idle, index, loop["start"] - transition + overlap, t * t * (3 - 2 * t))
                np.savetxt(lms, np.rint(points).astype(np.int32), fmt="%d")
                # Run conditioning on the same JPEG subsequently displayed by Android.
                ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 96])
                if not ok:
                    raise OSError(f"Could not encode loop transition frame {index}")
                image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                row = prepare_model_input(image, str(lms), device)
                if args.native_frames:
                    image_path.write_bytes(encoded.tobytes())
            else:
                image, row = resources(idle, index, device)
            ratio = width / image.shape[1]
            if abs(height - ratio * image.shape[0]) > 0.5:
                raise ValueError("Mobile assets must retain the idle frame aspect ratio")
            if args.native_frames:
                if overlap < 0:
                    shutil.copyfile(idle / "full_body_img" / f"{index}.jpg", image_path)
            else:
                small = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
                ok, encoded = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 93])
                if not ok:
                    raise OSError(f"Could not encode {image_path}")
                image_path.write_bytes(encoded.tobytes())
            x0, y0, x1, _ = row[2]
            scale = (x1 - x0) * ratio / 152
            left, top = x0 * ratio + scale * 4, y0 * ratio + scale * 4
            _, keep, keypoints = detector.detect(image)
            if not len(keep):
                raise ValueError(f"No visible face in frame {index}")
            transform, _ = cv2.estimateAffinePartial2D(
                keypoints[keep[0]].astype(np.float32), FACE_TEMPLATE, method=cv2.LMEDS)
            if transform is None:
                raise ValueError(f"Cannot align frame {index}")
            landmarks = np.rint(points).astype(np.int32) if overlap >= 0 else tracked_points(idle, index)
            center = transform[:, :2] @ landmarks[90:110].mean(axis=0) + transform[:, 2]
            mouth_width = np.linalg.norm(transform[:, :2] @ (landmarks[96] - landmarks[90]))
            sigma = max(2.0, 2 * np.linalg.norm(transform[0, :2]))
            transform[:, 2] += transform[:, :2].sum(axis=1) * (.5 / ratio - .5)
            transform[:, :2] /= ratio
            poses.write(struct.pack("<14f", left, top, left + scale * 144, top + scale * 144,
                                    *transform.ravel(), *center, mouth_width, sigma))
            model_inputs.write(np.rint(row[0].numpy() * 255).astype(np.uint8).tobytes())
    models = getattr(args, "models", None) or WORK / "mnn-models"
    files = {
        "feather_hubert.mnn": models / "feather_hubert.mnn",
        "feathertalk_144.mnn": models / "feathertalk_144.mnn",
        "park-walk.wav": WORK / "tts/park-walk.wav",
        "seal.wav": WORK / "restore-sequence/sea-lion.wav",
    }
    cropped_names = ("gfpgan-fixed-mouth-condition.mnn", "gfpgan-fixed-mouth.mnn")
    detail_names = (*cropped_names, "gfpgan-fixed-0.mnn", "gfpgan-v14.mnn")
    for name in detail_names:
        if name in cropped_names and not mouth_window_covers_poses(bundle / "pose.bin"):
            continue
        if (models / name).is_file():
            files[name] = models / name
            break
    for name in detail_names:
        if name not in files:
            (bundle / name).unlink(missing_ok=True)
    if (WORK / "tts/mobile-short.wav").is_file():
        files["short.wav"] = WORK / "tts/mobile-short.wav"
    for name in ("mouth-atlas.mnn", "mouth-anchor.mnn", "mouth-priority.bin"):
        source = models / name
        if source.is_file():
            files[name] = source
        else:
            (bundle / name).unlink(missing_ok=True)
    if getattr(args, "models", None):
        files = {name: models / name for name in ("feather_hubert.mnn", "feathertalk_144.mnn")}
        files["short.wav"] = args.demo_wav
    for name, source in files.items():
        shutil.copyfile(source, bundle / name)
    manifest = {name: hashlib.sha256((bundle / name).read_bytes()).hexdigest() for name in files}
    for name in ("pose.bin", "input.bin"):
        manifest[name] = hashlib.sha256((bundle / name).read_bytes()).hexdigest()
    (bundle / "manifest.json").write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
    (bundle / "idle.json").write_text(json.dumps({
        "source": source_info["source"], "sha256": source_info["sha256"],
        "source_frames": source_info["frames"], "loop": loop, "fps": 25,
        "width": width, "height": height, "transition_frames": transition,
        "cropped_detail_covered": mouth_window_covers_poses(bundle / "pose.bin"),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    for image_path in (bundle / "frames").glob("*.jpg"):
        if image_path.stem.isdecimal() and int(image_path.stem) >= len(indices):
            image_path.unlink()
    print(f"Android package assets: {len(indices)} idle frames, {width}x{height}")


if __name__ == "__main__":
    main()
