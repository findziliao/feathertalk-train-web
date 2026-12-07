"""Fine-tune a character on its own aligned clips and compare its oral detail."""
from pathlib import Path
import subprocess
import sys

import torch

import guide_data as gd
from review_guide import load_model, validation_score
from studio_engine import digest


def score(row):
    return (row["oral_gradient_mae_8bit"] + 0.5 * row["aligned_mouth_mae_8bit"]
            + 4 * abs(1 - row["oral_gradient_ratio"]))


def improves(baseline, candidate):
    return (candidate["aligned_mouth_mae_8bit"] < candidate["shifted_mouth_mae_8bit"]
            and candidate["aligned_mouth_mae_8bit"] <= baseline["aligned_mouth_mae_8bit"] + 0.5
            and abs(1 - candidate["oral_gradient_ratio"]) < abs(1 - baseline["oral_gradient_ratio"])
            and score(candidate) < score(baseline))


def train(run, dataset, baseline, clips, locations, offsets):
    checkpoint = Path(baseline["checkpoint"])
    start_epoch = torch.load(checkpoint, map_location="cpu", weights_only=True)["epoch"] + 1
    epochs = start_epoch + 3
    weights = run / ("mouth-detail-decoder-" + digest(checkpoint)[:12])
    snapshots = sorted(weights.glob("epoch-*.pth"))
    if not (weights/f"epoch-{epochs:03}.pth").exists():
        latest = snapshots[-1] if snapshots else checkpoint
        print("嘴部精修 · 固定語音模型與前段，只微調最後的解碼層", flush=True)
        subprocess.run([sys.executable, str(gd.HERE/"train_guide.py"), "--dataset", str(dataset),
                        "--output", str(weights), "--resume", str(latest), "--epochs", str(epochs),
                        "--max-steps", "100", "--save-steps", "1000000", "--batch", "4", "--bf16",
                        "--lr", "0.00012", "--decoder-only", "--perceptual", "0.003", "--mouth-perceptual",
                        "--mouth-gradient", "1.5", "--mouth-adversarial", "0.015",
                        "--oral-reconstruction", "1.0", "--oral-amplitude", "2.0", "--open-mouth-sampling", "0.22"], check=True)
    device = torch.device("cpu")
    encoder = gd.load_feather_hubert(gd.UPSTREAM/"feather_hubert.pth", device)

    def compare(index, candidates):
        speech = gd.shift_waveform(gd.read_wave(locations[index]/"speech.wav"), offsets[index])
        features = gd.audio_features(speech, clips[index]["frames"], encoder, device)
        results = []
        for ck in candidates:
            metrics = validation_score(load_model(str(ck), device), features, device, locations[index])
            results.append({"checkpoint": str(ck), **metrics})
        return results

    print("在第 7 段比較嘴部細節和對嘴", flush=True)
    reference, *candidates = compare(7, [checkpoint, *sorted(weights.glob("epoch-*.pth"))])
    accepted = [row for row in candidates if improves(reference, row)]
    selected = min(accepted, key=score) if accepted else None
    report = {"baseline": reference, "validation": candidates, "selection": selected}
    passed = False
    if selected:
        print("用第 8 段做獨立驗收", flush=True)
        old, new = compare(8, [checkpoint, Path(selected["checkpoint"])])
        passed = improves(old, new)
        report["heldout"] = {"baseline": old, "candidate": new, "passed": passed}
    result = weights/"quality.json"
    gd.save_json(result, report)
    if not passed:
        raise ValueError(f"嘴部精修未通過驗收，目前角色保留。比較紀錄：{result}")
    return selected, result
