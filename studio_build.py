"""Recoverable per-project H3 generation, tracking, training and Android export."""
import argparse
import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import requests
import torch

import guide_data as gd
from audit_sync import S, SYNCNET, embeddings, score, source_frames
from pack_android import export_avatar_zip, pack_bundle, prepare_idle_video
from review_guide import choose_loop, load_model, validation_score
from studio_engine import Network, convert_mnn, digest

ROLES = ["閉嘴待機", "雙唇閉合", "圓唇與開口", "唇齒音", "數字", "停頓再起音", "句尾收口", "選模", "保留驗收"]
LINES = {
    "粵語": ["", "婆婆慢慢擺好八本簿。", "今日天氣好，湖上有五艘小船。", "附近有花，風一吹就飛起。", "一二三，四五六，七八九。", "等一等。好，我哋而家出發。", "多謝你陪我行到呢度。", "你望吓前面，河邊有一排白花。", "麻煩幫我閂門。好，多謝。"],
    "普通話": ["", "爸爸慢慢把白布鋪平。", "湖上有五艘小船，水面很寬。", "風吹過來，花瓣輕輕飛起。", "一二三，四五六，七八九。", "請等一下。好，我們現在出發。", "謝謝你陪我走到這裡。", "前面有座小橋，旁邊開著白花。", "麻煩幫我把門關上。謝謝。"],
    "English": ["", "Bob packed my blue paper bag.", "Who drew the wide round moon?", "Five visitors found fresh flowers.", "One two three, four five six, seven eight nine.", "Wait a moment. Now we can begin.", "Thank you for joining me today.", "Beyond the bridge, a bright boat floats by.", "Please bring my map. Thank you."],
}


def save(path, data):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), "utf-8")
    tmp.replace(path)


def clip_revision(path):
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    return f"{info.st_size:x}-{info.st_mtime_ns:x}-{info.st_ino:x}"


def default_video_prompt(language, index):
    action = (f"使用{language}清晰自然地逐字說出：{LINES[language][index]}。人聲清楚、嘴形同步，句末自然閉嘴。"
              if index else "全段保持雙唇自然閉合，緩慢呼吸，無聲待機。")
    return "固定鏡位，保留首幀人物、衣服、背景和光線。正面自然表情，一鏡到底，無字幕或音樂。" + action


def video_prompt(config, index):
    return config.get("videoPrompts", {}).get(str(index)) or default_video_prompt(config["language"], index)


def fetch(project, config, index, *, destination=None):
    destination = destination or project
    path = destination / f"source-{index}.mp4"
    if path.exists():
        return path
    key = os.environ.get("SILICONFLOW_API_KEY", "").strip()
    if not key:
        raise ValueError("請輸入矽基流動 API Key 或匯入影片")
    auth = {"Authorization": "Bearer " + key}
    endpoint = "https://api.siliconflow.cn/v1/video/"
    job = destination / f"generation-{index}.json"
    if job.exists():
        state = json.loads(job.read_text("utf-8"))
        if not state.get("requestId"):
            raise ValueError(f"片段 {index} 提交結果待確認，可匯入影片或在素材頁重設此段")
    else:
        photo = cv2.imdecode(np.fromfile(project / config["photo"], np.uint8), cv2.IMREAD_COLOR)
        encoded = base64.b64encode(cv2.imencode(".jpg", photo)[1]).decode("ascii")
        prompt = video_prompt(config, index)
        payload = {"model": "MiniMaxAI/MiniMax-H3", "duration": 10, "resolution": "768p",
                   "prompt": prompt,
                   "images": [{"role": "first_frame", "url": "data:image/jpeg;base64," + encoded}]}
        state = {"trace": uuid.uuid4().hex, "role": ROLES[index], "prompt": prompt}
        save(job, state)
        response = requests.post(endpoint+"submit", json=payload,
                                 headers={**auth, "X-Trace-Id": state["trace"]}, timeout=90)
        if response.status_code in (400, 401, 403, 404, 429):
            job.unlink()
        response.raise_for_status()
        state["requestId"] = response.json()["requestId"]
        save(job, state)
    while True:
        response = requests.post(endpoint+"status", headers=auth, json={"requestId": state["requestId"]}, timeout=45)
        if response.status_code in (429, 503, 504):
            time.sleep(8)
            continue
        response.raise_for_status()
        result = response.json()
        status = result["status"]
        if status == "Succeed":
            break
        if status not in ("InQueue", "InProgress"):
            if status == "Failed":
                save(job, {**state, "failed": True})
            raise ValueError(f"第 {index} 段：{result.get('reason', status)}")
        time.sleep(5)
    with requests.get(result["results"]["videos"][0]["url"], stream=True, timeout=120) as response:
        response.raise_for_status()
        tmp = path.with_suffix(".download")
        with tmp.open("wb") as stream:
            for block in response.iter_content(1024*1024):
                stream.write(block)
        tmp.replace(path)
    return path


def regenerate_clip(project, index):
    config = json.loads((project/"project.json").read_text("utf-8"))
    staging = project/f"replacement-{index}"
    staging.mkdir(exist_ok=True)
    source = project/f"source-{index}.mp4"
    job = project/f"generation-{index}.json"
    pending = staging/job.name
    if not source.exists() and job.is_file() and not pending.exists():
        shutil.copyfile(job, pending)
    saved = json.loads(pending.read_text("utf-8")) if pending.exists() else {}
    if saved.get("replacementSha256") and source.is_file() and saved["replacementSha256"] == digest(source):
        (staging/source.name).unlink(missing_ok=True)
        pending.replace(job)
        staging.rmdir()
        print(f"第 {index} 段已就緒 · 可預覽影片", flush=True)
        return
    if saved.get("failed"):
        previous = project/"previous-materials"/uuid.uuid4().hex
        previous.mkdir(parents=True)
        pending.replace(previous/pending.name)
        # Avoid picking up the same failed batch request if a later attempt is interrupted.
        if not source.exists():
            job.unlink(missing_ok=True)
    print(f"單段生成 · 第 {index} 段 · {ROLES[index]}", flush=True)
    replacement = fetch(project, config, index, destination=staging)
    try:
        gd.ffmpeg("-i", replacement, "-map", "0:v:0", "-frames:v", "1", "-f", "null", "-")
    except subprocess.CalledProcessError:
        replacement.unlink(missing_ok=True)
        if pending.exists():
            save(pending, {**json.loads(pending.read_text("utf-8")), "failed": True})
        raise ValueError(f"第 {index} 段下載的影片無法解碼")
    if pending.exists():
        save(pending, {**json.loads(pending.read_text("utf-8")), "replacementSha256": digest(replacement)})
    replacement.replace(source)
    if pending.exists():
        pending.replace(job)
    staging.rmdir()
    print(f"第 {index} 段已就緒 · 可預覽影片", flush=True)


def export_visual_models(checkpoint, models):
    sys.path.insert(0, str(gd.UPSTREAM/"FeatherTalk-CPP/tools"))
    from export_models import export_visual
    onnx = models/"feathertalk_144.onnx"
    export_visual(Path(checkpoint), onnx, 17)
    convert_mnn(onnx, models/"feathertalk_144.mnn")
    probe = Network(models/"feathertalk_144.mnn").run("output",
                input=np.zeros((1,6,144,144), np.float32), audio=np.zeros((1,40,1024), np.float32))
    if probe.shape != (1,3,144,144) or not np.isfinite(probe).all():
        raise ValueError("角色模型轉換驗證失敗")
    shutil.copyfile(gd.WORK/"mnn-models/feather_hubert.mnn", models/"feather_hubert.mnn")


def build(project, *, mouth_detail=False):
    from get_landmark import Landmark
    config = json.loads((project / "project.json").read_text("utf-8"))
    current = project/"current.json"
    if current.is_file():
        mouth_detail = mouth_detail or bool(json.loads(current.read_text("utf-8")).get("qualityReport"))
    os.chdir(gd.UPSTREAM / "data_utils")
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    detector = Landmark()
    sync = S().eval()
    sync.load_state_dict(torch.load(SYNCNET / "syncnet-hf.model", map_location="cpu", weights_only=True))
    clips, locations, offsets, revisions = {}, {}, {}, {}
    for i in [1, 2, 3, 4, 5, 6, 7, 8, 0]:
        print(f"準備第 {i} 段 · {ROLES[i]}", flush=True)
        source = fetch(project, config, i)
        revisions[str(i)] = clip_revision(source)
        sha = digest(source)
        base = project / "prepared" / sha
        base.mkdir(parents=True, exist_ok=True)
        folder = base / f"clip-{i:02d}"
        locations[i] = folder
        if not i:
            if not (folder / "prepared.json").exists():
                if folder.exists():
                    shutil.rmtree(folder)
                folder.mkdir()
                info = prepare_idle_video(source, folder)
            else:
                info = json.loads((folder / "prepared.json").read_text("utf-8"))
            break
        clips[i] = gd.prepare_clip(i, source, sha, detector, work=base)
        audit = folder / "sync.json"
        if not audit.exists():
            with torch.inference_mode():
                data = embeddings(source_frames(folder), gd.read_wave(folder/"speech.wav")*32768, sync, 2)
                record = score(*data, 0, len(data[2]))
            if not record or record["confidence"] < 4 or abs(record["audio_lags_video_frames"]) > 3:
                raise ValueError(f"第 {i} 段人聲與嘴形未能對齊，請替換或重新生成此段。")
            save(audit, record)
        offsets[i] = json.loads(audit.read_text())["audio_lags_video_frames"]
    hashes = [clips[i]["sha256"] for i in range(1, 9)]
    if len(set(hashes)) != len(hashes):
        raise ValueError("訓練、選模和驗收必須使用不同影片")
    run = project / "runs" / hashlib.sha256("".join(hashes[:6]).encode()).hexdigest()[:16]
    run.mkdir(parents=True, exist_ok=True)
    dataset = run / "dataset"
    if not (dataset / "clip_ranges.json").exists():
        print("提取 FeatherHuBERT 特徵", flush=True)
        gd.build_dataset(clips, dataset, offsets, locations=locations)
    epochs = config.get("epochs", 8)
    out = run / "weights"
    checkpoints = sorted(out.glob("epoch-*.pth"))
    if not (out / f"epoch-{epochs:03}.pth").exists():
        cmd = [sys.executable, str(gd.HERE/"train_guide.py"), "--dataset", str(dataset), "--output", str(out),
               "--epochs", str(epochs), "--save-steps", "1000000"]
        if checkpoints:
            cmd += ["--resume", str(checkpoints[-1])]
        subprocess.run(cmd, check=True)
    checkpoints = sorted(out.glob("epoch-*.pth"))
    key = digest(checkpoints[-1])[:12] + "-" + hashes[6][:12]
    models = run / key
    models.mkdir(exist_ok=True)
    if not (models / "ready.json").exists():
        print("比較選模片、轉換 MNN 模型", flush=True)
        device = torch.device("cpu")
        encoder = gd.load_feather_hubert(gd.UPSTREAM/"feather_hubert.pth", device)
        wave = gd.shift_waveform(gd.read_wave(locations[7]/"speech.wav"), offsets[7])
        features = gd.audio_features(wave, clips[7]["frames"], encoder, device)
        scores = []
        for ck in checkpoints:
            metrics = validation_score(load_model(str(ck), device), features, device, locations[7])
            scores.append({"checkpoint": str(ck), **metrics})
        best = min(scores, key=lambda r: (r["aligned_mouth_mae_8bit"] >= r["shifted_mouth_mae_8bit"],
                                           r["aligned_mouth_mae_8bit"]))
        export_visual_models(best["checkpoint"], models)
        save(models/"ready.json", {"selection": best, "validation": scores})
    report = None
    if mouth_detail:
        from studio_mouth_detail import train
        baseline = json.loads((models/"ready.json").read_text("utf-8"))["selection"]
        selected, report = train(run, dataset, baseline, clips, locations, offsets)
        models = report.parent/("export-" + digest(Path(selected["checkpoint"]))[:12])
        models.mkdir(exist_ok=True)
        if not (models/"ready.json").exists():
            export_visual_models(selected["checkpoint"], models)
            save(models/"ready.json", {"selection": selected, "report": str(report.relative_to(project))})
    print("建立待機循環及 Android 角色包", flush=True)
    release = project/"releases"/uuid.uuid4().hex
    args = SimpleNamespace(output=release/"avatar", models=models, demo_wav=locations[8]/"speech.wav",
                           native_frames=True, loop_transition_frames=8)
    pack_bundle(args, locations[0], info, choose_loop(locations[0], preroll=8, max_frames=450))
    export_avatar_zip(args.output, release/"avatar.zip")
    result = {"bundle": str(args.output.relative_to(project)),
              "zip": str((release/"avatar.zip").relative_to(project)), "materials": revisions}
    if report:
        result["qualityReport"] = str(report.relative_to(project))
    save(project/"current.json", result)
    print("完成", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("project", type=Path)
    parser.add_argument("--clip", type=int, choices=range(len(ROLES)))
    parser.add_argument("--mouth-detail", action="store_true")
    from PySide6.QtCore import QLockFile
    args = parser.parse_args()
    project = args.project.resolve()
    lock = QLockFile(str(project/".worker.lock"))
    if not lock.tryLock(0):
        raise SystemExit("此專案的背景工作仍在執行")
    if args.clip is None:
        build(project, mouth_detail=args.mouth_detail)
    else:
        regenerate_clip(project, args.clip)
