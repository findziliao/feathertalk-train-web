"""Loopback HTTP interface for FeatherTalk Studio."""
import argparse
import atexit
import hashlib
import io
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid
import wave
import webbrowser
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import keyring
import numpy as np
import requests
from flask import Flask, Response, abort, jsonify, request, send_file

from guide_data import ffmpeg
from pack_android import export_avatar_zip
from studio_build import LINES, ROLES, clip_revision, default_video_prompt, save, video_prompt
from studio_engine import Avatar
from studio_speech import SpeechServices

HERE = Path(__file__).resolve().parent
DEMO = HERE / "work/mobile-bundle/ocean"
IMAGE_MODEL = "Tongyi-MAI/Z-Image-Turbo"


def key():
    return os.environ.get("SILICONFLOW_API_KEY") or keyring.get_password("FeatherTalk Studio", "SiliconFlow")


def jpeg(image):
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95,
                                           cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
    if not ok:
        raise ValueError("無法編碼畫格")
    return Response(data.tobytes(), mimetype="image/jpeg")


class Studio:
    def __init__(self, root):
        self.root = root.resolve()
        self.project = self.job = self.avatar = None
        self.voices = {}
        self.failure = self.job_clip = None
        self.revision = 0
        self.lock = threading.RLock()
        self.files = tempfile.TemporaryDirectory(prefix="feathertalk-web-")
        atexit.register(self.close)

    def close(self):
        if self.job and self.job.poll() is None:
            subprocess.run(["taskkill", "/PID", str(self.job.pid), "/T", "/F"], capture_output=True)
            self.job.wait(timeout=10)
        self.avatar = None
        self.voices.clear()
        self.files.cleanup()

    def config(self):
        if self.project is None:
            abort(409, "請先建立或開啟專案")
        return json.loads((self.project / "project.json").read_text("utf-8"))

    def running(self):
        return self.job is not None and self.job.poll() is None

    def editable(self):
        if self.running():
            abort(409, "工作執行中，請先完成或暫停")
        return self.config()

    def load(self, path):
        mouth_hd = None
        if self.project:
            current = self.project/"current.json"
            if current.is_file():
                release = json.loads(current.read_text("utf-8"))
                if path == self.project/release["bundle"] and release.get("mouthHD"):
                    candidate = self.project/release["mouthHD"]
                    if candidate.is_file():
                        mouth_hd = candidate
        self.avatar = Avatar(path, mouth_hd=mouth_hd)
        self.voices.clear()
        self.revision += 1

    def completed_bundle(self):
        current = self.project / "current.json"
        if current.is_file():
            release = json.loads(current.read_text("utf-8"))
            return self.project / release["bundle"]
        return None

    def start_job(self, credential=None, clip=None, *, mouth_detail=False):
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        if credential:
            env["SILICONFLOW_API_KEY"] = credential
        cmd = [sys.executable, "-u", str(HERE/"studio_build.py"), str(self.project)]
        if clip is not None:
            cmd += ["--clip", str(clip)]
        if mouth_detail:
            cmd += ["--mouth-detail"]
        with (self.project/"studio.log").open("ab") as out:
            self.job = subprocess.Popen(cmd, env=env, cwd=HERE, stdout=out, stderr=subprocess.STDOUT,
                                        creationflags=subprocess.CREATE_NO_WINDOW)
        self.failure, self.job_clip = None, clip

    def status(self):
        if self.job is not None and not self.running():
            code = self.job.returncode
            self.job = None
            self.failure = "工作已停止，可繼續製作" if code else None
            if code == 0 and self.job_clip is None:
                self.load(self.completed_bundle())
            self.job_clip = None
        config, clips, log, candidates = None, [], "", []
        training = "untrained"
        if self.project:
            config = self.config()
            for index, role in enumerate(ROLES):
                revision = clip_revision(self.project/f"source-{index}.mp4")
                imported = revision is not None
                task = self.project / f"generation-{index}.json"
                pending = self.project/f"replacement-{index}"/task.name
                job = pending if pending.exists() else task if not imported else None
                try:
                    progress = json.loads(job.read_text("utf-8")) if job else None
                except FileNotFoundError:
                    progress = None
                clips.append({"index": index, "role": role, "imported": imported,
                              "revision": revision, "task": task.exists() or pending.exists(),
                              "pending": bool(progress and not progress.get("failed")),
                              "uncertain": bool(progress and not progress.get("requestId"))})
            release = self.project/"current.json"
            if release.is_file():
                trained = json.loads(release.read_text("utf-8")).get("materials")
                current = {str(clip["index"]): clip["revision"] for clip in clips}
                training = "current" if current == trained else "stale"
            path = self.project / "studio.log"
            if path.exists():
                marker = self.project/"log-view.json"
                offset = json.loads(marker.read_text("utf-8"))["offset"] if marker.is_file() else 0
                with path.open("rb") as stream:
                    size = os.fstat(stream.fileno()).st_size
                    stream.seek(max(offset if offset <= size else 0, size - 12000))
                    log = stream.read().decode("utf-8", "replace")
            candidates = [p.name for p in sorted((self.project/"portraits").glob("*.png"),
                          key=lambda p: p.stat().st_mtime, reverse=True) if not p.name.startswith("upload-")]
        return {"project": str(self.project) if self.project else None, "config": {k: config[k] for k in ("language", "photo")} if config else None,
                "clips": clips, "training": training, "log": log, "running": self.running(), "activeClip": self.job_clip, "failure": self.failure, "demoAvailable": DEMO.is_dir(),
                "projectId": self.project_id(), "candidates": candidates, "languages": list(LINES), "hasKey": bool(key()),
                "avatar": {"frames": self.avatar.count, "revision": self.revision,
                           "name": self.avatar.path.name, "mouthHD": self.avatar.mouth_hd is not None} if self.avatar else None}

    def project_id(self):
        return hashlib.sha256(os.fsencode(self.project)).hexdigest() if self.project else None

    def archive_replacement(self, index):
        staged = self.project/f"replacement-{index}"
        if staged.exists():
            archived = self.project/"previous-materials"/uuid.uuid4().hex
            archived.parent.mkdir(exist_ok=True)
            staged.replace(archived)

    def archive(self, indices):
        for index in indices:
            self.archive_replacement(index)
        tasks = [self.project/f"generation-{i}.json" for i in indices]
        tasks = [task for task in tasks if task.exists()]
        if tasks:
            folder = self.project/"previous-materials"/uuid.uuid4().hex
            folder.mkdir(parents=True)
            for task in tasks:
                clip = self.project/("source-" + task.stem.split("-")[-1] + ".mp4")
                if clip.exists():
                    clip.replace(folder/clip.name)
                task.replace(folder/task.name)


def create_app(root):
    cv2.setNumThreads(1)
    app = Flask(__name__, static_folder=str(HERE/"studio_web"), static_url_path="/ui")
    app.config.update(MAX_CONTENT_LENGTH=512 * 1024 ** 2, TRUSTED_HOSTS=["127.0.0.1", "localhost"],
                      SEND_FILE_MAX_AGE_DEFAULT=0)
    studio = Studio(root)
    settings = Path(os.environ.get("LOCALAPPDATA", Path.home()))/"FeatherTalkStudio"/"speech.json"
    speech = SpeechServices(settings, key)
    token = secrets.token_urlsafe(32)

    @app.before_request
    def protect():
        if request.method == "POST":
            if request.headers.get("X-Studio-Token") != token:
                abort(403)
            origin = request.headers.get("Origin")
            if origin and urlsplit(origin).netloc != request.host:
                abort(403)

    @app.after_request
    def local_only(response):
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        response.headers["X-Frame-Options"] = "DENY"
        return response

    @app.errorhandler(Exception)
    def error(exc):
        code = getattr(exc, "code", 502 if isinstance(exc, ConnectionError) else 400 if isinstance(exc, (ValueError, OSError)) else 500)
        return jsonify(error=getattr(exc, "description", str(exc)) or "處理失敗"), code

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.get("/api/status")
    def status():
        with studio.lock:
            return jsonify(**studio.status(), token=token)

    @app.post("/api/project")
    def project():
        data = request.get_json()
        with studio.lock:
            if studio.running():
                abort(409, "請先暫停工作")
            if data.get("path"):
                folder = Path(data["path"]).expanduser().resolve()
                if folder.name == "project.json":
                    folder = folder.parent
                if not (folder/"project.json").is_file():
                    abort(404, "找不到 project.json")
                config = json.loads((folder/"project.json").read_text("utf-8"))
                if config.get("language") not in LINES:
                    abort(400, "專案語言設定無效")
            else:
                name = data.get("name", "").strip()
                if not name or len(name) > 80 or name in (".", "..") or any(c in name for c in '<>:"/\\|?*'):
                    abort(400, "請輸入有效的角色名稱")
                folder = studio.root/name
                folder.mkdir(parents=True, exist_ok=False)
                save(folder/"project.json", {"language": "粵語", "photo": ""})
            studio.project = folder
            studio.failure = studio.avatar = None
            studio.voices.clear()
            store = studio.completed_bundle()
            if store:
                studio.load(store)
            return jsonify(studio.status())

    @app.post("/api/project/browse")
    def browse_project():
        data = request.get_json()
        if data.get("drives"):
            return jsonify(path=None, parent=None, project=False, folders=os.listdrives())
        raw = data.get("path", "").strip()
        if raw:
            folder = Path(raw).expanduser().resolve()
            if folder.name.lower() == "project.json":
                folder = folder.parent
        else:
            with studio.lock:
                folder = studio.project or studio.root
            while not folder.is_dir() and folder.parent != folder:
                folder = folder.parent
        if not folder.is_dir():
            abort(404, "找不到資料夾")
        try:
            with os.scandir(folder) as entries:
                names = sorted((entry.name for entry in entries if entry.is_dir(follow_symlinks=False)),
                               key=str.casefold)
        except PermissionError:
            abort(403, "無法讀取這個資料夾")
        return jsonify(path=str(folder), parent=str(folder.parent) if folder.parent != folder else None,
                       project=(folder/"project.json").is_file(), folders=names)

    @app.post("/api/settings")
    def settings():
        value = request.get_json().get("apiKey", "").strip()
        if not value:
            abort(400, "請輸入 API Key")
        keyring.set_password("FeatherTalk Studio", "SiliconFlow", value)
        return jsonify(ok=True)

    @app.post("/api/language")
    def language():
        value = request.get_json()["language"]
        if value not in LINES:
            abort(400, "語言無效")
        with studio.lock:
            config = studio.editable()
            if config["language"] != value:
                studio.archive(range(1, 9))
                config["language"] = value
                save(studio.project/"project.json", config)
        return jsonify(ok=True)

    @app.get("/api/portrait")
    def portrait():
        with studio.lock:
            config = studio.config()
            name = request.args.get("candidate")
            if name and (Path(name).name != name or not name.endswith(".png")):
                abort(400)
            path = studio.project/"portraits"/name if name else studio.project/config["photo"]
            if not path.is_file():
                abort(404)
            return send_file(path, mimetype="image/png", max_age=0)

    @app.post("/api/photo")
    def photo():
        with studio.lock:
            config = studio.editable()
            folder = studio.project/"portraits"
            folder.mkdir(exist_ok=True)
            if "file" in request.files:
                raw = request.files["file"].read(20 * 1024 ** 2 + 1)
                if len(raw) > 20 * 1024 ** 2:
                    abort(413)
                image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    abort(400, "無法讀取照片")
                name = "upload-" + hashlib.sha256(raw).hexdigest() + ".png"
                ok, encoded = cv2.imencode(".png", image)
                if not ok:
                    abort(400, "無法儲存照片")
                (folder/name).write_bytes(encoded.tobytes())
            else:
                name = request.get_json()["candidate"]
                if Path(name).name != name or not name.endswith(".png") or not (folder/name).is_file():
                    abort(404)
            selected = "portraits/" + name
            if config["photo"] != selected:
                studio.archive(range(9))
                config["photo"] = selected
                save(studio.project/"project.json", config)
        return jsonify(ok=True)

    @app.post("/api/generate-portrait")
    def generate_portrait():
        with studio.lock:
            studio.editable()
            folder = studio.project/"portraits"
        credential = key()
        prompt = request.get_json().get("prompt", "").strip()
        if not prompt or not credential:
            abort(400, "請填寫角色描述與矽基流動 API Key")
        prompt += "。單一人物半身肖像，正面平視鏡頭，頭部完整，下巴及嘴唇清晰可見，自然閉唇，光線均勻。"
        result = requests.post("https://api.siliconflow.cn/v1/images/generations",
            headers={"Authorization": "Bearer " + credential},
            json={"model": IMAGE_MODEL, "prompt": prompt, "image_size": "768x1024", "num_inference_steps": 8},
            timeout=180)
        if not result.ok:
            abort(502, f"矽基流動生圖失敗（HTTP {result.status_code}）")
        body = result.json()
        url = body["images"][0]["url"]
        if urlsplit(url).scheme != "https":
            abort(502, "圖片下載連結無效")
        image = requests.get(url, timeout=90)
        image.raise_for_status()
        pixels = cv2.imdecode(np.frombuffer(image.content, np.uint8), cv2.IMREAD_COLOR)
        if pixels is None:
            abort(502, "無法讀取生成圖片")
        folder.mkdir(exist_ok=True)
        filename = uuid.uuid4().hex + ".png"
        ok, encoded = cv2.imencode(".png", pixels)
        if not ok:
            abort(502, "無法儲存生成圖片")
        (folder/filename).write_bytes(encoded.tobytes())
        save((folder/filename).with_suffix(".json"), {"model": IMAGE_MODEL, "prompt": prompt, "seed": body.get("seed")})
        return jsonify(candidate=filename)

    @app.post("/api/clip/<int:index>")
    def clip(index):
        if not 0 <= index < len(ROLES):
            abort(404)
        with studio.lock:
            studio.editable()
            if request.form.get("projectId") != studio.project_id():
                abort(409, "專案已切換，請重新選取影片")
            dest = studio.project/f"source-{index}.mp4"
            file = request.files["file"]
            tmp = dest.with_suffix(".import")
            try:
                file.save(tmp)
                ffmpeg("-xerror", "-i", tmp, "-map", "0:v:0", "-frames:v", "1", "-f", "null", "-")
                replaced = dest.exists()
                tmp.replace(dest)
            except subprocess.CalledProcessError:
                abort(422, "新影片無法解碼，請選擇能正常播放的影片")
            finally:
                tmp.unlink(missing_ok=True)
            studio.archive_replacement(index)
            (studio.project/f"generation-{index}.json").unlink(missing_ok=True)
            return jsonify(replaced=replaced, state=studio.status())

    @app.get("/api/clip/<int:index>/preview")
    def clip_preview(index):
        with studio.lock:
            if not 0 <= index < len(ROLES) or studio.project_id() != request.args.get("project"):
                abort(404)
            studio.config()
            source = studio.project/f"source-{index}.mp4"
            revision = clip_revision(source)
            requested_revision = request.args.get("v")
            if not revision or (requested_revision and requested_revision != revision):
                abort(404, "這段影片已變更或尚未備妥")
        # Imported files may contain MOV, WebM or other codecs. Prepare a seekable H.264/AAC copy.
        identity = f"{source}|{revision}"
        cache = hashlib.sha256(identity.encode("utf-8")).hexdigest()
        target = Path(studio.files.name)/f"preview-{cache}.mp4"
        if not target.exists():
            staged = target.with_name(uuid.uuid4().hex+".mp4")
            try:
                ffmpeg("-i", source, "-map", "0:v:0", "-map", "0:a:0?",
                       "-vf", "scale=w='min(960,iw)':h=-2", "-c:v", "libx264",
                       "-preset", "ultrafast", "-crf", "23", "-pix_fmt", "yuv420p",
                       "-c:a", "aac", "-movflags", "+faststart", staged)
                try:
                    staged.replace(target)
                except PermissionError:
                    if not target.is_file():
                        raise
            except subprocess.CalledProcessError:
                abort(422, "無法預覽這段影片，請檢查原始素材能否播放")
            finally:
                staged.unlink(missing_ok=True)
        response = send_file(target, mimetype="video/mp4", conditional=True, max_age=0)
        response.cache_control.no_store = True
        return response

    @app.post("/api/reset/<int:index>")
    def reset(index):
        if not 0 <= index < len(ROLES):
            abort(404)
        with studio.lock:
            studio.editable()
            studio.archive([index])
            (studio.project/f"source-{index}.mp4").unlink(missing_ok=True)
        return jsonify(ok=True)

    @app.get("/api/clip/<int:index>/prompt")
    @app.post("/api/clip/<int:index>/prompt")
    def clip_prompt(index):
        if index >= len(ROLES):
            abort(404)
        with studio.lock:
            config = studio.editable() if request.method == "POST" else studio.config()
            if request.method == "POST":
                data = request.get_json()
                if data.get("projectId") != studio.project_id():
                    abort(409, "專案已切換，請重新開啟提示詞")
                prompt = data.get("prompt")
                prompts = config.setdefault("videoPrompts", {})
                if prompt is None:
                    prompts.pop(str(index), None)
                elif not isinstance(prompt, str) or not prompt.strip() or len(prompt.strip()) > 4000:
                    abort(400, "提示詞須為 1 至 4000 個字元")
                else:
                    prompts[str(index)] = prompt.strip()
                save(studio.project/"project.json", config)
            return jsonify(prompt=video_prompt(config, index),
                           default=default_video_prompt(config["language"], index),
                           custom=str(index) in config.get("videoPrompts", {}))

    @app.post("/api/clip/<int:index>/generate")
    def generate_clip(index):
        if index >= len(ROLES):
            abort(404)
        with studio.lock:
            studio.status()
            config = studio.editable()
            credential = key()
            if not credential or not config["photo"]:
                abort(400, "請先加入角色照片並設定矽基流動 API Key")
            if request.get_json().get("retryUncertain"):
                filename = f"generation-{index}.json"
                pending = studio.project/f"replacement-{index}"/filename
                canonical = studio.project/filename
                # Only discard tasks whose submit response failed to return a request ID.
                job = pending if pending.exists() else canonical
                if job.exists() and not json.loads(job.read_text("utf-8")).get("requestId"):
                    if job == pending:
                        studio.archive_replacement(index)
                    if not (studio.project/f"source-{index}.mp4").exists():
                        studio.archive([index])
            studio.start_job(credential, clip=index)
        return jsonify(ok=True)

    @app.post("/api/build")
    def build():
        with studio.lock:
            studio.status()
            config = studio.editable()
            missing = [i for i in range(9) if not (studio.project/f"source-{i}.mp4").exists()]
            options = request.get_json(silent=True) or {}
            mouth_detail = options.get("mouthDetail") is True
            if missing and (options.get("localOnly") or mouth_detail):
                abort(409, "請先備齊 9 段訓練素材")
            for i in missing:
                if (studio.project/f"replacement-{i}"/f"generation-{i}.json").is_file():
                    abort(409, f"請先完成第 {i} 段的單段生成，或匯入替代影片")
            credential = key() if missing else None
            if missing and (not credential or not config["photo"]):
                abort(400, "生成缺少的片段需要角色照片與矽基流動 API Key")
            studio.start_job(credential, mouth_detail=mouth_detail)
        return jsonify(ok=True)

    @app.post("/api/log/clear")
    def clear_log():
        with studio.lock:
            studio.config()
            if request.get_json().get("projectId") != studio.project_id():
                abort(409, "專案已切換，請重試")
            path = studio.project/"studio.log"
            offset = path.stat().st_size if path.exists() else 0
            # Keep the open append stream valid while the worker is running.
            save(studio.project/"log-view.json", {"offset": offset})
            studio.failure = None
            return jsonify(studio.status())

    @app.post("/api/pause")
    def pause():
        with studio.lock:
            if studio.running():
                subprocess.run(["taskkill", "/PID", str(studio.job.pid), "/T", "/F"], capture_output=True)
        return jsonify(ok=True)

    @app.post("/api/avatar")
    def avatar():
        with studio.lock:
            if "file" in request.files:
                with tempfile.NamedTemporaryFile(dir=studio.files.name, suffix=".zip", delete=False) as out:
                    path = Path(out.name)
                    shutil.copyfileobj(request.files["file"].stream, out)
                try:
                    studio.load(path)
                finally:
                    path.unlink()
            elif request.get_json().get("demo"):
                if not DEMO.is_dir():
                    abort(404, "請先匯入自己的角色 ZIP")
                studio.load(DEMO)
            else:
                path = studio.completed_bundle() if studio.project else None
                if not path:
                    abort(404, "專案尚未產生角色")
                studio.load(path)
            return jsonify(studio.status())

    @app.get("/api/idle/<int:index>")
    def idle(index):
        with studio.lock:
            if studio.avatar is None or request.args.get("rev", type=int) != studio.revision:
                abort(404)
            path = studio.avatar.path / "frames" / f"{index % studio.avatar.count:03}.jpg"
            return send_file(path, max_age=3600)

    @app.get("/api/speech/settings")
    @app.post("/api/speech/settings")
    def speech_settings():
        with studio.lock:
            if request.method == "POST":
                return jsonify(speech.configure(request.get_json()))
            return jsonify(speech.describe())

    def spoken_text(data):
        text = data.get("text", "")
        if not isinstance(text, str) or not text.strip() or len(text.strip()) > 1500:
            abort(400, "請輸入 1 至 1500 個字元")
        return text.strip()

    @app.post("/api/speech/asr")
    def transcribe():
        audio = request.files.get("file")
        if not audio:
            abort(400, "請先錄一段語音")
        with tempfile.TemporaryDirectory(prefix="ft-recording-") as folder:
            source = Path(folder)/"recording"
            with source.open("wb") as out:
                data = audio.stream.read(12 * 1024 ** 2 + 1)
                if len(data) > 12 * 1024 ** 2:
                    abort(413, "錄音超過 12 MiB")
                out.write(data)
            try:
                return jsonify(text=speech.transcribe(source))
            except subprocess.CalledProcessError:
                abort(422, "無法讀取錄音，請重新錄製")

    @app.post("/api/speech/llm")
    def answer():
        return jsonify(text=speech.complete(spoken_text(request.get_json())))

    @app.post("/api/speech/llm/stream")
    def stream_answer():
        prompt = spoken_text(request.get_json())

        def events():
            received = False
            try:
                for delta in speech.stream_answer(prompt):
                    if delta:
                        received = True
                        yield json.dumps({"delta": delta}, ensure_ascii=False) + "\n"
                if not received:
                    raise ConnectionError("LLM 回傳了空白答案。")
                yield '{"done":true}\n'
            except ConnectionError as error:
                yield json.dumps({"error": str(error)}, ensure_ascii=False) + "\n"

        return Response(events(), mimetype="application/x-ndjson",
                        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    def register_voice(source, start):
        pcm, features = studio.avatar.speech(source)
        start = start % studio.avatar.count
        voice_id = uuid.uuid4().hex
        studio.voices[voice_id] = (pcm, features, start)
        while len(studio.voices) > 24 or (len(studio.voices) > 1 and sum(
                pcm.nbytes + (0 if features is None else features.nbytes)
                for pcm, features, _ in studio.voices.values()) > 160 * 1024**2):
            studio.voices.pop(next(iter(studio.voices)))
        return jsonify(id=voice_id, frames=(len(pcm)+639)//640, start=start)

    @app.post("/api/speech/tts")
    def synthesize():
        data = request.get_json()
        text = spoken_text(data)
        with studio.lock:
            if not studio.avatar or data.get("revision") != studio.revision:
                abort(409, "請先載入角色")
        audio = speech.synthesize(text)
        with studio.lock, tempfile.TemporaryDirectory(dir=studio.files.name) as folder:
            if not studio.avatar or data.get("revision") != studio.revision:
                abort(409, "角色已切換，請重新試播")
            path = Path(folder)/"synthesized.wav"
            path.write_bytes(audio.getbuffer())
            try:
                return register_voice(path, int(data.get("start", 0)))
            except subprocess.CalledProcessError:
                abort(502, "TTS 回傳的音訊無法解碼")

    @app.post("/api/voice")
    def voice():
        with studio.lock:
            if not studio.avatar:
                abort(409, "請先載入角色")
            file = request.files.get("file")
            start = request.form.get("start", default=0, type=int)
            if not file:
                demo = studio.avatar.path/"short.wav"
                if not demo.exists():
                    abort(404, "這個角色沒有內附 WAV")
                return register_voice(demo, start)
            with tempfile.TemporaryDirectory(dir=studio.files.name) as folder:
                source = Path(folder)/"speech.wav"
                file.save(source)
                return register_voice(source, start)

    def get_voice(voice_id):
        if voice_id not in studio.voices:
            abort(404)
        return studio.voices[voice_id]

    @app.get("/api/audio/<voice_id>")
    def audio(voice_id):
        with studio.lock:
            pcm, _, _ = get_voice(voice_id)
            out = io.BytesIO()
            with wave.open(out, "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                wav.writeframes(pcm.tobytes())
            out.seek(0)
            return send_file(out, mimetype="audio/wav", conditional=True)

    @app.get("/api/frame/<voice_id>/<int:index>")
    def frame(voice_id, index):
        with studio.lock:
            pcm, features, start = get_voice(voice_id)
            if index * 640 >= len(pcm):
                abort(404)
            start = request.args.get("base", default=start, type=int)
            return jpeg(studio.avatar.frame(start+index, features, index, enhance=request.args.get("detail") != "0"))

    @app.get("/api/export/<kind>")
    def export(kind):
        with studio.lock:
            if not studio.avatar:
                abort(409, "請先載入角色")
            if kind not in ("zip", "mp4"):
                abort(404)
            folder = Path(studio.files.name)
            out = folder/(uuid.uuid4().hex+"."+kind)
            if kind == "zip":
                export_avatar_zip(studio.avatar.path, out)
            else:
                voice_ids = request.args.get("voice", "").split(",")
                if len(voice_ids) > 24:
                    abort(400, "語音段落過多")
                segments = [get_voice(voice_id) for voice_id in voice_ids]
                pcm = np.concatenate([part[0] for part in segments]) if len(segments) > 1 else segments[0][0]
                start = request.args.get("base", default=segments[0][2], type=int)
                with tempfile.TemporaryDirectory(dir=folder) as scratch:
                    source = Path(scratch)/"speech.wav"
                    with wave.open(str(source), "wb") as wav:
                        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                        wav.writeframes(pcm.tobytes())
                    studio.avatar.export(source, out, start, enhance=request.args.get("detail") != "0")
            return send_file(out, as_attachment=True, download_name="feathertalk."+kind)

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default=18765, type=int)
    parser.add_argument("--projects", type=Path, default=Path.home()/"Documents/FeatherTalk Studio Projects")
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    app = create_app(args.projects)
    if args.open:
        threading.Timer(1, webbrowser.open, args=[f"http://127.0.0.1:{args.port}/"]).start()
    app.run(host="127.0.0.1", port=args.port, threaded=True)
