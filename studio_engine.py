"""Desktop player for the basic FeatherTalk Android asset format."""
import ctypes
import hashlib
import os
import shutil
import json
import struct
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import cv2
import MNN
import numpy as np

REQUIRED = {"pose.bin", "input.bin", "feather_hubert.mnn", "feathertalk_144.mnn"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def mnn_filename(path):
    filename = str(path)
    if os.name != "nt" or filename.isascii():
        return filename
    short = ctypes.create_unicode_buffer(32768)
    length = ctypes.windll.kernel32.GetShortPathNameW(filename, short, len(short))
    return short.value if 0 < length < len(short) and short.value.isascii() else None


def convert_mnn(onnx, output):
    """Run the native converter on relative ASCII paths and check its output."""
    convert = "import sys,os,_tools;_tools.mnnconvert(sys.argv);sys.stdout.flush();os._exit(0)"
    with tempfile.TemporaryDirectory(prefix="ft-convert-") as folder:
        scratch = Path(folder)
        shutil.copyfile(onnx, scratch/"model.onnx")
        subprocess.run([sys.executable, "-c", convert, "-f", "ONNX", "--modelFile", "model.onnx",
                        "--MNNModel", "model.mnn", "--bizCode", "FeatherTalk"], cwd=scratch, check=True)
        candidate = scratch/"model.mnn"
        if not candidate.is_file() or not candidate.stat().st_size:
            raise RuntimeError("MNN 轉換未產生模型，請檢查上方轉換訊息")
        staged = output.with_suffix(".pending")
        try:
            shutil.copyfile(candidate, staged)
            staged.replace(output)
        finally:
            staged.unlink(missing_ok=True)


class Network:
    def __init__(self, path, *, threads=4):
        path = Path(path).resolve(strict=True)
        filename = mnn_filename(path)
        if filename:
            self.model = MNN.Interpreter(filename)
            self.session = self.model.createSession({"backend": "CPU", "precision": "high", "numThread": threads})
            return
        # MNN's Python extension opens narrow filenames on Windows.
        with tempfile.TemporaryDirectory(prefix="ft-mnn-", dir=os.environ.get("FEATHERTALK_MNN_TEMP")) as folder:
            staged = Path(folder)/"model.mnn"
            shutil.copyfile(path, staged)
            filename = mnn_filename(staged)
            if not filename:
                raise OSError("請將 FEATHERTALK_MNN_TEMP 設為只有英數字的可寫入資料夾")
            self.model = MNN.Interpreter(filename)
            self.session = self.model.createSession({"backend": "CPU", "precision": "high", "numThread": threads})

    def run(self, output, **arrays):
        changed = False
        for name, array in arrays.items():
            tensor = self.model.getSessionInput(self.session, name)
            if tuple(tensor.getShape()) != array.shape:
                self.model.resizeTensor(tensor, array.shape)
                changed = True
        if changed:
            self.model.resizeSession(self.session)
        for name, array in arrays.items():
            host = MNN.Tensor(array.shape, MNN.Halide_Type_Float,
                              np.ascontiguousarray(array, dtype=np.float32), MNN.Tensor_DimensionType_Caffe)
            if not self.model.getSessionInput(self.session, name).copyFromHostTensor(host):
                raise RuntimeError(f"MNN input: {name}")
        if self.model.runSession(self.session):
            raise RuntimeError("MNN inference failed")
        tensor = self.model.getSessionOutput(self.session, output)
        host = MNN.Tensor(tensor.getShape(), MNN.Halide_Type_Float, MNN.Tensor_DimensionType_Caffe)
        tensor.copyToHostTensor(host)
        return host.getNumpyData().copy()


class Avatar:
    def __init__(self, path, *, mouth_hd=None):
        path = Path(path)
        self.temp = None
        if path.is_file():
            self.temp = tempfile.TemporaryDirectory(prefix="feathertalk-")
            root = Path(self.temp.name)
            with zipfile.ZipFile(path) as archive:
                if sum(i.file_size for i in archive.infolist()) > 512 * 1024 ** 2:
                    raise ValueError("角色包超出 512 MiB")
                archive.extractall(root)
            manifests = list(root.rglob("manifest.json"))
            if len(manifests) != 1:
                raise ValueError("角色包需要一份 manifest.json")
            path = manifests[0].parent
        self.path = path
        manifest = json.loads((path / "manifest.json").read_text("utf-8"))
        if not REQUIRED <= manifest.keys():
            raise ValueError("角色包缺少模型或逐幀資料")
        for name, sha in manifest.items():
            if Path(name).name != name or digest(path / name) != sha:
                raise ValueError(f"角色檔案驗證失敗：{name}")
        pose = (path / "pose.bin").read_bytes()
        magic, self.count, self.width, self.height = struct.unpack_from("<4i", pose)
        if magic != 0x4f434541 or not 0 < self.count <= 1000 or len(pose) != 16 + self.count * 56:
            raise ValueError("pose.bin 格式錯誤")
        self.poses = np.frombuffer(pose, "<f4", offset=16).reshape(-1, 14)
        self.images = np.fromfile(path / "input.bin", dtype="uint8").reshape(self.count, 6, 144, 144)
        self.audio = Network(path / "feather_hubert.mnn")
        self.visual = Network(path / "feathertalk_144.mnn")
        self.mouth_hd = Network(mouth_hd, threads=2) if mouth_hd else None
        self.yy, self.xx = np.mgrid[:144, :144].astype("float32") + .5

    def idle(self, index):
        filename = self.path / "frames" / f"{index % self.count:03}.jpg"
        image = cv2.imdecode(np.fromfile(filename, np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (self.height, self.width):
            raise ValueError(f"無效待機影格：{filename.name}")
        return image

    def speech(self, path):
        from guide_data import ffmpeg

        raw = ffmpeg("-i", path, "-ac", 1, "-ar", 16000, "-f", "s16le", "-",
                     stdout=subprocess.PIPE).stdout
        pcm = np.frombuffer(raw, "<i2")
        if not pcm.size:
            raise ValueError("音訊是空的")
        count = (pcm.size + 639) // 640
        if not np.any(pcm):
            return pcm, None
        wave = np.pad(pcm.astype(np.float32) / 32768, (0, count * 640 + 80 - pcm.size))
        wave = (wave - wave.mean()) / np.sqrt(wave.var() + 1e-7)
        parts = [self.audio.run("hidden", waveform=wave[None, i:i+320080]).reshape(-1, 1024)
                 for i in range(0, wave.size - 399, 320000)]
        features = np.concatenate(parts).reshape(count * 2, 1024)
        return pcm, np.pad(features, ((20, 20), (0, 0)))

    def frame(self, index, features, step, *, enhance=True):
        i = index % self.count
        image = self.idle(i)
        if features is None:
            return image
        pred = self.visual.run("output", input=self.images[None, i].astype(np.float32) / 255,
                               audio=features[None, step*2:step*2+40])[0].transpose(1, 2, 0)
        l, t, r, b, a, c, e, f, g, h, mx, my, width, _ = self.poses[i]
        x = l + self.xx * (r-l) / 144 - .5
        y = t + self.yy * (b-t) / 144 - .5
        u = (a*x + c*y + e - mx) / (.70 * width)
        down = (f*x + g*y + h - my) / width
        v = down / np.where(down > 0, .68, .47)
        edge = np.clip((1-u*u-v*v) / .40, 0, 1)
        jaw = np.clip((.68-down)/.36, 0, 1)
        crop_alpha = np.clip((1 - ((self.xx-72.5)/68)**2 - ((self.yy-72.5)/69)**2)*4, 0, 1)
        mask = crop_alpha * edge**2 * (3-2*edge) * jaw**2 * (3-2*jaw)
        x1, y1, x2, y2 = map(round, (l,t,r,b))
        if not (0 <= x1 < x2 <= self.width and 0 <= y1 < y2 <= self.height):
            raise ValueError("嘴部超出底片範圍")
        size = (x2-x1, y2-y1)
        alpha = cv2.resize(mask, size)[..., None]
        roi = image[y1:y2, x1:x2]
        if enhance:
            original = pred
            # Sharpen existing luminance texture inside the overlay without lifting its seam.
            luma = cv2.cvtColor(pred, cv2.COLOR_BGR2GRAY)
            detail = luma - cv2.GaussianBlur(luma, (0, 0), sigmaX=.85)
            detail = np.sign(detail) * np.maximum(0.0, np.abs(detail) - 1.0/255)
            pred = np.clip(pred + np.clip(0.85*detail, -10/255, 10/255)[..., None], 0, 1)
            if self.mouth_hd:
                low = cv2.resize(original, (112, 112), interpolation=cv2.INTER_AREA)
                residual = self.mouth_hd.run("output", input=np.ascontiguousarray(low.transpose(2, 0, 1)[None]))[0, 0]
                if residual.shape != (224, 224):
                    raise ValueError("高清嘴部模型輸出尺寸無效")
                pred = cv2.resize(pred, (224, 224), interpolation=cv2.INTER_CUBIC)
                zone = np.exp(-((u*.70/.62)**4 + (down/.40)**4))
                pred = np.clip(pred + (residual * cv2.resize(zone, (224, 224)))[..., None], 0, 1)
        patch = cv2.resize(pred, size, interpolation=cv2.INTER_CUBIC if enhance else cv2.INTER_LINEAR)
        roi[:] = np.clip(roi * (1-alpha) + patch * 255 * alpha, 0, 255)
        return image

    def export(self, wav, destination, start=0, *, enhance=True):
        from guide_data import ffmpeg

        pcm, features = self.speech(wav)
        with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
            silent = Path(folder) / "frames.avi"
            writer = cv2.VideoWriter(str(silent), cv2.VideoWriter_fourcc(*"MJPG"), 25,
                                     (self.width, self.height))
            if not writer.isOpened():
                raise OSError("無法建立影片")
            try:
                for i in range((len(pcm)+639)//640):
                    writer.write(self.frame(start+i, features, i, enhance=enhance))
            finally:
                writer.release()
            output = Path(folder) / "output.mp4"
            ffmpeg("-i", silent, "-i", wav, "-map", "0:v", "-map", "1:a", "-c:v", "libx264",
                   "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", output)
            output.replace(destination)
