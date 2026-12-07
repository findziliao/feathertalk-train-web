"""Train an optional 224-pixel mouth-detail layer against a character's own footage."""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import guide_data as gd
from review_guide import inputs, load_model, resources, tracked_points
from studio_engine import Network, convert_mnn, digest

SIZE = 224
RADIUS = 0.075


class MouthDetail(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv2d(3, 16, 3, padding=1), nn.LeakyReLU(.1),
            nn.Conv2d(16, 16, 3, padding=1), nn.LeakyReLU(.1),
            nn.Conv2d(16, 16, 3, padding=1), nn.LeakyReLU(.1),
            nn.Conv2d(16, 4, 3, padding=1), nn.PixelShuffle(2),
        )
        nn.init.zeros_(self[-2].weight)
        nn.init.zeros_(self[-2].bias)

    def forward(self, image):
        residual = high(super().forward(image))
        y = image[:, :1] * .114 + image[:, 1:2] * .587 + image[:, 2:] * .299
        guide = high(F.interpolate(y, scale_factor=2.0, mode="bilinear", align_corners=False))
        return (residual + .65*guide).clamp(-RADIUS, RADIUS)


@torch.inference_mode()
def collect(project, model, index, count):
    clip = project/"prepared"/digest(project/f"source-{index}.mp4")/f"clip-{index:02d}"
    meta = json.loads((clip/"prepared.json").read_text("utf-8"))
    offset = json.loads((clip/"sync.json").read_text("utf-8"))["audio_lags_video_frames"]
    wav = gd.shift_waveform(gd.read_wave(clip/"speech.wav"), offset)
    if not hasattr(collect, "encoder"):
        collect.encoder = gd.load_feather_hubert(gd.UPSTREAM/"feather_hubert.pth", torch.device("cpu"))
    device = torch.device("cpu")
    feats = gd.audio_features(wav, meta["frames"], collect.encoder, device)
    frames = np.unique(np.linspace(8, meta["frames"]-9, count).astype(int)).tolist()
    reference = resources(clip, 0, device)[1][0][:, :3]
    rows = []
    for begin in range(0, len(frames), 8):
        batch = frames[begin:begin+8]
        source = [resources(clip, i, device) for i in batch]
        conditioned = torch.cat([torch.cat((reference, row[0][:, 3:]), 1) for _, row in source])
        predictions = model(conditioned, inputs(feats, batch, model, device)).numpy()
        for frame, (original, row), prediction in zip(batch, source, predictions, strict=True):
            x, y, right, bottom = row[2]
            points = tracked_points(clip, frame).astype("float32")
            scale = (right-x)/152
            # Sample the same inner region that the 144 visual model covers, from native source pixels.
            pos = (np.arange(SIZE, dtype=np.float32)+.5) * (144*scale/SIZE) + 4*scale - .5
            mx, my = np.meshgrid(pos+x, pos+y)
            real = cv2.remap(original, mx, my, cv2.INTER_CUBIC).astype(np.float32)/255
            luma = cv2.cvtColor(real, cv2.COLOR_BGR2GRAY)
            pred = np.transpose(prediction, (1, 2, 0))
            base = cv2.cvtColor(cv2.resize(pred, (SIZE,SIZE), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2GRAY)
            center = (points[90:110].mean(axis=0)-[x+4*scale,y+4*scale]) * SIZE/(144*scale)
            span = np.linalg.norm(points[90]-points[96]) * SIZE/(144*scale)
            yy, xx = np.mgrid[:SIZE, :SIZE]
            weight = np.exp(-(((xx-center[0])/max(1,.62*span))**4 + ((yy-center[1])/max(1,.40*span))**4)).astype(np.float32)
            low = cv2.resize(pred, (SIZE//2,SIZE//2), interpolation=cv2.INTER_AREA).transpose(2,0,1)
            rows.append((low, base[None], luma[None], weight[None]))
    return tuple(torch.from_numpy(np.stack(group)) for group in zip(*rows, strict=True))


def high(image):
    return image - F.avg_pool2d(image, 5, 1, 2, count_include_pad=False)


def metrics(output, base, target, mask):
    result = {}
    region = mask > .5
    for name, pixels in (("base", base), ("detail", base + output)):
        detail = high(pixels)
        edges = pixels.diff(dim=-1).abs()
        edge_ref = target.diff(dim=-1).abs()
        edge_region = region[..., 1:] & region[..., :-1]
        shared_region = region[1:] & region[:-1]
        temporal = ((detail.diff(dim=0)-high(target).diff(dim=0)).abs()*shared_region).sum(dim=(1,2,3))
        temporal /= shared_region.sum(dim=(1,2,3)).clamp_min(1)
        result[name] = {
            "temporalHighMAEP95": float(torch.quantile(temporal, .95)*255),
            "highBandMAE": float(((detail - high(target)).abs()[region].mean()*255)),
            "horizontalEdgeRatio": float(edges[edge_region].mean()/edge_ref[edge_region].mean()),
            "lumaMAE": float(((pixels-target).abs()[region].mean()*255)),
        }
    return result


def improves(quality):
    old, new = quality["base"], quality["detail"]
    return (new["lumaMAE"] <= old["lumaMAE"] + .15
            and new["highBandMAE"] <= old["highBandMAE"] * 1.02
            and new["temporalHighMAEP95"] <= old["temporalHighMAEP95"] * 1.03
            and abs(1-new["horizontalEdgeRatio"]) < abs(1-old["horizontalEdgeRatio"]))


def build(project):
    torch.manual_seed(2026)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    active_path = project/"current.json"
    release = json.loads(active_path.read_text("utf-8"))
    report = json.loads((project/release["qualityReport"]).read_text("utf-8"))
    checkpoint = Path(report["selection"]["checkpoint"])
    folder = checkpoint.parent/"mouth-hd"
    folder.mkdir(exist_ok=True)
    model = load_model(str(checkpoint), torch.device("cpu"))
    datasets = {}
    for i in range(1, 9):
        cache = folder/f"clip-{i}-{digest(project/f'source-{i}.mp4')[:12]}.pt"
        if not cache.is_file():
            print(f"建立局部高解析對照 · 第 {i} 段", flush=True)
            torch.save(collect(project, model, i, 48 if i <= 6 else 64), cache)
        datasets[i] = torch.load(cache, weights_only=True)
    dataset = tuple(torch.cat(group) for group in zip(*(datasets[i] for i in range(1,7)), strict=True))
    model = MouthDetail()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015)
    valid = datasets[7]
    heldout = datasets[8]
    best = None
    start = time.monotonic()
    for step in range(1, 301):
        idx = torch.randint(dataset[0].shape[0], (8,))
        low, base, target, mask = (t[idx] for t in dataset)
        result = model(low)
        desired = (high(target) - high(base)).clamp(-RADIUS, RADIUS)
        error = (result-desired).abs()
        # Ground-truth edges matter most; keep changes small outside the central mouth.
        weight = mask * (1 + high(target).abs()*18)
        rendered = base + result
        loss = (error*weight).mean() / weight.mean() * .35
        for axis in (-1, -2):
            band = mask.narrow(axis, 0, SIZE-1) * mask.narrow(axis, 1, SIZE-1)
            amount = band.sum(dim=(-1,-2)).clamp_min(1)
            predicted = (rendered.diff(dim=axis).abs()*band).sum(dim=(-1,-2))/amount
            reference = (target.diff(dim=axis).abs()*band).sum(dim=(-1,-2))/amount
            loss += F.l1_loss(predicted, reference)*1.4
        loss += .15*(result.abs()*(1-mask)).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 50 == 0:
            with torch.inference_mode():
                candidate = model(valid[0])
                for amount in (.2, .35, .5, .65):
                    quality = metrics(candidate*amount, *valid[1:])
                    new = quality["detail"]
                    score = new["highBandMAE"] + 1.2*abs(1-new["horizontalEdgeRatio"])
                    if improves(quality) and (best is None or score < best[0]):
                        best = score, step, amount, quality, {key:value.clone() for key,value in model.state_dict().items()}
            print(f"step {step} · {time.monotonic()-start:.1f}s", flush=True)
    if best is None:
        raise ValueError("第 7 段的細節層沒有改善")
    model.load_state_dict(best[4])
    amount = best[2]

    class Calibrated(nn.Module):
        def __init__(self, refinement):
            super().__init__()
            self.refinement = refinement

        def forward(self, image):
            return self.refinement(image) * amount

    model = Calibrated(model).eval()
    with torch.inference_mode():
        outcome = metrics(model(heldout[0]), *heldout[1:])
    passed = improves(outcome)
    gd.save_json(folder/"quality.json", {"step":best[1], "amount":amount, "validation":best[3], "heldout":outcome, "passed":passed})
    print("獨立驗收:", outcome, "通過:", passed, flush=True)
    if not passed:
        raise ValueError("第 8 段沒有通過高清驗收，保留原版")
    low = torch.zeros(1, 3, SIZE//2, SIZE//2)
    onnx = folder/"mouth-hd.onnx"
    torch.onnx.export(model.eval(), low, onnx, input_names=["input"], output_names=["output"], opset_version=17, dynamo=False)
    mnn = folder/"mouth-hd.mnn"
    convert_mnn(onnx, mnn)
    net = Network(mnn, threads=2)
    with torch.inference_mode():
        sample = heldout[0][:1]
        expected = model(sample).numpy()
    actual = net.run("output", input=sample.numpy())
    if not np.allclose(actual, expected, atol=.001, rtol=.01):
        raise ValueError("MNN 高清模型輸出與訓練模型不同")
    print("高清嘴部模型可用:", mnn, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("project", type=Path)
    build(parser.parse_args().project.resolve())
