"""Train the upstream model with a cached dataset and resumable pilot checkpoints."""

import argparse
import json
from pathlib import Path
import random
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from guide_data import WORK, oral_region, save_json
from dataset_mouth_roi import TemporalMouthRoiDataset
from face_utils import read_landmarks
from model import create_model, visual_model_config
from train import (
    PerceptualLoss, compute_total_loss, get_training_device, mouth_gradient_loss,
    mouth_l1_loss, resume_if_any,
)


class CachedPairs(TemporalMouthRoiDataset):
    def __init__(self, directory, oral_focus=False):
        super().__init__(directory)
        build = super()._build_target_masked_and_mouth
        self.cached = [build(i) for i in range(self.frame_count)]
        self.oral_masks = self.oral_areas = None
        if oral_focus:
            records = [oral_region(read_landmarks(path)) for path in self.lms_path_list[:self.frame_count]]
            masks, self.oral_areas = zip(*records, strict=True)
            self.oral_masks = tuple(torch.from_numpy(mask) for mask in masks)

    def _build_target_masked_and_mouth(self, idx):
        return self.cached[idx]

    def _build_reference_at(self, ref_idx):
        return self.cached[ref_idx][0]

    def __getitem__(self, index):
        pair = super().__getitem__(index)
        if self.oral_masks is None:
            return pair
        first = self.pair_starts[index]
        mask_pair = torch.stack((self.oral_masks[first], self.oral_masks[first + self.temporal_stride]))
        return (*pair, mask_pair)

    def sampler(self, fraction):
        if not fraction:
            return None
        mouth_sizes = np.sqrt(np.asarray(self.oral_areas))
        focus = mouth_sizes[self.pair_starts] + mouth_sizes[np.array(self.pair_starts) + self.temporal_stride]
        total = focus.sum()
        if not total:
            return None
        weights = (1 - fraction) / len(focus) + fraction * focus / total
        return WeightedRandomSampler(weights, num_samples=len(weights))


class MouthCritic(nn.Sequential):
    """Local patch discriminator with an explicit high-frequency input."""

    def __init__(self):
        layers = []
        previous = 6
        for channels in (24, 48, 64):
            convolution = nn.Conv2d(previous, channels, kernel_size=4, stride=2, padding=1)
            layers.extend((nn.utils.parametrizations.spectral_norm(convolution), nn.LeakyReLU(0.2)))
            previous = channels
        layers.append(nn.utils.parametrizations.spectral_norm(nn.Conv2d(previous, 1, 3, padding=1)))
        super().__init__(*layers)

    def forward(self, images):
        mouth = images.flatten(0, 1)[..., 16:96, 12:132]
        detail = mouth - F.avg_pool2d(mouth, 5, stride=1, padding=2, count_include_pad=False)
        return super().forward(torch.cat((mouth, detail * 4.0), dim=1))


def oral_gradient_strength_loss(prediction, labels, masks):
    """Match the observed edge strength inside each true mouth opening."""
    loss = prediction.new_zeros(())
    for axis in (-1, -2):
        size = masks.size(axis) - 1
        mask = masks.narrow(axis, 0, size) * masks.narrow(axis, 1, size)
        pixels = mask.sum(dim=(-2, -1)).clamp_min(1)
        predicted_strength = (prediction.diff(dim=axis).abs() * mask).sum(dim=(-2, -1)) / pixels
        target_strength = (labels.diff(dim=axis).abs() * mask).sum(dim=(-2, -1)) / pixels
        loss = loss + F.l1_loss(predicted_strength, target_strength)
    return loss * 0.5


def checkpoint_to(path, network, optimizer, epoch, critic=None, critic_optimizer=None):
    temporary = path.with_suffix(".tmp")
    state = {"epoch": epoch, "model": network.state_dict(), "optimizer": optimizer.state_dict(),
             "model_config": visual_model_config(network)}
    if critic is not None:
        state.update(critic=critic.state_dict(), critic_optimizer=critic_optimizer.state_dict())
    torch.save(state, temporary)
    temporary.replace(path)


def make_perceptual(weight, device, use_bf16, mouth_only):
    if not weight:
        return lambda generated, target: generated.new_zeros(())
    perceptual = PerceptualLoss(nn.MSELoss(), device)
    perceptual.content.to(memory_format=torch.channels_last)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]

    def prepare(images):
        if mouth_only:
            # Upstream face patches are BGR. The VGG weights expect RGB ImageNet normalization.
            images = (images[:, [2, 1, 0], 16:96, 12:132] - mean) / std
        return images.contiguous(memory_format=torch.channels_last)

    def compare(generated, target):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            return perceptual(prepare(generated), prepare(target))

    return compare


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=6, help="adjacent pairs per batch")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--save-steps", type=int, default=150)
    parser.add_argument("--max-steps", type=int, help="maximum optimizer steps per epoch")
    parser.add_argument("--lr", type=float)
    parser.add_argument("--perceptual", type=float, default=0.0)
    parser.add_argument("--mouth-perceptual", action="store_true")
    parser.add_argument("--mouth-gradient", type=float, default=0.5)
    parser.add_argument("--mouth-adversarial", type=float, default=0.0)
    parser.add_argument("--oral-reconstruction", type=float, default=0.0)
    parser.add_argument("--oral-amplitude", type=float, default=0.0)
    parser.add_argument("--open-mouth-sampling", type=float, default=0.0)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--decoder-only", action="store_true", help="train only the final visual decoder blocks")
    parser.add_argument("--resume", default="")
    parser.add_argument("--output", default="pilot")
    parser.add_argument("--dataset", type=Path, default=WORK / "train")
    args = parser.parse_args()
    if not 0 <= args.open_mouth_sampling <= 1:
        parser.error("--open-mouth-sampling must be a fraction between 0 and 1")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(2026)
    random.seed(2026)
    np.random.seed(2026)
    device = get_training_device(allow_cpu=True)
    directory = WORK / args.output
    directory.mkdir(parents=True, exist_ok=True)
    save_json(directory / "settings.json", {**vars(args), "dataset": str(args.dataset.resolve()),
                                            "device": str(device), "seed": 2026})

    oral_focus = bool(args.oral_reconstruction or args.oral_amplitude or args.open_mouth_sampling)
    dataset = CachedPairs(args.dataset, oral_focus)
    sampler = dataset.sampler(args.open_mouth_sampling)
    loader = DataLoader(dataset, args.batch, shuffle=sampler is None, sampler=sampler,
                        pin_memory=device.type == "cuda")
    network = create_model("feathertalk").to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(network.parameters(), lr=args.lr or 1e-3)
    pixel_loss = nn.L1Loss()
    perceptual_loss = make_perceptual(args.perceptual, device, args.bf16, args.mouth_perceptual)
    start = resume_if_any(args.resume, network, optimizer, device)
    if args.decoder_only:
        network.eval().requires_grad_(False)
        for head in (network.up3, network.up4, network.outc):
            head.train().requires_grad_(True)
    if args.lr is not None:
        for parameters in optimizer.param_groups:
            parameters["lr"] = args.lr
    critic = critic_optimizer = None
    critic_ready = False
    if args.mouth_adversarial > 0:
        critic = MouthCritic().to(device=device, memory_format=torch.channels_last)
        critic_optimizer = torch.optim.Adam(critic.parameters(), lr=2e-4, betas=(0.5, 0.99))
        if args.resume:
            state = torch.load(args.resume, map_location="cpu", weights_only=True)
            if "critic" in state:
                critic.load_state_dict(state["critic"])
                critic_optimizer.load_state_dict(state["critic_optimizer"])
                critic_ready = True
            del state
    steps = 0
    tick = time.monotonic()
    print(f"{device}: {len(dataset)} frame pairs, {len(loader)} batches per epoch", flush=True)
    for epoch in range(start, args.epochs):
        for iteration, batch in enumerate(loader, start=1):
            images, labels, audio, masks = batch[:4]
            images = images.flatten(0, 1).to(device, memory_format=torch.channels_last)
            labels, audio, masks = (item.to(device) for item in (labels, audio, masks))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16):
                prediction = network(images, audio.flatten(0, 1)).float().reshape_as(labels)
            loss, parts = compute_total_loss(
                prediction, labels, masks, pixel_loss, perceptual_loss,
                mouth_weight=4, temporal_weight=0.5, temporal_mouth_weight=4,
                perceptual_weight=args.perceptual, mouth_gradient_weight=args.mouth_gradient,
                temporal_lowpass_kernel=5,
            )
            if args.oral_reconstruction or args.oral_amplitude:
                oral_masks = batch[4].to(device)
            if args.oral_reconstruction:
                oral_l1 = mouth_l1_loss(prediction.flatten(0, 1), labels.flatten(0, 1),
                                       oral_masks.flatten(0, 1))
                oral_grad = mouth_gradient_loss(prediction, labels, oral_masks)
                loss = loss + args.oral_reconstruction * (oral_l1 + 0.5 * oral_grad)
            if args.oral_amplitude:
                loss = loss + args.oral_amplitude * oral_gradient_strength_loss(prediction, labels, oral_masks)
            if not np.isfinite(parts["total"]):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch + 1}, batch {iteration}")
            if critic is not None:
                critic.train().requires_grad_(True)
                critic_optimizer.zero_grad(set_to_none=True)
                pair_scores = critic(torch.cat((labels, prediction.detach()), dim=0))
                real_score, generated_score = pair_scores.chunk(2)
                critic_loss = F.relu(1.0 - real_score).mean() + F.relu(1.0 + generated_score).mean()
                critic_loss.backward()
                critic_optimizer.step()
                critic.eval().requires_grad_(False)
                if critic_ready or steps >= 40:
                    loss = loss - args.mouth_adversarial * critic(prediction).mean()
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"Non-finite combined loss at epoch {epoch + 1}, batch {iteration}")
            loss.backward()
            optimizer.step()
            steps += 1
            if steps % 25 == 0:
                print(json.dumps({"epoch": epoch + 1, "batch": iteration, "step": steps,
                                  "mouth_l1": round(parts["mouth"], 4),
                                  "mouth_grad": round(parts["mouth_grad"], 4),
                                  "perceptual": round(parts["percep"], 4),
                                  "seconds": round(time.monotonic() - tick, 1)}), flush=True)
            if steps % args.save_steps == 0:
                checkpoint_to(directory / f"step-{steps:05d}.pth", network, optimizer, epoch,
                              critic, critic_optimizer)
            if args.max_steps and iteration >= args.max_steps:
                break
        checkpoint = directory / f"epoch-{epoch + 1:03d}.pth"
        checkpoint_to(checkpoint, network, optimizer, epoch, critic, critic_optimizer)
        print(f"Saved {checkpoint.name}", flush=True)


if __name__ == "__main__":
    main()
