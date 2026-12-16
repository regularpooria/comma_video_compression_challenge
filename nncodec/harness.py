"""The exact path from a decoder output to the judge models (mirrors evaluate.py)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from frame_utils import camera_size
from modules import DistortionNet, posenet_sd_path, segnet_sd_path
from nncodec.model import FULL_HW, to_full  # noqa: F401  (re-exported; no judge imports needed for decoding)

FULL_H, FULL_W = FULL_HW
JUDGE_H, JUDGE_W = 384, 512


def judge_view(full: torch.Tensor) -> torch.Tensor:
    """(B, 3, 874, 1164) float frames -> the 512x384 view, the resize both judges apply first."""
    return F.interpolate(full, size=(JUDGE_H, JUDGE_W), mode="bilinear", align_corners=False)


def as_pairs(frames_bchw: torch.Tensor) -> torch.Tensor:
    """(2P, C, H, W) -> (P, 2, H, W, C): the layout DistortionNet expects."""
    assert frames_bchw.shape[0] % 2 == 0, "need an even number of frames"
    b = frames_bchw.shape[0] // 2
    return frames_bchw.reshape(b, 2, *frames_bchw.shape[1:]).permute(0, 1, 3, 4, 2)


def load_judges(device: str | torch.device = "cpu") -> DistortionNet:
    net = DistortionNet().eval().to(device)
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, device)
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def judge_losses(
    net: DistortionNet,
    rec_full_pairs: torch.Tensor,
    target_pose: torch.Tensor,
    target_seg: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """PoseNet MSE and SegNet cross-entropy against the original frames' judge outputs.

    SegNet's decision (argmax) has no gradient, so the loss keeps its raw scores aligned
    with the original's chosen class instead.
    """
    pose, seg = net(rec_full_pairs)
    pose_loss = F.mse_loss(pose["pose"][..., :6], target_pose["pose"][..., :6])
    seg_loss = F.cross_entropy(seg, target_seg.argmax(dim=1))
    return pose_loss, seg_loss
