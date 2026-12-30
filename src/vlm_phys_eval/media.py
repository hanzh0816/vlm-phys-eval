"""Benchmark-selected frames, independent of the model's tensor processor."""

import math

import numpy as np


def frame_indices(total, fps, sampling):
    factor = sampling.get("frame_factor", 1)
    if total < factor:
        return list(range(total)), total
    minimum = math.ceil(sampling.get("min_frames", 1) / factor) * factor
    maximum = math.floor(min(sampling.get("max_frames", total), total) / factor) * factor
    count = min(max(total / fps * sampling["fps"], minimum), maximum, total)
    count = math.floor(count / factor) * factor
    indices = np.linspace(0, total - 1, count).round().astype(int)
    if sampling.get("uniform_cap") and len(indices) > sampling["uniform_cap"]:
        positions = np.unique(np.linspace(0, len(indices) - 1, sampling["uniform_cap"], dtype=int))
        indices = indices[positions]
    return indices.tolist(), count


def read_video(block):
    import cv2
    from PIL import Image

    capture = cv2.VideoCapture(block["path"])
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    indices, before_cap = frame_indices(total, fps, block["sampling"])
    frames = []
    for index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        _, frame = capture.read()
        frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    capture.release()
    return frames, {"fps": fps, "frames_indices": indices, "total_num_frames": total}, before_cap
