"""
FrameStore: load all video frames once and serve them to all tools.

One shared mutable instance per pipeline run. Constructed once at startup;
re-loaded before each video via ``fs.load(video_path)`` — no re-instantiation needed.
Loads **every frame** at **native resolution** — no sampling, no resizing.

**Backend selection** (via ``vision_preprocessing.fetch_all_frames()``):
``torchcodec → decord → pyav → torchvision`` — first available wins.
Override with the ``FORCE_VIDEO_READER_BACKEND`` env var.

**Canonical format:** ``(T, H, W, C)`` uint8 ``torch.Tensor`` on CPU (``"THWC"``).
TCHW output (torchcodec, torchvision) is normalised to THWC on load.

**Thread-safety:** ``fs.sample()`` has no side effects on ``self`` — no caching,
no mutated fields. Concurrent calls from different threads are safe to interleave.

Adapted from
`https://github.com/QwenLM/Qwen3-VL/blob/main/qwen-vl-utils/src/qwen_vl_utils/vision_process.py`
with the following changes:

- No forced downsizing when the frame count or frame size exceeds ``max_pixels``
- ``VideoSamplingConfig`` controls per-model sampling and resize in ``fs.sample()``
"""

from __future__ import annotations

import base64
import copy
import logging
import math
import os
import sys
import warnings
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import requests
import torch
import torchvision
from packaging import version
from PIL import Image
from torchvision import io, transforms
from torchvision.transforms import InterpolationMode


MAX_RATIO = 200
FORCE_VIDEO_READER_BACKEND = os.environ.get("FORCE_VIDEO_READER_BACKEND", None)
logger = logging.getLogger(__name__)


@dataclass
class VideoSamplingConfig:
    """Frame-sampling configuration used by ``FrameStore.sample()`` and ``fetch_video()``.

    Primary use — sample from already-loaded frames::

        from ir_generation.vision_preprocessing import VideoSamplingConfig
        from ir_generation.frame_store import FrameStore

        fs = FrameStore()
        fs.load("clip.mp4")

        # Uniformly pick 16 frames
        frames, meta = fs.sample(VideoSamplingConfig(num_frames=16))

        # Sample at 2 fps
        frames, meta = fs.sample(VideoSamplingConfig(
            frame_sampling_mode="fps", sampling_fps=2
        ))

        # Pick specific frames by index
        frames, meta = fs.sample(VideoSamplingConfig(
            frame_sampling_mode="specified_frame", frame_index=[0, 10, 20]
        ))

    Sampling modes (``frame_sampling_mode``):

    ``"uniform_last_frame"`` (default)
        Uniformly sample ``num_frames`` frames, always including the last frame.

    ``"fps"``
        Sample at ``sampling_fps`` frames per second.  Set
        ``temporal_patch_size=True`` (default) rounds the computed frame count
        to the nearest multiple of ``temporal_patch_size``.

    ``"specified_frame"``
        Explicitly specify which frames to return.  Exactly one of the
        following must be set:

        - ``frame_index`` — list of integer frame indices
        - ``frame_time``  — list of timestamps in seconds
        - ``frame_fraction`` — list of fractions of the video duration,
          e.g. ``[0.0, 0.5, 1.0]`` for start, middle, and end

    Resize (applied by both ``FrameStore.sample()`` and ``fetch_video()``):

    - ``resize_height`` / ``resize_width``: force output to exact dimensions
      (bypasses ``smart_resize``).  Both must be set together.
    - ``patch_factor``, ``min_pixels``, ``max_pixels``: ``min/max_pixels``
      are the **total** pixel budget across all sampled frames; they are
      divided by the frame count before being passed to ``smart_resize``
      per frame.  Default values leave native resolution unchanged.

    Fields only used by ``fetch_video()`` (ignored by ``FrameStore.sample()``):
        ``video_reader_backend``, ``min_frames``, ``handle_short_video_method``.
    """
    # "uniform_last_frame", "fps", "specified_frame"
    frame_sampling_mode: str = "uniform_last_frame"

    # "uniform_last_frame" mode
    num_frames: int = 16  # the number of frames to sample

    # "fps" mode
    sampling_fps: Union[int, float] = 2  # given "fps", the fps to sample at
    temporal_patch_size: int = 1  # round computed nframes to nearest multiple of this value (1 == no rounding).
    # NOTE: leave at 1. VLM processors handle temporal alignment internally by duplicating the last
    # frame to pad to their own temporal_patch_size — setting this here fights that and selects
    # different frames than the processor would.

    # "specified_frame" mode, only one of the following should be specified
    frame_time: Optional[List[float]] = None  # list of times (in seconds) of the frames to sample
    frame_index: Optional[List[int]] = None   # list of indices of the frames to sample
    frame_fraction: Optional[List[float]] = None  # list of fractions of the video duration to sample from (e.g., 0.5 for middle frame)

    # Sampled frame constraints
    # Note that resizing will not mess up tracking b/c tracking is in
    #  normalized coordinates.
    patch_factor: int = 1  # smart-resize frames to be divisible by this factor
    min_pixels: int = 1  # minimum total pixels across all sampled frames
    max_pixels: int = 20000 * 20000 * 16  # maximum total pixels across all sampled frames

    # Optional: force output to exact per-frame dimensions (bypasses smart_resize).
    resize_height: Optional[int] = None
    resize_width: Optional[int] = None

    # Backend: None = auto-detect (torchcodec > decord > pyav > torchvision)
    video_reader_backend: Optional[str] = None  # "decord", "torchcodec", "pyav", "torchvision", or None

    # Handling of short videos
    min_frames: int = 2  # The min number of frames to be considered a video
    # Modes:
    # - "repeat": repeat the last frame until min_frames is met
    # - "to_image": convert the video and associated message to an image
    # - "none": do not perform any special handling (the model may error if it expects a video input)
    handle_short_video_method: str = "none"

    def __post_init__(self):
        if (self.resize_height is None) != (self.resize_width is None):
            raise ValueError(
                "resize_height and resize_width must both be set or both be None."
            )


def _resize_video(video: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Resize a (T, C, H, W) uint8 tensor to (height, width), using CUDA when available.

    Falls back to CPU if CUDA is unavailable or raises an out-of-memory error.
    """
    def _do_resize(t: torch.Tensor) -> torch.Tensor:
        out = transforms.functional.resize(
            t,
            [height, width],
            interpolation=InterpolationMode.BICUBIC,
            antialias=True,
        )
        if out.dtype != torch.uint8:
            out = out.round().clamp(0, 255).to(dtype=torch.uint8)
            # out = out.to(dtype=torch.uint8)
        return out

    if torch.cuda.is_available():
        # In practice the resize tensor is tiny (e.g. 32 frames × 3 × 1080 × 1920 ≈ 200MB) compared to model weights,
        # so OOM is unlikely — but this makes it safe regardless.
        return _do_resize(video.cuda()).cpu()


def round_by_factor(number: int, factor: int) -> int:
    """Returns the closest integer to 'number' that is divisible by 'factor'."""
    return round(number / factor) * factor


def ceil_by_factor(number: int, factor: int) -> int:
    """Returns the smallest integer greater than or equal to 'number' that is divisible by 'factor'."""
    return math.ceil(number / factor) * factor


def floor_by_factor(number: int, factor: int) -> int:
    """Returns the largest integer less than or equal to 'number' that is divisible by 'factor'."""
    return math.floor(number / factor) * factor


def smart_resize(height: int, width: int, factor: int, min_pixels: int, max_pixels: int) -> Tuple[int, int]:
    """
    Rescales the image so that the following conditions are met:

    1. Both dimensions (height and width) are divisible by 'factor'.
    2. The total number of pixels is within the range ['min_pixels', 'max_pixels'].
    3. The aspect ratio of the image is maintained as closely as possible.
    """
    assert max_pixels >= min_pixels, "The max_pixels of image must be greater than or equal to min_pixels."
    if max(height, width) / min(height, width) > MAX_RATIO:
        raise ValueError(
            f"absolute aspect ratio must be smaller than {MAX_RATIO}, got {max(height, width) / min(height, width)}"
        )
    h_bar = max(factor, round_by_factor(height, factor))
    w_bar = max(factor, round_by_factor(width, factor))
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = floor_by_factor(height / beta, factor)
        w_bar = floor_by_factor(width / beta, factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = ceil_by_factor(height * beta, factor)
        w_bar = ceil_by_factor(width * beta, factor)
    return h_bar, w_bar


def to_rgb(pil_image: Image.Image) -> Image.Image:
      if pil_image.mode == 'RGBA':
          white_background = Image.new("RGB", pil_image.size, (255, 255, 255))
          white_background.paste(pil_image, mask=pil_image.split()[3])  # Use alpha channel as mask
          return white_background
      else:
          return pil_image.convert("RGB")


def fetch_image(
    ele: Dict[str, Union[str, Image.Image]],
    patch_factor: int,
    min_pixels: int,
    max_pixels: int,
    resize_height: Optional[int] = None,
    resize_width: Optional[int] = None,
) -> Image.Image:
    if "image" in ele:
        image = ele["image"]
    else:
        image = ele["image_url"]

    image_obj = None
    if isinstance(image, Image.Image):
        image_obj = image
    elif image.startswith("http://") or image.startswith("https://"):
        with requests.get(image, stream=True) as response:
            response.raise_for_status()
            with BytesIO(response.content) as bio:
                image_obj = copy.deepcopy(Image.open(bio))
    elif image.startswith("file://"):
        image_obj = Image.open(image[7:])
    elif image.startswith("data:image"):
        if "base64," in image:
            _, base64_data = image.split("base64,", 1)
            data = base64.b64decode(base64_data)
            with BytesIO(data) as bio:
                image_obj = copy.deepcopy(Image.open(bio))
    else:
        image_obj = Image.open(image)
    if image_obj is None:
        raise ValueError(f"Unrecognized image input, support local path, http url, base64 and PIL.Image, got {image}")
    image = to_rgb(image_obj)

    width, height = image.size
    if resize_height is not None and resize_width is not None:
        resized_height, resized_width = resize_height, resize_width
    else:
        resized_height, resized_width = smart_resize(
            height,
            width,
            factor=patch_factor,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
    image = image.resize((resized_width, resized_height))
    return image


def smart_nframes(
    total_frames: int,
    video_fps: Union[int, float],
    frame_sampling_mode: str = "uniform_last_frame",
    num_frames: int = 16,
    sampling_fps: Union[int, float] = 2,
    temporal_patch_size: int = 1,
    frame_time: Optional[List[float]] = None,
    frame_index: Optional[List[int]] = None,
    frame_fraction: Optional[List[float]] = None,
) -> Tuple[torch.Tensor, float]:
    """Calculate the frame indices to sample from a video and the actual sample FPS.

    Args:
        total_frames: The original total number of frames of the video.
        video_fps: The original fps of the video.
        frame_sampling_mode: Sampling mode - "uniform_last_frame", "fps", or "specified_frame".
        num_frames: Number of frames to sample (for "uniform_last_frame" mode).
        sampling_fps: Target fps for sampling (for "fps" mode).
        temporal_patch_size: Round the computed frame count to the nearest multiple of this
            value (for "fps" mode). 1 means no rounding.
        frame_time: List of times (in seconds) of frames to sample (for "specified_frame" mode).
        frame_index: List of indices of frames to sample (for "specified_frame" mode).
        frame_fraction: List of fractions (0.0-1.0) of video duration to sample from (for "specified_frame" mode).

    Returns:
        Tuple[torch.Tensor, float]: A tuple containing:
            - The indices of the frames to sample (long tensor).
            - The actual sample FPS calculated from the sampled frames.

    Note:
        Warning: Variable FPS sampling is currently not supported!!!
    """
    if frame_sampling_mode == "uniform_last_frame" or frame_sampling_mode == "fps":
        if frame_sampling_mode == "uniform_last_frame":
            nframes = min(num_frames, total_frames)
        else:
            nframes = int(total_frames / video_fps * sampling_fps)  # floor matches HF processor
            nframes = temporal_patch_size * round(nframes / temporal_patch_size)
        idx = torch.linspace(0, total_frames - 1, nframes).round().long()  # include the last frame
        if len(idx) > 1:
            sampling_fps = float(video_fps) * (len(idx) - 1) / (total_frames - 1)
        else:
            sampling_fps = -1.0  # Not meaningful

    elif frame_sampling_mode == "specified_frame":
        # Sample specific frames based on provided list
        if frame_index is not None:
            # Direct frame indices
            indices = [min(max(idx, 0), total_frames - 1) for idx in frame_index]
        elif frame_time is not None:
            # Convert times to frame indices
            indices = [min(int(t * video_fps), total_frames - 1) for t in frame_time]
        elif frame_fraction is not None:
            # Convert fractions to frame indices
            indices = [int(round(f * (total_frames - 1))) for f in frame_fraction]
        else:
            raise ValueError(
                "For 'specified_frame' mode, one of frame_index, frame_time, or frame_fraction must be specified."
            )
        idx = torch.tensor(indices, dtype=torch.long)
        sampling_fps = -1.0  # No meaningful sample FPS in general

    elif frame_sampling_mode == "all_frames":
        idx = torch.arange(total_frames, dtype=torch.long)
        sampling_fps = float(video_fps) if total_frames > 1 else -1.0

    else:
        raise ValueError(
            f"Invalid frame_sampling_mode: {frame_sampling_mode}. "
            f"Must be one of: 'uniform_last_frame', 'fps', 'specified_frame', 'all_frames'"
        )

    return idx, sampling_fps


def load_video_decord(ele: Dict[str, Any], default_config: Optional[VideoSamplingConfig] = None) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Load video using decord.VideoReader

    Args:
        ele (dict): a dict contains the configuration of video.
        support keys:
            - video: the path of video. support "file://", "http://", "https://" and local path.
            - clip (tuple): the start and end time of clip.
            - frame_sampling_mode (str): "uniform_last_frame", "fps", or "specified_frame"
            - num_frames (int): number of frames to sample (for "uniform_last_frame" mode)
            - sampling_fps (float): target fps for sampling (for "fps" mode)
            - temporal_patch_size (int): round computed nframes to nearest multiple of this value (for "fps" mode)
            - frame_time, frame_index, frame_fraction: for "specified_frame" mode
        default_config: VideoSamplingConfig to use as fallback defaults.
    Returns:
        tuple[`torch.Tensor`, `VideoMetadata`]: A tuple containing:
            - Torch tensor of frames in RGB, uint8, on CPU (shape: [T, H, W, C]).
            - A dictionary containing the metadata of the video.
    """
    import decord

    if default_config is None:
        default_config = VideoSamplingConfig()

    # Load video
    video_path = ele["video"]
    vr = decord.VideoReader(video_path, num_threads=1, ctx=decord.cpu(0))
    video_fps = vr.get_avg_fps()
    total_frames = len(vr)

    # Get frame indices for full video using defaults from VideoSamplingConfig
    idx, actual_sampling_fps = smart_nframes(
        total_frames=total_frames,
        video_fps=video_fps,
        frame_sampling_mode=ele.get("frame_sampling_mode", default_config.frame_sampling_mode),
        num_frames=ele.get("num_frames", default_config.num_frames),
        sampling_fps=ele.get("sampling_fps", default_config.sampling_fps),
        temporal_patch_size=ele.get("temporal_patch_size", default_config.temporal_patch_size),
        frame_time=ele.get("frame_time", default_config.frame_time),
        frame_index=ele.get("frame_index", default_config.frame_index),
        frame_fraction=ele.get("frame_fraction", default_config.frame_fraction),
    )

    time_stamps = vr.get_frame_timestamp([0, total_frames - 1])
    duration = time_stamps[-1][1] - time_stamps[0][0]

    metadata = dict(
        video_num_frames=total_frames,
        video_fps=float(video_fps),
        duration=float(duration),
        video_backend="decord",
    )

    # Get frames in native (T, H, W, C) format and convert to torch tensor
    frames = vr.get_batch(idx.tolist()).asnumpy()  # (T, H, W, C)
    frames = torch.from_numpy(frames).to(dtype=torch.uint8, device="cpu")

    metadata.update({
        "frames_indices": idx.numpy(),
        "actual_sampling_fps": float(actual_sampling_fps),
        "height": frames.shape[1],
        "width": frames.shape[2],
        "format": "THWC",
    })

    return frames, metadata



def load_video_torchcodec(ele: Dict[str, Any], default_config: Optional[VideoSamplingConfig] = None) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Load video using torchcodec.VideoDecoder

    Args:
        ele (dict): a dict contains the configuration of video.
        support keys:
            - video: the path of video. support "file://", "http://", "https://" and local path.
            - frame_sampling_mode (str): "uniform_last_frame", "fps", or "specified_frame"
            - num_frames (int): number of frames to sample (for "uniform_last_frame" mode)
            - sampling_fps (float): target fps for sampling (for "fps" mode)
            - temporal_patch_size (int): round computed nframes to nearest multiple of this value (for "fps" mode)
            - frame_time, frame_index, frame_fraction: for "specified_frame" mode
        default_config: VideoSamplingConfig to use as fallback defaults.
    Returns:
        tuple[`torch.Tensor`, `VideoMetadata`]: A tuple containing:
            - Torch tensor of frames in RGB, uint8, on CPU (shape: [T, H, W, C]).
            - A dictionary containing the metadata of the video.
    """
    import torchcodec

    # Get default configuration
    if default_config is None:
        default_config = VideoSamplingConfig()

    video_path = ele["video"]

    # Load video
    decoder = torchcodec.decoders.VideoDecoder(video_path, num_ffmpeg_threads=1, device="cpu")
    video_fps = decoder.metadata.average_fps
    total_frames = decoder.metadata.num_frames
    duration = decoder.metadata.duration_seconds

    # Get frame indices using defaults from VideoSamplingConfig
    idx, actual_sampling_fps = smart_nframes(
        total_frames=total_frames,
        video_fps=video_fps,
        frame_sampling_mode=ele.get("frame_sampling_mode", default_config.frame_sampling_mode),
        num_frames=ele.get("num_frames", default_config.num_frames),
        sampling_fps=ele.get("sampling_fps", default_config.sampling_fps),
        temporal_patch_size=ele.get("temporal_patch_size", default_config.temporal_patch_size),
        frame_time=ele.get("frame_time", default_config.frame_time),
        frame_index=ele.get("frame_index", default_config.frame_index),
        frame_fraction=ele.get("frame_fraction", default_config.frame_fraction),
    )

    # Convert frame indices to timestamps
    target_timestamps = (idx.float() / video_fps).tolist()

    # Handle torchcodec timestamp boundaries
    # 1e-6 padding since torchcodec can throw out-of-bounds errors even if you ask for the
    # exact boundary value, we should still get the first/last frame anyway
    time_offset = decoder.metadata.begin_stream_seconds_from_content
    max_timestamp = decoder.metadata.end_stream_seconds_from_content - 1e-6
    min_timestamp = decoder.metadata.begin_stream_seconds_from_content + 1e-6

    timestamps = [x + time_offset for x in target_timestamps]
    timestamps = [max(min_timestamp, min(max_timestamp, x)) for x in timestamps]

    # Get frames in native (T, C, H, W) format
    frames = decoder.get_frames_played_at(timestamps)
    frames = frames.data.to(dtype=torch.uint8, device="cpu")  # Keep native (T, C, H, W) format

    metadata = dict(
        video_num_frames=int(total_frames),
        video_fps=float(video_fps),
        duration=float(duration),
        video_backend="torchcodec",
        frames_indices=idx.numpy(),
        actual_sampling_fps=float(actual_sampling_fps),
        height=frames.shape[2],
        width=frames.shape[3],
        format="TCHW",
    )

    return frames, metadata


def load_video_pyav_noseek(ele: Dict[str, Any], default_config: Optional[VideoSamplingConfig] = None) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Load a video frames by decoding all frames with PyAV

    More robust than `load_video_decord` but can be much slower for long videos
    Args:
        ele (dict): a dict contains the configuration of video.
        support keys:
            - video: the path of video. support "file://", "http://", "https://" and local path.
            - frame_sampling_mode (str): "uniform_last_frame", "fps", or "specified_frame"
            - num_frames (int): number of frames to sample (for "uniform_last_frame" mode)
            - sampling_fps (float): target fps for sampling (for "fps" mode)
            - temporal_patch_size (int): round computed nframes to nearest multiple of this value (for "fps" mode)
            - frame_time, frame_index, frame_fraction: for "specified_frame" mode
        default_config: VideoSamplingConfig to use as fallback defaults.
    Returns:
        tuple[`torch.Tensor`, `VideoMetadata`]: A tuple containing:
            - Torch tensor of frames in RGB, uint8, on CPU (shape: [T, H, W, C]).
            - A dictionary containing the metadata of the video.
    """
    import av

    # Get default configuration
    if default_config is None:
        default_config = VideoSamplingConfig()

    video_path = ele["video"]
    if "http://" in video_path or "https://" in video_path:
        raise ValueError("av does not support http/https video path")
    if "file://" in video_path:
        video_path = video_path[7:]

    # Decode all frames
    with av.open(video_path) as container:
        video_stream = container.streams.video[0]
        fps = video_stream.average_rate or video_stream.guessed_rate
        it = container.decode(video=0)
        frames = list(it)
        total_frames = len(frames)

        # Calculate duration
        stream = container.streams.video[0]
        start = frames[0].pts * stream.time_base
        container_end = stream.duration
        if container_end is not None:
            container_end *= stream.time_base
        if container_end is None or container_end < frames[-1].pts:
            # Some problem with stream duration, so use the frame PTS directly
            # and guess the duration of the last frame
            end = frames[-1].pts * stream.time_base + 1/fps
        else:
            end = container_end
        duration = float(end - start)

        # Get frame indices using defaults from VideoSamplingConfig
        idx, actual_sampling_fps = smart_nframes(
            total_frames=total_frames,
            video_fps=fps,
            frame_sampling_mode=ele.get("frame_sampling_mode", default_config.frame_sampling_mode),
            num_frames=ele.get("num_frames", default_config.num_frames),
            sampling_fps=ele.get("sampling_fps", default_config.sampling_fps),
            temporal_patch_size=ele.get("temporal_patch_size", default_config.temporal_patch_size),
            frame_time=ele.get("frame_time", default_config.frame_time),
            frame_index=ele.get("frame_index", default_config.frame_index),
            frame_fraction=ele.get("frame_fraction", default_config.frame_fraction),
        )

        # Extract frames at the selected indices in (H, W, C) format
        selected_frames = [frames[i].to_ndarray(format="rgb24") for i in idx.tolist()]
        # Stack to native (T, H, W, C) format and convert to torch tensor
        selected_frames = np.stack(selected_frames, axis=0)  # (T, H, W, C)
        selected_frames = torch.from_numpy(selected_frames).to(dtype=torch.uint8, device="cpu")

        metadata = dict(
            video_num_frames=total_frames,
            video_fps=float(fps),
            duration=float(duration),
            video_backend="pyav",
            frames_indices=idx.numpy(),
            actual_sampling_fps=float(actual_sampling_fps),
            height=selected_frames.shape[1],
            width=selected_frames.shape[2],
            format="THWC",
        )

        return selected_frames, metadata
    

def load_video_torchvision(ele: Dict[str, Any], default_config: Optional[VideoSamplingConfig] = None) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Load video using torchvision.io.read_video

    Args:
        ele (dict): a dict contains the configuration of video.
        support keys:
            - video: the path of video. support "file://", "http://", "https://" and local path.
            - frame_sampling_mode (str): "uniform_last_frame", "fps", or "specified_frame"
            - num_frames (int): number of frames to sample (for "uniform_last_frame" mode)
            - sampling_fps (float): target fps for sampling (for "fps" mode)
            - temporal_patch_size (int): round computed nframes to nearest multiple of this value (for "fps" mode)
            - frame_time, frame_index, frame_fraction: for "specified_frame" mode
        default_config: VideoSamplingConfig to use as fallback defaults.
    Returns:
        tuple[`torch.Tensor`, `VideoMetadata`]: A tuple containing:
            - Torch tensor of frames in RGB, uint8, on CPU (shape: [T, H, W, C]).
            - A dictionary containing the metadata of the video.
    """
    # Get default configuration
    if default_config is None:
        default_config = VideoSamplingConfig()

    video_path = ele["video"]
    if version.parse(torchvision.__version__) < version.parse("0.19.0"):
        if "http://" in video_path or "https://" in video_path:
            warnings.warn("torchvision < 0.19.0 does not support http/https video path, please upgrade to 0.19.0.")
        if "file://" in video_path:
            video_path = video_path[7:]

    # Load video
    video, audio, info = io.read_video(
        video_path,
        start_pts=ele.get("video_start", 0.0),
        end_pts=ele.get("video_end", None),
        pts_unit="sec",
        output_format="TCHW",
    )
    total_frames = video.size(0)
    video_fps = info["video_fps"]

    # Get frame indices using defaults from VideoSamplingConfig
    idx, actual_sampling_fps = smart_nframes(
        total_frames=total_frames,
        video_fps=video_fps,
        frame_sampling_mode=ele.get("frame_sampling_mode", default_config.frame_sampling_mode),
        num_frames=ele.get("num_frames", default_config.num_frames),
        sampling_fps=ele.get("sampling_fps", default_config.sampling_fps),
        temporal_patch_size=ele.get("temporal_patch_size", default_config.temporal_patch_size),
        frame_time=ele.get("frame_time", default_config.frame_time),
        frame_index=ele.get("frame_index", default_config.frame_index),
        frame_fraction=ele.get("frame_fraction", default_config.frame_fraction),
    )

    # Get frames in native (T, C, H, W) format
    frames = video[idx].to(dtype=torch.uint8, device="cpu")  # Keep native (T, C, H, W) format

    metadata = dict(
        video_num_frames=int(total_frames),
        video_fps=float(video_fps),
        duration=float(total_frames / video_fps),
        video_backend="torchvision",
        height=frames.shape[2],
        width=frames.shape[3],
        frames_indices=idx.numpy(),
        actual_sampling_fps=float(actual_sampling_fps),
        format="TCHW",
    )

    return frames, metadata


VIDEO_READER_BACKENDS = {
    "decord": load_video_decord,
    "torchcodec": load_video_torchcodec,
    "pyav": load_video_pyav_noseek,
    "torchvision": load_video_torchvision
}


def is_torchcodec_available() -> bool:
    import importlib.util
    return importlib.util.find_spec("torchcodec") is not None


def is_decord_available() -> bool:
    import importlib.util
    return importlib.util.find_spec("decord") is not None


def is_av_available() -> bool:
    import importlib.util
    return importlib.util.find_spec("av") is not None


@lru_cache(maxsize=1)
def get_video_reader_backend() -> str:
    if FORCE_VIDEO_READER_BACKEND is not None:
        video_reader_backend = FORCE_VIDEO_READER_BACKEND
    elif is_torchcodec_available():
        video_reader_backend = "torchcodec"
    elif is_decord_available():
        video_reader_backend = "decord"
    elif is_av_available():
        video_reader_backend = "pyav"
    else:
        video_reader_backend = "torchvision"
    print(f"Using {video_reader_backend} to read video.", file=sys.stderr)
    return video_reader_backend


def fetch_video(
    ele: Dict[str, Any],
    video_sampling_config: Optional[VideoSamplingConfig] = None,
) -> Union[torch.Tensor, List[Image.Image]]:
    if isinstance(ele["video"], str):
        # Resolve backend: config override > env var > auto-detect
        if video_sampling_config is not None and video_sampling_config.video_reader_backend is not None:
            video_reader_backend = video_sampling_config.video_reader_backend
        else:
            video_reader_backend = get_video_reader_backend()
        try:
            video, video_metadata = VIDEO_READER_BACKENDS[video_reader_backend](ele, default_config=video_sampling_config)
        except Exception as e:
            logger.warning(f"video_reader_backend {video_reader_backend} error, use torchvision as default, msg: {e}")
            video, video_metadata = VIDEO_READER_BACKENDS["torchvision"](ele, default_config=video_sampling_config)
    else:
        # Pass-through: video tensor and metadata provided directly
        video = ele["video"]
        if isinstance(video, np.ndarray):
            video = torch.from_numpy(video)

        # Assert video is in expected format (T, H, W, C) or (T, C, H, W)
        assert isinstance(video, torch.Tensor), f"Video must be a torch.Tensor or np.ndarray, got {type(video)}"
        assert video.ndim == 4, f"Video tensor must be 4D (T, H, W, C) or (T, C, H, W), got shape {video.shape}"

        # Validate metadata is provided
        if "video_metadata" not in ele:
            raise ValueError(
                "When passing video tensor directly, 'video_metadata' must be provided in the element dict."
            )

        video_metadata = ele["video_metadata"]

        # Validate all required metadata fields
        required_fields = {
            "video_num_frames": int,    # The real video number of frames
            "video_fps": (int, float),  # The real video sampled from
            "actual_sampling_fps": (int, float),  # The fps of the sampled frames
            "duration": (int, float),
            "frames_indices": (list, np.ndarray),
            "height": int,
            "width": int,
            "format": str,
        }

        for field, expected_type in required_fields.items():
            if field not in video_metadata:
                raise ValueError(
                    f"Missing required field '{field}' in video_metadata. "
                    f"Required fields: {list(required_fields.keys())}"
                )
            if not isinstance(video_metadata[field], expected_type):
                raise TypeError(
                    f"Field '{field}' must be of type {expected_type}, "
                    f"got {type(video_metadata[field])}"
                )

        # Validate metadata consistency with video tensor
        video_format = video_metadata["format"]
        if video_format == "THWC":
            nframes, height, width, channels = video.shape
        elif video_format == "TCHW":
            nframes, channels, height, width = video.shape
        else:
            raise ValueError(f"Invalid format '{video_format}'. Must be 'THWC' or 'TCHW'")

        if video_metadata["height"] != height:
            raise ValueError(
                f"Metadata height ({video_metadata['height']}) does not match "
                f"video tensor height ({height})"
            )
        if video_metadata["width"] != width:
            raise ValueError(
                f"Metadata width ({video_metadata['width']}) does not match "
                f"video tensor width ({width})"
            )

        frames_indices = video_metadata["frames_indices"]
        if isinstance(frames_indices, list):
            frames_indices = np.array(frames_indices)
        if len(frames_indices) != nframes:
            raise ValueError(
                f"Length of frames_indices ({len(frames_indices)}) does not match "
                f"number of frames in video tensor ({nframes})"
            )
        
    # Resize
    video_format = video_metadata["format"]
    if video_format == "THWC":
        nframes, height, width, _ = video.shape
    elif video_format == "TCHW":
        nframes, _, height, width = video.shape
    else:
        raise ValueError(f"Invalid format '{video_format}' in metadata. Must be 'THWC' or 'TCHW'")

    if video_sampling_config is None:
        video_sampling_config = VideoSamplingConfig()
    
    per_frame_min_pixels = video_sampling_config.min_pixels // nframes
    per_frame_max_pixels = video_sampling_config.max_pixels // nframes
    patch_factor = video_sampling_config.patch_factor

    # Priority 1: config-level forced resize (bypasses smart_resize entirely)
    if video_sampling_config.resize_height is not None:
        resized_height = video_sampling_config.resize_height
        resized_width = video_sampling_config.resize_width
    # Priority 2: element-level hint
    elif "resized_height" in ele and "resized_width" in ele:
        resized_height, resized_width = smart_resize(
            ele["resized_height"],
            ele["resized_width"],
            factor=patch_factor,
            min_pixels=per_frame_min_pixels,
            max_pixels=per_frame_max_pixels,
        )
    # Priority 3: default smart-resize of raw video dimensions
    else:
        resized_height, resized_width = smart_resize(
            height,
            width,
            factor=patch_factor,
            min_pixels=per_frame_min_pixels,
            max_pixels=per_frame_max_pixels,
        )

    # Resize: _resize_video expects (T, C, H, W) format
    # Convert to TCHW if needed, resize, then convert back to original format
    needs_permute = video_format == "THWC"
    if needs_permute:
        video = video.permute(0, 3, 1, 2)  # (T, H, W, C) -> (T, C, H, W)

    video = _resize_video(video, resized_height, resized_width)

    if needs_permute:
        video = video.permute(0, 2, 3, 1)  # (T, C, H, W) -> (T, H, W, C)

    video_metadata["resized_height"] = resized_height
    video_metadata["resized_width"] = resized_width

    return video, video_metadata


def fetch_all_frames(
    video_path: str,
    backend: Optional[str] = None,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Load every frame from *video_path* without sampling or resizing.

    Uses the same multi-backend dispatch as ``fetch_video``
    (torchcodec → decord → pyav → torchvision).
    Override the backend with the *backend* argument or the
    ``FORCE_VIDEO_READER_BACKEND`` environment variable.

    Returns:
        Tuple of ``(frames, metadata)`` where *frames* is a
        ``(T, H, W, C)`` uint8 CPU tensor and *metadata* contains the
        standard keys (``video_num_frames``, ``video_fps``, ``duration``,
        ``video_backend``, ``frames_indices``, ``actual_sampling_fps``,
        ``height``, ``width``, ``format``).
    """
    if backend is None:
        backend = FORCE_VIDEO_READER_BACKEND or get_video_reader_backend()

    ele = {"video": video_path, "frame_sampling_mode": "all_frames"}
    try:
        video, metadata = VIDEO_READER_BACKENDS[backend](ele, default_config=None)
    except Exception as e:
        logger.warning(
            f"fetch_all_frames: backend {backend!r} failed, falling back to torchvision. Error: {e}"
        )
        video, metadata = VIDEO_READER_BACKENDS["torchvision"](ele, default_config=None)

    # Normalise to THWC
    if metadata["format"] == "TCHW":
        video = video.permute(0, 2, 3, 1).contiguous()
        metadata = {**metadata, "format": "THWC"}

    if video.dtype != torch.uint8:
        video = video.to(dtype=torch.uint8)

    return video, metadata


def extract_vision_info(
    conversations: Union[List[Dict[str, Any]], List[List[Dict[str, Any]]]],
) -> List[Dict[str, Any]]:
    all_vision_infos = []
    if isinstance(conversations[0], dict):
        conversations = [conversations]
    for conversation in conversations:
        vision_infos = []
        for message in conversation:
            if isinstance(message["content"], (list, tuple)):
                for ele in message["content"]:
                    if (
                        "image" in ele
                        or "image_url" in ele
                        or "video" in ele
                        or ele.get("type", "text") in ("image", "image_url", "video")
                    ):
                        vision_infos.append(ele)
        all_vision_infos.append(vision_infos)
    return all_vision_infos


def process_vision_info(
    conversations: Union[List[Dict[str, Any]], List[List[Dict[str, Any]]]],
    video_sampling_configs: Union[Optional[VideoSamplingConfig], List[Optional[VideoSamplingConfig]]] = None,
    return_flattened: bool = True,
) -> Tuple[List[List[Image.Image]], List[List[Tuple[torch.Tensor, Dict[str, Any]]]]]:
    """Process vision information (images and videos) from conversation messages.

    This function extracts and processes all images and videos from a batch of conversations,
    applying appropriate resizing and frame sampling based on the provided configurations.

    Args:
        conversations: Either a single conversation (list of message dicts) or a batch of
            conversations (list of lists of message dicts). Each message should have a "content"
            field that can contain vision elements (images/videos) as dicts with keys:
            - "image" or "image_url": Path/URL to image or PIL.Image object
            - "video": Path/URL to video or torch.Tensor/np.ndarray
            - "video_metadata": Required when passing video tensor directly (see fetch_video)

        video_sampling_configs: Either a single VideoSamplingConfig to apply to all conversations,
            a list of VideoSamplingConfig objects (one per conversation), or None.
            If None, default configurations are used for all conversations. Controls:
            - Frame sampling strategy (uniform, fps-based, or specified frames)
            - Image/video resizing parameters (min_pixels, max_pixels, patch_factor)
        
        return_flattened: If True, returns flattened lists of images and videos across all conversations.
            If False, returns nested lists where each sublist corresponds to a conversation.

    Returns:
        tuple containing:
            - all_image_inputs (list[list[Image.Image]]): For each conversation, a list of
              processed PIL Images, resized according to the video_sampling_config.
            - all_video_inputs (list[list[tuple[torch.Tensor, dict]]]): For each conversation,
              a list of (video_tensor, metadata) tuples where:
                - video_tensor: Sampled and resized frames (torch.uint8, CPU)
                - metadata: Dict with keys: video_num_frames, video_fps, duration,
                  video_backend, frames_indices, actual_sampling_fps, height, width, format
            - conversations: The original conversations (potentially modified to handle videos that do
                not meet the min_frames requirement in the VideoSamplingConfig

    Raises:
        AssertionError: If length of video_sampling_configs list doesn't match number of conversations
        ValueError: If content elements don't contain image, image_url, or video keys

    Example:
        >>> # Single conversation with single config
        >>> conversation = [
        ...     {"role": "user", "content": [
        ...         {"type": "image", "image": "path/to/image.jpg"},
        ...         {"type": "video", "video": "path/to/video.mp4"}
        ...     ]}
        ... ]
        >>> config = VideoSamplingConfig(num_frames=8)
        >>> conversations, images, videos = process_vision_info(conversation, config)
        >>> # images[0] contains processed PIL Images for the conversation
        >>> # videos[0] contains (tensor, metadata) tuples for the conversation
    """

    # Normalize conversations to list of conversations
    if isinstance(conversations, list) and len(conversations) > 0 and isinstance(conversations[0], dict):
        conversations = [conversations]

    # Normalize video_sampling_configs to list
    if video_sampling_configs is None:
        video_sampling_configs = [None] * len(conversations)
    elif isinstance(video_sampling_configs, VideoSamplingConfig):
        video_sampling_configs = [video_sampling_configs] * len(conversations)

    # Validate lengths match
    assert len(conversations) == len(video_sampling_configs), \
        f"Length of video_sampling_configs ({len(video_sampling_configs)}) must match number of conversations ({len(conversations)})"

    # Fill in defaults for None configs
    for i in range(len(video_sampling_configs)):
        if video_sampling_configs[i] is None:
            video_sampling_configs[i] = VideoSamplingConfig()

    all_vision_infos = extract_vision_info(conversations)
    all_image_inputs = []
    all_video_inputs = []
    for i, vision_infos in enumerate(all_vision_infos):
        image_inputs = []
        video_inputs = []
        for vision_info in vision_infos:
            if "image" in vision_info or "image_url" in vision_info:
                # Break out video sampling configs
                patch_factor = video_sampling_configs[i].patch_factor
                min_pixels = video_sampling_configs[i].min_pixels
                max_pixels = video_sampling_configs[i].max_pixels
                image_inputs.append(
                    fetch_image(
                        vision_info,
                        patch_factor=patch_factor,
                        min_pixels=min_pixels,
                        max_pixels=max_pixels,
                        resize_height=video_sampling_configs[i].resize_height,
                        resize_width=video_sampling_configs[i].resize_width,
                    )
                )
            elif "video" in vision_info:
                video, video_metadata = fetch_video(
                    vision_info,
                    video_sampling_config=video_sampling_configs[i]
                )

                # Handle short videos based on configuration
                config = video_sampling_configs[i]
                num_frames = video.shape[0]  # Get number of frames from video tensor

                if num_frames < config.min_frames and config.handle_short_video_method != "none":
                    if config.handle_short_video_method == "repeat":
                        # Repeat the last frame until min_frames is met
                        frames_to_add = config.min_frames - num_frames
                        last_frame = video[-1:].repeat(frames_to_add, 1, 1, 1)  # Repeat along time dimension
                        video = torch.cat([video, last_frame], dim=0)

                        # Update metadata to reflect the new number of frames
                        video_metadata = video_metadata.copy()
                        original_indices = video_metadata["frames_indices"]
                        if isinstance(original_indices, list):
                            original_indices = np.array(original_indices)
                        # Append the last index repeatedly
                        new_indices = np.concatenate([
                            original_indices,
                            np.repeat(original_indices[-1], frames_to_add)
                        ])
                        video_metadata["frames_indices"] = new_indices.tolist()

                        video_inputs.append((video, video_metadata))

                    elif config.handle_short_video_method == "to_image":
                        # Convert all video frames to images: create multi-image conversation
                        video_format = video_metadata["format"]
                        frame_images = []

                        # Convert each frame to a PIL Image
                        for frame_idx in range(num_frames):
                            frame = video[frame_idx]  # Shape: (H, W, C) or (C, H, W)

                            if video_format == "THWC":
                                # (H, W, C) format
                                frame_np = frame.cpu().numpy()
                            elif video_format == "TCHW":
                                # (C, H, W) format - permute to (H, W, C)
                                frame_np = frame.permute(1, 2, 0).cpu().numpy()
                            else:
                                raise ValueError(f"Invalid format '{video_format}'. Must be 'THWC' or 'TCHW'")

                            image = Image.fromarray(frame_np)
                            frame_images.append(image)
                            image_inputs.append(image)

                        # Update the conversation to replace video with multiple images
                        # Find the corresponding message and content element
                        for message in conversations[i]:
                            if isinstance(message["content"], (list, tuple)):
                                content_list = list(message["content"])  # Convert to list to allow modification

                                # Find the index of the vision_info element (safer than modifying during iteration)
                                idx = 0
                                found = False
                                while idx < len(content_list):
                                    if content_list[idx] is vision_info:
                                        found = True
                                        break
                                    idx += 1

                                if found:
                                    # Remove the video element
                                    content_list.pop(idx)

                                    # Insert multiple image elements (one per frame)
                                    for frame_idx, frame_image in enumerate(frame_images):
                                        image_element = {
                                            "type": "image",
                                            "image": frame_image
                                        }
                                        content_list.insert(idx + frame_idx, image_element)

                                    # Update the message content
                                    message["content"] = content_list
                                    break
                    else:
                        raise ValueError(
                            f"Invalid handle_short_video_method: '{config.handle_short_video_method}'. "
                            "Must be one of: 'repeat', 'to_image', 'none'"
                        )
                else:
                    # No special handling needed
                    video_inputs.append((video, video_metadata))
            else:
                raise ValueError("image, image_url or video should be in content")

        if return_flattened:
            all_image_inputs.extend(image_inputs)
            all_video_inputs.extend(video_inputs)
        else:
            all_image_inputs.append(image_inputs)
            all_video_inputs.append(video_inputs)

    return conversations, all_image_inputs, all_video_inputs


class FrameStore:
    """Single shared mutable instance per pipeline run.

    Usage::

        fs = FrameStore()
        fs.load("video1.mp4")          # called before each video
        tool.run(fs)                   # tools read fs.frames / fs.metadata
        fs.load("video2.mp4")          # re-use the same instance
    """

    def __init__(self) -> None:
        self._frames: Optional[torch.Tensor] = None   # (T, H, W, C) uint8
        self._metadata: Optional[Dict[str, Any]] = None
        self._video_path: Optional[str] = None

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load(self, video_path: str) -> None:
        """Load all frames from *video_path* into memory.

        Replaces any previously loaded video — no re-instantiation needed.
        The backend is auto-detected (torchcodec → decord → pyav →
        torchvision); override with the ``FORCE_VIDEO_READER_BACKEND``
        environment variable.
        """
        frames, metadata = fetch_all_frames(video_path)
        self._frames = frames
        self._metadata = metadata
        self._video_path = video_path

    # ------------------------------------------------------------------
    # Frame access
    # ------------------------------------------------------------------

    @property
    def frames(self) -> torch.Tensor:
        """All frames as ``(T, H, W, C)`` uint8 CPU tensor."""
        if self._frames is None:
            raise RuntimeError("No video loaded — call load() first.")
        return self._frames

    @property
    def metadata(self) -> Dict[str, Any]:
        """Metadata dict produced by the active backend.

        Guaranteed keys: ``video_num_frames``, ``video_fps``, ``duration``,
        ``video_backend``, ``frames_indices``, ``actual_sampling_fps``,
        ``height``, ``width``, ``format`` (always ``"THWC"`` after load).
        """
        if self._metadata is None:
            raise RuntimeError("No video loaded — call load() first.")
        return self._metadata

    def sample(self, config: VideoSamplingConfig) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Return a sampled and optionally resized view of the loaded frames.

        Applies *config* to the already-decoded in-memory frames — no disk
        I/O.  The same ``VideoSamplingConfig`` modes are supported:
        ``"uniform_last_frame"``, ``"fps"``, ``"specified_frame"``.

        Resize behaviour mirrors ``fetch_video()``:

        - If ``config.resize_height`` / ``resize_width`` are set, frames are
          resized to exactly those dimensions.
        - Otherwise ``smart_resize`` is applied using ``config.patch_factor``,
          ``min_pixels``, and ``max_pixels`` to pick the nearest valid size
          that preserves aspect ratio.

        Returns:
            frames: ``(T', H', W', C)`` uint8 CPU tensor of sampled frames.
            metadata: copy of the store's metadata with ``frames_indices``,
                ``actual_sampling_fps``, ``height``, and ``width`` updated
                to reflect the sampling and resize.
        """
        if self._frames is None:
            raise RuntimeError("No video loaded — call load() first.")
        m = self._metadata
        idx, actual_sampling_fps = smart_nframes(
            total_frames=self._frames.shape[0],
            video_fps=m["video_fps"],
            frame_sampling_mode=config.frame_sampling_mode,
            num_frames=config.num_frames,
            sampling_fps=config.sampling_fps,
            temporal_patch_size=config.temporal_patch_size,
            frame_time=config.frame_time,
            frame_index=config.frame_index,
            frame_fraction=config.frame_fraction,
        )
        sampled = self._frames[idx]

        # Resize
        nsampled = sampled.shape[0]
        h, w = sampled.shape[1], sampled.shape[2]
        if config.resize_height is not None:
            rh, rw = config.resize_height, config.resize_width
        else:
            rh, rw = smart_resize(
                h, w,
                factor=config.patch_factor,
                min_pixels=config.min_pixels // nsampled,
                max_pixels=config.max_pixels // nsampled,
            )
        if (rh, rw) != (h, w):
            sampled = sampled.permute(0, 3, 1, 2)  # THWC -> TCHW
            sampled = _resize_video(sampled, rh, rw)
            sampled = sampled.permute(0, 2, 3, 1)  # TCHW -> THWC

        metadata = {
            **m,
            "frames_indices": idx.numpy(),
            "actual_sampling_fps": actual_sampling_fps,
            "height": rh,
            "width": rw,
        }
        return sampled, metadata

    # ------------------------------------------------------------------
    # Summary (used by VideoInfoDummy and other lightweight tools)
    # ------------------------------------------------------------------

    def summary(self) -> Dict[str, Any]:
        """High-level video stats.

        Returns:
            num_frames: number of frames loaded (equals total frames in video)
            fps: original video fps
            width, height: frame dimensions (native resolution)
            duration: video duration in seconds
            video_backend: which backend was used (e.g. "decord")
        """
        m = self.metadata
        return {
            "num_frames": self._frames.shape[0],
            "fps": m["video_fps"],
            "width": m["width"],
            "height": m["height"],
            "duration": m["duration"],
            "video_backend": m["video_backend"],
        }

    # ------------------------------------------------------------------
    # Misc
    # ------------------------------------------------------------------

    @property
    def video_path(self) -> Optional[str]:
        return self._video_path

    def __repr__(self) -> str:
        if self._frames is None:
            return "FrameStore(empty)"
        m = self._metadata
        return (
            f"FrameStore(video={self._video_path!r}, "
            f"frames={self._frames.shape[0]}, "
            f"{m['width']}x{m['height']}, "
            f"backend={m['video_backend']!r})"
        )
