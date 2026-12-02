"""Video decoding by presentation timestamp, with a bounded image cache."""

from bisect import bisect_left, bisect_right
from collections import OrderedDict
import math
from pathlib import Path

import av
from PIL import Image


def resize(image, mode="standard", *, min_pixels=100352, max_pixels=602112,
           factor=28, long_edge=1280):
    image = image.convert("RGB")
    if mode == "none":
        return image
    if mode != "standard":
        raise ValueError(f"Unknown resize mode: {mode}")
    from qwen_vl_utils.vision_process import smart_resize
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms.functional import pil_to_tensor, resize as tv_resize, to_pil_image
    height, width = smart_resize(image.height, image.width, factor=factor,
                                 min_pixels=min_pixels, max_pixels=max_pixels)
    result = to_pil_image(tv_resize(pil_to_tensor(image), [height, width],
                                   interpolation=InterpolationMode.BICUBIC, antialias=True))
    result.thumbnail((long_edge, long_edge), Image.Resampling.LANCZOS)
    return result


def cap_long_edge(image, long_edge=1280):
    image = image.convert("RGB")
    if max(image.size) > long_edge:
        image = image.copy()
        image.thumbnail((long_edge, long_edge), Image.Resampling.LANCZOS)
    return image


def _open_container(path: str):
    try:
        return av.open(path, metadata_errors="ignore")
    except TypeError:
        return av.open(path)


class Video:
    def __init__(self, path, cache_size=64):
        self.path = str(Path(path).resolve())
        self.cache_size = cache_size
        self.cache = OrderedDict()
        with _open_container(self.path) as container:
            stream = container.streams.video[0]
            self.fps = float(stream.average_rate)
            self.time_base = stream.time_base
            self.origin = stream.start_time or 0
            # Packet PTS is sufficient for the H.264/MP4 benchmark videos.
            if stream.codec_context.name == "h264" and "mp4" in container.format.name:
                points = {p.pts for p in container.demux(stream) if p.pts is not None and p.pts >= 0}
            else:
                points = {f.pts for f in container.decode(stream) if f.pts is not None and f.pts >= 0}
        self.points = sorted(points)
        self.timestamps = [float((p - self.origin) * self.time_base) for p in self.points]
        self.frame_count = len(self.points)
        if not self.points:
            raise ValueError(f"No decodable video frames: {self.path}")
        self.duration = self.timestamps[-1] + 1 / self.fps

    def sample_indices(self, indices):
        indices = [int(i) for i in indices]
        if any(i < 0 or i >= self.frame_count for i in indices):
            raise IndexError(f"Frame index outside video: {self.path}")
        selected = [self.points[i] for i in indices]
        pending = set(selected).difference(self.cache)
        decoded = {}
        if pending:
            with av.open(self.path) as container:
                stream = container.streams.video[0]
                stream.codec_context.thread_count = 1
                container.seek(min(pending), stream=stream, backward=True)
                for frame in container.decode(stream):
                    if frame.pts in pending:
                        decoded[frame.pts] = frame.to_image().convert("RGB")
                        pending.remove(frame.pts)
                    if not pending:
                        break
            if pending:
                raise ValueError(f"Could not decode source PTS {sorted(pending)[:5]}: {self.path}")
        images = {**self.cache, **decoded}
        result = [{"image": images[p], "time": self.timestamps[i], "pts": p,
                   "path": self.path, "index": i} for i, p in zip(indices, selected)]
        for p in selected:
            self.cache[p] = images[p]
            self.cache.move_to_end(p)
        while len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return result

    def sample(self, start=0, end=None, fps=1, max_frames=64, min_frames=1):
        """Sample frames up to ``end`` at ``fps`` using endpoint-inclusive linspace."""
        if fps <= 0 or max_frames < 1 or min_frames < 1:
            raise ValueError("Sampling rates and frame limits must be positive")
        end = self.timestamps[-1] if end is None else end
        if not math.isfinite(start) or not math.isfinite(end) or start > end:
            raise ValueError("Invalid observation window")
        start_pts = self.origin + math.floor(max(0, start) / self.time_base)
        left = bisect_left(self.points, start_pts)
        if left and (left == self.frame_count or self.points[left] != start_pts):
            left -= 1
        right = bisect_right(self.timestamps, end)
        count = right - left
        if count <= 0:
            raise ValueError(f"No frames at or before {end}s in {self.path}")
        from qwen_vl_utils.vision_process import smart_nframes
        n = count if count < 2 else smart_nframes(
            {"fps": fps, "min_frames": max(4, min_frames)}, total_frames=count, video_fps=self.fps)
        import torch
        indices = [left + i for i in torch.linspace(0, count - 1, n).round().long().tolist()][-max_frames:]
        return self.sample_indices(indices)

    def close(self):
        self.cache.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
