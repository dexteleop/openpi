"""Export a raw Joint SDK capture as a LeRobot v2.1 episode."""

import argparse
from bisect import bisect_right
from collections import defaultdict
from contextlib import ExitStack
from fractions import Fraction
from itertools import islice
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .rollout_schema import CODECS, COLOR_TAGS, COLUMNS, CROPS, DATA_PATH, VIDEO_PATH
from .rollout_schema import _dataset_info, _dataset_lock, _directory_lock, _dump, _finite, _jsonlines
from .rollout_schema import _publish_pending, _update_poses, _write_json, pack_action, pack_state
from .rollout_spool import _merge_native, _parameter_sets, _preroll_data
from .sdk_video_interface import create_decoder


def _stage_recovered_jsonl(path, raw_dest, count):
    # A committed raw episode must also be readable by a later, strict external import.
    with path.open("rb") as source:
        source.seek(-1, os.SEEK_END)
        if source.read(1) != b"\n":
            source.seek(0)
            with (raw_dest / path.name).open("wb") as dest:
                dest.writelines(islice(source, count))


def _native_rows(path):
    # Only the EE poses between control ticks are needed for the freshness fallback.
    columns = ["seq", "arm.list.element.ee", "fresh_mask", "session_epoch"]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=512, columns=columns):
        yield from batch.to_pylist()


def _step_rows(raw, native_path, info, task_index, meta):
    if drops := meta.get("step_queue_drops", 0):
        raise ValueError(f"Dropped {drops} control steps in {raw}")
    native = _native_rows(native_path)
    sample = next(native, None)
    poses = np.zeros((2, 7))
    rows, alignment = [], []
    steps = _jsonlines(raw / "steps_raw.jsonl", allow_truncated_tail=meta.get("status") == "recording")
    for i, record in enumerate(steps):
        step = record.get("step")
        if type(step) is not int or step != i:
            raise ValueError(f"Noncontiguous control steps in {raw}: expected step {i}, found {step}")
        state, video = record["state"], record["video"] or {}
        while (
            sample is not None and sample["session_epoch"] == state["session_epoch"] and sample["seq"] <= state["seq"]
        ):
            _update_poses(sample, poses)
            sample = next(native, None)
        rows.append(
            {
                "observation.state": pack_state(state, poses),
                "action": pack_action(record["action"], record["grip_trigger"]),
                "timestamp": i / info["fps"],
                "frame_index": i,
                "episode_index": info["total_episodes"],
                "index": info["total_frames"] + i,
                "task_index": task_index,
                "observation.state_seq": state["seq"],
                "observation.state_sample_time_us": state["sample_time_us"],
                "observation.state_recv_mono_s": state["recv_mono_s"],
                "observation.fresh_mask": state["fresh_mask"],
                "observation.tracking_error": [_finite(a.get("tracking_error")) for a in state["arm"]],
                "action.gripper_trigger": record["grip_trigger"],
                "action.submit_mono_s": record["submit_mono_s"],
                "action.obs_mono_s": record["obs_mono_s"],
            }
        )
        alignment.append((video, record["submit_mono_s"]))
    if "accepted_steps" in meta and len(rows) != meta["accepted_steps"]:
        raise ValueError(
            f"Recorded {len(rows)} control steps in {raw}, expected {meta['accepted_steps']} accepted steps"
        )
    if not rows:
        raise ValueError("Cannot finalize an empty episode")
    return rows, alignment


def _write_data(path, rows, selected_packets):
    for row, packet in zip(rows, selected_packets, strict=True):
        row["observation.video_seq"] = packet["seq"]
        row["observation.video_timestamp_us"] = packet["timestamp_us"]
        row["observation.video_recv_mono_s"] = packet["recv_mono_s"]
    columns, stats = {}, {}
    for key, (dtype, size) in COLUMNS.items():
        values = np.asarray([row[key] for row in rows], dtype=dtype)
        columns[key] = pa.array(values) if size == 1 else pa.FixedSizeListArray.from_arrays(values.ravel(), size)
        stats[key] = {
            name: np.atleast_1d(reduce(values, axis=0))
            for name, reduce in (("min", np.min), ("max", np.max), ("mean", np.mean), ("std", np.std))
        }
        stats[key]["count"] = [len(values)]
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(columns), path)
    return stats


def _plane(plane):
    return np.frombuffer(plane, dtype=np.uint8).reshape(-1, plane.line_size)


def _crop_yuv(frame, rect):
    x, y, right, bottom = rect
    out = av.VideoFrame(right - x, bottom - y, "yuv420p")
    out.colorspace, out.color_range = frame.colorspace, frame.color_range
    out.opaque = frame.opaque
    for name in COLOR_TAGS:
        if hasattr(frame, name):
            setattr(out, name, getattr(frame, name))
    _plane(out.planes[0])[: bottom - y, : right - x] = _plane(frame.planes[0])[y:bottom, x:right]
    for channel in (1, 2):
        if frame.format.name == "nv12":
            src = _plane(frame.planes[1])[y // 2 : bottom // 2, x + channel - 1 : right : 2]
        else:
            src = _plane(frame.planes[channel])[y // 2 : bottom // 2, x // 2 : right // 2]
        _plane(out.planes[channel])[: src.shape[0], : src.shape[1]] = src
    return out


def _packet_id(p):
    return p.get("session_epoch"), p.get("stream_generation"), p.get("seq")


def _offline_decoder(name):
    if name != "hevc":
        return create_decoder(name)
    codec = av.CodecContext.create(name, "r")
    codec.thread_type = "AUTO"
    codec.thread_count = 0
    codec.open()
    return codec


def _decode(raw, packets, stats, video_decoder="auto"):
    """Yield the input watermark and each decoded frame's original packet index."""
    backend = "hevc_cuvid" if video_decoder == "auto" else video_decoder
    try:
        decoder = _offline_decoder(backend)
    except (av.FFmpegError, OSError, ValueError) as exc:
        if video_decoder != "auto":
            raise
        stats["decoder_fallback"] = str(exc)
        backend = "hevc"
        decoder = _offline_decoder(backend)
    stats["decoder"] = backend
    pending = {}
    parameter_sets = {}
    waiting = True

    def decode(unit):
        for frame in decoder.decode(unit):
            pts = frame.pts
            if pts is not None and frame.time_base is not None:
                pts = pts * frame.time_base * 1_000_000
            if frame.is_corrupt or (frame.width, frame.height) != (1280, 2720):
                raise ValueError(f"Invalid composite frame at PTS {pts} in {raw}")
            if pts not in pending:
                raise ValueError(f"Decoded HEVC frame with unmatched PTS {pts} in {raw}")
            # PyAV 14 exposes primaries and transfer characteristics only on the decoder.
            frame.opaque = {name: getattr(decoder, name) for name in COLOR_TAGS if not hasattr(frame, name)}
            yield pending.pop(pts), frame

    with (raw / "composite.h265").open("rb", buffering=1 << 20) as source:
        for i, meta in enumerate(packets):
            size = meta["byte_size"]
            if source.tell() != meta["byte_offset"] or len(data := source.read(size)) != size:
                raise ValueError("Composite and packet index disagree")
            parameter_sets.update(_parameter_sets(data))
            if i:
                prev = packets[i - 1]
                if _packet_id(meta) != (*_packet_id(prev)[:2], prev["seq"] + 1):
                    for idx, frame in decode(None):
                        yield i, idx, frame
                    decoder = _offline_decoder(backend)
                    pending.clear()
                    waiting = True
            if meta["key_frame"]:
                if waiting:
                    data = _preroll_data(data, parameter_sets)
                waiting = False
            if not waiting:
                packet = av.Packet(data)
                # A packet index stays unique when delayed frames share a robot timestamp.
                packet.pts = i if backend == "hevc" else meta["timestamp_us"]
                packet.time_base = Fraction(1, 1_000_000)
                pending[packet.pts] = i
                for idx, frame in decode(packet):
                    yield i, idx, frame
            yield i, None, None
        for idx, frame in decode(None):
            yield len(packets), idx, frame


def _ordered_frames(raw, packets, stats, video_decoder):
    # HEVC outputs display order. Restore receive order using packet PTS, including B frames.
    order = sorted(range(len(packets)), key=lambda i: packets[i]["recv_mono_s"])
    frames = {}
    cursor = 0
    for watermark, index, frame in _decode(raw, packets, stats, video_decoder):
        if index is not None:
            frames[index] = frame
        # As in the live decoder, retire missing AUs beyond its 64-packet reorder window.
        while cursor < len(order) and (order[cursor] in frames or order[cursor] + 64 < watermark):
            yield cursor, frames.pop(order[cursor], None)
            cursor += 1
    for rank in range(cursor, len(order)):
        yield rank, frames.pop(order[rank], None)


def _aligned(raw, packets, alignment, stats, video_decoder):
    stats["video_packets"] = len(packets)
    timeline = sorted(packets, key=lambda p: p["recv_mono_s"])
    by_id = {_packet_id(p): rank for rank, p in enumerate(timeline)}
    times = [p["recv_mono_s"] for p in timeline]
    exact_at, fallback_at = defaultdict(list), defaultdict(list)
    ready = []
    for step, (video, submit) in enumerate(alignment):
        exact = by_id.get(_packet_id(video), -1)
        prior = bisect_right(times, submit) - 1
        exact_at[exact].append(step)
        fallback_at[prior].append(step)
        ready.append(max(exact, prior))
    exact_frames, prior_frames = {}, {}
    step = 0
    first = prev = None
    for rank, frame in _ordered_frames(raw, packets, stats, video_decoder):
        if frame is not None:
            prev = (frame, timeline[rank])
            if first is None:
                first = prev
            for idx in exact_at.pop(rank, ()):
                exact_frames[idx] = prev
        if prev is not None:
            for idx in fallback_at.pop(rank, ()):
                prior_frames[idx] = prev
        while first is not None and step < len(ready) and ready[step] <= rank:
            exact = exact_frames.pop(step, None)
            prior = prior_frames.pop(step, None)
            if exact is not None:
                stats["exact"] += 1
                yield exact
            elif prior is not None:
                stats["prior"] += 1
                yield prior
            else:
                stats["nearest"] += 1
                yield first
            step += 1
    if step != len(alignment):
        raise ValueError(f"No decodable composite for {len(alignment) - step} steps in {raw}")


class _VideoStats:
    def __init__(self):
        self.hist = np.zeros((3, 256), dtype=np.int64)
        self.count = 0

    def add(self, frame):
        stride = max(1, max(frame.width, frame.height) // 150)
        if frame.format.name != "rgb24" and frame.color_range:
            rgb = frame.reformat(format="rgb24", src_color_range=frame.color_range).to_ndarray()
        else:
            rgb = frame.to_ndarray(format="rgb24")
        pixels = rgb[::stride, ::stride]
        for c in range(3):
            self.hist[c] += np.bincount(pixels[:, :, c].ravel(), minlength=256)
        self.count += 1

    def result(self):
        values = np.arange(256) / 255.0
        p = self.hist / self.hist.sum(axis=1, keepdims=True)
        mean = p @ values
        stats = {
            "min": values[np.argmax(self.hist != 0, axis=1)],
            "max": values[255 - np.argmax(self.hist[:, ::-1] != 0, axis=1)],
            "mean": mean,
            "std": np.sqrt((p * (values - mean[:, None]) ** 2).sum(axis=1)),
        }
        return {**{k: v.reshape(3, 1, 1) for k, v in stats.items()}, "count": [self.count]}


class _Encoder:
    def __init__(self, files, path, fps, frame, codec):
        self.time_base = Fraction(1, fps)
        self.reason = None
        path.parent.mkdir(parents=True, exist_ok=True)
        if codec == "auto" and "h264_nvenc" not in av.codecs_available:
            self.reason = "FFmpeg was built without h264_nvenc"
            codec = "libx264"
        for self.codec in ("h264_nvenc", "libx264") if codec == "auto" else (codec,):
            self.container = files.enter_context(av.open(str(path), "w", options={"video_track_timescale": str(fps)}))
            try:
                self.stream = self._open(frame, fps)
            except av.FFmpegError as exc:
                if codec != "auto" or self.codec != "h264_nvenc":
                    raise
                self.reason = str(exc)
                self.container.close()
                continue
            self.container.start_encoding()
            break

    def _open(self, frame, fps):
        stream = self.container.add_stream(self.codec, rate=fps)
        stream.width, stream.height = frame.width, frame.height
        stream.pix_fmt = "yuv420p"
        ctx = stream.codec_context
        stream.time_base = ctx.time_base = self.time_base
        ctx.gop_size = 15
        ctx.max_b_frames = 0
        if frame.colorspace != 2:  # AVCOL_SPC_UNSPECIFIED
            ctx.colorspace = frame.colorspace
        if frame.color_range:
            ctx.color_range = frame.color_range
        for name in COLOR_TAGS:
            value = getattr(frame, name, (frame.opaque or {}).get(name, 2))
            if value != 2:  # AVCOL_PRI_UNSPECIFIED / AVCOL_TRC_UNSPECIFIED
                setattr(ctx, name, value)
        if self.codec in ("libx264", "libx265"):
            ctx.options = {"preset": "veryfast", "crf": "18"}
            ctx.thread_count = 0
            if self.codec == "libx265":
                ctx.options["x265-params"] = "log-level=error"
        ctx.open()
        return stream

    def write(self, frame, index):
        if frame is not None:
            frame.pts, frame.time_base = index, self.time_base
        self.container.mux(self.stream.encode(frame))


def _probe_video(path, length, fps):
    with av.open(str(path)) as container:
        s = container.streams.video[0]
        if s.frames != length or s.base_rate != fps:
            raise ValueError(f"Incorrect CFR video at {path}: {s.frames} frames at {s.base_rate} fps")
        return {
            "video.height": s.height,
            "video.width": s.width,
            "video.codec": s.codec.canonical_name,
            "video.pix_fmt": s.pix_fmt,
            "video.is_depth_map": False,
            "video.fps": int(s.base_rate),
            "video.channels": 3,
            "has_audio": bool(container.streams.audio),
        }


def _transcode(raw, packets, alignment, paths, fps, codec, video_decoder):
    length = len(alignment)
    samples = max(min(length, 100), min(int(length**0.75), 10000))
    sampled = set(np.round(np.linspace(0, length - 1, samples)).astype(int))
    accumulators = {k: _VideoStats() for k in paths}
    split = {"exact": 0, "prior": 0, "nearest": 0}
    selected_packets = []
    last_progress = time.monotonic()
    with ExitStack() as files:
        encoders = {}
        last = None
        for i, (frame, packet) in enumerate(_aligned(raw, packets, alignment, split, video_decoder)):
            selected_packets.append(packet)
            if last is not frame:
                last = frame
                yuv = (
                    frame if frame.format.name in ("yuv420p", "yuvj420p", "nv12") else frame.reformat(format="yuv420p")
                )
                crops = {k: _crop_yuv(yuv, rect) for k, rect in CROPS.items()}
            if i == 0:
                encoders = {k: _Encoder(files, p, fps, crops[k], codec) for k, p in paths.items()}
            for k, encoder in encoders.items():
                if i in sampled:
                    accumulators[k].add(crops[k])
                encoder.write(crops[k], i)
            now = time.monotonic()
            if now - last_progress >= 2.0:
                print(f"Finalizing rollout: {i + 1}/{length} frames ({100 * (i + 1) // length}%)", flush=True)
                last_progress = now
        for encoder in encoders.values():
            encoder.write(None, length)
        split["encoders"] = {k: {"codec": enc.codec, "fallback": enc.reason} for k, enc in encoders.items()}
    return selected_packets, split, {k: a.result() for k, a in accumulators.items()}


def _append_metadata(root, staging, name, row=None):
    dest = staging / "meta" / name
    source = root / "meta" / name
    if source.exists():
        shutil.copyfile(source, dest)
    if row is not None:
        with dest.open("a", encoding="utf-8") as out:
            out.write(_dump(row) + "\n")


def _finalize(root, raw, codec, video_decoder="auto"):
    raw = raw.resolve()
    with ExitStack() as locks:
        replayed = locks.enter_context(_dataset_lock(root))
        if replayed is not None and replayed.resolve() == raw:
            return
        locks.enter_context(_directory_lock(raw, shared=True))
        if raw.parent.name == "raw" and raw.parent.parent != root.resolve():
            locks.enter_context(_dataset_lock(raw.parent.parent, shared=True))
        _export_episode(root, raw, codec, video_decoder)


def _export_episode(root, raw, codec, video_decoder, *, keep_raw=None):
    started = time.monotonic()
    meta_path = raw / "rollout_meta.json"
    meta = json.loads(meta_path.read_text())
    if meta["writer_error"]:
        raise ValueError(f"Incomplete raw spool: {meta['writer_error']}")
    recovering = meta.get("status") == "recording"
    fps = meta["fps"]
    info = _dataset_info(root, fps)
    idx = info["total_episodes"]
    canonical = root / "raw" / f"episode_{idx:06d}"
    local_run = raw.parent == canonical.parent.resolve() and raw.name.startswith("run_")
    if keep_raw is None:
        config = meta.get("config", {})
        advanced = config.get("advanced", {})
        keep_raw = not local_run or advanced.get("rollout_keep_raw", config.get("rollout_keep_raw", True))
    importing = not local_run and raw != canonical.resolve()
    if importing:
        if raw.parent == canonical.parent.resolve():
            if "episode_index" in meta and meta["episode_index"] < idx:
                return  # Idempotent offline retry after the commit.
            raise ValueError(f"Expected next raw episode {canonical}")
        if idx and meta.get("run_id"):
            previous = canonical.parent / f"episode_{idx - 1:06d}" / "rollout_meta.json"
            if previous.is_file() and json.loads(previous.read_text()).get("run_id") == meta["run_id"]:
                return
    if (local_run or importing) and canonical.exists():
        raise FileExistsError(f"Unfinished rollout already exists at {canonical}")
    tasks = list(_jsonlines(root / "meta/tasks.jsonl")) if idx else []
    task = next((t["task_index"] for t in tasks if t["task"] == meta["prompt"]), len(tasks))
    chunk = {"episode_chunk": idx // 1000, "episode_index": idx}
    with tempfile.TemporaryDirectory(dir=root, prefix=".rollout-build-") as tmp:
        staging = Path(tmp) / "episode"
        data = staging / DATA_PATH.format(**chunk)
        paths = {k: staging / VIDEO_PATH.format(video_key=k, **chunk) for k in CROPS}
        raw_dest = staging / "raw" / (raw.name if local_run else canonical.name)
        native = raw / "states_native.parquet"
        if recovering and not native.exists():
            native = Path(tmp) / native.name
            _merge_native(sorted(raw.glob("states_native.*.parquet")), native)
        state_rows = pq.ParquetFile(native).metadata.num_rows
        rows, alignment = _step_rows(raw, native, info, task, meta)
        length = len(alignment)
        packets = list(_jsonlines(raw / "video_packets.jsonl", allow_truncated_tail=recovering))
        selected_packets, split_stats, video_stats = _transcode(
            raw, packets, alignment, paths, fps, codec, video_decoder
        )
        stats = _write_data(data, rows, selected_packets)
        for key, path in paths.items():
            probed = _probe_video(path, length, fps)
            if idx and probed != info["features"][key].get("info"):
                raise ValueError(f"Incompatible video info for {key}")
            info["features"][key]["info"] = probed
        new_task = {"task_index": task, "task": meta["prompt"]} if task == len(tasks) else None
        (staging / "meta").mkdir()
        _append_metadata(root, staging, "tasks.jsonl", new_task)
        _append_metadata(
            root, staging, "episodes.jsonl", {"episode_index": idx, "tasks": [meta["prompt"]], "length": length}
        )
        _append_metadata(
            root, staging, "episodes_stats.jsonl", {"episode_index": idx, "stats": {**stats, **video_stats}}
        )
        info.update(
            total_frames=info["total_frames"] + length,
            total_episodes=idx + 1,
            total_tasks=len(tasks) + int(new_task is not None),
            total_videos=(idx + 1) * len(CROPS),
            total_chunks=chunk["episode_chunk"] + 1,
            splits={"train": f"0:{idx + 1}"},
        )
        _write_json(staging / "meta/info.json", info)
        if keep_raw:
            if importing:
                shutil.copytree(raw, raw_dest)
            else:
                raw_dest.mkdir(parents=True)
            if recovering:
                if native.parent != raw:
                    native.replace(raw_dest / native.name)
                _stage_recovered_jsonl(raw / "steps_raw.jsonl", raw_dest, length)
                _stage_recovered_jsonl(raw / "video_packets.jsonl", raw_dest, len(packets))
            status = "recovered" if meta.get("status") in ("recording", "recovered") else "finalized"
            _write_json(
                raw_dest / "rollout_meta.json",
                {**meta, "status": status, "episode_index": idx, "split_stats": split_stats},
            )
        if local_run:
            _write_json(staging / f"{raw.name}.json", idx if keep_raw else None)
        staging.rename(root / ".rollout-commit")
        _publish_pending(root)
    if recovering:
        print(f"Recovered {length} contiguous control steps from the interrupted capture at {raw}")
    codecs = ", ".join(sorted({e["codec"] for e in split_stats["encoders"].values()}))
    print(
        f"Episode {idx} saved to {root} | {length} steps, {length / fps:.2f} s, "
        f"{state_rows} native states, {split_stats['video_packets']} video packets | "
        f"alignment exact={split_stats['exact']} prior={split_stats['prior']} nearest={split_stats['nearest']} | "
        f"encoder={codecs}, finalized in {time.monotonic() - started:.2f} s"
    )
    return canonical


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True).add_parser("finalize")
    sub.add_argument("dataset_dir", type=Path)
    sub.add_argument("raw_episode_dir", type=Path)
    sub.add_argument("--rollout-video-codec", choices=CODECS, default="auto")
    sub.add_argument("--video-decoder", choices=("auto", "hevc_cuvid", "hevc"), default="auto")
    args = parser.parse_args()
    _finalize(args.dataset_dir, args.raw_episode_dir, args.rollout_video_codec, args.video_decoder)


if __name__ == "__main__":
    main()
