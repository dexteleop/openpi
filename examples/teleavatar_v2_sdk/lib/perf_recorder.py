"""Lightweight performance recorder and offline analyzer for TeleAvatar V2 Joint SDK.

Recording adds near-zero overhead on the 45 Hz control loop and RTC worker:
events are pushed to an in-memory SimpleQueue and written asynchronously to a
JSONL file by a dedicated background thread, alongside a 1 Hz snapshot of SDK
link and video-decoder diagnostics.

Usage:
  # 1) Record during any main.py run (dry-run or live, open-loop or RTC):
  python main.py ... --advanced.perf-trace /tmp/ta2_perf.jsonl

  # 2) Analyze a recorded trace (terminal summary + optional CSV & PNG chart):
  python perf_recorder.py analyze /tmp/ta2_perf.jsonl \
      --csv-dir /tmp/ta2_perf_csv --plot /tmp/ta2_perf.png
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import dataclasses
import datetime
import json
import os
from pathlib import Path
import platform
import queue
import sys
import threading
import time
from typing import Any

import numpy as np


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.floating | np.integer):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    if dataclasses.is_dataclass(obj):
        return dataclasses.asdict(obj)
    return str(obj)


class PerfRecorder:
    """Thread-safe, non-blocking JSONL performance trace recorder."""

    def __init__(self, path: str | Path, *, metadata: dict[str, Any] | None = None, sample_period_s: float = 1.0):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.t0 = time.monotonic()
        self.wall_start = datetime.datetime.now().astimezone().isoformat(timespec="milliseconds")
        self._sample_period_s = max(0.2, float(sample_period_s))
        self._queue: queue.SimpleQueue[dict[str, Any] | None] = queue.SimpleQueue()
        self._stop = threading.Event()
        self._closed = False
        self._close_lock = threading.Lock()
        self._live_playback = False
        self._sampler_thread: threading.Thread | None = None
        self._writer_error: str | None = None
        self._writer_thread = threading.Thread(target=self._writer_loop, name="perf-trace-writer", daemon=True)
        self._writer_thread.start()

        meta = {
            "event": "meta",
            "t_s": 0.0,
            "wall_start": self.wall_start,
            "pid": os.getpid(),
            "hostname": platform.node(),
            "python": platform.python_version(),
            **(metadata or {}),
        }
        self._emit(meta)

    def _emit(self, record: dict[str, Any]) -> None:
        if not self._closed:
            self._queue.put(record)

    def _rel_t(self, now: float | None = None) -> float:
        return round((time.monotonic() if now is None else now) - self.t0, 6)

    def set_live_playback(self, *, active: bool = True) -> None:
        self._live_playback = bool(active)

    def start_periodic_sampler(self, interface: Any) -> None:
        """Start a 1 Hz background sampler for SDK link stats and video diagnostics."""
        if self._sampler_thread is not None:
            return

        def _loop() -> None:
            while not self._stop.wait(self._sample_period_s):
                snap: dict[str, Any] = {"event": "periodic", "t_s": self._rel_t(), "live": self._live_playback}
                try:
                    snap["link"] = interface.robot.link_stats()
                except Exception as exc:
                    snap["link_error"] = str(exc)
                try:
                    if not getattr(interface, "joint_only", False):
                        diag = interface.video.diagnostics()
                        snap["video"] = {
                            "decoder": diag.get("decoder"),
                            "decode_fps": round(float(diag.get("decode_fps", 0.0)), 2),
                            "rgb_conversions": diag.get("rgb_conversions", 0),
                            "last_rgb_ms": round(float(diag.get("last_rgb_ms", 0.0)), 3),
                            "latency_samples": diag.get("latency_samples", 0),
                            "recv_to_decode_ms_p50_p95_p99_max": [
                                round(float(x), 3) for x in diag.get("recv_to_decode_ms_p50_p95_p99_max", [])
                            ],
                            "queue": diag.get("queue"),
                        }
                except Exception as exc:
                    snap["video_error"] = str(exc)
                self._emit(snap)

        self._sampler_thread = threading.Thread(target=_loop, name="perf-periodic-sampler", daemon=True)
        self._sampler_thread.start()

    def record_obs(self, metrics: dict[str, Any]) -> None:
        self._emit({"event": "obs", "t_s": self._rel_t(), "live": self._live_playback, **metrics})

    def record_policy_infer(self, observation, result, rows, rtt_ms, validate_ms):
        request_fields = ("prev_chunk_id", "prefix_start", "inference_delay", "execution_horizon")
        response_fields = ("chunk_id", "action_horizon", "prefix_shortfall")
        self.record_infer(
            client_rtt_ms=rtt_ms,
            validate_ms=validate_ms,
            server_timing=result.get("server_timing"),
            policy_timing=result.get("policy_timing"),
            request_meta={f"rtc_{k}": observation[f"rtc/{k}"] for k in request_fields if f"rtc/{k}" in observation},
            response_meta={"action_rows": rows, **{
                f"rtc_{k}": result[f"rtc/{k}"] for k in response_fields if f"rtc/{k}" in result
            }},
        )

    def finish_playback(self, interface, steps, elapsed_s, plot_path):
        """Snapshot live diagnostics and return a report writer for use after disconnect."""
        summary = {"steps": steps, "elapsed_s": round(elapsed_s, 4), "first_action": interface.first_action}
        with contextlib.suppress(Exception):
            summary["link_stats"] = interface.robot.link_stats()
        if not interface.joint_only:
            with contextlib.suppress(Exception):
                summary["video_diagnostics"] = interface.video.diagnostics()

        def finalize(stop_reports):
            self.record_summary({**summary, "stop_report": stop_reports})
            writer_error = self.close()
            if writer_error:
                print(f"PerfRecorder writer warning: {writer_error}")
                return
            try:
                trace = load_trace(self.path)
                report = compute_report(trace)
                print(format_report(report))
                print(f"Perf trace saved to: {self.path}")
                if plot_path:
                    print(f"Perf plot saved to: {plot_trace(trace, report, plot_path)}")
            except Exception as exc:
                print(f"PerfRecorder summary error: {exc}")

        return finalize

    def record_infer(
        self,
        *,
        client_rtt_ms: float,
        validate_ms: float,
        server_timing: dict[str, Any] | None = None,
        policy_timing: dict[str, Any] | None = None,
        request_meta: dict[str, Any] | None = None,
        response_meta: dict[str, Any] | None = None,
    ) -> None:
        rec: dict[str, Any] = {
            "event": "infer",
            "t_s": self._rel_t(),
            "live": self._live_playback,
            "client_rtt_ms": round(client_rtt_ms, 3),
            "validate_ms": round(validate_ms, 3),
        }
        server_infer_ms = None
        if isinstance(server_timing, dict):
            if "infer_ms" in server_timing:
                server_infer_ms = float(server_timing["infer_ms"])
                rec["server_infer_ms"] = round(server_infer_ms, 3)
            if "prev_total_ms" in server_timing:
                rec["server_prev_total_ms"] = round(float(server_timing["prev_total_ms"]), 3)
        if isinstance(policy_timing, dict) and "infer_ms" in policy_timing:
            rec["policy_infer_ms"] = round(float(policy_timing["infer_ms"]), 3)
            if server_infer_ms is None:
                server_infer_ms = float(policy_timing["infer_ms"])
        if server_infer_ms is not None:
            rec["net_serdes_ms"] = round(max(0.0, client_rtt_ms - server_infer_ms), 3)
        if request_meta:
            rec.update(request_meta)
        if response_meta:
            rec.update(response_meta)
        self._emit(rec)

    def record_step(
        self,
        *,
        step: int,
        period_ms: float | None,
        jitter_ms: float | None,
        broker_ms: float,
        preflight_ms: float,
        submit_ms: float,
        control_ms: float,
        obs_to_submit_ms: float,
        mode: str,
    ) -> None:
        self._emit(
            {
                "event": "step",
                "t_s": self._rel_t(),
                "live": True,
                "step": step,
                "mode": mode,
                "period_ms": None if period_ms is None else round(period_ms, 3),
                "jitter_ms": None if jitter_ms is None else round(jitter_ms, 3),
                "broker_ms": round(broker_ms, 3),
                "preflight_ms": round(preflight_ms, 3),
                "submit_ms": round(submit_ms, 3),
                "control_ms": round(control_ms, 3),
                "obs_to_submit_ms": round(obs_to_submit_ms, 3),
            }
        )

    def record_summary(self, summary: dict[str, Any]) -> None:
        self._emit({"event": "summary", "t_s": self._rel_t(), **summary})

    def _writer_loop(self) -> None:
        try:
            with self.path.open("w", encoding="utf-8", buffering=1) as fh:
                while True:
                    item = self._queue.get()
                    if item is None:
                        break
                    fh.write(json.dumps(item, ensure_ascii=False, default=_json_default) + "\n")
                fh.flush()
        except Exception as exc:
            self._writer_error = repr(exc)

    def close(self) -> str | None:
        with self._close_lock:
            if self._closed:
                return self._writer_error
            self._stop.set()
            if self._sampler_thread is not None:
                self._sampler_thread.join(timeout=2.0)
            self._closed = True
            self._queue.put(None)
            self._writer_thread.join(timeout=5.0)
            return self._writer_error


def _stats(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    p50, p90, p95, p99 = np.percentile(arr, [50, 90, 95, 99])
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "p50": float(p50),
        "p90": float(p90),
        "p95": float(p95),
        "p99": float(p99),
        "max": float(arr.max()),
        "min": float(arr.min()),
    }


def load_trace(path: str | Path) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    summary: dict[str, Any] = {}
    obs: list[dict[str, Any]] = []
    infer: list[dict[str, Any]] = []
    steps: list[dict[str, Any]] = []
    periodic: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            rec = json.loads(line)
            kind = rec.get("event")
            if kind == "meta":
                meta = rec
            elif kind == "obs":
                obs.append(rec)
            elif kind == "infer":
                infer.append(rec)
            elif kind == "step":
                steps.append(rec)
            elif kind == "periodic":
                periodic.append(rec)
            elif kind == "summary":
                summary = rec
    return {
        "meta": meta,
        "obs": obs,
        "infer": infer,
        "steps": steps,
        "periodic": periodic,
        "summary": summary,
    }


def _collect(records: list[dict[str, Any]], key: str, *, live_only: bool = False) -> list[float]:
    out: list[float] = []
    for rec in records:
        if live_only and not rec.get("live", True):
            continue
        val = rec.get(key)
        if val is not None:
            out.append(float(val))
    return out


def compute_report(trace: dict[str, Any], *, include_warmup: bool = False) -> dict[str, Any]:
    live_only = not include_warmup
    obs = trace["obs"]
    infer = trace["infer"]
    steps = trace["steps"]
    periodic = trace["periodic"]

    # If a run had no live playback (e.g. failed during warmup), fall back to all samples.
    has_live_infer = any(r.get("live") for r in infer)
    has_live_obs = any(r.get("live") for r in obs)
    infer_live_flag = live_only and has_live_infer
    obs_live_flag = live_only and has_live_obs

    metrics = {
        "inference": {
            "client_rtt_ms": _stats(_collect(infer, "client_rtt_ms", live_only=infer_live_flag)),
            "server_infer_ms": _stats(_collect(infer, "server_infer_ms", live_only=infer_live_flag)),
            "net_serdes_ms": _stats(_collect(infer, "net_serdes_ms", live_only=infer_live_flag)),
            "validate_ms": _stats(_collect(infer, "validate_ms", live_only=infer_live_flag)),
            "warmup_client_rtt_ms": _stats([float(r["client_rtt_ms"]) for r in infer if not r.get("live", True)]),
        },
        "vision_decode": {
            "recv_to_decode_ms": _stats(_collect(obs, "recv_to_decode_ms", live_only=obs_live_flag)),
            "rgb_ms": _stats(_collect(obs, "rgb_ms", live_only=obs_live_flag)),
            "obs_total_ms": _stats(_collect(obs, "obs_total_ms", live_only=obs_live_flag)),
            "image_age_ms": _stats(_collect(obs, "image_age_ms", live_only=obs_live_flag)),
            "state_age_ms": _stats(_collect(obs, "state_age_ms", live_only=obs_live_flag)),
            "state_image_skew_ms": _stats(_collect(obs, "state_image_skew_ms", live_only=obs_live_flag)),
        },
        "control_loop": {
            "period_ms": _stats(_collect(steps, "period_ms")),
            "jitter_ms": _stats(_collect(steps, "jitter_ms")),
            "broker_ms": _stats(_collect(steps, "broker_ms")),
            "preflight_ms": _stats(_collect(steps, "preflight_ms")),
            "submit_ms": _stats(_collect(steps, "submit_ms")),
            "control_ms": _stats(_collect(steps, "control_ms")),
            "obs_to_submit_ms": _stats(_collect(steps, "obs_to_submit_ms")),
        },
    }

    last_periodic = periodic[-1] if periodic else {}
    last_video = last_periodic.get("video") or trace["summary"].get("video_diagnostics") or {}
    last_link = last_periodic.get("link") or trace["summary"].get("link_stats") or {}

    elapsed_s = trace["summary"].get("elapsed_s")
    if elapsed_s is None and len(steps) >= 2:
        elapsed_s = steps[-1]["t_s"] - steps[0]["t_s"]
    step_count = len(steps)
    achieved_hz = (step_count / elapsed_s) if elapsed_s and elapsed_s > 0 else 0.0

    return {
        "meta": trace["meta"],
        "summary": trace["summary"],
        "step_count": step_count,
        "elapsed_s": elapsed_s,
        "achieved_hz": achieved_hz,
        "infer_scope": "live_only" if infer_live_flag else "all",
        "obs_scope": "live_only" if obs_live_flag else "all",
        "metrics": metrics,
        "last_video": last_video,
        "last_link": last_link,
    }


def format_report(report: dict[str, Any]) -> str:
    meta = report["meta"]
    lines = [
        "=" * 78,
        "TeleAvatar V2 SDK 实机性能分析报告",
        "=" * 78,
        f"开始时间: {meta.get('wall_start', '-')}  主机: {meta.get('hostname', '-')}",
        f"模式: {'RTC' if meta.get('rtc') else 'Open-Loop'} | "
        f"{'真机控臂(publish)' if meta.get('publish') else '干跑(no-publish)'} | "
        f"目标频率: {meta.get('control_frequency', '-')} Hz | "
        f"实测步数: {report['step_count']} ({report['achieved_hz']:.2f} Hz)",
    ]
    if meta.get("server_metadata"):
        lines.append(f"策略服务端: {meta['server_metadata']}")

    header = f"  {'指标 (ms)':<26} {'N':>5} {'Mean':>8} {'P50':>8} {'P90':>8} {'P95':>8} {'P99':>8} {'Max':>8}"
    sep = "  " + "-" * 74

    sections = [
        (
            f"[1] 策略推理时延 ({report['infer_scope']})",
            report["metrics"]["inference"],
            [
                ("client_rtt_ms", "客户端总RTT (infer)"),
                ("server_infer_ms", "服务端纯推理 (GPU)"),
                ("net_serdes_ms", "网络+序列化开销"),
                ("validate_ms", "客户端Chunk校验"),
                ("warmup_client_rtt_ms", "预热/校准RTT"),
            ],
        ),
        (
            f"[2] 视频解码与观测采集 ({report['obs_scope']})",
            report["metrics"]["vision_decode"],
            [
                ("recv_to_decode_ms", "AU到达→解码完成"),
                ("rgb_ms", "YUV裁剪+RGB+224缩放"),
                ("obs_total_ms", "单次观测采集总耗时"),
                ("image_age_ms", "图像采集年龄"),
                ("state_age_ms", "关节状态年龄"),
                ("state_image_skew_ms", "状态-图像时间差"),
            ],
        ),
        (
            "[3] 45Hz 控制循环时延",
            report["metrics"]["control_loop"],
            [
                ("period_ms", "实际控制周期"),
                ("jitter_ms", "定时器唤醒抖动"),
                ("broker_ms", "RTC Broker等待"),
                ("preflight_ms", "Chunk安全预检"),
                ("submit_ms", "submit()下发耗时"),
                ("control_ms", "单拍控制程序总耗时"),
                ("obs_to_submit_ms", "端到端观测→下发延迟"),
            ],
        ),
    ]

    for title, group, items in sections:
        lines.append("")
        lines.append(title)
        lines.append(header)
        lines.append(sep)
        any_row = False
        for key, label in items:
            st = group.get(key)
            if not st:
                continue
            any_row = True
            lines.append(
                f"  {label:<24} {st['n']:>5d} {st['mean']:>8.2f} {st['p50']:>8.2f} "
                f"{st['p90']:>8.2f} {st['p95']:>8.2f} {st['p99']:>8.2f} {st['max']:>8.2f}"
            )
        if not any_row:
            lines.append("  (无样本)")

    lines.append("")
    lines.append("[4] 解码器与底层链路汇总")
    video = report["last_video"]
    if video:
        q = video.get("queue") or {}
        lines.append(
            f"  解码器={video.get('decoder')} | decode_fps={video.get('decode_fps', 0)} | "
            f"RGB转换次数={video.get('rgb_conversions', 0)} | "
            f"队列丢帧={q.get('dropped', 0)} | resets={q.get('resets', 0)} | "
            f"原生拷贝={q.get('last_copy_us', 0):.2f} us"
        )
        pct = video.get("recv_to_decode_ms_p50_p95_p99_max")
        if pct:
            lines.append(
                f"  全量解码延迟(P50/P95/P99/Max, n={video.get('latency_samples', 0)}): "
                f"{pct[0]:.2f} / {pct[1]:.2f} / {pct[2]:.2f} / {pct[3]:.2f} ms"
            )
    link = report["last_link"]
    if link:
        lines.append(
            f"  状态帧收/丢={link.get('state_frames_received', 0)}/{link.get('state_frames_lost', 0)} | "
            f"控制帧发/跳/错={link.get('cmd_frames_sent', 0)}/"
            f"{link.get('cmd_frames_skipped', 0)}/{link.get('cmd_send_failures', 0)}"
        )
    lines.append("=" * 78)
    return "\n".join(lines)


def export_csv(trace: dict[str, Any], out_dir: str | Path) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name in ("obs", "infer", "steps", "periodic"):
        rows = trace[name]
        if not rows:
            continue
        keys: list[str] = []
        seen: set[str] = set()
        for row in rows:
            for k in row:
                if k not in seen:
                    seen.add(k)
                    keys.append(k)
        csv_path = out / f"{name}.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=keys)
            writer.writeheader()
            for row in rows:
                flat = {
                    k: (json.dumps(v, ensure_ascii=False) if isinstance(v, dict | list) else v)
                    for k, v in row.items()
                }
                writer.writerow(flat)
        written.append(csv_path)
    return written


def plot_trace(trace: dict[str, Any], report: dict[str, Any], out_path: str | Path) -> Path:
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=140)
    fig.suptitle(
        f"TeleAvatar V2 SDK Performance ({'RTC' if report['meta'].get('rtc') else 'Open-Loop'}, "
        f"{report['step_count']} steps @ {report['achieved_hz']:.1f} Hz)",
        fontsize=13,
    )

    # 1) Policy inference latency timeline
    ax = axes[0, 0]
    live_infer = [r for r in trace["infer"] if r.get("live", True)] or trace["infer"]
    if live_infer:
        ts = [r["t_s"] for r in live_infer]
        ax.plot(ts, [r["client_rtt_ms"] for r in live_infer], label="Client RTT", marker="o", markersize=2.5, lw=1.1)
        srv = [(r["t_s"], r["server_infer_ms"]) for r in live_infer if "server_infer_ms" in r]
        if srv:
            ax.plot([x[0] for x in srv], [x[1] for x in srv], label="Server GPU Infer", lw=1.1)
        net = [(r["t_s"], r["net_serdes_ms"]) for r in live_infer if "net_serdes_ms" in r]
        if net:
            ax.plot([x[0] for x in net], [x[1] for x in net], label="Net+Serdes", lw=1.0, alpha=0.8)
        ax.legend(fontsize=8)
    ax.set_title("Policy Inference Latency")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("ms")
    ax.grid(visible=True, alpha=0.3)

    # 2) Control loop period & E2E obs->submit latency
    ax = axes[0, 1]
    steps = trace["steps"]
    if steps:
        ts = [r["t_s"] for r in steps]
        periods = [(r["t_s"], r["period_ms"]) for r in steps if r.get("period_ms") is not None]
        if periods:
            ax.plot([x[0] for x in periods], [x[1] for x in periods], label="Control Period", lw=0.9)
        ax.plot(ts, [r["control_ms"] for r in steps], label="Control Compute", lw=0.9)
        ax2 = ax.twinx()
        ax2.plot(ts, [r["obs_to_submit_ms"] for r in steps], color="tab:red", alpha=0.65, label="Obs->Submit E2E", lw=0.9)
        ax2.set_ylabel("E2E Obs->Submit (ms)", color="tab:red")
        ax.legend(loc="upper left", fontsize=8)
        ax2.legend(loc="upper right", fontsize=8)
    ax.set_title("Control Loop Period & E2E Latency")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Period / Compute (ms)")
    ax.grid(visible=True, alpha=0.3)

    # 3) Video decode & vision preprocessing timeline
    ax = axes[1, 0]
    live_obs = [r for r in trace["obs"] if r.get("live", True)] or trace["obs"]
    if live_obs:
        ts = [r["t_s"] for r in live_obs]
        for key, label in (
            ("recv_to_decode_ms", "Recv->Decode"),
            ("rgb_ms", "YUV->RGB+Resize"),
            ("image_age_ms", "Image Age"),
            ("state_age_ms", "State Age"),
        ):
            pts = [(r["t_s"], r[key]) for r in live_obs if r.get(key) is not None]
            if pts:
                ax.plot([x[0] for x in pts], [x[1] for x in pts], label=label, lw=1.0)
        ax.legend(fontsize=8)
    ax.set_title("Decode, Vision & Sensor Age")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("ms")
    ax.grid(visible=True, alpha=0.3)

    # 4) Summary P50 / P95 / P99 bar chart
    ax = axes[1, 1]
    bar_items = [
        ("Client RTT", report["metrics"]["inference"].get("client_rtt_ms")),
        ("Server GPU", report["metrics"]["inference"].get("server_infer_ms")),
        ("Decode", report["metrics"]["vision_decode"].get("recv_to_decode_ms")),
        ("RGB+Resize", report["metrics"]["vision_decode"].get("rgb_ms")),
        ("Control", report["metrics"]["control_loop"].get("control_ms")),
        ("Obs->Sub", report["metrics"]["control_loop"].get("obs_to_submit_ms")),
    ]
    bar_items = [(lbl, st) for lbl, st in bar_items if st]
    if bar_items:
        x = np.arange(len(bar_items))
        w = 0.25
        ax.bar(x - w, [st["p50"] for _, st in bar_items], width=w, label="P50")
        ax.bar(x, [st["p95"] for _, st in bar_items], width=w, label="P95")
        ax.bar(x + w, [st["p99"] for _, st in bar_items], width=w, label="P99")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for lbl, _ in bar_items], fontsize=8)
        ax.legend(fontsize=8)
    ax.set_title("Key Latency Percentiles (P50 / P95 / P99)")
    ax.set_ylabel("ms")
    ax.grid(visible=True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def _cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TeleAvatar V2 SDK 性能录制分析工具")
    sub = parser.add_subparsers(dest="cmd", required=True)

    an = sub.add_parser("analyze", help="分析已录制的 perf JSONL 文件并生成统计报告")
    an.add_argument("trace", help="JSONL 性能录制文件路径")
    an.add_argument("--include-warmup", action="store_true", help="将预热/校准期样本也计入统计")
    an.add_argument("--csv-dir", default="", help="可选: 导出 CSV 表格目录")
    an.add_argument("--plot", default="", help="可选: 导出性能曲线 PNG 图片路径")
    an.add_argument("--json-out", default="", help="可选: 导出汇总统计 JSON 路径")

    args = parser.parse_args(argv)
    if args.cmd == "analyze":
        trace = load_trace(args.trace)
        report = compute_report(trace, include_warmup=args.include_warmup)
        print(format_report(report))
        if args.csv_dir:
            paths = export_csv(trace, args.csv_dir)
            print("已导出 CSV:", ", ".join(str(p) for p in paths))
        if args.plot:
            img = plot_trace(trace, report, args.plot)
            print("已导出性能图:", img)
        if args.json_out:
            out = Path(args.json_out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")
            print("已导出汇总 JSON:", out)
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
