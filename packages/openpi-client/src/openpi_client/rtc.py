"""Client side of Real-Time Chunking.

Drop-in for `ActionChunkBroker`, but queries the policy from a background thread while the
control loop keeps draining the chunk it already has, telling the server how much of that
chunk will have been executed by the time the answer arrives. Needs a server started with
`--rtc.enabled`. See docs/real_time_chunking.md.
"""

import collections
import concurrent.futures
import dataclasses
import logging
import math
import threading
import time
from typing import Any, Callable, Dict, Optional, Union

import numpy as np
import tree
from typing_extensions import override

from openpi_client import base_policy as _base_policy

logger = logging.getLogger(__name__)

# Must match openpi.policies.policy.
RTC_PREV_CHUNK_ID = "rtc/prev_chunk_id"
RTC_PREFIX_START = "rtc/prefix_start"
RTC_INFERENCE_DELAY = "rtc/inference_delay"
RTC_EXECUTION_HORIZON = "rtc/execution_horizon"
RTC_CHUNK_ID = "rtc/chunk_id"
RTC_ACTION_HORIZON = "rtc/action_horizon"
Observation = Union[Dict, Callable[[], Dict]]


@dataclasses.dataclass
class RTCBrokerConfig:
    """How the delay and execution horizon are obtained: measured at startup, or pinned."""

    # Rate at which the control loop calls `infer()`; converts latency into control steps.
    control_frequency: float

    # Warm start. Two JAX compilations happen here (unconstrained, then constrained), so
    # warmup_steps should be >= 2 for the measurement to land on warm code.
    warmup_steps: int = 2
    calibration_steps: int = 5
    # 1.0 = worst case. Underestimating the delay leaves executed steps unconstrained.
    calibration_quantile: float = 1.0
    delay_margin_steps: int = 1

    # Explicit values, skipping the measurement for whichever is set.
    inference_delay: Optional[int] = None
    execution_horizon: Optional[int] = None
    # Used when execution_horizon is None: clip(scale * delay, min_execution_horizon, chunk).
    execution_horizon_scale: float = 2.0
    min_execution_horizon: int = 4

    # Keep tracking the real delay during the episode.
    adapt_delay: bool = True
    adapt_window: int = 20

    # How long `infer()` may block if the queue drains before a result arrives.
    max_wait_s: float = 5.0

    # After a chunk switch, cross-fade the old and new chunks' actions for the same control
    # steps over this many steps (cosine weights). Absolute action spaces only; 0 disables.
    blend_steps: int = 0

    max_observation_age_s: Optional[float] = None
    rtc_training_max_delay: int = 0

    def __post_init__(self) -> None:
        if self.max_observation_age_s is not None and not (0 < self.max_observation_age_s < math.inf):
            raise ValueError("max_observation_age_s must be finite and positive")
        if self.inference_delay is not None and self.inference_delay < 0:
            raise ValueError("inference_delay cannot be negative")
        if not 0 < self.max_wait_s < math.inf or self.warmup_steps < 0 or self.calibration_steps < 0:
            raise ValueError("Invalid RTC timeouts or warmup/calibration steps")
        if not 0 < self.control_frequency < math.inf:
            raise ValueError("control_frequency must be positive")
        if self.calibration_steps == 0 and self.inference_delay is None:
            raise ValueError("Set either calibration_steps > 0 or an explicit inference_delay.")
        if self.blend_steps < 0:
            raise ValueError("blend_steps cannot be negative")


class RTCActionBroker(_base_policy.BasePolicy):
    """Serves an action chunk one step at a time, refilling it asynchronously.

    Expects a single control-loop caller (what `Runtime` provides); the inference thread is
    the only other participant.
    """

    def __init__(
        self,
        policy: _base_policy.BasePolicy,
        config: RTCBrokerConfig,
        *,
        action_blender: Optional[Callable] = None,
        chunk_validator: Optional[Callable] = None,
    ):
        self._policy = policy
        self._config = config
        self._action_blender = action_blender
        self._chunk_validator = chunk_validator
        self._closed = False
        self._check_delay(config.inference_delay or 0)
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="rtc-infer")
        self._lock = threading.Lock()
        self._reset_state()

    def _reset_state(self, *, keep_calibration: bool = False) -> None:
        self._chunk: Optional[Dict[str, Any]] = None
        self._cursor = 0
        self._blended_until = 0
        self._step = 0
        self._chunk_id = 0
        self._pending: Optional[concurrent.futures.Future] = None
        self._pending_step = 0
        self._last_request_step = 0
        self._calibrated = False
        self._reset_required = False
        if not keep_calibration:
            self._action_horizon = 0
            self._inference_delay = self._config.inference_delay or 0
            self._execution_horizon = self._config.execution_horizon or 0
            self._observed_delays: collections.deque = collections.deque(maxlen=self._config.adapt_window)
            self._measured = False

    @property
    def inference_delay(self) -> int:
        return self._inference_delay

    @property
    def execution_horizon(self) -> int:
        return self._execution_horizon

    def _query(self, obs: Observation, *, prev_chunk_id: int, prefix_start: int, delay: int, horizon: int) -> Dict:
        """One blocking round trip. Runs on the worker thread, so delay/horizon are
        snapshotted by the caller rather than read here."""
        # A supplier acquires images only for real requests, on the inference worker.
        if self._closed:
            raise RuntimeError("RTC broker is closed")
        started = time.monotonic()
        request = dict(obs() if callable(obs) else obs)
        captured = request.pop("_ee_observed_at", started)
        request[RTC_PREV_CHUNK_ID] = int(prev_chunk_id)
        request[RTC_PREFIX_START] = int(prefix_start)
        request[RTC_INFERENCE_DELAY] = int(delay)
        request[RTC_EXECUTION_HORIZON] = int(horizon)
        if self._closed:
            raise RuntimeError("RTC broker closed during observation")
        result = self._policy.infer(request)
        if RTC_CHUNK_ID not in result:
            raise RuntimeError(
                "Policy server did not return an RTC chunk id. Start it with `--rtc.enabled` "
                "(scripts/serve_policy.py), or use ActionChunkBroker instead of RTCActionBroker."
            )
        return {**result, "_rtc_captured": captured, "_rtc_latency": time.monotonic() - started}

    def _check_delay(self, steps):
        maximum = self._config.rtc_training_max_delay
        if maximum and steps > maximum:
            logger.error("RTC delay %d exceeds training maximum %d", steps, maximum)
            raise RuntimeError(f"RTC delay {steps} exceeds rtc_training_max_delay={maximum}")

    def _check_age(self, captured):
        age = time.monotonic() - captured
        maximum = self._config.max_observation_age_s
        if maximum is not None and not 0 <= age <= maximum:
            raise RuntimeError(f"RTC observation stale at execution ({age:.3f}s, maximum {maximum}s)")

    def _install(self, result: Dict, cursor: int) -> None:
        if self._closed:
            raise RuntimeError("RTC broker closed during inference")
        if result.get("rtc/prefix_shortfall", 0):
            raise RuntimeError(f"RTC valid prefix shortfall: {result['rtc/prefix_shortfall']} steps; replan required")
        captured = result.pop("_rtc_captured")
        self._check_age(captured)
        self._check_delay(math.ceil(result.pop("_rtc_latency") * self._config.control_frequency))
        timestamps = np.full(len(result["actions"]), captured)
        if cursor >= len(result["actions"]):
            raise RuntimeError("RTC inference returned an exhausted chunk")
        blend_count = 0
        if self._chunk is not None and self._config.blend_steps:
            actions = np.array(result["actions"], copy=True)
            old_actions = self._chunk["actions"][self._cursor :]
            # The server only knows the original chunk. Consume locally blended
            # waypoints before using its tail as a new RTC prefix. Reserve refill time.
            runway = max(self._inference_delay, cursor, 1)
            blend_count = min(self._config.blend_steps, len(old_actions), max(0, len(actions) - cursor - runway))
            if blend_count > 0:
                weights = 0.5 - 0.5 * np.cos(np.pi * np.arange(1, blend_count + 1, dtype=np.float64) / (blend_count + 1))
                timestamps[cursor : cursor + blend_count] = np.minimum(
                    captured, self._timestamps[self._cursor : self._cursor + blend_count]
                )
                old_slice = old_actions[:blend_count]
                new_slice = actions[cursor : cursor + blend_count]
                if self._action_blender is None:
                    w = weights.reshape((blend_count,) + (1,) * (old_slice.ndim - 1))
                    actions[cursor : cursor + blend_count] = (1.0 - w) * old_slice + w * new_slice
                elif getattr(self._action_blender, "supports_batch", False):
                    actions[cursor : cursor + blend_count] = self._action_blender(old_slice, new_slice, weights)
                else:
                    for i in range(blend_count):
                        actions[cursor + i] = self._action_blender(old_slice[i], new_slice[i], float(weights[i]))
            result["actions"] = actions
        if self._chunk_validator is not None:
            self._chunk_validator(result["actions"][cursor:])
        self._blended_until = cursor + blend_count
        self._timestamps = timestamps
        self._chunk = result
        self._cursor = cursor
        self._chunk_id = int(result[RTC_CHUNK_ID])
        self._action_horizon = int(result.get(RTC_ACTION_HORIZON, len(result["actions"])))

    def _bootstrap(self, obs: Observation) -> None:
        """Size the delay from a few unconstrained inferences, then start executing.

        Runs inside the first `infer()` call, which therefore returns before the runtime
        ever reaches `apply_action`: nothing is commanded while measuring.
        """
        cfg = self._config
        total = cfg.warmup_steps + cfg.calibration_steps if cfg.calibration_steps and not self._measured else 0
        latencies = []
        chunk_id = 0  # 0 on the first query only: nothing is executing yet
        horizon = self._execution_horizon
        for i in range(total):
            started = time.perf_counter()
            # Every query after the first carries a previous chunk, so the server traces and
            # compiles the *constrained* graph here rather than on the first real request --
            # and the latencies measured below are the ones steady state will actually see.
            result = self._query(
                obs,
                prev_chunk_id=chunk_id,
                prefix_start=0,
                delay=self._inference_delay,
                horizon=horizon,
            )
            chunk_id = int(result[RTC_CHUNK_ID])
            # Exercise the full soft overlap until the execution horizon is known.
            horizon = int(result.get(RTC_ACTION_HORIZON, len(result["actions"])))
            elapsed = time.perf_counter() - started
            if cfg.calibration_steps and i >= cfg.warmup_steps:
                latencies.append(elapsed)
            logger.info("RTC calibration request %d/%d: %.1f ms", i + 1, total, elapsed * 1000)

        # Warmup outputs were never executed. Start an independent chunk at a fresh observation.
        result = self._query(obs, prev_chunk_id=0, prefix_start=0, delay=0, horizon=0)
        self._install(result, cursor=0)
        if latencies:
            self._check_delay(math.ceil(max(latencies) * cfg.control_frequency))
            if cfg.inference_delay is None:
                self._inference_delay = self._delay_from_latencies(latencies)
        if self._inference_delay >= self._action_horizon:
            raise ValueError("inference_delay must leave a free step in the action horizon")
        self._execution_horizon = self._resolve_execution_horizon()
        self._measured = self._calibrated = True
        logger.info(
            "RTC delay=%d, execution horizon=%d, training maximum=%d",
            self._inference_delay,
            self._execution_horizon,
            cfg.rtc_training_max_delay,
        )
        self._last_request_step = self._step

    def _delay_from_steps(self, step_delays) -> int:
        cfg = self._config
        worst = float(np.quantile(np.asarray(step_delays, dtype=float), cfg.calibration_quantile))
        # The epsilon stops float noise (4.0000000001) rounding up a whole step.
        steps = math.ceil(worst - 1e-9) + cfg.delay_margin_steps
        # Leave one step unconstrained, otherwise the new chunk is fully pinned.
        self._check_delay(steps)
        return int(np.clip(steps, 0, max(self._action_horizon - 1, 0)))

    def _delay_from_latencies(self, latencies) -> int:
        return self._delay_from_steps([latency * self._config.control_frequency for latency in latencies])

    def _resolve_execution_horizon(self) -> int:
        cfg = self._config
        if cfg.execution_horizon is not None:
            horizon = cfg.execution_horizon
        else:
            horizon = max(round(cfg.execution_horizon_scale * self._inference_delay), cfg.min_execution_horizon)
        # Leave room for at least one step of progress per inference round.
        return int(np.clip(horizon, self._inference_delay + 1, self._action_horizon))

    def _collect(self, *, block: bool) -> None:
        """Install a finished inference, if there is one."""
        if self._pending is None:
            return
        if not block and not self._pending.done():
            return
        timeout = self._config.max_wait_s if block else None
        try:
            result = self._pending.result(timeout=timeout)
        except concurrent.futures.TimeoutError as e:
            raise RuntimeError(
                f"RTC: queue ran dry and inference did not finish within {self._config.max_wait_s}s; "
                "lower execution_horizon or control_frequency."
            ) from e
        finally:
            if self._pending is not None and self._pending.done():
                self._pending = None

        real_delay = self._step - self._pending_step
        self._check_delay(real_delay)
        self._observed_delays.append(real_delay)
        if real_delay > self._inference_delay:
            logger.warning(
                "RTC: inference took %d control steps but only %d were constrained; raise delay_margin_steps.",
                real_delay,
                self._inference_delay,
            )
        # The chunk is indexed from the step the request was issued, so index `real_delay`
        # is the step about to execute.
        self._install(result, cursor=real_delay)
        if self._config.inference_delay is None and self._config.adapt_delay and self._observed_delays:
            self._inference_delay = self._delay_from_steps(self._observed_delays)
            if self._config.execution_horizon is None:
                self._execution_horizon = self._resolve_execution_horizon()

    def _maybe_launch(self, obs: Observation) -> None:
        if self._pending is not None or self._cursor < self._blended_until:
            return
        # Fire `inference_delay` steps before the execution horizon runs out, so the answer
        # lands on the boundary.
        elapsed = self._step - self._last_request_step
        if elapsed < max(self._execution_horizon - self._inference_delay, 1):
            return
        prev_chunk_id, prefix_start = self._chunk_id, self._cursor
        self._pending_step = self._step
        self._last_request_step = self._step
        self._pending = self._executor.submit(
            self._query,
            obs,
            prev_chunk_id=prev_chunk_id,
            prefix_start=prefix_start,
            delay=self._inference_delay,
            horizon=self._execution_horizon,
        )

    def _pop(self) -> Dict:
        if self._cursor >= len(self._chunk["actions"]):
            # Wait for the refill rather than repeating a stale command.
            logger.warning("RTC: action queue empty, blocking on in-flight inference")
            self._collect(block=True)
            if self._cursor >= len(self._chunk["actions"]):
                raise RuntimeError("RTC: action queue still empty after refill; execution_horizon is too large.")

        self._check_age(self._timestamps[self._cursor])
        index = self._cursor
        chunk_len = len(self._chunk["actions"])

        def slicer(x):
            # Index the chunked fields only; scalars and metadata pass through.
            if isinstance(x, np.ndarray) and x.ndim >= 1 and x.shape[0] == chunk_len:
                return x[index, ...]
            return x

        self._cursor += 1
        action = tree.map_structure(slicer, self._chunk)
        if self._config.max_observation_age_s is not None:
            action["rtc/observed_at"] = self._timestamps[index]
        return action

    @override
    def infer(self, obs: Observation) -> Dict:
        """Consume one action; a callable observation is evaluated only when querying."""
        with self._lock:
            if self._closed:
                raise RuntimeError("RTC broker is closed")
            if self._reset_required:
                raise RuntimeError("Previous RTC session is still draining; reset or close the broker")
            if not self._calibrated:
                self._bootstrap(obs)
            else:
                self._step += 1
                self._collect(block=False)
                self._maybe_launch(obs)
            if self._closed:
                raise RuntimeError("RTC broker closed during inference")
            return self._pop()

    @override
    def reset(self) -> None:
        with self._lock:
            if self._pending is not None:
                self._pending.cancel()
                _, unfinished = concurrent.futures.wait([self._pending], timeout=self._config.max_wait_s)
                if unfinished:
                    self._reset_required = True
                    raise RuntimeError("RTC request still running; close the broker before starting a new session")
            self._policy.reset()
            # Keep the calibration: it measures this machine, not this episode.
            self._reset_state(keep_calibration=True)

    def close(self) -> None:
        """End this session and interrupt a pending websocket receive."""
        first_close = not self._closed
        self._closed = True
        try:
            # Interrupt the transport before waiting for the control-loop caller.
            close = getattr(self._policy, "close", None)
            if first_close and close is not None:
                close()
            deadline = time.monotonic() + self._config.max_wait_s
            if not self._lock.acquire(timeout=self._config.max_wait_s):
                raise RuntimeError("RTC inference still running after transport close")
            try:
                if self._pending is not None:
                    self._pending.cancel()
                    _, unfinished = concurrent.futures.wait([self._pending], timeout=max(0, deadline - time.monotonic()))
                    if unfinished:
                        raise RuntimeError("RTC worker still running after transport close")
            finally:
                self._lock.release()
        finally:
            self._executor.shutdown(wait=False, cancel_futures=True)
