"""Tests for the client side of Real-Time Chunking.

The property that matters is splice alignment: every control step executes exactly one
action, with no gap and no repeat when a new chunk replaces the one in flight. These drive
the broker against a fake latency-simulating policy and reconstruct, for every executed
action, which control step it was predicted for.
"""

import time

import numpy as np
import pytest

from openpi_client import rtc

ACTION_HORIZON = 30


class _FakePolicy:
    """Returns chunks whose action value encodes the index within the chunk."""

    def __init__(self, latency: float):
        self._latency = latency
        self.calls = 0
        self.requests: list[dict] = []

    def infer(self, obs: dict) -> dict:
        self.requests.append({k: v for k, v in obs.items() if k.startswith("rtc/")})
        time.sleep(self._latency)
        self.calls += 1
        return {
            "actions": np.arange(ACTION_HORIZON, dtype=np.float64)[:, None].repeat(4, axis=1),
            rtc.RTC_CHUNK_ID: self.calls,
            rtc.RTC_ACTION_HORIZON: ACTION_HORIZON,
            # Echoed back so the test can reconstruct chunk alignment.
            "req_prefix_start": int(obs[rtc.RTC_PREFIX_START]),
            "req_prev_id": int(obs[rtc.RTC_PREV_CHUNK_ID]),
        }

    def reset(self) -> None:
        pass


def _run(latency: float, control_hz: float, n_steps: int, **config_kwargs):
    policy = _FakePolicy(latency)
    config_kwargs.setdefault("warmup_steps", 1)
    config_kwargs.setdefault("calibration_steps", 3)
    broker = rtc.RTCActionBroker(policy, rtc.RTCBrokerConfig(control_frequency=control_hz, **config_kwargs))

    step_time = 1.0 / control_hz
    offsets: dict[int, int] = {}  # chunk id -> global control step of that chunk's index 0
    executed = []
    deadline = time.perf_counter()
    for step in range(n_steps):
        result = broker.infer({"observation": step})
        index = int(result["actions"][0])
        chunk_id = result[rtc.RTC_CHUNK_ID]
        if chunk_id not in offsets:
            # Warm-start chunks are all aligned with step 0 (same observation, prefix_start 0)
            # and are absent from `offsets` because none of them was executed.
            previous = result["req_prev_id"]
            offsets[chunk_id] = offsets.get(previous, 0) + result["req_prefix_start"]
        executed.append((step, chunk_id, offsets[chunk_id] + index))
        # Pace like Runtime._run_episode: never catch up a deficit, or the blocking warm
        # start on step 0 is followed by a burst of free steps.
        deadline = max(deadline + step_time, time.perf_counter())
        time.sleep(max(0.0, deadline - time.perf_counter()))
    return broker, policy, executed


def _assert_aligned(executed):
    mismatches = [(step, target) for step, _, target in executed if step != target]
    assert not mismatches, f"action/step misalignment at {mismatches[:5]}"
    chunk_ids = [chunk_id for _, chunk_id, _ in executed]
    assert len(set(chunk_ids)) > 1, "test did not exercise a chunk splice"


@pytest.mark.parametrize(("latency", "control_hz"), [(0.12, 20.0), (0.40, 20.0)])
def test_splices_execute_every_step_exactly_once(latency, control_hz):
    _, policy, executed = _run(latency, control_hz, 90)
    _assert_aligned(executed)
    constrained = [r for r in policy.requests if r[rtc.RTC_PREV_CHUNK_ID] != 0]
    assert constrained, "no RTC-constrained request was issued"
    assert all(0 <= r[rtc.RTC_PREFIX_START] < ACTION_HORIZON for r in constrained)
    assert all(r[rtc.RTC_INFERENCE_DELAY] < r[rtc.RTC_EXECUTION_HORIZON] for r in constrained)


def test_calibration_sizes_the_delay_from_measured_latency():
    # 120 ms at 20 Hz is 2.4 steps -> ceil 3, plus the default 1 step of margin.
    # adapt_delay off so this reflects calibration alone.
    broker, _, _ = _run(0.12, 20.0, 40, adapt_delay=False)
    assert broker.inference_delay == 4
    assert broker.execution_horizon == 8  # 2x the delay by default


def test_explicit_delay_and_horizon_skip_calibration():
    broker, policy, executed = _run(
        0.12, 20.0, 60, calibration_steps=0, inference_delay=5, execution_horizon=12, adapt_delay=False
    )
    assert (broker.inference_delay, broker.execution_horizon) == (5, 12)
    # Only the single bootstrap inference runs before the first action is executed.
    assert policy.requests[0][rtc.RTC_PREV_CHUNK_ID] == 0
    _assert_aligned(executed)


def test_warm_start_exercises_the_constrained_path():
    # The server traces a different graph once a previous chunk is attached, so the warm
    # start has to trigger that compile and measure on it. Measuring the unconstrained path
    # instead both under-estimates the delay and leaves the compile for the first real
    # request, which then overruns the queue.
    _, policy, _ = _run(0.05, 20.0, 25)
    warm_start = policy.requests[:4]  # warmup_steps=1 + calibration_steps=3
    assert warm_start[0][rtc.RTC_PREV_CHUNK_ID] == 0, "the first query has nothing to constrain against"
    assert all(r[rtc.RTC_PREV_CHUNK_ID] != 0 for r in warm_start[1:])


def test_nothing_is_executed_until_the_warm_start_finishes():
    policy = _FakePolicy(0.05)
    broker = rtc.RTCActionBroker(
        policy, rtc.RTCBrokerConfig(control_frequency=20.0, warmup_steps=2, calibration_steps=3)
    )
    assert policy.calls == 0
    broker.infer({"observation": 0})  # the very first control step blocks through calibration
    assert policy.calls == 6, "warm start must be followed by one fresh, unconstrained query"


def test_reset_reuses_the_calibration():
    # Runtime calls agent.reset() at every episode boundary. Re-measuring there costs a
    # multiple of the inference time during which the robot is not being commanded by the
    # policy, and measures the same machine again; one blocking query for a fresh chunk is
    # all a new episode needs.
    policy = _FakePolicy(0.02)
    broker = rtc.RTCActionBroker(
        policy, rtc.RTCBrokerConfig(control_frequency=20.0, warmup_steps=2, calibration_steps=3)
    )
    broker.infer({"observation": 0})
    assert policy.calls == 6
    delay, horizon = broker.inference_delay, broker.execution_horizon

    broker.reset()
    broker.infer({"observation": 1})
    assert policy.calls == 7, "a new episode should cost one query, not another warm start"
    assert (broker.inference_delay, broker.execution_horizon) == (delay, horizon)
    # The chunk is fresh, and nothing of the previous episode is carried over.
    assert policy.requests[-1][rtc.RTC_PREV_CHUNK_ID] == 0


def test_requires_an_rtc_enabled_server():
    class _PlainPolicy:
        def infer(self, obs):
            return {"actions": np.zeros((ACTION_HORIZON, 4))}

        def reset(self):
            pass

    broker = rtc.RTCActionBroker(_PlainPolicy(), rtc.RTCBrokerConfig(control_frequency=20.0, calibration_steps=1))
    with pytest.raises(RuntimeError, match="rtc.enabled"):
        broker.infer({"observation": 0})


def test_config_requires_a_delay_source():
    with pytest.raises(ValueError, match="calibration_steps"):
        rtc.RTCBrokerConfig(control_frequency=20.0, calibration_steps=0)


def test_bootstrap_takes_fresh_observation_and_fixed_delay_survives_refills():
    policy = _FakePolicy(0)
    seen = []

    def supplier():
        seen.append(len(seen))
        return {"sequence": seen[-1]}

    broker = rtc.RTCActionBroker(
        policy,
        rtc.RTCBrokerConfig(
            control_frequency=20, warmup_steps=2, calibration_steps=2, inference_delay=8, execution_horizon=9
        ),
    )
    try:
        first = broker.infer(supplier)
        assert len(seen) == 5
        assert first["req_prev_id"] == 0
        assert broker.inference_delay == 8
        broker.infer(supplier)
        broker._pending.result(timeout=1)
        broker.infer(supplier)
        assert broker.inference_delay == 8
    finally:
        broker.close()
    with pytest.raises(RuntimeError, match="closed"):
        broker.infer(supplier)


def test_stale_observation_at_install_and_on_pop(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(rtc.time, "monotonic", lambda: clock[0])
    config = rtc.RTCBrokerConfig(control_frequency=10, inference_delay=0, calibration_steps=0, max_observation_age_s=1)
    broker = rtc.RTCActionBroker(_FakePolicy(0), config)
    with pytest.raises(RuntimeError, match="stale"):
        broker.infer({"_ee_observed_at": 90})
    broker.infer({"_ee_observed_at": 100})
    clock[0] += 1.1
    with pytest.raises(RuntimeError, match="stale"):
        broker.infer({})
    broker.close()


def test_training_delay_limit_and_prefix_shortfall_stop_playback():
    with pytest.raises(RuntimeError, match="rtc_training_max_delay=8"):
        rtc.RTCActionBroker(
            _FakePolicy(0), rtc.RTCBrokerConfig(control_frequency=10, inference_delay=9, rtc_training_max_delay=8)
        )
    config = rtc.RTCBrokerConfig(control_frequency=10, inference_delay=0, calibration_steps=0, rtc_training_max_delay=8)
    broker = rtc.RTCActionBroker(_FakePolicy(0), config)
    broker.infer({})
    with pytest.raises(RuntimeError, match="training_max_delay"):
        broker._install({"_rtc_captured": time.monotonic(), "_rtc_latency": 1.5}, 0)
    with pytest.raises(RuntimeError, match="prefix shortfall"):
        broker._install({"rtc/prefix_shortfall": 5}, 0)
    broker.close()


def test_ee_blend_half_turn_preflight_sees_executed_rotation():
    from openpi_client import ee_geometry

    config = rtc.RTCBrokerConfig(control_frequency=10, inference_delay=0, calibration_steps=0, blend_steps=1)
    inspected = []
    broker = rtc.RTCActionBroker(
        _FakePolicy(0),
        config,
        action_blender=ee_geometry.blend_ee_actions,
        chunk_validator=lambda chunk: inspected.append(chunk.copy()),
    )

    def chunk(sign, chunk_id):
        arm = [0, 0, 0, sign, 0, 0, 0, sign, 0, 0.5]
        return {
            "actions": np.tile(arm * 2, (2, 1)),
            rtc.RTC_CHUNK_ID: chunk_id,
            "_rtc_captured": time.monotonic(),
            "_rtc_latency": 0.01,
        }

    broker._install(chunk(1, 1), 0)
    broker._install(chunk(-1, 2), 0)
    action = broker._pop()["actions"]
    np.testing.assert_array_equal(action, inspected[-1][0])
    for rot in (action[3:9], action[13:19]):
        matrix = ee_geometry._rot6d_to_matrix(rot)
        assert np.linalg.det(matrix) == pytest.approx(1)
        assert np.trace(matrix) == pytest.approx(1)
    broker.close()


def test_websocket_receive_deadline_does_not_reuse_expired_response(monkeypatch):
    from unittest.mock import MagicMock

    from openpi_client import msgpack_numpy
    from openpi_client import websocket_client_policy as ws

    conn = MagicMock()
    conn.recv.side_effect = [msgpack_numpy.packb({}), TimeoutError]
    monkeypatch.setattr(ws.websockets.sync.client, "connect", lambda *args, **kwargs: conn)
    client = ws.WebsocketClientPolicy("test", 1, request_timeout=0.1)
    with pytest.raises(TimeoutError):
        client.infer({})
    assert 0 < conn.recv.call_args.kwargs["timeout"] <= 0.1
    with pytest.raises(RuntimeError, match="expired"):
        client.infer({})
    client.close()
    conn.close.assert_called_once()


def test_websocket_send_timeout_interrupts_backpressure(monkeypatch):
    import threading
    from unittest.mock import MagicMock

    from openpi_client import msgpack_numpy
    from openpi_client import websocket_client_policy as ws

    conn = MagicMock()
    release = threading.Event()

    def blocked_send(_):
        assert release.wait(2)
        raise OSError("transport shut down")

    conn.send.side_effect = blocked_send
    conn.socket.shutdown.side_effect = lambda _: release.set()
    conn.recv.return_value = msgpack_numpy.packb({})
    monkeypatch.setattr(ws.websockets.sync.client, "connect", lambda *a, **kw: conn)
    client = ws.WebsocketClientPolicy("test", request_timeout=0.02)
    with pytest.raises(TimeoutError):
        client.infer({})
    conn.socket.shutdown.assert_called_once()
    assert conn.recv.call_count == 1
    client.close()


def test_close_is_bounded_when_bootstrap_observation_is_blocked():
    import concurrent.futures
    import threading

    entered, release = threading.Event(), threading.Event()
    policy = _FakePolicy(0)
    broker = rtc.RTCActionBroker(policy, rtc.RTCBrokerConfig(control_frequency=45, max_wait_s=0.03))

    def supplier():
        entered.set()
        assert release.wait(2)
        return {}

    with concurrent.futures.ThreadPoolExecutor(1) as executor:
        future = executor.submit(broker.infer, supplier)
        try:
            assert entered.wait(1)
            with pytest.raises(RuntimeError, match="still running"):
                broker.close()
            assert not future.done()
        finally:
            release.set()
        with pytest.raises(RuntimeError, match="closed"):
            future.result(timeout=1)
    assert policy.calls == 0


def test_websocket_public_default_waits_for_metadata_and_inference(monkeypatch):
    from unittest.mock import MagicMock

    from openpi_client import msgpack_numpy
    from openpi_client import websocket_client_policy as ws

    conn = MagicMock()
    conn.recv.return_value = msgpack_numpy.packb({})
    monkeypatch.setattr(ws.websockets.sync.client, "connect", lambda *a, **kw: conn)
    client = ws.WebsocketClientPolicy()
    assert client._connect_timeout is None
    client.infer({})
    assert [call.kwargs["timeout"] for call in conn.recv.call_args_list] == [None, None]
    client.close()


def test_refill_only_uses_unmodified_tail_of_locally_blended_chunk():
    policy = _FakePolicy(0)
    cfg = rtc.RTCBrokerConfig(
        control_frequency=20, calibration_steps=0, inference_delay=2, execution_horizon=3, blend_steps=20
    )
    broker = rtc.RTCActionBroker(policy, cfg)

    def result(value, chunk_id):
        return {
            "actions": np.full((7, 2), value),
            rtc.RTC_CHUNK_ID: chunk_id,
            "_rtc_latency": 0.01,
            "_rtc_captured": time.monotonic(),
        }

    try:
        broker._install(result(0.0, 1), 0)
        broker._install(result(1.0, 2), 1)
        broker._step = 10  # Next request would already be due in the absence of local edits.
        for _ in range(4):
            broker._maybe_launch({})
            assert broker._pending is None
            assert np.all(broker._pop()["actions"] < 1.0)
        broker._maybe_launch({})
        broker._pending.result(timeout=1)
        assert policy.requests[-1][rtc.RTC_PREFIX_START] == 5
        np.testing.assert_array_equal(broker._chunk["actions"][5:], 1.0)
    finally:
        broker.close()
