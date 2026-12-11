"""TeleAvatar V2 Joint SDK observation, open-loop and RTC deployment."""

import dataclasses
import logging
import math
from pathlib import Path
import sys
import time
from typing import Literal

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from examples.teleavatar_v2_ee.shutdown import handle_sigterm
from examples.teleavatar_v2_sdk.lib.contract import validate_metadata
from examples.teleavatar_v2_sdk.lib.runner import play
from examples.teleavatar_v2_sdk.lib.runner import run_policy as run_policy
from examples.teleavatar_v2_sdk.lib.sdk_interface import JointSDKConfig
from examples.teleavatar_v2_sdk.lib.sdk_interface import TeleavatarV2JointSDKInterface
from examples.teleavatar_v2_sdk.lib.session import DeploymentSession
from examples.teleavatar_v2_sdk.lib.session import log_connected
from examples.teleavatar_v2_sdk.lib.session import log_sensors_ready
from examples.teleavatar_v2_sdk.lib.session import parse_cli

DESCRIPTION = "Deploy a joint policy. See --help-advanced for --advanced.* options."


@dataclasses.dataclass
class AdvancedArgs:
    """Session tuning, certificate enrollment, video queues and diagnostics."""

    listen_port: int = JointSDKConfig.listen_port
    server_cert: str = JointSDKConfig.server_cert
    server_key: str = JointSDKConfig.server_key
    client_ca: str = JointSDKConfig.client_ca
    log_dir: str = JointSDKConfig.log_dir
    platform_code: str = JointSDKConfig.platform_code
    hardware_id: str = JointSDKConfig.hardware_id
    login_url: str = JointSDKConfig.login_url
    issue_url: str = JointSDKConfig.issue_url
    http_timeout_ms: int = JointSDKConfig.http_timeout_ms
    sensor_timeout: float = JointSDKConfig.sensor_timeout
    max_sensor_skew: float = JointSDKConfig.max_sensor_skew
    max_source_skew: float | None = JointSDKConfig.max_source_skew
    initial_action_timeout: float = JointSDKConfig.initial_action_timeout
    action_lease: float = JointSDKConfig.action_lease
    writer_progress_timeout: float = JointSDKConfig.writer_progress_timeout
    ready_timeout: float = JointSDKConfig.ready_timeout
    initial_data_timeout: float = JointSDKConfig.initial_data_timeout
    takeoff_max_vel: float | None = JointSDKConfig.takeoff_max_vel
    max_takeoff_dev_rad: float = JointSDKConfig.max_takeoff_dev_rad
    max_command_dev_rad: float = JointSDKConfig.max_command_dev_rad
    max_tracking_error_rad: float = JointSDKConfig.max_tracking_error_rad
    soft_margin: float = JointSDKConfig.soft_margin
    clip_to_limits: bool = JointSDKConfig.clip_to_limits
    hard_limit_tolerance: float = JointSDKConfig.hard_limit_tolerance
    measured_limit_tolerance: float = JointSDKConfig.measured_limit_tolerance
    allowed_fsm: tuple[int, ...] = JointSDKConfig.allowed_fsm
    require_authority_flag: bool = JointSDKConfig.require_authority_flag
    layout_version: int | None = JointSDKConfig.layout_version
    video_queue: str = JointSDKConfig.video_queue
    max_frames: int = JointSDKConfig.max_frames
    max_bytes: int = JointSDKConfig.max_bytes
    strict_video_continuity: bool = JointSDKConfig.strict_video_continuity
    strict_manifest: bool = JointSDKConfig.strict_manifest
    strict_contract: bool = JointSDKConfig.strict_contract
    hold_only: bool = False
    packet_trace: str = ""
    perf_trace: str = ""
    perf_plot: str = ""
    ws_connect_timeout: float = 30.0
    chunk_blend_steps: int = 4
    rtc_warmup_steps: int = 2
    rtc_calibration_steps: int = 5
    rtc_inference_delay: int | None = None
    rtc_execution_horizon: int | None = None
    rtc_blend_steps: int = 5
    rtc_max_wait_s: float = 2.0
    #: Override the client certificate file.
    cert_path: str = JointSDKConfig.cert_path
    #: Override the client private key file.
    key_path: str = JointSDKConfig.key_path
    #: Robot connection TLS mode.
    tls: str = JointSDKConfig.tls
    #: Offline encoder for rollout camera views.
    rollout_video_codec: str = "auto"
    #: Keep raw capture files after successful export.
    rollout_keep_raw: bool = True
    #: Directory for observe-only camera snapshots.
    screenshot_dir: str = ""
    #: Policy control rate in Hz.
    control_frequency: float = JointSDKConfig.control_frequency
    #: Steps to execute from each open-loop chunk.
    open_loop_horizon: int = 10
    #: Ramp from the confirmed hold pose to the first policy target.
    smooth_takeoff: bool = True
    #: Maximum joint speed during the takeoff ramp in rad/s.
    takeoff_ramp_vel: float = 1.0
    #: Maximum joint displacement per tick in radians.
    max_step_rad: float = JointSDKConfig.max_step_rad
    #: Policy request timeout in seconds.
    ws_request_timeout: float = 120.0
    #: Composite video decoder (auto prefers hardware).
    video_decoder: Literal["hevc", "hevc_cuvid", "auto"] = JointSDKConfig.video_decoder
    #: Letterbox cropped camera views to policy input size.
    resize_images: bool = JointSDKConfig.resize_images


@dataclasses.dataclass
class _DailyArgs:
    #: Robot address to connect to.
    address: str = JointSDKConfig.address
    #: Directory containing the robot CA and client credentials.
    pki_dir: str = JointSDKConfig.pki_dir
    #: Certificate environment (TEST or PROD).
    cert_environment: str = JointSDKConfig.cert_environment
    #: Policy server hostname or IP address.
    remote_host: str = "127.0.0.1"
    #: Policy server WebSocket port.
    remote_port: int = 8000
    #: Task instruction sent to the policy.
    prompt: str = "perform the manipulation task"
    #: Send motion commands to the robot.
    publish: bool = JointSDKConfig.publish
    #: Use real-time chunking for playback.
    rtc: bool = False
    #: Enable chassis motion with a 19D policy.
    enable_chassis: bool = JointSDKConfig.enable_chassis
    #: Maximum right, forward (m/s) and yaw (rad/s) speeds.
    chassis_limits: tuple[float, float, float] = JointSDKConfig.chassis_limits
    #: Maximum joint velocity in rad/s.
    max_joint_vel: float = JointSDKConfig.max_joint_vel
    #: Reject unsafe chunks instead of shaping each command.
    strict_guards: bool = JointSDKConfig.strict_guards
    #: Dataset directory for recorded LeRobot episodes.
    record_rollout: str = ""
    #: Inspect robot feedback and cameras without a policy.
    observe_only: bool = JointSDKConfig.observe_only
    #: Playback steps (0 runs until interrupted).
    max_steps: int = 0


@dataclasses.dataclass
class Args(_DailyArgs):
    advanced: AdvancedArgs = dataclasses.field(default_factory=AdvancedArgs)

    def to_sdk_config(self) -> JointSDKConfig:
        options = vars(self) | vars(self.advanced)
        fields = dataclasses.fields(JointSDKConfig)
        return JointSDKConfig(**{field.name: options[field.name] for field in fields if field.name in options})

    def validate(self, *, metadata=None):
        advanced = self.advanced
        if self.observe_only and (self.publish or self.rtc or advanced.hold_only):
            raise ValueError("--observe-only requires read-only mode")
        if advanced.hold_only and (not self.publish or self.rtc):
            raise ValueError("--advanced.hold-only requires --publish")
        if self.max_steps < 0 or advanced.open_loop_horizon < 1 or advanced.chunk_blend_steps < 0:
            raise ValueError("Invalid playback parameters")
        self.to_sdk_config().validate()
        if not 0 < advanced.takeoff_ramp_vel < math.inf:
            raise ValueError("Invalid takeoff ramp velocity")
        if advanced.rollout_video_codec != "auto":
            from examples.teleavatar_v2_sdk.lib.rollout_schema import CODECS

            if advanced.rollout_video_codec not in CODECS:
                raise ValueError("Invalid --advanced.rollout-video-codec")
        if self.record_rollout:
            if self.observe_only or advanced.hold_only:
                raise ValueError("--record-rollout requires policy playback")
            if round(advanced.control_frequency) != advanced.control_frequency:
                raise ValueError("--record-rollout requires an integer control frequency")
        timeouts = (advanced.ws_connect_timeout, advanced.ws_request_timeout, advanced.rtc_max_wait_s)
        if not (0 < self.remote_port < 65536 and all(0 < timeout < math.inf for timeout in timeouts)):
            raise ValueError("Invalid network port or timeout")
        if (
            min(advanced.rtc_warmup_steps, advanced.rtc_calibration_steps, advanced.rtc_blend_steps) < 0
            or (advanced.rtc_inference_delay is not None and advanced.rtc_inference_delay < 0)
            or (advanced.rtc_execution_horizon is not None and advanced.rtc_execution_horizon < 1)
            or (self.rtc and not advanced.rtc_calibration_steps and advanced.rtc_inference_delay is None)
        ):
            raise ValueError("Invalid RTC timing parameters")

        if metadata is None:
            return
        validate_metadata(
            metadata, publish=self.publish, rtc=self.rtc, control_frequency=advanced.control_frequency,
            chassis=self.enable_chassis, strict=advanced.strict_contract,
        )
        horizon = metadata.get("action_horizon")
        if horizon is None:
            return
        if not self.rtc and advanced.open_loop_horizon > horizon:
            raise ValueError("Open-loop horizon exceeds server action_horizon")
        if self.rtc:
            delay, execution = advanced.rtc_inference_delay, advanced.rtc_execution_horizon
            if delay is not None and delay >= horizon:
                raise ValueError("RTC inference delay must leave a free action")
            if execution is not None and not (delay or 0) < execution <= horizon:
                raise ValueError("RTC execution horizon outside handshake bounds")


def main(args):
    args.validate()
    advanced = args.advanced
    interface = TeleavatarV2JointSDKInterface(args.to_sdk_config())
    with DeploymentSession(interface) as session:
        session.arm_rollout(args)
        if advanced.packet_trace:
            interface.video.trace_path = advanced.packet_trace
        interface.connect()
        log_connected(interface.config)
        if not args.observe_only:
            state = interface.wait_for_initial_data()
            log_sensors_ready(interface, state)
        if advanced.hold_only:
            interface.enable_output()
            end = time.monotonic() + 0.25
            while time.monotonic() < end:
                interface.measured()
                time.sleep(0.005)
        elif args.observe_only:
            if advanced.screenshot_dir:
                interface.wait_for_probe_image()
            for i in range(args.max_steps or 1):
                print(interface.probe(advanced.screenshot_dir))
                if i + 1 < args.max_steps:
                    time.sleep(1 / advanced.control_frequency)
        else:
            from openpi_client.websocket_client_policy import WebsocketClientPolicy

            client = WebsocketClientPolicy(
                host=args.remote_host,
                port=args.remote_port,
                connect_timeout=advanced.ws_connect_timeout,
                request_timeout=advanced.ws_request_timeout,
            )
            play(args, session, client)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("openpi_client.rtc").setLevel(logging.WARNING)
    with handle_sigterm():
        main(parse_cli(Args, _DailyArgs, DESCRIPTION))
