#pragma once
#include "robot_cmd_wire.h"
#include "talite_ops.h"
#include "signer.h"
#include <array>
#include <chrono>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace joint {
using Clock = std::chrono::steady_clock;
double monotonic();
std::vector<std::string> offline_contract();
struct SessionInfo {
    enum Flag : uint32_t { LEFT_ARM = 1, RIGHT_ARM = 2, CHASSIS = 4, LIFT = 8, FSM = 16 };
    uint32_t struct_size = sizeof(SessionInfo);
    talite_session_state state = talite_session_state_idle;
    uint64_t generation = 0;
    uint32_t session_epoch = 0, cmd_rate_hz = 100, arm_dof = 7, flags = 0;
};
struct LinkStats {
    uint32_t struct_size = sizeof(LinkStats);
    uint64_t last_state_recv_us = 0, state_frames_received = 0, state_frames_lost = 0;
    uint32_t rtt_us = 0;
    uint64_t cmd_frames_sent = 0, cmd_frames_skipped = 0, cmd_send_failures = 0;
};
struct Config {
    bool joint_only = false, publish = false, chassis = false, pose = false, strict_video_continuity = false,
         require_authority_flag = false, base_lift_only = false;
    // ee_only selects continuous Cartesian control. pose alone is the joint-referenced probe.
    bool ee_only = false, ee_interpolate = true;
    std::array<double, 3> ee_workspace_min{-.8, -.8, -.9}, ee_workspace_max{.8, .8, .8};
    double ee_measured_workspace_tolerance = .05;
    double ee_max_step = .15, ee_max_angle_step = 1., ee_max_speed = 4.5, ee_max_angular_speed = 12.;
    double ee_takeoff_distance = .15, ee_takeoff_angle = 1.;
    std::optional<Pose> ee_right_to_left_pose;
    double ee_min_separation = .08, ee_separation_margin = 0.;
    std::optional<double> ee_max_acceleration, ee_max_angular_acceleration;
    double ee_hold_tolerance_distance = .05, ee_hold_tolerance_angle = .25;
    double ee_max_tracking_distance = .25, ee_max_tracking_angle = 1.2;
    double ee_trigger_min = 0., ee_trigger_max = 1.;
    double lift_limit = 0.5, jog_lease = 0.25;
    std::string video_queue = "gop_fifo";
    size_t max_frames = 16, max_bytes = 16<<20;
    double sensor_timeout = 1.0, max_vel = 4.0, takeoff_vel = 4.0, max_step = .10, soft_margin = 0.0, takeoff = .25, command_deviation = .30, tracking = .35;
    double measured_limit_tolerance = .02;
    double ramp = 1./45, tick = .005, lease = 2.0, progress_timeout = .25, initial_timeout = 5.0;
    std::vector<int> allowed_fsm{0, 4, 7, 8};
    std::array<double, 3> chassis_limits{.1, .1, .2};
    std::optional<Q> joint_lower, joint_upper, joint_vel_limit;
};
struct Connection {
    CertOptions certificates;
    std::string address, log_dir, tls = "mtls", server_cert, server_key, client_ca;
    uint16_t listen_port = 0;
};
struct Snapshot {
    talite_state value{};
    double recv = 0, callback_mono = 0;
};
struct Frame {
    talite_h265_stream_params meta{};
    std::vector<uint8_t> bytes;
    double recv = 0, callback_mono = 0;
    uint32_t epoch = 0;
    uint64_t stream_generation = 0;
};
struct VideoQueueStats {
    size_t queued = 0, bytes = 0;
    uint64_t dropped = 0, resets = 0;
    double last_copy_us = 0;
};
using VideoGeneration = std::array<uint64_t, 2>; // native stream, Python decoder
struct SendWindow {
    std::string phase;
    std::optional<uint64_t> sent, skipped, failures;
    bool regressed = false;
};
struct Drop {
    const char* reason;
    talite_h265_stream_params header;
    double at;
};
struct StopReport {
    std::vector<SendWindow> windows;
    std::optional<uint64_t> first_hold_sent;
    bool local_latched = false, commands_attempted = false, complete = false, interrupted = false;
    std::optional<bool> robot_confirmed; // No per-domain acknowledgement in ABI v1.1.
    uint64_t cmd_frames_delta = 0;
    std::vector<std::string> retry_errors; // Failed staging attempts before the final outcome.
    std::vector<std::string> errors;
};
class TaliteClient {
public:
    explicit TaliteClient(Config = {}, TaliteOps = {});
    ~TaliteClient() noexcept;
    TaliteClient(const TaliteClient&) = delete;
    void connect(const Connection&);
    bool wait_ready(int timeout_ms);
    void request_cancel();
    Snapshot state() const;
    Snapshot raw_state() const;
    SessionInfo session_info();
    LinkStats link_stats();
    talite_video_stats video_stats();
    VideoQueueStats queue_stats() const;
    std::vector<std::string> events();
    std::optional<Frame> take_video_frame(int timeout_ms);
    uint64_t admit(uint32_t epoch, uint64_t seq, uint64_t session_generation, double remaining,
                   VideoGeneration video, bool joint_only, double sampled_at);
    void refresh_health(double remaining, VideoGeneration video, double sampled_at);
    void decoder_reset(uint64_t generation);
    void start_feedback();
    std::pair<bool, std::vector<Snapshot>> drain_feedback();
    std::vector<Drop> video_drops();
    bool confirm(uint64_t generation);
    void submit(uint64_t generation, const Intent&, double remaining_s, double issued_mono);
    void submit_pose(uint64_t generation, Poses poses, std::array<double, 2> grip, double remaining_s, double issued_mono);
    Poses last_pose_command() const;
    void start_base_lift();
    void set_base_lift(double vx, double vy, double wz, bool lift_enable, double lift_trigger, double lease_s);
    void stop_base_lift_motion();
    Q last_command() const;
    bool target_reached() const;
    bool latched() const;
    StopReport safe_stop(int timeout_ms = 1000);
    StopReport close(int timeout_ms = 1500);
    struct Core;
private:
    std::shared_ptr<Core> p;
};
}
