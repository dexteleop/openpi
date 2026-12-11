#include "talite_client.h"
#include "joint_bounds.h"
#include "robot_state_decoder.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <future>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>

namespace joint {
using namespace std::chrono_literals;
using Lock = std::unique_lock<std::timed_mutex>;
double monotonic() {
    return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}
namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}
std::string joint_label(size_t i) {
    return "joint=" + std::to_string(i) + " [" + (i < 7 ? "l_joint" : "r_joint") + std::to_string(i % 7 + 1) + "]";
}
void check_delta(const char* message, size_t i, double delta, double limit, double tolerance = 0.) {
    if (!(delta <= limit + tolerance))
        throw std::runtime_error(std::string(message) + " (" + joint_label(i) + ", delta=" +
                                 std::to_string(delta) + ", limit=" + std::to_string(limit) + ")");
}
std::string state_details(const talite_state& s) {
    return " (seq=" + std::to_string(s.seq) + ", fsm=" + std::to_string(s.fsm) +
           ", authority=" + std::to_string(s.authority_active) + ", fault=" + std::to_string(s.fault_active) +
           ", machine_error=" + std::to_string(s.machine_error_code) + ", epoch=" + std::to_string(s.session_epoch) + ")";
}
void check(talite_result rc, const char* op) {
    if (rc != talite_result_success) throw std::runtime_error(std::string(op) + " rc=" + std::to_string(rc));
}
std::mutex slot_mutex;
std::shared_ptr<TaliteClient::Core> sink;
bool retired = false;
constexpr std::array<talite_side, 2> sides{talite_side_left, talite_side_right};
constexpr auto both_ee = TALITE_STATE_SRC_LEFT_EE | TALITE_STATE_SRC_RIGHT_EE;
bool fresh_joint(const talite_state& s, talite_side side) {
    const auto& joint = s.arm[side].joint;
    return (s.fresh_mask & (64u << side)) && joint.fresh && joint.dof == 7;
}
constexpr uint64_t required_endpoint_ticks = 3; // First endpoint and two complete repeats.
void positive(double v, const char* name) {
    require(std::isfinite(v) && v>0, name);
}
template <class Predicate>
void wait_sliced(std::condition_variable_any& cv, Lock& lock, int timeout_ms, Predicate done) {
    const auto end = Clock::now() + std::chrono::milliseconds(timeout_ms);
    while (!done() && Clock::now() < end) {
        cv.wait_until(lock, std::min(end, Clock::now() + 50ms));
    }
}
double arrival(double now, uint64_t sdk_us) {
    if (!sdk_us) return now;
    double sdk = sdk_us*1e-6;
    return sdk <= now+.001 ? std::min(sdk, now) : 0; // future receive time invalidates sample
}
double quat_dot(const Pose& a, const Pose& b) {
    return std::inner_product(a.begin()+3, a.end(), b.begin()+3, 0.);
}
void normalize(Pose& p) {
    double norm = std::sqrt(quat_dot(p, p));
    require(std::isfinite(norm) && std::abs(norm-1.) <= 1e-2, "EE quaternion is not unit length");
    for (size_t j = 3; j < 7; ++j) p[j] /= norm;
}
double distance(const Pose& a, const Pose& b) {
    return std::hypot(a[0]-b[0], a[1]-b[1], a[2]-b[2]);
}
double angle(const Pose& a, const Pose& b) {
    // Chord length is accurate even for tiny rotations where acos(dot) loses precision.
    double chord2 = 0;
    const double sign = quat_dot(a, b) < 0 ? -1. : 1.;
    for (size_t j = 3; j < 7; ++j) {
        const double d = a[j]-sign*b[j];
        chord2 += d*d;
    }
    return 4 * std::asin(std::min(1., .5*std::sqrt(chord2)));
}
using Vec3 = std::array<double, 3>;
Vec3 xyz(const Pose& p) { return {p[0], p[1], p[2]}; }
Vec3 imag(const Pose& p) { return {p[3], p[4], p[5]}; }
Vec3 operator+(Vec3 a, Vec3 b) { return {a[0]+b[0], a[1]+b[1], a[2]+b[2]}; }
Vec3 operator-(Vec3 a, Vec3 b) { return {a[0]-b[0], a[1]-b[1], a[2]-b[2]}; }
Vec3 operator*(double k, Vec3 a) { return {k*a[0], k*a[1], k*a[2]}; }
double dot(Vec3 a, Vec3 b) { return std::inner_product(a.begin(), a.end(), b.begin(), 0.); }
Vec3 cross(Vec3 a, Vec3 b) {
    return {a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]};
}
Vec3 rotate(const Pose& frame, Vec3 v) {
    const auto q = imag(frame);
    return v + 2.*cross(q, frame[6]*v + cross(q, v));
}
// Rotation vector of end * conjugate(start), expressed in the parent frame.
Vec3 rotation_delta(const Pose& start, const Pose& end) {
    const auto a = imag(start), b = imag(end);
    const auto v = start[6]*b - end[6]*a + cross(a, b);
    const double len = std::sqrt(dot(v, v)), w = quat_dot(start, end);
    if (len == 0) return {};
    return (std::copysign(2.*std::atan2(len, std::abs(w)), w)/len)*v;
}
double edge_distance2(Vec3 origin, Vec3 direction) {
    const double length2 = dot(direction, direction);
    const double t = length2 ? std::clamp(-dot(origin, direction)/length2, 0., 1.) : 0.;
    auto residual = origin + t*direction;
    return dot(residual, residual);
}
bool same_ee_pose(const talite_pose& a, const talite_pose& b) {
    for (size_t j = 0; j < 3; ++j)
        if (!std::isfinite(a.position[j]) || a.position[j] != b.position[j]) return false;
    auto norm = [](const talite_pose& p) {
        return std::sqrt(std::inner_product(p.orientation, p.orientation+4, p.orientation, 0.));
    };
    const double na = norm(a), nb = norm(b);
    if (!(std::isfinite(na) && std::isfinite(nb) && std::abs(na-1.) <= 1e-2 && std::abs(nb-1.) <= 1e-2)) return false;
    return std::abs(std::inner_product(a.orientation, a.orientation+4, b.orientation, 0.))/(na*nb) >= 1.-1e-5;
}
double linear(double a, double b, double t) {
    // Keep a constant coordinate exact, including a TCP or trigger at its configured bound.
    return std::clamp((1-t)*a+t*b, std::min(a,b), std::max(a,b));
}
Pose interpolate(const Pose& a, const Pose& b, double t) {
    Pose result;
    for (size_t j = 0; j < 3; ++j) result[j] = linear(a[j], b[j], t);
    double dot = quat_dot(a, b);
    double left = 1-t, right = t;
    if (std::abs(dot) < .999999) {
        const double theta = std::acos(std::abs(dot));
        left = std::sin((1-t)*theta)/std::sin(theta);
        right = std::sin(t*theta)/std::sin(theta);
    }
    if (dot < 0) right = -right;
    for (size_t j = 3; j < 7; ++j) result[j] = left*a[j]+right*b[j];
    normalize(result);
    return result;
}

}
struct TaliteClient::Core {
    Config cfg;
    TaliteOps ops;
    Q j_lower = lower, j_upper = upper, j_vel = vel_limit;
    // Nested locking is only mu -> video_mu. Video callbacks never acquire mu.
    std::timed_mutex mu, io, lifecycle, video_mu;
    std::condition_variable_any video_cv;
    std::atomic<bool> stopped{false}, cancelled{false}, close_requested{false};
    std::atomic<uint64_t> stream_generation{0};
    std::atomic<uint32_t> current_epoch{0};
    uint64_t decoder_generation = 0;
    VideoGeneration admitted_video{};
    double sensor_health_deadline = 0, initial_action_deadline = 0;
    double action_lease_deadline = 0, observation_deadline = 0;
    std::atomic<double> last_video_recv{0};
    unsigned stable_authority = 0;
    bool collecting_feedback = false, feedback_gap = false, state_corrupted = false;
    std::vector<Snapshot> feedback_batch;
    std::array<Drop, 128> drops{};
    size_t drop_head = 0, drop_count = 0;
    std::condition_variable_any cv;
    std::promise<void> teardown_signal;
    std::shared_future<void> teardown_done = teardown_signal.get_future().share();
    TALITE_CONTEXT ctx = nullptr;
    std::unique_ptr<Signer> signer;
    std::filesystem::path pinned_pki;
    std::atomic<bool> accepting{false};
    bool started = false, closing = false, closed = false, dialed = false;
    bool active = false, confirmed = false;
    uint8_t commanded = 0;
    uint64_t command_sequence = 0;
    std::optional<Intent> sent_arm_target;
    bool jog_lift_enable = false;
    std::array<double, 3> jog_chassis{};
    double jog_lift_trigger = 0, jog_deadline = 0;
    uint64_t gen = 1, hold_seq = 0, rev = 0;
    uint32_t epoch = 0, state_epoch = 0;
    double progress = 0, last_tick = 0, ramp_left = 0;
    Intent goal;
    Q last{};
    Poses last_poses{};
    Intent ee_ramp_start;
    double ee_submitted_at = 0, ee_waypoint_interval = 0, ee_command_time = 0, ee_stationary_time = 0;
    std::optional<uint64_t> staged_revision;
    bool previous_send_stalled = false;
    struct Velocity { Vec3 linear{}, angular{}; };
    using Velocities = std::array<Velocity, 2>;
    Velocities ee_velocity{}, sending_velocity{};
    std::optional<Poses> sending_poses;
    double sending_deadline = 0;
    uint64_t endpoint_ticks_confirmed = 0;
    Snapshot snapshot, raw_snapshot;
    SessionInfo session;
    LinkStats link;
    double first_hold_observed_at = 0;
    double last_joint_hold_sample = 0;
    uint64_t last_sample_time_us = 0;
    double sample_time_progress_mono = 0;
    // S100's 45 Hz FK node can transiently clear fresh_mask bits 0/1 for a single 50 Hz 0x33 frame.
    // Cache the latest fresh EE poses and only latch "Stale EE feedback" after sensor_timeout.
    std::optional<Poses> last_fresh_ee;
    std::array<std::optional<talite_arm_joint_state>, 2> last_fresh_joint;
    std::array<double, 2> last_joint_fresh_mono{0, 0};
    double last_ee_fresh_mono = 0, last_chassis_fresh_mono = 0, last_lift_fresh_mono = 0;
    std::deque<Frame> frames;
    VideoQueueStats queue;
    bool have_video = false, need_key = true, have_state = false;
    uint64_t cancellations = 0;
    uint64_t video_seq = 0;
    uint32_t video_epoch = 0;
    std::deque<std::string> messages;
    StopReport report;
    explicit Core(Config c, TaliteOps f):cfg(std::move(c)), ops(f) {
        if (cfg.ee_only) {
            require(!cfg.chassis && !cfg.base_lift_only, "EE control requires exclusive arm targets");
            for (size_t j = 0; j < 3; ++j) {
                require(std::isfinite(cfg.ee_workspace_min[j]) && std::isfinite(cfg.ee_workspace_max[j]) &&
                        cfg.ee_workspace_min[j] < cfg.ee_workspace_max[j], "Invalid EE workspace");
            }
            for (double limit : {cfg.ee_max_step, cfg.ee_max_angle_step, cfg.ee_max_speed, cfg.ee_max_angular_speed,
                                 cfg.ee_max_tracking_distance, cfg.ee_max_tracking_angle, cfg.ee_min_separation,
                                 cfg.ee_hold_tolerance_distance, cfg.ee_hold_tolerance_angle,
                                 cfg.ee_takeoff_distance, cfg.ee_takeoff_angle}) positive(limit, "Invalid EE limit");
            require(std::isfinite(cfg.ee_measured_workspace_tolerance) && cfg.ee_measured_workspace_tolerance >= 0,
                    "Invalid EE measured workspace tolerance");
            for (auto cap : {cfg.ee_max_acceleration, cfg.ee_max_angular_acceleration})
                if (cap) positive(*cap, "Invalid EE acceleration limit");
            require(std::isfinite(cfg.ee_separation_margin) && cfg.ee_separation_margin >= 0, "Invalid EE separation margin");
            if (cfg.ee_right_to_left_pose) {
                auto& frame = *cfg.ee_right_to_left_pose;
                require(std::all_of(frame.begin(), frame.end(), [](double x){ return std::isfinite(x); }), "Invalid EE frame");
                const double norm = std::sqrt(quat_dot(frame, frame));
                require(std::isfinite(norm) && norm >= 1e-6, "Invalid EE frame quaternion");
                for (size_t j = 3; j < 7; ++j) frame[j] /= norm;
            }
            require(cfg.ee_trigger_min >= 0 && cfg.ee_trigger_min <= .1 &&
                    cfg.ee_trigger_max >= .1 && cfg.ee_trigger_max <= 1, "EE trigger range must include neutral");
        } else {
            if (cfg.joint_lower) j_lower = *cfg.joint_lower;
            if (cfg.joint_upper) j_upper = *cfg.joint_upper;
            if (cfg.joint_vel_limit) j_vel = *cfg.joint_vel_limit;
            for (size_t i = 0; i < 14; ++i) {
                require(std::isfinite(j_lower[i]) && std::isfinite(j_upper[i]) && j_lower[i] < j_upper[i], "Invalid joint limits");
                positive(j_vel[i], "Invalid joint velocity limits");
            }
            require(cfg.soft_margin >= 0 && std::isfinite(cfg.soft_margin), "Invalid joint margin");
            require(cfg.measured_limit_tolerance >= 0 && std::isfinite(cfg.measured_limit_tolerance), "Invalid measured limit tolerance");
            for (size_t i = 0; i < 14; ++i) require(j_upper[i] - j_lower[i] > 2 * cfg.soft_margin, "Invalid soft joint margin");
            for (double v : {cfg.max_vel, cfg.takeoff_vel, cfg.max_step, cfg.takeoff, cfg.command_deviation, cfg.tracking})
                positive(v, "Invalid joint limit");
        }
        for (double v : {cfg.tick, cfg.ramp, cfg.lease, cfg.sensor_timeout, cfg.progress_timeout, cfg.initial_timeout})
            positive(v, "Invalid motion timing");
        session.cmd_rate_hz = static_cast<uint32_t>(std::clamp(std::round(1./cfg.tick), 1., double(UINT32_MAX)));
        require(cfg.tick <= cfg.ramp && cfg.tick <= .05 && cfg.ramp <= 1 && cfg.max_frames && cfg.max_bytes, "Invalid worker bounds");
        require(cfg.video_queue == "gop_fifo" || cfg.video_queue == "latest_keyframe", "Invalid video_queue");
        require(!cfg.allowed_fsm.empty(), "Empty FSM whitelist");
        for (int f : cfg.allowed_fsm) {
            require(f >= 0 && f <= 8 && f != talite_fsm_error && f != talite_fsm_left_arm_only && f != talite_fsm_right_arm_only,
                    "Unsafe FSM whitelist");
        }
        for (double v : cfg.chassis_limits) positive(v, "Invalid chassis limits");
        require(std::isfinite(cfg.lift_limit) && cfg.lift_limit > 0 && cfg.lift_limit <= 1.0, "Invalid lift limit");
        positive(cfg.jog_lease, "Invalid jog lease");
    }
    void latch(const std::string& why = {}) {
        if (!report.local_latched) {
            ++gen;
            stopped = true;
            video_cv.notify_all();
            report.local_latched = true;
            if (!why.empty()) report.errors.push_back(why);
        }
        cv.notify_all();
    }
    void note_video(const talite_h265_stream_params& f, const char* reason, double at) {
        auto& entry = drops[drop_head];
        entry = {reason, f, at};
        entry.header.data = nullptr;
        drop_head = (drop_head+1) % drops.size();
        drop_count = std::min(drops.size(), drop_count+1);
    }
    void drop(const talite_h265_stream_params& f, const char* reason, double at) {
        note_video(f, reason, at);
        ++queue.dropped;
    }
    void reset_video(const char* why) { // video_mu held
        for (auto& f : frames) drop(f.meta, why, f.callback_mono);
        frames.clear();
        queue.bytes = 0;
        queue.resets = ++stream_generation;
        need_key = true;
        last_video_recv = 0;
        cv.notify_all();
    }
    void video(const talite_h265_stream_params& f, double now) {
        if (cfg.joint_only || !accepting || stopped) return;
        auto ep = current_epoch.load();
        Frame copy;
        bool valid = f.size && f.data && f.size <= cfg.max_bytes && f.source == TALITE_VIDEO_SOURCE_COMPOSITE;
        bool filtered = cfg.video_queue == "latest_keyframe" && !f.key_frame;
        if (valid && !filtered) copy.bytes.assign(f.data, f.data+f.size);
        Lock lock(video_mu);
        if (!accepting || stopped) return;
        if (ep != current_epoch) {
            drop(f, "old_epoch", now);
            return;
        }
        if (have_video && (video_seq+1 != f.sequence || ep != video_epoch)) {
            note_video(f, "sequence_or_epoch", now);
            reset_video("sequence_or_epoch");
        }
        have_video = true;
        video_seq = f.sequence;
        video_epoch = ep;
        if (!valid) {
            reset_video("invalid_packet");
            drop(f, "invalid_packet", now);
            return;
        }
        if (filtered) {
            drop(f, "keyframe_filter", now);
            return;
        }
        if (frames.size() >= cfg.max_frames || queue.bytes > cfg.max_bytes-f.size ||
            (cfg.video_queue == "latest_keyframe" && !frames.empty())) reset_video("queue_overflow");
        if (need_key && !f.key_frame) {
            drop(f, "waiting_for_key", now);
            return;
        }
        copy.meta = f;
        copy.meta.data = nullptr;
        copy.callback_mono = now;
        copy.recv = arrival(now, f.recv_time_us);
        last_video_recv = copy.recv;
        copy.epoch = ep;
        copy.stream_generation = queue.resets;
        frames.push_back(std::move(copy));
        queue.bytes += f.size;
        need_key = false;
        queue.last_copy_us = (monotonic()-now)*1e6;
        video_cv.notify_all();
    }
    void on_state(const talite_state& s, double now) {
        Lock lock(mu);
        if (!accepting) return;
        raw_snapshot = {s, arrival(now, s.recv_time_us), now};
        ++link.state_frames_received;
        link.last_state_recv_us = s.recv_time_us ? s.recv_time_us : static_cast<uint64_t>(now * 1e6);
        auto& old = snapshot.value;
        const bool observe_restart = !cfg.publish && s.session_epoch == 0 && s.seq < old.seq;
        const bool same_epoch = have_state && s.session_epoch == old.session_epoch && !observe_restart;
        if (!same_epoch) {
            last_sample_time_us = 0;
            last_fresh_ee.reset();
            last_ee_fresh_mono = 0;
            last_fresh_joint = {};
            last_joint_fresh_mono = {};
        }
        if (cfg.publish && (active || s.sample_time_us) && s.sample_time_us < last_sample_time_us)
            latch("Robot sample clock regressed: sample=" + std::to_string(s.sample_time_us) +
                  ", previous=" + std::to_string(last_sample_time_us));
        if (same_epoch && s.seq <= old.seq) {
            bool conflict = s.struct_size != old.struct_size || s.authority_active != old.authority_active || s.fault_active != old.fault_active ||
                s.machine_error_code != old.machine_error_code || s.fsm != old.fsm || s.fresh_mask != old.fresh_mask;
            for (auto side : sides) {
                const auto& a = s.arm[side];
                const auto& b = old.arm[side];
                conflict |= a.last_reject != b.last_reject || a.last_reject_cmd_seq != b.last_reject_cmd_seq;
                if (cfg.ee_only || cfg.pose) conflict |= !same_ee_pose(a.ee, b.ee);
                if (!cfg.ee_only) {
                    conflict |= a.joint.fresh != b.joint.fresh || a.joint.dof != b.joint.dof || a.tracking_error != b.tracking_error ||
                        !std::equal(std::begin(a.joint.position), std::end(a.joint.position), b.joint.position) ||
                        !std::equal(std::begin(a.joint.velocity), std::end(a.joint.velocity), b.joint.velocity) ||
                        !std::equal(std::begin(a.joint.effort), std::end(a.joint.effort), b.joint.effort);
                }
            }
            if (s.seq < old.seq || conflict) {
                feedback_gap = true;
                state_corrupted = true;
                if (cfg.publish) latch("Regressed or contradictory state sequence: previous=" +
                                       std::to_string(old.seq) + state_details(s));
            }
            return;
        }
        if (!same_epoch) {
            Lock video_lock(video_mu);
            if (have_state) {
                ++session.generation;
                feedback_gap = true;
            }
            session.session_epoch = s.session_epoch;
            session.flags = 0;
            current_epoch = s.session_epoch;
            if (have_state || have_video) reset_video("session_epoch");
            if (active) latch("Session epoch changed: previous=" + std::to_string(old.session_epoch) + state_details(s));
        }
        bool sequence_gap = same_epoch && s.seq != old.seq+1;
        if (sequence_gap) link.state_frames_lost += s.seq - old.seq - 1;
        // Capabilities accumulate from observed domains within this epoch. Freshness is checked per command.
        if (s.fresh_mask & (TALITE_STATE_SRC_LEFT_JOINTS | TALITE_STATE_SRC_LEFT_EE)) session.flags |= SessionInfo::LEFT_ARM;
        if (s.fresh_mask & (TALITE_STATE_SRC_RIGHT_JOINTS | TALITE_STATE_SRC_RIGHT_EE)) session.flags |= SessionInfo::RIGHT_ARM;
        if ((s.fresh_mask & TALITE_STATE_SRC_CHASSIS) || s.chassis.enabled) session.flags |= SessionInfo::CHASSIS;
        if ((s.fresh_mask & TALITE_STATE_SRC_LIFT) || s.lift.enabled) session.flags |= SessionInfo::LIFT;
        if (s.fsm != talite_fsm_unspecified) session.flags |= SessionInfo::FSM;
        have_state = true;
        const bool advancing_sample = s.sample_time_us > last_sample_time_us;
        snapshot = raw_snapshot;
        if (advancing_sample) {
            last_sample_time_us = s.sample_time_us;
            sample_time_progress_mono = snapshot.recv;
        }
        if (s.fresh_mask & TALITE_STATE_SRC_CHASSIS) last_chassis_fresh_mono = snapshot.recv;
        if (s.fresh_mask & TALITE_STATE_SRC_LIFT) last_lift_fresh_mono = snapshot.recv;
        for (auto side : sides) {
            if (fresh_joint(s, side)) {
                last_fresh_joint[side] = s.arm[side].joint;
                last_joint_fresh_mono[side] = snapshot.recv;
            }
        }
        const bool fresh_bimanual_ee = (s.fresh_mask & both_ee) == both_ee;
        if (cfg.ee_only && fresh_bimanual_ee) {
            try {
                Poses fresh;
                for (auto side : sides) {
                    auto& p = fresh[side];
                    std::copy_n(s.arm[side].ee.position, 3, p.begin());
                    std::copy_n(s.arm[side].ee.orientation, 4, p.begin()+3);
                    workspace(p, cfg.ee_measured_workspace_tolerance);
                    normalize(p);
                }
                last_fresh_ee = fresh;
                last_ee_fresh_mono = snapshot.recv;
            } catch (const std::exception&) {
                // Invalid EE pose payload will be caught by ee_feedback() immediately below.
            }
        }
        if (cfg.publish && !cfg.base_lift_only &&
            (s.fault_active || s.machine_error_code || s.arm[0].last_reject || s.arm[1].last_reject))
            latch("Fault or rejected command in state callback: left_reject=" + std::to_string(s.arm[0].last_reject) +
                  ", right_reject=" + std::to_string(s.arm[1].last_reject) + state_details(s));
        if (cfg.publish && cfg.base_lift_only && (s.fault_active || s.machine_error_code))
            latch("Fault in base/lift state callback" + state_details(s));
        if (active && !cfg.base_lift_only && !report.local_latched) {
            try {
                const bool authority = confirmed || stable_authority > 0;
                bool new_hold_sample = true;
                bool held = report.first_hold_sent && snapshot.recv > first_hold_observed_at &&
                                  s.seq > hold_seq && (!cfg.require_authority_flag || s.authority_active == 1);
                if (cfg.ee_only) {
                    auto measured = check_ee_tracking(now, authority);
                    if (!confirmed) held = held && fresh_bimanual_ee && last_ee_fresh_mono > first_hold_observed_at &&
                        within(measured, last_poses, cfg.ee_hold_tolerance_distance, cfg.ee_hold_tolerance_angle);
                } else {
                    auto measured = feedback(now, authority);
                    if (held) bounds(last, measured, last, 0);
                    if (held && !confirmed) {
                        // Each hold confirmation needs new measurements from both arms.
                        new_hold_sample = std::min(last_joint_fresh_mono[0], last_joint_fresh_mono[1]) >
                                          std::max(first_hold_observed_at, last_joint_hold_sample);
                        if (new_hold_sample) last_joint_hold_sample = snapshot.recv;
                    }
                }
                if (held && new_hold_sample) {
                    stable_authority = sequence_gap ? 1u : std::min(2u, stable_authority+1);
                } else if (!confirmed && (!held || sequence_gap)) stable_authority = 0;
            } catch (const std::exception& e) { latch(e.what()); }
        }
        if (collecting_feedback) {
            if (feedback_batch.size() == 128) {
                feedback_gap = true;
                feedback_batch.clear();
            }
            feedback_batch.push_back(snapshot);
        }
        cv.notify_all();
    }
    void error(int code, const char* text) {
        Lock lock(mu);
        if (!accepting) return;
        session.state = talite_session_state_fault;
        std::string msg = "error "+std::to_string(code)+" "+(text?text:"");
        if (messages.size() >= 64) messages.pop_front();
        messages.push_back(msg);
        latch(msg);
        Lock video_lock(video_mu);
        reset_video("session_event");
    }
    void fresh_state(double now) const {
        require(snapshot.recv > 0 && now-snapshot.recv <= cfg.sensor_timeout, "Stale state");
        require(!last_sample_time_us || now-sample_time_progress_mono <= cfg.sensor_timeout, "Frozen robot sample clock");
    }
    void validate_state(double now, bool authority) const {
        const auto& sample = snapshot;
        const auto& s = sample.value;
        fresh_state(now);
        if (s.struct_size != sizeof(s))
            throw std::runtime_error("Invalid state size: received=" + std::to_string(s.struct_size) +
                                     ", expected=" + std::to_string(sizeof(s)));
        if (s.session_epoch != state_epoch || (s.session_epoch != 0 && s.session_epoch != epoch) ||
            s.fault_active || s.machine_error_code)
            throw std::runtime_error("Invalid session or faulted state" + state_details(s) +
                                     ", state_epoch=" + std::to_string(state_epoch) + ", session_epoch=" + std::to_string(epoch));
        if (std::find(cfg.allowed_fsm.begin(), cfg.allowed_fsm.end(), s.fsm) == cfg.allowed_fsm.end())
            throw std::runtime_error("Dual-arm FSM" + state_details(s));
        if (authority && cfg.require_authority_flag && s.authority_active != 1)
            throw std::runtime_error("Authority lost" + state_details(s));
    }
    void workspace(const Pose& pose, double tolerance = 0.) const {
        for (size_t j = 0; j < 3; ++j)
            require(pose[j] >= cfg.ee_workspace_min[j] - tolerance && pose[j] <= cfg.ee_workspace_max[j] + tolerance,
                    "EE workspace exceeded");
    }
    Poses ee_feedback(double now, bool authority) const {
        validate_state(now, authority);
        const auto& s = snapshot.value;
        for (auto side : sides) require(!s.arm[side].last_reject, "Rejected EE target");
        if ((s.fresh_mask & both_ee) != both_ee) {
            require(last_fresh_ee && last_ee_fresh_mono > 0 && now - last_ee_fresh_mono <= cfg.sensor_timeout,
                    "Stale EE feedback");
            return *last_fresh_ee;
        }
        Poses measured;
        for (auto side : sides) {
            const auto& arm = s.arm[side];
            auto& p = measured[side];
            std::copy_n(arm.ee.position, 3, p.begin());
            std::copy_n(arm.ee.orientation, 4, p.begin()+3);
            if (cfg.ee_only) workspace(p, cfg.ee_measured_workspace_tolerance);
            normalize(p);
        }
        return measured;
    }
    void clearance(const Poses& from, const Poses& to) const {
        if (!cfg.ee_right_to_left_pose) return;
        const auto& frame = *cfg.ee_right_to_left_pose;
        const auto r = xyz(from[0]) - (rotate(frame, xyz(from[1])) + xyz(frame));
        const auto u = xyz(to[0]) - xyz(from[0]);
        const auto v = rotate(frame, xyz(to[1]) - xyz(from[1]));
        const double limit = cfg.ee_min_separation + cfg.ee_separation_margin;
        const auto message = "TCP path violates minimum arm separation";
        // Independently moving TCPs: minimize |r + s*u - t*v| on all four
        // edges, then at the interior closest points of the supporting lines.
        const auto back = -1.*v;
        require(std::min({edge_distance2(r,u), edge_distance2(r-v,u),
                          edge_distance2(r,back), edge_distance2(r+u,back)}) >= limit*limit, message);
        const auto n = cross(u, v);
        const double det = dot(n, n);
        if (det > 0) {
            const double s = dot(cross(v,r),n)/det, t = dot(cross(u,r),n)/det;
            if (0 < s && s < 1 && 0 < t && t < 1)
                require(std::pow(dot(r,n), 2) >= limit*limit*det, message);
        }
    }
    static bool within(const Poses& a, const Poses& b, double metres, double radians) {
        for (auto side : sides)
            if (distance(a[side], b[side]) > metres || angle(a[side], b[side]) > radians) return false;
        return true;
    }
    void staging_clearance(const Poses& measured, const Poses& previous, const Poses& next) const {
        // Allow for independent arm progress between measured and commanded poses.
        const Poses mixed{next[0], previous[1]};
        clearance(previous, next);
        clearance(measured, mixed);
        clearance(previous, mixed);
        clearance(mixed, next);
    }
    void track(const Poses& poses, const Poses& measured) const {
        clearance(measured, poses);
        require(within(poses, measured, cfg.ee_max_tracking_distance, cfg.ee_max_tracking_angle), "EE tracking deviation");
    }
    Poses check_ee_tracking(double now, bool authority) const {
        auto measured = ee_feedback(now, authority);
        track(last_poses, measured);
        track(*goal.poses, measured);
        if (sending_poses) {
            require(now < sending_deadline, "In-flight EE intent expired");
            track(*sending_poses, measured);
            staging_clearance(measured, last_poses, *sending_poses);
        }
        return measured;
    }
    bool within_speed(const Poses& from, const Poses& to, double dt) const {
        return within(from, to, cfg.ee_max_speed*dt+1e-10, cfg.ee_max_angular_speed*dt+1e-10);
    }
    void ee_bounds(const Poses& from, const Poses& to, double dt) const {
        require(within(from, to, cfg.ee_max_step, cfg.ee_max_angle_step), "EE step exceeded");
        require(within_speed(from, to, dt), "EE speed exceeded");
    }
    void check_takeoff(const Poses& measured, const Poses& target) const {
        if (staged_revision.value_or(0) == 0)
            require(within(measured, target, cfg.ee_takeoff_distance, cfg.ee_takeoff_angle), "Measured EE takeoff step exceeded");
    }
    Velocities check_acceleration(const Poses& from, const Poses& to, double travel_dt, double accel_dt) const {
        Velocities next{};
        if (!cfg.ee_max_acceleration && !cfg.ee_max_angular_acceleration) return next;
        require(travel_dt > 0 && accel_dt > 0, "Invalid EE command interval");
        auto check_cap = [&](Vec3 delta_v, std::optional<double> cap) {
            if (cap) require(std::sqrt(dot(delta_v, delta_v)) <= *cap*accel_dt+1e-10, "EE acceleration exceeded");
        };
        for (auto side : sides) {
            auto& velocity = next[side];
            velocity.linear = (1./travel_dt)*(xyz(to[side]) - xyz(from[side]));
            velocity.angular = (1./travel_dt)*rotation_delta(from[side], to[side]);
            const auto& previous = sending_poses ? sending_velocity[side] : ee_velocity[side];
            check_cap(velocity.linear - previous.linear, cfg.ee_max_acceleration);
            check_cap(velocity.angular - previous.angular, cfg.ee_max_angular_acceleration);
        }
        return next;
    }
    double ee_fraction(double now) const {
        return rev && cfg.ee_interpolate ? std::clamp((now-ee_submitted_at)/cfg.ramp, 0., 1.) : 1.;
    }
    Intent ee_sample(double fraction) const {
        Intent cmd = goal;
        for (auto side : sides) {
            (*cmd.poses)[side] = interpolate((*ee_ramp_start.poses)[side], (*goal.poses)[side], fraction);
            cmd.grip[side] = linear(ee_ramp_start.grip[side], goal.grip[side], fraction);
        }
        return cmd;
    }
    Q feedback(double now, bool authority) const {
        validate_state(now, authority);
        const auto& s = snapshot.value;
        Q q{};
        for (auto side : sides) {
            const auto& a = s.arm[side];
            const auto* joint = &a.joint;
            if (!fresh_joint(s, side)) {
                require(last_fresh_joint[side] && last_joint_fresh_mono[side] > 0 &&
                        now - last_joint_fresh_mono[side] <= cfg.sensor_timeout, "Joint feedback unavailable");
                joint = &*last_fresh_joint[side];
            }
            if (a.last_reject) {
                throw std::runtime_error("Arm rejected target, reason=" + std::to_string(a.last_reject) +
                                         " cmd_seq=" + std::to_string(a.last_reject_cmd_seq));
            }
            if ((s.fresh_mask & (256u << side)) &&
                !(std::isfinite(a.tracking_error) && std::abs(a.tracking_error) <= cfg.tracking))
                throw std::runtime_error(std::string("Tracking error (side=") + (side == talite_side_left ? "left" : "right") +
                                         ", tracking_error=" + std::to_string(a.tracking_error) +
                                         ", limit=" + std::to_string(cfg.tracking) + ")");
            for (size_t j = 0; j<7; ++j) {
                size_t i = side*7+j;
                q[i] = joint->position[j];
                const double lo = j_lower[i] - cfg.measured_limit_tolerance;
                const double hi = j_upper[i] + cfg.measured_limit_tolerance;
                if (!std::isfinite(q[i]) || q[i] < lo || q[i] > hi ||
                    !std::isfinite(joint->velocity[j]) || !std::isfinite(joint->effort[j])) {
                    throw std::runtime_error("Invalid measured joint (joint=" + std::to_string(i) +
                        ", value=" + std::to_string(q[i]) + ", limit=[" + std::to_string(lo) + ", " +
                        std::to_string(hi) + "], velocity=" + std::to_string(joint->velocity[j]) +
                        ", effort=" + std::to_string(joint->effort[j]) + ")");
                }
            }
        }
        return q;
    }


    void bounds(const Q& q, const Q& measured, const Q& from, double dt) const {
        for (size_t i = 0; i<q.size(); ++i) {
            const double lo = j_lower[i]+cfg.soft_margin, hi = j_upper[i]-cfg.soft_margin;
            if (!(q[i] >= lo && q[i] <= hi))
                throw std::runtime_error("Joint limit (" + joint_label(i) + ", value=" + std::to_string(q[i]) +
                                         ", limit=[" + std::to_string(lo) + ", " + std::to_string(hi) + "])");
            const double step_limit = std::min(cfg.max_step, std::min(cfg.max_vel, j_vel[i])*dt);
            check_delta("Joint step/velocity", i, std::abs(q[i]-from[i]), step_limit, 1e-10);
            check_delta("Command tracking deviation", i, std::abs(q[i]-measured[i]), cfg.tracking);
        }
    }
    void extra(const Intent& cmd) const {
        if (cfg.ee_only) {
            require(cmd.poses && !cmd.chassis, "Expected bimanual EE target");
            for (auto g : cmd.grip) require(g >= cfg.ee_trigger_min && g <= cfg.ee_trigger_max, "EE trigger range");
            return;
        }
        for (auto g : cmd.grip) require(g >= 0 && g <= 1, "Invalid gripper trigger");
        if (cmd.chassis) {
            require(cfg.chassis && (snapshot.value.fresh_mask&32) && snapshot.value.chassis.fresh, "Chassis unavailable");
            const auto& chassis = snapshot.value.chassis;
            for (auto wheel : chassis.wheel_velocity) require(std::isfinite(wheel), "Invalid wheel feedback");
            require(std::isfinite(chassis.target_vx) && std::isfinite(chassis.target_vy) &&
                    std::isfinite(chassis.target_wz), "Invalid chassis feedback");
            for (size_t i = 0; i<3; i++) require(std::abs((*cmd.chassis)[i]) <= cfg.chassis_limits[i], "Chassis limit");
        }
        if (cmd.poses) {
            require(cfg.pose && (snapshot.value.fresh_mask&3) == 3, "EE feedback unavailable");
            for (auto side : sides) {
                auto& pose = (*cmd.poses)[side];
                auto& ee = snapshot.value.arm[side].ee;
                double norm = 0, measured_norm = 0, dot = 0;
                for (size_t j = 0; j<3; j++) require(std::abs(pose[j]-ee.position[j]) <= .005, "EE translation deviation");
                for (size_t j = 0; j<4; j++) {
                    norm += pose[j+3]*pose[j+3];
                    dot += pose[j+3]*ee.orientation[j];
                    measured_norm += ee.orientation[j]*ee.orientation[j];
                }
                require(std::abs(norm-1)<1e-5 && std::abs(measured_norm-1)<1e-4 && std::abs(std::abs(dot)-1)<.0001, "EE orientation deviation");
            }
        }
    }
    double health_deadline(double sampled_at, double remaining) const {
        auto end = std::min({sampled_at + remaining, sampled_at + cfg.sensor_timeout,
                             snapshot.recv + cfg.sensor_timeout});
        return cfg.joint_only ? end : std::min(end, last_video_recv.load() + cfg.sensor_timeout);
    }
    double motion_deadline() const {
        auto action_end = rev ? std::min(action_lease_deadline, observation_deadline) : initial_action_deadline;
        return std::min(action_end, sensor_health_deadline);
    }
    void live(double now) const {
        require(!cancelled && !report.local_latched && active && session.state == talite_session_state_ready &&
                    now < motion_deadline(),
                "Expired or revoked motion generation");
        require(cfg.joint_only || !cfg.strict_video_continuity ||
                    admitted_video == VideoGeneration{stream_generation.load(), decoder_generation},
                "Video generation changed");
        require(now-progress <= cfg.progress_timeout, "Native writer stalled");
    }
    void verify_motion(double packet_deadline, const Intent& cmd) {
        double now = monotonic();
        require(now<packet_deadline, "In-flight intent expired");
        live(now);
        if (cfg.ee_only) {
            auto measured = check_ee_tracking(now, confirmed);
            if (rev) {
                check_takeoff(measured, *goal.poses);
                check_takeoff(measured, *cmd.poses);
            }
        } else {
            auto measured = feedback(now, confirmed);
            for (size_t i = 0; i<14; ++i)
                check_delta("In-flight tracking deviation", i, std::abs(cmd.q[i]-measured[i]), cfg.tracking);
        }
        extra(cmd);
    }
    // Only the worker sends. Keep the state lock available to callbacks and cancellation during SDK I/O.
    talite_result send(Lock& lock, uint8_t enabled, uint8_t released, const Intent& cmd, float lift_trigger = 0) {
        auto bytes = wire::encode(static_cast<uint64_t>(monotonic() * 1e6), ++command_sequence,
                                  enabled, released, cmd, lift_trigger);
        commanded |= enabled; // A failed transport call can have an ambiguous outcome.
        report.commands_attempted = true;
        lock.unlock();
        auto rc = ops.send_teleop_command(ctx, bytes.data(), bytes.size());
        lock.lock();
        if (rc == talite_result_success) {
            ++link.cmd_frames_sent;
        } else {
            ++link.cmd_send_failures;
        }
        return rc;
    }
    void write(Lock& lock) {
        double now = monotonic();
        live(now);
        auto cmd = goal;
        double dt = std::clamp(now-last_tick, 0., cfg.tick);
        double fraction = ramp_left>0?std::min(1., dt/ramp_left):1.;
        Velocities velocity{};
        if (cfg.ee_only) {
            fraction = ee_fraction(now);
            cmd = ee_sample(fraction);
            auto measured = check_ee_tracking(now, confirmed);
            track(*cmd.poses, measured);
            if (rev) {
                check_takeoff(measured, *goal.poses);
                check_takeoff(measured, *cmd.poses);
            }
            clearance(last_poses, *goal.poses);
            staging_clearance(measured, last_poses, *cmd.poses);
            const double elapsed = (now-ee_command_time) + ee_stationary_time;
            double interval = elapsed;
            if (!cfg.ee_interpolate && rev) {
                interval = std::min(elapsed, ee_waypoint_interval);
                // A valid waypoint can arrive early relative to the previous send.
                // After a transport stall keep the original one-tick catch-up bound.
                const double wait_interval = previous_send_stalled ? elapsed+cfg.tick : ee_waypoint_interval;
                if (elapsed < ee_waypoint_interval && !within_speed(last_poses, *cmd.poses, elapsed) &&
                    within_speed(last_poses, *cmd.poses, wait_interval)) {
                    ++link.cmd_frames_skipped;
                    return;
                }
            }
            ee_bounds(last_poses, *cmd.poses, interval);
            velocity = check_acceleration(last_poses, *cmd.poses, interval, interval);
        } else {
            for (size_t i = 0; i<last.size(); ++i) cmd.q[i] = last[i]+fraction*(goal.q[i]-last[i]);
            bounds(cmd.q, feedback(now, confirmed), last, dt);
        }
        extra(cmd);
        auto revision = rev;
        const auto packet_deadline = motion_deadline();
        if (cfg.ee_only) {
            // A newer submission can replace goal while the SDK send has released mu.
            sending_poses = cmd.poses;
            sending_velocity = velocity;
            sending_deadline = packet_deadline;
        }
        const uint8_t domains = wire::arms | wire::grippers | (cmd.chassis ? wire::chassis : 0);
        verify_motion(packet_deadline, cmd);
        check(send(lock, domains, 0, cmd), "send arm command");
        verify_motion(packet_deadline, cmd);
        sent_arm_target = cmd;
        if (cfg.ee_only) {
            // Repeated writes of the same waypoint contribute only the idle
            // time between calls. Time inside the transport call never counts.
            if (staged_revision == revision && last_poses == *cmd.poses) ee_stationary_time += now-ee_command_time;
            else ee_stationary_time = 0;
            ee_command_time = monotonic();
            previous_send_stalled = ee_command_time - now > cfg.tick;
            staged_revision = revision;
            last_poses = *cmd.poses;
            ee_velocity = velocity;
        }
        sending_poses.reset();
        last = cmd.q;
        if (revision == rev) {
            if (!cfg.ee_only) ramp_left = std::max(0., ramp_left-dt);
            if (fraction >= 1) ++endpoint_ticks_confirmed;
        }
        if (!report.first_hold_sent && endpoint_ticks_confirmed >= required_endpoint_ticks) {
            report.first_hold_sent = link.cmd_frames_sent;
            first_hold_observed_at = monotonic();
            hold_seq = snapshot.value.seq;
        }
        progress = last_tick = monotonic();
        cv.notify_all();
    }
    void set_goal(const Intent& cmd, double now, double remaining, double issued) {
        require(std::isfinite(issued) && issued <= now && std::isfinite(remaining) && remaining>0, "Invalid submission time");
        double observation_end = issued+remaining;
        double lease_end = now+cfg.lease;
        if (cfg.ee_only) {
            observation_end = std::min({observation_end, issued+cfg.sensor_timeout, snapshot.recv+cfg.sensor_timeout});
            lease_end = issued+cfg.lease;
        }
        require(std::min({observation_end, lease_end, snapshot.recv+cfg.sensor_timeout}) > now, "Expired observation");
        goal = cmd;
        observation_deadline = observation_end;
        action_lease_deadline = lease_end;
        if (!cfg.ee_only) ramp_left = cfg.ramp;
        endpoint_ticks_confirmed = 0;
        ++rev;
        cv.notify_all();
    }
    void check_base_lift_feedback(double now, bool lift_enabled) const {
        fresh_state(now);
        const auto& s = snapshot.value;
        require(!s.fault_active && !s.machine_error_code, "Robot fault active");
        require(last_chassis_fresh_mono > 0 && now - last_chassis_fresh_mono <= cfg.sensor_timeout,
                "Stale chassis feedback");
        require(!lift_enabled || (last_lift_fresh_mono > 0 && now - last_lift_fresh_mono <= cfg.sensor_timeout),
                "Stale lift feedback");
    }
    void write_base_lift(Lock& lock) {
        const double now = monotonic();
        require(!closing && !report.local_latched, "Base/lift stopped");
        const bool alive = now <= jog_deadline;
        Intent jog;
        jog.chassis = alive ? jog_chassis : Vec3{};
        // Once used, keep sending explicit zero lift velocity through the deadman timeout.
        const bool lift = (alive && jog_lift_enable) || (commanded & wire::lift);
        check_base_lift_feedback(now, lift);
        const float trigger = alive && jog_lift_enable ? jog_lift_trigger : 0.f;
        check(send(lock, wire::chassis | (lift ? wire::lift : 0), 0, jog, trigger), "send base/lift command");
        if (!report.first_hold_sent && *jog.chassis == Vec3{} && trigger == 0)
            report.first_hold_sent = link.cmd_frames_sent;
        cv.notify_all();
    }
    void revoke(Lock& lock) {
        const uint8_t domains = commanded;
        if (domains) {
            Intent hold;
            if (domains & wire::chassis) hold.chassis = Vec3{};
            if (sent_arm_target) {
                hold.q = sent_arm_target->q;
                hold.poses = sent_arm_target->poses;
            }
            auto safe_hold = [&] {
                if (!sent_arm_target || state_corrupted) return false;
                try {
                    if (cfg.ee_only) {
                        auto measured = ee_feedback(monotonic(), confirmed);
                        track(*hold.poses, measured);
                        check_takeoff(measured, *hold.poses);
                    } else {
                        bounds(hold.q, feedback(monotonic(), confirmed), hold.q, 0);
                    }
                    extra(hold);
                    return true;
                } catch (const std::runtime_error&) {
                    return false; // Stale, faulted or divergent arms go straight to release.
                }
            };
            bool release_arms = false;
            auto phase = [&](const char* name, uint8_t enabled, uint8_t released) {
                SendWindow window{name, 0, 0, 0};
                for (int attempt = 1; attempt <= 3; ++attempt) {
                    if (enabled && (domains & wire::arms) && !release_arms && !safe_hold()) {
                        release_arms = true;
                        report.retry_errors.emplace_back("Skipped unsafe arm hold; releasing arms");
                    }
                    if (release_arms) {
                        enabled &= ~wire::arms;
                        released |= wire::arms;
                    }
                    auto rc = send(lock, enabled, released, hold);
                    if (rc == talite_result_success) {
                        ++*window.sent;
                        ++report.cmd_frames_delta;
                        break;
                    }
                    ++*window.failures;
                    auto error = std::string(name) + " attempt " + std::to_string(attempt) + " rc=" + std::to_string(rc);
                    if (attempt == 3) report.errors.push_back(error + " (unresolved)");
                    else {
                        report.retry_errors.push_back(error);
                        lock.unlock();
                        std::this_thread::sleep_for(10ms);
                        lock.lock();
                    }
                }
                report.windows.push_back(window);
            };
            phase("hold", domains, 0);
            phase("release", 0, domains);
        }
        report.complete = true;
        active = false;
        cv.notify_all();
    }
    void teardown() {
        Lock sdk_lock(io);
        accepting = false;
        std::vector<std::string> errors;
        auto record = [&](const char* name, talite_result rc) {
            if (rc) errors.push_back(std::string(name) + " rc=" + std::to_string(rc));
        };
        if (ctx) {
            record("unregister video", ops.set_h265_stream_callback(ctx, nullptr));
            record("unregister state", ops.set_state_callback(ctx, nullptr));
            record("unregister error", ops.set_error_callback(ctx, nullptr));
            record("disconnect", ops.disconnect(ctx));
            record("clear signer", ops.set_client_signer(ctx, nullptr, nullptr, nullptr, 0));
            auto rc = ops.destroy_context(ctx);
            record("destroy context", rc);
            if (rc == talite_result_success) {
                ctx = nullptr;
                signer.reset();
            }
        }
        if (!ctx && !pinned_pki.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(pinned_pki, ec);
            if (ec) errors.emplace_back("Cannot remove session certificate directory");
        }
        {
            std::lock_guard guard(slot_mutex);
            if (sink.get() == this) {
                retired = (dialed && !ops.disconnect_barrier_verified) || !errors.empty();
                // An ambiguous destroy result retains the session, its immutable PKI and signer.
                if (!ctx) sink.reset();
            }
        }
        Lock lock(mu);
        report.errors.insert(report.errors.end(), errors.begin(), errors.end());
        report.complete = ctx == nullptr;
        session.state = talite_session_state_idle;
        closed = true;
        teardown_signal.set_value();
        cv.notify_all();
    }

    void worker() {
        Lock lock(mu);
        for (;;) {
            if (close_requested) closing = true;
            if (cancelled && !report.local_latched) latch();
            if (closing && report.complete) break;
            if (report.complete || (!active && !report.local_latched)) {
                cv.wait(lock, [&]{ return close_requested || (report.local_latched ? !report.complete : active); });
                continue;
            }
            // Acquire transport ownership before sampling any deadlines or motion targets.
            lock.unlock();
            Lock transport(io);
            lock.lock();
            if (report.local_latched) {
                if (!report.complete) revoke(lock);
                continue;
            }
            const auto revision = rev;
            try {
                if (cfg.base_lift_only) write_base_lift(lock);
                else write(lock);
            } catch (const std::exception& e) {
                latch(e.what());
                continue;
            }
            transport.unlock();
            cv.wait_for(lock, std::chrono::duration<double>(cfg.tick), [&] {
                return report.local_latched || (cfg.ee_only && !cfg.ee_interpolate && rev != revision);
            });
        }
        lock.unlock();
        teardown();
    }
    void watchdog() {
        Lock lock(mu);
        while (!report.local_latched) {
            if (active) {
                try {
                    auto now = monotonic();
                    if (cfg.base_lift_only) {
                        check_base_lift_feedback(now, (now <= jog_deadline && jog_lift_enable) || (commanded & wire::lift));
                    } else {
                        live(now);
                        if (cfg.ee_only) check_ee_tracking(now, confirmed);
                        else feedback(now, confirmed);
                    }
                }
                catch (const std::exception& e) {
                    latch(e.what());
                }
            }
            cv.wait_for(lock, 5ms);
        }
    }
    void refresh_readiness_locked_io() {
        {
            Lock l(mu);
            if (!started || closing) return;
            if (report.local_latched) {
                session.state = talite_session_state_fault;
                return;
            }
        }
        auto rc = ops.wait_ready(ctx, 0);
        Lock l(mu);
        if (!started || closing) return;
        if (rc == talite_result_success) {
            session.state = report.local_latched ? talite_session_state_fault : talite_session_state_ready;
        } else if (rc == talite_result_not_connected) {
            session.state = report.local_latched ? talite_session_state_fault : talite_session_state_connecting;
            if (active) latch("Session readiness lost");
        } else {
            check(rc, "wait_ready");
        }
    }
};
namespace {
// Acquire ownership before touching a callback payload. No callback needs Python.
template <class F> void route(F f) noexcept {
    try {
        std::shared_ptr<TaliteClient::Core> p;
        {
            std::lock_guard guard(slot_mutex);
            p = sink;
        }
        if (p && p->accepting) f(*p);
    } catch (...) {
        // Fail closed even on a receive-side allocation error.
        std::lock_guard guard(slot_mutex);
        if (sink) {
            Lock lock(sink->mu);
            sink->latch("Callback exception");
        }
    }
}
void on_video(const talite_h265_stream_params* f) noexcept {
    auto t = monotonic();
    if (f) route([&](auto& p) {
        p.video(*f, t);
    });
}
void on_state(const talite_robot_state_params* params) noexcept {
    auto t = monotonic();
    if (!params) return;
    talite_state decoded{};
    if (!params->data || !params->size ||
        !robot_state::DecodeTaliteState(params->data, params->size, params->recv_time_us, decoded)) {
        route([&](auto& p) {
            Lock lock(p.mu);
            p.state_corrupted = true;
            p.latch("Corrupted robot state frame");
        });
        return;
    }
    route([&](auto& p) {
        p.on_state(decoded, t);
    });
}
void on_error(TALITE_CONTEXT, talite_result e, const char* msg) noexcept {
    route([&](auto& p) {
        p.error(e, msg);
    });
}
}
TaliteClient::TaliteClient(Config c, TaliteOps ops):p(std::make_shared<Core>(std::move(c), ops)) {
    }
TaliteClient::~TaliteClient() noexcept {
    try {
        close();
    } catch (...) {
        }
    }
void TaliteClient::connect(const Connection& c) {
    Lock lifecycle(p->lifecycle);
    {
        Lock l(p->mu);
        require(!p->started && !p->closing && !p->cancelled && !p->report.local_latched, "Client already used");
    }
    require(!c.address.empty() && !c.log_dir.empty(), "Missing address/log directory");
    require(c.tls == "mtls" || c.tls == "mtls_auto_enroll" || c.tls == "one_way_tls", "Unknown TLS mode");
    auto cancelled = [&] { return p->cancelled.load() || p->stopped.load(); };
    auto checkpoint = [&] { require(!cancelled(), "Connection cancelled"); };
    auto cert = c.certificates;
    cert.resolve_defaults();
    auto dir = std::filesystem::absolute(cert.pki_dir);
    std::unique_ptr<Signer> signer;
    std::optional<Identity> identity;
    std::string ca = c.client_ca.empty()?(dir/"ca.pem").string():std::filesystem::absolute(c.client_ca).string();
    if (!c.listen_port && c.tls != "one_way_tls") {
        auto id = certificates(cert, c.tls == "mtls_auto_enroll", enroll_certificates, cancelled);
        checkpoint();
        dir = id.pki;
        identity = id;
        signer = std::make_unique<Signer>(id.key);
    }
    checkpoint();
    auto log = std::filesystem::absolute(c.log_dir);
    std::filesystem::create_directories(log);
    {
        std::lock_guard g(slot_mutex);
        require(!sink && !retired, "SDK session unavailable; start a fresh process");
        sink = p;
    }
    p->signer = std::move(signer);
    try {
        checkpoint();
        std::string pattern = (std::filesystem::temp_directory_path()/"talite-pki-XXXXXX").string();
        require(mkdtemp(pattern.data()) != nullptr, "Cannot pin session PKI");
        p->pinned_pki = dir = pattern;
        std::filesystem::copy_file(std::filesystem::path(cert.pki_dir)/"ca.pem", dir/"ca.pem");
        check_ca(dir/"ca.pem");
        if (c.listen_port) {
            std::filesystem::copy_file(c.server_cert, dir/"server.pem");
            std::filesystem::copy_file(c.server_key, dir/"server.key");
            std::filesystem::copy_file(c.client_ca.empty() ? dir/"ca.pem" : std::filesystem::path(ca), dir/"client-ca.pem");
            check_ca(dir/"client-ca.pem");
            check_server_key(dir/"server.pem", dir/"server.key", dir/"ca.pem", cert.cert_environment);
        }
        if (identity) {
            std::filesystem::copy_file(identity->cert, p->pinned_pki/"cert.pem");
            auto pinned = cert;
            pinned.pki_dir = pattern;
            pinned.cert_path = "";
            pinned.key_path = identity->key;
            certificates(pinned, false);
            p->signer->verify_leaf(p->pinned_pki/"cert.pem");
            dir = p->pinned_pki;
        }
        checkpoint();
        auto& o = p->ops;
        auto ctx = p->ctx = o.create_context();
        require(ctx, "create_context");
        checkpoint();
        check(o.set_log_dir(ctx, log.c_str()), "log directory");
        checkpoint();
        check(o.set_pki_dir(ctx, dir.c_str()), "PKI directory");
        checkpoint();
        auto* s = p->signer.get();
        check(o.set_client_signer(ctx, s?Signer::sign:nullptr, s, s?&s->scheme:nullptr, s?1:0), "client signer");
        checkpoint();
        p->accepting = true;
        check(o.set_h265_stream_callback(ctx, on_video), "video callback");
        checkpoint();
        check(o.set_state_callback(ctx, on_state), "state callback");
        checkpoint();
        check(o.set_error_callback(ctx, on_error), "error callback");
        checkpoint();
        const uint32_t channels = p->cfg.joint_only
            ? TALITE_CHANNEL_DEV_CONTROL | TALITE_CHANNEL_DEV_STATE : TALITE_CHANNEL_GROUP_DEV;
        check(o.subscribe_channels(ctx, channels), "subscribe channels");
        checkpoint();
        {
            Lock lock(p->mu);
            p->session.state = talite_session_state_connecting;
        }
        p->dialed = true;
        if (c.listen_port) check(o.connect_listen(ctx, c.address.c_str(), c.listen_port, (dir/"server.pem").c_str(), (dir/"server.key").c_str(), (dir/"client-ca.pem").c_str()), "listen");
        else check(o.connect(ctx, c.address.c_str()), "connect");
        Lock lock(p->mu);
        checkpoint();
        std::thread([core = p] {
            core->watchdog();
        }).detach();
        std::thread([core = p] {
            core->worker();
        }).detach();
        p->started = true;
    } catch (...) {
        {
            Lock lock(p->mu);
            p->latch();
            p->closing = true;
            p->report.complete = true;
        }
        p->teardown();
        throw;
    }
}
SessionInfo TaliteClient::session_info() {
    Lock io(p->io, std::try_to_lock);
    if (io.owns_lock()) p->refresh_readiness_locked_io();
    Lock lock(p->mu);
    require(p->started && !p->closing, "Session closed");
    return p->session;
}
LinkStats TaliteClient::link_stats() {
    Lock io(p->io, std::try_to_lock);
    Lock lock(p->mu);
    require(p->started && !p->closing, "Session closed");
    if (io.owns_lock() && p->ops.get_rtt_us) {
        uint32_t rtt = 0;
        lock.unlock();
        auto rc = p->ops.get_rtt_us(p->ctx, &rtt);
        lock.lock();
        if (rc == talite_result_success) p->link.rtt_us = rtt;
    }
    return p->link;
}
talite_video_stats TaliteClient::video_stats() {
    Lock io(p->io);
    { Lock lock(p->mu); require(p->started && !p->closing, "Session closed"); }
    talite_video_stats out{};
    check(p->ops.get_video_stats(p->ctx, &out), "video stats");
    return out;
}
bool TaliteClient::wait_ready(int ms) {
    auto end = Clock::now()+std::chrono::milliseconds(ms);
    for (;;) {
        {
            Lock io(p->io);
            {
                Lock l(p->mu);
                if (!p->started || p->closing || p->cancelled || p->report.local_latched) return false;
            }
            auto rc = p->ops.wait_ready(p->ctx, 0);
            Lock l(p->mu);
            if (rc == talite_result_success) {
                if (p->closing || p->cancelled || p->report.local_latched) return false;
                p->session.state = talite_session_state_ready;
                return true;
            }
            if (rc != talite_result_not_connected) check(rc, "wait_ready");
            p->session.state = p->report.local_latched ? talite_session_state_fault : talite_session_state_connecting;
            if (p->active) p->latch("Session readiness lost");
        }
        Lock l(p->mu);
        if (Clock::now() >= end || p->cancelled || p->closing || p->report.local_latched) return false;
        p->cv.wait_until(l, std::min(end, Clock::now()+50ms));
    }
}
void TaliteClient::request_cancel() {
    Lock l(p->mu);
    p->cancelled = true;
    ++p->cancellations;
    p->latch();
}
Snapshot TaliteClient::state() const {
    Lock l(p->mu);
    return p->snapshot;
}
Snapshot TaliteClient::raw_state() const {
    Lock l(p->mu);
    return p->raw_snapshot;
}
VideoQueueStats TaliteClient::queue_stats() const {
    Lock l(p->video_mu);
    auto q = p->queue;
    q.queued = p->frames.size();
    return q;
}
std::vector<std::string> TaliteClient::events() {
    Lock l(p->mu);
    std::vector<std::string> out(p->messages.begin(), p->messages.end());
    p->messages.clear();
    // Both the sensor supervisor and the control loop can read the latched cause.
    if (!p->report.errors.empty() && (out.empty() || out.back() != p->report.errors.front()))
        out.push_back(p->report.errors.front());
    return out;
}
std::optional<Frame> TaliteClient::take_video_frame(int ms) {
    auto end = Clock::now()+std::chrono::milliseconds(ms);
    Lock l(p->video_mu);
    while (p->frames.empty() && !p->stopped && Clock::now()<end)
        p->video_cv.wait_until(l, std::min(end, Clock::now()+50ms));
    if (p->frames.empty() || p->stopped) return {};
    if (monotonic()-p->frames.front().recv>p->cfg.sensor_timeout) {
        p->reset_video("expired_packet");
        return {};
    }
    auto f = std::move(p->frames.front());
    p->frames.pop_front();
    p->queue.bytes -= f.bytes.size();
    return f;
}
void TaliteClient::start_feedback() {
    Lock l(p->mu);
    p->feedback_batch.clear();
    p->feedback_batch.reserve(128);
    p->feedback_gap = false;
    p->collecting_feedback = true;
}
std::pair<bool, std::vector<Snapshot>> TaliteClient::drain_feedback() {
    Lock l(p->mu);
    auto out = std::make_pair(p->feedback_gap, p->feedback_batch);
    p->feedback_batch.clear();
    p->feedback_gap = false;
    return out;
}
std::vector<Drop> TaliteClient::video_drops() {
    Lock l(p->video_mu);
    std::vector<Drop> out;
    for (size_t i = p->drop_count; i; --i)
        out.push_back(p->drops[(p->drop_head+p->drops.size()-i)%p->drops.size()]);
    p->drop_count = 0;
    return out;
}
void TaliteClient::decoder_reset(uint64_t generation) {
    Lock l(p->mu);
    p->decoder_generation = generation;
    if (p->active && !p->cfg.joint_only && p->cfg.strict_video_continuity && generation != p->admitted_video[1])
        p->latch("Decoder reset");
}
uint64_t TaliteClient::admit(uint32_t epoch, uint64_t seq, uint64_t session_generation, double remaining,
                             VideoGeneration video, bool joint_only, double sampled_at) {
    {
        Lock io(p->io);
        p->refresh_readiness_locked_io();
    }
    Lock l(p->mu);
    const auto& info = p->session;
    require(p->started && p->cfg.publish && !p->closing && !p->report.local_latched && !p->active, "Cannot admit");
    constexpr uint32_t both_arms = SessionInfo::LEFT_ARM | SessionInfo::RIGHT_ARM;
    require(info.state == talite_session_state_ready && info.session_epoch == epoch && info.arm_dof == 7 &&
            (info.flags & both_arms) == both_arms, "Session capabilities");
    require(!p->cfg.chassis || (info.flags & SessionInfo::CHASSIS), "Chassis capability missing");
    require(seq == p->snapshot.value.seq, "Admission snapshot moved");
    require(info.generation == session_generation && p->cfg.joint_only == joint_only, "Admission identity mismatch");
    require(joint_only || video == VideoGeneration{p->stream_generation.load(), p->decoder_generation},
            "Admission video generation moved");
    p->admitted_video = video;
    p->epoch = epoch;
    const uint32_t snap_epoch = p->snapshot.value.session_epoch;
    require(snap_epoch == 0 || snap_epoch == epoch, "State session epoch mismatch");
    p->state_epoch = snap_epoch;
    auto now = monotonic();
    require(std::isfinite(sampled_at) && sampled_at <= now && std::isfinite(remaining) && remaining > 0,
            "Invalid sensor evidence");
    p->sensor_health_deadline = p->health_deadline(sampled_at, remaining);
    require(now < p->sensor_health_deadline, "Expired admission sensors");
    if (p->cfg.ee_only) {
        p->goal.poses = p->last_poses = p->ee_feedback(now, false);
        p->clearance(p->last_poses, p->last_poses);
        p->ee_command_time = now;
        p->ee_ramp_start = p->goal;
    } else {
        auto measured = p->feedback(now, false);
        p->last = measured;
        for (size_t i = 0; i < 14; ++i) {
            p->last[i] = std::clamp(p->last[i], p->j_lower[i] + p->cfg.soft_margin, p->j_upper[i] - p->cfg.soft_margin);
        }
        p->bounds(p->last, measured, p->last, 0);
        p->goal.q = p->last;
        if (p->cfg.pose) {
            p->goal.poses = p->ee_feedback(now, false);
            p->extra(p->goal);
        }
    }
    if (p->cfg.chassis) p->goal.chassis = std::array<double,3>{};
    p->hold_seq = seq;
    p->initial_action_deadline = now+p->cfg.initial_timeout;
    p->last_tick = p->progress = now;
    p->active = true;
    p->cv.notify_all();
    return p->gen;
}
bool TaliteClient::confirm(uint64_t gen) {
    Lock l(p->mu);
    p->live(monotonic());
    require(gen == p->gen, "Hold generation changed");
    if (p->stable_authority < 2) return false;
    p->confirmed = true;
    return true;
}
void TaliteClient::refresh_health(double remaining, VideoGeneration video, double sampled_at) {
    Lock l(p->mu);
    try {
        auto now = monotonic();
        p->live(now); // Never revive expired evidence.
        if (!p->cfg.joint_only) {
            if (p->cfg.strict_video_continuity) {
                require(video == p->admitted_video, "Health generation mismatch");
            } else {
                p->admitted_video = video;
            }
        }
        require(std::isfinite(sampled_at) && sampled_at <= now && std::isfinite(remaining) && remaining > 0,
                "Invalid sensor health");
        auto end = p->health_deadline(sampled_at, remaining);
        require(end > now, "Expired sensor health");
        p->sensor_health_deadline = std::max(p->sensor_health_deadline, end);
    } catch (const std::exception& e) { p->latch(e.what()); throw; }
}
void TaliteClient::submit(uint64_t gen, const Intent& cmd, double remaining, double issued) {
    Lock l(p->mu);
    try {
        auto now = monotonic();
        p->live(now);
        require(p->confirmed && gen == p->gen, "Generation or authority");
        require(!p->cfg.ee_only, "Use submit_pose for EE control");
        auto q = p->feedback(now, true);
        p->bounds(cmd.q, q, p->last, p->cfg.ramp);
        require(p->cfg.chassis == cmd.chassis.has_value(), "Explicit chassis domain mismatch");
        p->extra(cmd);
        for (size_t i = 0; i<14; i++) {
            const double delta = std::abs(cmd.q[i]-q[i]);
            check_delta("Target tracking deviation", i, delta, p->cfg.tracking);
            const double command_limit = p->rev ? p->cfg.command_deviation : p->cfg.takeoff;
            check_delta("Command-to-feedback deviation", i, delta, command_limit);
            if (!p->rev && p->cfg.takeoff_vel<p->cfg.max_vel)
                check_delta("Slow takeoff velocity", i, delta, p->cfg.takeoff_vel*p->cfg.ramp);
        }
        if (p->cfg.pose) {
            require(cmd.poses.has_value(), "Pose session requires two explicit poses");
            for (size_t i = 0; i<14; i++) require(std::abs(cmd.q[i]-q[i])<1e-5, "Pose session requires measured joint reference");
        }
        p->set_goal(cmd, now, remaining, issued);
    } catch (const std::exception& e) {
        p->latch(e.what());
        throw;
    }
}
void TaliteClient::submit_pose(uint64_t gen, Poses poses, std::array<double, 2> grip, double remaining, double issued) {
    Lock l(p->mu);
    try {
        auto now = monotonic();
        p->live(now);
        require(p->cfg.ee_only && p->confirmed && gen == p->gen, "EE generation or authority");
        for (auto& pose : poses) {
            normalize(pose);
            p->workspace(pose);
        }
        auto measured = p->check_ee_tracking(now, true);
        p->track(poses, measured);
        const auto& staged = p->sending_poses ? *p->sending_poses : p->last_poses;
        p->staging_clearance(measured, staged, poses);
        p->check_takeoff(measured, poses);
        // Waypoint cadence belongs to the submitting thread. Sample the old
        // ramp at this instant, without claiming it has already been staged.
        const double cadence = p->rev ? std::min(p->cfg.ramp, now-p->ee_submitted_at) : p->cfg.ramp;
        auto start = p->ee_sample(p->ee_fraction(now));
        p->ee_bounds(*p->goal.poses, poses, cadence);
        const auto& origin = p->cfg.ee_interpolate ? *start.poses : staged;
        if (p->cfg.ee_interpolate) p->clearance(origin, poses);
        p->ee_bounds(origin, poses, p->cfg.ee_interpolate ? p->cfg.ramp : cadence);
        p->check_acceleration(origin, poses, p->cfg.ee_interpolate ? p->cfg.ramp : p->cfg.tick, p->cfg.tick);
        Intent cmd;
        cmd.poses = poses;
        cmd.grip = grip;
        p->extra(cmd);
        p->set_goal(cmd, now, remaining, issued);
        p->ee_ramp_start = start;
        p->ee_submitted_at = now;
        p->ee_waypoint_interval = cadence;
    } catch (const std::exception& e) {
        p->latch(e.what());
        throw;
    }
}
Poses TaliteClient::last_pose_command() const {
    Lock l(p->mu);
    require(p->cfg.ee_only && p->active, "No admitted EE command");
    return p->last_poses;
}
Q TaliteClient::last_command() const {
    Lock l(p->mu);
    return p->last;
}
void TaliteClient::start_base_lift() {
    {
        Lock io(p->io);
        p->refresh_readiness_locked_io();
    }
    Lock l(p->mu);
    const auto& info = p->session;
    require(p->started && p->cfg.base_lift_only && p->cfg.publish && !p->closing && !p->report.local_latched && !p->active,
            "Cannot start base/lift control");
    require(info.state == talite_session_state_ready, "Session not ready");
    auto now = monotonic();
    p->check_base_lift_feedback(now, false);
    p->jog_chassis = {0.0, 0.0, 0.0};
    p->jog_lift_enable = false;
    p->jog_lift_trigger = 0.0;
    p->jog_deadline = 0.0;
    p->active = true;
    p->cv.notify_all();
}
void TaliteClient::set_base_lift(double vx, double vy, double wz, bool lift_enable, double lift_trigger, double lease_s) {
    Lock l(p->mu);
    require(p->cfg.base_lift_only && p->active && p->session.state == talite_session_state_ready &&
                !p->closing && !p->report.local_latched,
            "Base/lift not engaged");
    require(std::isfinite(vx) && std::isfinite(vy) && std::isfinite(wz) && std::isfinite(lift_trigger) &&
            std::isfinite(lease_s) && lease_s > 0 && lease_s <= p->cfg.jog_lease, "Invalid jog parameters");
    require(std::abs(vx) <= p->cfg.chassis_limits[0] + 1e-9 &&
            std::abs(vy) <= p->cfg.chassis_limits[1] + 1e-9 &&
            std::abs(wz) <= p->cfg.chassis_limits[2] + 1e-9, "Chassis velocity exceeds limit");
    require(std::abs(lift_trigger) <= p->cfg.lift_limit + 1e-9, "Lift trigger exceeds limit");
    p->jog_chassis = {vx, vy, wz};
    p->jog_lift_enable = lift_enable;
    p->jog_lift_trigger = p->jog_lift_enable ? lift_trigger : 0.0;
    p->jog_deadline = monotonic() + lease_s;
    p->cv.notify_all();
}
void TaliteClient::stop_base_lift_motion() {
    Lock l(p->mu);
    p->jog_chassis = {0.0, 0.0, 0.0};
    p->jog_lift_enable = false;
    p->jog_lift_trigger = 0.0;
    p->jog_deadline = 0.0;
    p->cv.notify_all();
}
bool TaliteClient::target_reached() const {
    Lock l(p->mu);
    return p->endpoint_ticks_confirmed >= required_endpoint_ticks && !p->report.local_latched;
}
bool TaliteClient::latched() const {
    Lock l(p->mu);
    return p->report.local_latched;
}
StopReport TaliteClient::safe_stop(int ms) {
    Lock lock(p->mu);
    p->latch();
    if (p->closed) return p->report;
    if (!p->started) {
        p->report.complete = true;
        return p->report;
    }
    const auto cancellations = p->cancellations;
    wait_sliced(p->cv, lock, ms, [&] {
        return p->report.complete || p->cancellations != cancellations;
    });
    auto out = p->report;
    out.interrupted = !out.complete && p->cancellations != cancellations;
    if (!out.complete) out.errors.emplace_back("Writer draining; revocation pending");
    return out;
}
StopReport TaliteClient::close(int ms) {
    const auto end = Clock::now()+std::chrono::milliseconds(ms);
    p->close_requested = p->cancelled = true;
    p->cv.notify_all();
    auto pending = [] {
        StopReport r;
        r.errors.emplace_back("Close pending; session retained");
        return r;
    };
    Lock l(p->mu, std::defer_lock);
    if (!l.try_lock_until(end)) return pending();
    p->closing = true;
    p->latch();
    if (p->closed) return p->report;
    if (!p->started) {
        l.unlock();
        Lock life(p->lifecycle, std::defer_lock);
        if (!life.try_lock_until(end)) {
            auto r = pending();
            r.local_latched = true;
            return r;
        }
        if (!l.try_lock_until(end)) return pending();
        if (!p->started) {
            if (!p->closed) p->closed = p->report.complete = true;
            return p->report;
        }
    }
    // A condition-variable wait would reacquire the state lock without a time bound.
    l.unlock();
    p->teardown_done.wait_until(end);
    if (!l.try_lock_until(end)) {
        auto r = pending();
        r.local_latched = true;
        return r;
    }
    auto out = p->report;
    if (!p->closed) {
        out.complete = false;
        out.errors.emplace_back("Close pending; session retained");
    }
    return out;
}
// Exercise the vendor demo API contracts in an isolated, disconnected context. Never dial or start a transport.
std::vector<std::string> offline_contract() {
    std::lock_guard guard(slot_mutex);
    require(!sink && !retired, "An SDK session already owns this process");
    auto ctx = talite_create_context();
    require(ctx, "offline create_context");
    auto destroy = [](void* p) {
        talite_destroy_context(p);
    };
    std::unique_ptr<void, decltype(destroy)> owner(ctx, destroy);
    std::vector<std::string> passed;
    auto test = [&](const char* name, talite_result got, talite_result expected = talite_result_success) {
        require(got == expected, std::string("SDK contract ")+name+" rc="+std::to_string(got));
        passed.emplace_back(name);
    };
    test("empty subscription", talite_subscribe_channels(ctx, 0), talite_result_invalid_param);
    test("undefined subscription", talite_subscribe_channels(ctx, 1u << 31), talite_result_invalid_param);
    test("control and state", talite_subscribe_channels(ctx, TALITE_CHANNEL_DEV_CONTROL | TALITE_CHANNEL_DEV_STATE));
    test("DEV group", talite_subscribe_channels(ctx, TALITE_CHANNEL_GROUP_DEV));
    auto packet = wire::encode(1, 1, 0, wire::chassis, {}, 0);
    test("disconnected teleop", talite_send_teleop_command(ctx, packet.data(), packet.size()),
         talite_result_transport_not_supported);
    test("missing listen identity", talite_connect_listen(ctx, "127.0.0.1", 4433, "/dev/null/not-a-file", "/dev/null/not-a-file", nullptr), talite_result_invalid_param);
    test("empty listen address", talite_connect_listen(ctx, "", 4433, "", "", nullptr), talite_result_invalid_param);
    test("clear state callback", talite_set_state_callback(ctx, nullptr));
    {
        const uint8_t bad_state[] = {0xff, 0xff};
        talite_state decoded{};
        require(!robot_state::DecodeTaliteState(bad_state, sizeof(bad_state), 1, decoded),
                "SDK contract corrupt state decode");
        passed.emplace_back("corrupt state decode");
    }
    return passed;
}

}
