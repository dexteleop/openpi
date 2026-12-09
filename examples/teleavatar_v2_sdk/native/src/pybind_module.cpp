#include "talite_client.h"
#include "joint_bounds.h"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <dlfcn.h>
#include <filesystem>
#include <set>

namespace py = pybind11;
using namespace pybind11::literals;
using namespace joint;
namespace {
template <class F> auto native(F f) {
    py::gil_scoped_release release;
    return f();
}
struct Fields {
    const py::dict& d;
    std::set<std::string> known;
    template <class T> void get(const char* k, T& value) {
        known.insert(k);
        if (d.contains(k)) value = d[k].cast<T>();
    }
    void finish() {
        for (auto kv : d) if (!known.count(py::cast<std::string>(kv.first))) throw py::value_error("Unknown option: "+py::str(kv.first).cast<std::string>());
    }
};
#define FIELD(reader,obj,key) reader.get(#key,obj.key)
Config config(const py::dict& d) {
    Config c;
    Fields r{d};
    FIELD(r, c, publish);
    FIELD(r, c, joint_only);
    FIELD(r, c, chassis);
    FIELD(r, c, pose);
    FIELD(r, c, ee_only);
    FIELD(r, c, ee_interpolate);
    FIELD(r, c, ee_workspace_min);
    FIELD(r, c, ee_workspace_max);
    FIELD(r, c, ee_measured_workspace_tolerance);
    FIELD(r, c, ee_right_to_left_pose);
    FIELD(r, c, ee_min_separation);
    FIELD(r, c, ee_separation_margin);
    FIELD(r, c, ee_max_acceleration);
    FIELD(r, c, ee_max_angular_acceleration);
    FIELD(r, c, ee_hold_tolerance_distance);
    FIELD(r, c, ee_hold_tolerance_angle);
    FIELD(r, c, ee_takeoff_distance);
    FIELD(r, c, ee_takeoff_angle);
    FIELD(r, c, ee_max_step);
    FIELD(r, c, ee_max_angle_step);
    FIELD(r, c, ee_max_speed);
    FIELD(r, c, ee_max_angular_speed);
    FIELD(r, c, ee_max_tracking_distance);
    FIELD(r, c, ee_max_tracking_angle);
    FIELD(r, c, ee_trigger_min);
    FIELD(r, c, ee_trigger_max);
    FIELD(r, c, strict_video_continuity);
    FIELD(r, c, video_queue);
    FIELD(r, c, max_frames);
    FIELD(r, c, max_bytes);
    FIELD(r, c, sensor_timeout);
    FIELD(r, c, max_vel);
    FIELD(r, c, takeoff_vel);
    FIELD(r, c, max_step);
    FIELD(r, c, soft_margin);
    FIELD(r, c, takeoff);
    FIELD(r, c, command_deviation);
    FIELD(r, c, tracking);
    FIELD(r, c, measured_limit_tolerance);
    FIELD(r, c, ramp);
    FIELD(r, c, tick);
    FIELD(r, c, lease);
    FIELD(r, c, progress_timeout);
    FIELD(r, c, initial_timeout);
    FIELD(r, c, allowed_fsm);
    FIELD(r, c, require_authority_flag);
    FIELD(r, c, base_lift_only);
    FIELD(r, c, lift_limit);
    FIELD(r, c, jog_lease);
    FIELD(r, c, chassis_limits);
    FIELD(r, c, joint_lower);
    FIELD(r, c, joint_upper);
    FIELD(r, c, joint_vel_limit);
    r.finish();
    return c;
}
CertOptions options(const py::dict& d) {
    CertOptions o;
    Fields r{d};
    FIELD(r, o, pki_dir);
    FIELD(r, o, cert_path);
    FIELD(r, o, key_path);
    FIELD(r, o, login_url);
    FIELD(r, o, issue_url);
    FIELD(r, o, hardware_id);
    FIELD(r, o, cert_environment);
    FIELD(r, o, platform_code);
    FIELD(r, o, username);
    FIELD(r, o, password);
    FIELD(r, o, http_timeout_ms);
    r.finish();
    return o;
}
py::dict certs(const py::dict& d, bool enroll) {
    auto o = options(d);
    auto id = native([&] { return certificates(o, enroll); });
    return py::dict("pki_dir"_a = id.pki, "cert_path"_a = id.cert, "key_path"_a = id.key, "renewed"_a = id.renewed);
}
py::dict report(const StopReport& r) {
    py::list windows;
    for (const auto& w : r.windows)
        windows.append(py::dict("phase"_a=w.phase, "sent"_a=w.sent, "skipped"_a=w.skipped,
                                "failures"_a=w.failures, "regressed"_a=w.regressed));
    return py::dict("windows"_a=windows, "first_hold_sent"_a=r.first_hold_sent, "local_latched"_a = r.local_latched, "commands_attempted"_a = r.commands_attempted,
        "complete"_a = r.complete, "interrupted"_a = r.interrupted, "cmd_frames_delta"_a = r.cmd_frames_delta,
        "robot_confirmed"_a = r.robot_confirmed, "retry_errors"_a = r.retry_errors, "errors"_a = r.errors);
}
template <typename T, size_t N>
std::array<T, N> values(const T (&field)[N]) {
    std::array<T, N> out;
    std::copy_n(field, N, out.begin());
    return out;
}
py::dict snapshot(const Snapshot& snap) {
    auto& s = snap.value;
    py::list arms;
    for (auto& a : s.arm) {
        auto& j = a.joint;
        auto& g = a.gripper;
        arms.append(py::dict("joint"_a = py::dict("position"_a = values(j.position), "velocity"_a = values(j.velocity), "effort"_a = values(j.effort),
            "struct_size"_a = j.struct_size, "fresh"_a = j.fresh, "dof"_a = j.dof, "sample_time_us"_a = j.sample_time_us),
            "ee"_a = py::dict("position"_a = values(a.ee.position), "orientation"_a = values(a.ee.orientation)),
            "gripper"_a = py::dict("struct_size"_a = g.struct_size, "fresh"_a = g.fresh, "position"_a = g.position, "effort"_a = g.effort),
            "tracking_error"_a = a.tracking_error, "last_reject"_a = int(a.last_reject), "last_reject_cmd_seq"_a = a.last_reject_cmd_seq));
    }
    auto& b = s.chassis;
    return py::dict("struct_size"_a = s.struct_size,
        "lift"_a = py::dict("struct_size"_a=s.lift.struct_size, "fresh"_a=s.lift.fresh, "enabled"_a=s.lift.enabled,
                            "position"_a=s.lift.position, "velocity"_a=s.lift.velocity), "arm"_a = arms, "recv_mono_s"_a = snap.recv, "callback_mono_s"_a = snap.callback_mono, "seq"_a = s.seq, "session_epoch"_a = s.session_epoch,
        "sample_time_us"_a = s.sample_time_us, "recv_time_us"_a = s.recv_time_us, "fresh_mask"_a = s.fresh_mask,
        "fsm"_a = int(s.fsm), "authority_active"_a = s.authority_active, "fault_active"_a = s.fault_active,
        "machine_error_code"_a = s.machine_error_code, "chassis"_a = py::dict("struct_size"_a = b.struct_size, "fresh"_a = b.fresh, "enabled"_a = b.enabled,
            "wheel_velocity"_a = values(b.wheel_velocity), "target_vx"_a = b.target_vx, "target_vy"_a = b.target_vy, "target_wz"_a = b.target_wz));
}
template <class F> auto poll(int ms, F f) {
    auto end = Clock::now()+std::chrono::milliseconds(ms);
    for (;;) {
        auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(end-Clock::now()).count();
        auto result = native([&] { return f(std::clamp<long>(remaining, 0, 50)); });
        if (PyErr_CheckSignals() != 0) throw py::error_already_set();
        if (result || Clock::now() >= end) return result;
    }
}
std::string dso(void* symbol) {
    Dl_info info{};
    if (!dladdr(symbol, &info)) throw std::runtime_error("Cannot resolve SDK library");
    return std::filesystem::canonical(info.dli_fname);
}
}
PYBIND11_MODULE(_talite_sdk, m) {
    m.def("_offline_snapshot", [] {
        Snapshot snap{};
        snap.recv = snap.callback_mono = monotonic();
        auto& s = snap.value;
        s.struct_size = sizeof(s);
        s.session_epoch = 3;
        s.seq = 1;
        s.fresh_mask = 192;
        s.fsm = talite_fsm_ready;
        for (size_t side = 0; side < 2; ++side) {
            auto& arm = s.arm[side];
            auto& j = arm.joint;
            j.fresh = true;
            j.dof = 7;
            for (size_t axis = 0; axis < 7; ++axis) {
                auto i = 8*side + axis + 1;
                j.position[axis] = (side ? -1. : 1.) * (.25 + i / 64.);
                j.velocity[axis] = 16 + i;
                j.effort[axis] = 32 + i;
            }
            for (int i=0; i<3; ++i) arm.ee.position[i] = side*8+i;
            for (int i=0; i<4; ++i) arm.ee.orientation[i] = side*8+i+3;
        }
        for (int i=0; i<4; ++i) s.chassis.wheel_velocity[i] = 10+i;
        return snapshot(snap);
    });
    m.def("abi_metadata", [] {
        auto abi = reinterpret_cast<int(*)()>(dlsym(RTLD_DEFAULT, "vr_quic_abi_version"));
        if (!abi) {
            auto h = dlopen(HORUS_ROOT "/sdk/lib/lib_quic.so", RTLD_NOW|RTLD_NOLOAD);
            if (!h) throw std::runtime_error("QUIC DSO missing");
            abi = reinterpret_cast<int(*)()>(dlsym(h, "vr_quic_abi_version"));
            dlclose(h);
        }
        if (!abi) throw std::runtime_error("QUIC ABI symbol missing");
        return py::dict("sdk_path"_a = dso(reinterpret_cast<void*>(&talite_create_context)),
            "quic_path"_a = dso(reinterpret_cast<void*>(abi)), "horus_dir"_a = HORUS_ROOT,
            "joint_config_sha256"_a = joint_config_sha256, "joint_limits"_a = std::array{lower, upper, vel_limit},
            "quic_abi"_a = native(abi), "sdk_version"_a = "1.1.0", "sizes"_a = std::array<size_t, 4>{
            sizeof(talite_state), offsetof(talite_state, arm), sizeof(talite_h265_stream_params), sizeof(talite_video_stats)});
    });
    m.def("inspect_certificates", [](py::dict d) { return certs(d, false); });
    m.def("ensure_certificates", [](py::dict d) { return certs(d, true); });
    m.def("offline_contract", &offline_contract, py::call_guard<py::gil_scoped_release>());
    m.def("monotonic", &monotonic);
    py::class_<TaliteClient>(m, "TaliteClient", py::release_gil_before_calling_cpp_dtor())
      .def(py::init([](py::dict d) { return std::make_unique<TaliteClient>(config(d)); }), "config"_a = py::dict())
      .def("connect", [](TaliteClient& c, py::dict d, py::dict cert) {
          Connection s;
          Fields r{d};
          FIELD(r, s, address);
          FIELD(r, s, log_dir);
          FIELD(r, s, tls);
          FIELD(r, s, listen_port);
          FIELD(r, s, server_cert);
          FIELD(r, s, server_key);
          FIELD(r, s, client_ca);
          r.finish();
          s.certificates = options(cert);
          native([&] {
              c.connect(s);
          });
      }, "connection"_a, "certificates"_a = py::dict())
      .def("wait_ready", [](TaliteClient& c, int ms) {
          return poll(ms, [&](int slice) { return c.wait_ready(slice) || c.latched(); }) && native([&] { return !c.latched(); });
      })
      .def("get_state", [](TaliteClient& c) { return snapshot(native([&] { return c.state(); })); })
      .def("raw_state", [](TaliteClient& c) { return snapshot(native([&] { return c.raw_state(); })); })
      .def("start_feedback", &TaliteClient::start_feedback, py::call_guard<py::gil_scoped_release>())
      .def("drain_feedback", [](TaliteClient& c) {
          auto batch = native([&]{ return c.drain_feedback(); });
          py::list samples;
          for (auto& s : batch.second) samples.append(snapshot(s));
          return py::make_tuple(batch.first, samples);
      })
      .def("video_drops", [](TaliteClient& c) {
          auto events = native([&]{ return c.video_drops(); });
          py::list out;
          for (const auto& e : events) {
              auto& h = e.header;
              out.append(py::dict("reason"_a=e.reason, "seq"_a=h.sequence, "source"_a=h.source,
                  "layout_version"_a=h.layout_version, "timestamp_us"_a=h.timestamp_us, "size"_a=h.size,
                  "width"_a=h.width, "height"_a=h.height, "key_frame"_a=h.key_frame,
                  "recv_time_us"_a=h.recv_time_us, "callback_mono_s"_a=e.at));
          }
          return out;
      })
      .def("session_info", [](TaliteClient& c) {
          auto s = native([&] { return c.session_info(); });
          return py::dict("struct_size"_a=s.struct_size, "session_epoch"_a = s.session_epoch, "generation"_a = s.generation, "state"_a = int(s.state),
              "arm_dof"_a = s.arm_dof, "flags"_a = s.flags, "cmd_rate_hz"_a = s.cmd_rate_hz);
              })
      .def("link_stats", [](TaliteClient& c) {
          auto s = native([&] { return c.link_stats(); });
          return py::dict("struct_size"_a = s.struct_size, "last_state_recv_us"_a = s.last_state_recv_us, "rtt_us"_a = s.rtt_us,
              "state_frames_received"_a = s.state_frames_received, "state_frames_lost"_a = s.state_frames_lost,
              "cmd_frames_sent"_a = s.cmd_frames_sent, "cmd_frames_skipped"_a = s.cmd_frames_skipped, "cmd_send_failures"_a = s.cmd_send_failures);
              })
      .def("video_stats", [](TaliteClient& c) {
          auto s = native([&] { return c.video_stats(); });
          return py::dict("frames"_a = s.frames, "bytes"_a = s.bytes, "missing"_a = s.missing, "invalid"_a = s.invalid,
              "loss_rate_percent"_a = s.loss_rate_percent, "callback_max_us"_a = s.callback_max_us);
              })
      .def("queue_stats", [](TaliteClient& c) {
          auto s = native([&] { return c.queue_stats(); });
          return py::dict("queued"_a = s.queued, "bytes"_a = s.bytes, "dropped"_a = s.dropped, "resets"_a = s.resets, "last_copy_us"_a = s.last_copy_us);
          })
      .def("events", &TaliteClient::events, py::call_guard<py::gil_scoped_release>())
      .def("take_video_frame", [](TaliteClient& c, int ms)->py::object{
          std::optional<Frame> f;
          poll(ms, [&](int slice) {
              f = c.take_video_frame(slice);
              return bool(f) || c.latched();
          });
          if (!f) return py::none();
          auto& v = f->meta;
          return py::dict("data"_a = py::bytes(reinterpret_cast<const char*>(f->bytes.data()), f->bytes.size()),
              "width"_a = v.width, "height"_a = v.height, "source"_a = v.source, "key_frame"_a = v.key_frame,
              "seq"_a = v.sequence, "session_epoch"_a = f->epoch, "stream_generation"_a = f->stream_generation,
              "layout_version"_a = v.layout_version, "timestamp_us"_a = v.timestamp_us, "recv_time_us"_a = v.recv_time_us, "recv_mono_s"_a = f->recv, "callback_mono_s"_a = f->callback_mono);
      }, "timeout_ms"_a = 50)
      .def("admit", &TaliteClient::admit, py::call_guard<py::gil_scoped_release>())
      .def("refresh_health", &TaliteClient::refresh_health, py::call_guard<py::gil_scoped_release>())
      .def("decoder_reset", &TaliteClient::decoder_reset, py::call_guard<py::gil_scoped_release>())
      .def("confirm_hold", &TaliteClient::confirm, py::call_guard<py::gil_scoped_release>())
      .def("submit", [](TaliteClient& c, uint64_t g, Q q, std::array<double, 2> grip, double remaining, double issued,
               std::optional<std::array<double, 3>> chassis, std::optional<std::array<std::array<double, 7>, 2>> poses) {
          native([&] {
              c.submit(g, Intent{q, grip, chassis, poses}, remaining, issued);
          });
      }, "generation"_a, "q"_a, "grip"_a, "remaining_s"_a, "issued_mono"_a, "chassis"_a = py::none(), "poses"_a = py::none())
      .def("submit_pose", &TaliteClient::submit_pose, "generation"_a, "poses"_a, "grip"_a, "remaining_s"_a,
           "issued_mono"_a, py::call_guard<py::gil_scoped_release>())
      .def("last_pose_command", &TaliteClient::last_pose_command, py::call_guard<py::gil_scoped_release>())
      .def("last_command", &TaliteClient::last_command, py::call_guard<py::gil_scoped_release>())
      .def("start_base_lift", &TaliteClient::start_base_lift, py::call_guard<py::gil_scoped_release>())
      .def("set_base_lift", &TaliteClient::set_base_lift,
           "vx"_a, "vy"_a, "wz"_a, "lift_enable"_a, "lift_trigger"_a, "lease_s"_a = 0.2,
           py::call_guard<py::gil_scoped_release>())
      .def("stop_base_lift_motion", &TaliteClient::stop_base_lift_motion, py::call_guard<py::gil_scoped_release>())
      .def("target_reached", &TaliteClient::target_reached, py::call_guard<py::gil_scoped_release>())
      .def("latched", &TaliteClient::latched, py::call_guard<py::gil_scoped_release>())
      .def("request_cancel", &TaliteClient::request_cancel, py::call_guard<py::gil_scoped_release>())
      .def("safe_stop", [](TaliteClient& c, int ms) {
          StopReport r;
          poll(ms, [&](int s) {
              r = c.safe_stop(s);
              return r.complete || r.interrupted;
          });
          return report(r);
      }, "timeout_ms"_a = 1000)
      .def("close", [](TaliteClient& c, int ms) {
          StopReport r;
          poll(ms, [&](int s) {
              r = c.close(s);
              return r.complete;
          });
          return report(r);
      }, "timeout_ms"_a = 1500);
}
