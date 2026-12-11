#include "talite_client.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <mutex>
#include <sys/file.h>
#include <fcntl.h>
#include <openssl/ssl.h>
#include <openssl/err.h>
#include <unistd.h>
#include <thread>

using namespace joint;
using namespace std::chrono_literals;
namespace fs = std::filesystem;
namespace {
void expect(bool pass, const char* message) {
    if (!pass) throw std::runtime_error(message);
}
template <class F> void rejected(F f, const std::string& prefix = {}) {
    try {
        f();
    } catch (const std::exception& e) {
        expect(std::string(e.what()).find(prefix) == 0, e.what());
        return;
    }
    throw std::runtime_error("Missing rejection");
}
template <class F> void until(F f) {
    auto end = Clock::now()+2s;
    while (!f()) {
        expect(Clock::now()<end, "Test wait timeout");
        std::this_thread::sleep_for(1ms);
    }
}
const Q origin{.41, 1.16, -.47, .90, .23, -.15, .60, -.50, -.92, .52, -1.28, .32, .55, -.52};
struct Entry {std::string name;
double t;
};
// Independent reader for the proto3 subset used by RobotCmdInfo. Nested readers must
// consume their complete payload, including the empty payload of an explicit release.
struct Reader {
    const uint8_t* p;
    const uint8_t* end;
    bool empty() const { return p == end; }
    uint64_t varint() {
        uint64_t n = 0;
        for (int shift = 0; shift < 64 && p < end; shift += 7) {
            auto b = *p++;
            n |= uint64_t(b & 127) << shift;
            if (!(b & 128)) return n;
        }
        throw std::runtime_error("Truncated varint");
    }
    void tag(unsigned field, unsigned type) {
        expect(varint() == ((field << 3) | type), "Unexpected protobuf tag");
    }
    Reader message(unsigned field) {
        tag(field, 2);
        auto n = varint();
        expect(n <= static_cast<size_t>(end-p), "Truncated message");
        auto begin = p;
        p += n;
        return {begin, p};
    }
    uint64_t fixed(size_t width) {
        expect(static_cast<size_t>(end-p) >= width, "Truncated fixed-width field");
        uint64_t result = 0;
        for (size_t i = 0; i < width; ++i) result |= uint64_t(*p++) << (8*i);
        return result;
    }
    float number() {
        uint32_t bits = fixed(4);
        float result;
        std::memcpy(&result, &bits, sizeof(result));
        expect(std::isfinite(result), "Nonfinite float on wire");
        return result;
    }
    float scalar(unsigned field) {
        tag(field, 5);
        return number();
    }
    void packed(unsigned field, double* out, size_t count) {
        auto body = message(field);
        for (size_t i = 0; i < count; ++i) out[i] = body.number();
        expect(body.empty(), "Wrong packed float count");
    }
};
struct Packet {
    uint64_t seq = 0;
    unsigned mask = 0, present = 0;
    Intent cmd;
    float lift = 0;
};
Packet decode(const uint8_t* data, size_t size) {
    Reader r{data, data+size};
    Packet packet;
    auto h = r.message(1);
    expect(h.end - h.p == 18, "Header size");
    h.tag(1, 1);
    expect(h.fixed(8) > 0, "Missing timestamp");
    h.tag(2, 1);
    packet.seq = h.fixed(8);
    r.tag(2, 0);
    expect(r.varint() == 2, "Wrong command source");
    r.tag(3, 0);
    const auto mask = r.varint();
    expect(mask <= 0x3f, "Reserved enable bits");
    packet.mask = mask;
    constexpr unsigned bits[] = {1, 2, 16, 32, 4, 8};
    for (unsigned field = 4; field <= 9; ++field) {
        if (r.empty() || (*r.p >> 3) != field) continue;
        auto body = r.message(field);
        const unsigned bit = bits[field-4];
        packet.present |= bit;
        if (mask & bit) {
            if (field <= 5) {
                unsigned side = field-4;
                expect(!body.empty(), "Enabled arm missing target");
                if ((*body.p >> 3) == 1) {
                    expect(!(mask & wire::lift) && !packet.cmd.poses, "Invalid JOINT combination");
                    auto joints = body.message(1);
                    joints.packed(1, packet.cmd.q.data() + 7*side, 7);
                    expect(joints.empty(), "Extra joint field");
                } else {
                    auto pose = body.message(2);
                    pose.tag(1, 0);
                    expect(pose.varint() == 1, "Expected shoulder-base frame");
                    if (!side) packet.cmd.poses.emplace();
                    auto& values = packet.cmd.poses.value()[side];
                    pose.packed(2, values.data(), 3);
                    pose.packed(3, values.data()+3, 4);
                    expect(pose.empty(), "Extra pose field");
                }
            } else if (field <= 7) {
                auto effort = body.scalar(2);
                expect(effort >= 0 && effort <= 1, "Gripper effort range");
                packet.cmd.grip[field-6] = effort;
            } else if (field == 8) {
                auto twist = body.message(1); // physical velocity
                packet.cmd.chassis = std::array<double,3>{twist.scalar(1), twist.scalar(2), twist.scalar(3)};
                expect(twist.empty(), "Extra twist field");
            } else {
                packet.lift = body.scalar(1);
                expect(std::abs(packet.lift) <= 1, "Lift trigger range");
            }
        }
        expect(body.empty(), "Extra domain fields or nonempty release");
    }
    expect(r.empty(), "Unexpected SDK field (including VR control/tags)");
    expect((packet.mask & packet.present) == packet.mask, "Enabled domain omitted");
    return packet;
}
wire::Bytes encode_whole_body_state(const talite_state& s) {
    using wire::Bytes;
    auto msg_field = [](Bytes& out, unsigned field, const Bytes& body) {
        wire::varint(out, (field << 3) | 2u);
        wire::varint(out, body.size());
        out.insert(out.end(), body.begin(), body.end());
    };
    auto uvarint_field = [](Bytes& out, unsigned field, uint64_t v) {
        if (!v) return;
        wire::varint(out, (field << 3) | 0u);
        wire::varint(out, v);
    };
    auto f64 = [](Bytes& out, double v) {
        uint64_t bits;
        std::memcpy(&bits, &v, sizeof(bits));
        wire::little_endian(out, bits);
    };
    auto packed_f64 = [&](Bytes& out, unsigned field, const double* vals, size_t n) {
        if (!n) return;
        Bytes buf;
        for (size_t i = 0; i < n; ++i) f64(buf, vals[i]);
        msg_field(out, field, buf);
    };
    auto packed_f32_arr = [&](Bytes& out, unsigned field, const auto* vals, size_t n) {
        if (!n) return;
        Bytes buf;
        for (size_t i = 0; i < n; ++i) wire::float32(buf, static_cast<float>(vals[i]));
        msg_field(out, field, buf);
    };
    auto quantity = [&](double v) {
        Bytes q;
        q.push_back((1u << 3) | 1u);
        f64(q, v);
        return q;
    };
    Bytes out, header;
    header.push_back(0x09);
    wire::little_endian(header, s.sample_time_us);
    header.push_back(0x11);
    wire::little_endian(header, s.seq);
    msg_field(out, 1, header);
    uvarint_field(out, 3, s.session_epoch);
    uvarint_field(out, 4, s.sample_time_us);
    uvarint_field(out, 5, s.seq);
    for (unsigned side = 0; side < 2; ++side) {
        const auto& a = s.arm[side];
        Bytes arm, pose;
        packed_f64(pose, 3, a.ee.position, 3);
        packed_f64(pose, 4, a.ee.orientation, 4);
        msg_field(arm, 1, pose);
        const size_t dof = std::min<size_t>(a.joint.dof, TALITE_ARM_MAX_DOF);
        if (dof) {
            packed_f64(arm, 2, a.joint.position, dof);
            packed_f32_arr(arm, 4, a.joint.velocity, dof);
            packed_f32_arr(arm, 5, a.joint.effort, dof);
        }
        msg_field(out, 9 + side, arm);
        Bytes grip;
        msg_field(grip, 3, quantity(a.gripper.position));
        msg_field(grip, 4, quantity(a.gripper.effort));
        msg_field(out, 11 + side, grip);
    }
    Bytes chassis;
    packed_f32_arr(chassis, 4, s.chassis.wheel_velocity, 4);
    wire::scalar(chassis, 5, s.chassis.target_vx);
    wire::scalar(chassis, 6, s.chassis.target_vy);
    wire::scalar(chassis, 7, s.chassis.target_wz);
    uvarint_field(chassis, 8, s.chassis.enabled);
    msg_field(out, 13, chassis);
    Bytes lift;
    msg_field(lift, 2, quantity(s.lift.position));
    msg_field(lift, 3, quantity(s.lift.velocity));
    uvarint_field(lift, 4, s.lift.enabled);
    msg_field(out, 14, lift);
    uvarint_field(out, 16, s.fresh_mask);
    Bytes exec;
    uvarint_field(exec, 2, static_cast<uint64_t>(s.fsm));
    uvarint_field(exec, 3, s.authority_active);
    for (unsigned side = 0; side < 2; ++side) {
        Bytes as;
        uvarint_field(as, 2, static_cast<uint64_t>(s.arm[side].last_reject));
        uvarint_field(as, 3, s.arm[side].last_reject_cmd_seq);
        msg_field(as, 4, quantity(s.arm[side].tracking_error));
        msg_field(exec, 4 + side, as);
    }
    uvarint_field(exec, 6, s.fault_active);
    if (s.machine_error_code) {
        wire::varint(exec, (7u << 3) | 0u);
        wire::varint(exec, static_cast<uint64_t>(static_cast<int64_t>(s.machine_error_code)));
    }
    msg_field(out, 17, exec);
    return out;
}
struct Fake {
    static Fake* current;
    std::atomic<talite_on_robot_state> state_cb{};
    std::atomic<talite_on_h265_stream> video_cb{};
    std::atomic<talite_on_error> error_cb{};
    std::atomic<bool> ready{true};
    std::string pinned_dir;
    uint32_t channels = 0;
    std::vector<Packet> packets;
    std::function<bool(const Packet&)> pause_packet;
    std::mutex mu;
    std::condition_variable cv;
    std::vector<Entry> entries;
    std::string failure, block;
    bool blocked = false, unblock = false, fail_once = false;
    talite_client_sign_fn sign = nullptr;
    void* user = nullptr;
    uint16_t scheme = 0;
    int signatures = 0;
    Fake() {
        current = this;
    }
    talite_result log(std::string name, std::optional<Packet> packet = {}) {
        std::unique_lock l(mu);
        if (packet) {
            expect(packet->seq > (packets.empty() ? 0 : packets.back().seq), "Regressed command sequence");
            packets.push_back(*packet);
        }
        entries.push_back({name, monotonic()});
        if ((name == block || (packet && pause_packet && pause_packet(*packet))) && !unblock) {
            blocked = true;
            cv.notify_all();
            cv.wait(l, [&] { return unblock; });
            entries.push_back({"late-return", monotonic()});
        }
        if (name == failure || (failure == "all sends" && packet)) {
            if (fail_once) failure.clear();
            return talite_result_internal_error;
        }
        return talite_result_success;
    }
    void unlock() {
        std::lock_guard l(mu);
        unblock = true;
        cv.notify_all();
    }
    template<class F> void while_blocked(F fn) {
        try {
            until([&]{ std::lock_guard l(mu); return blocked; });
            fn();
        } catch (...) { unlock(); throw; }
        unlock();
    }
    std::vector<Entry> trace() {
        std::lock_guard l(mu);
        return entries;
    }
    static Fake& at(void* c) {
        return *static_cast<Fake*>(c);
    }
    void signature() {
        if (!sign) return;
        uint8_t src[4] {
            1, 2, 3, 4
        }, dst[512] {
            };
        expect(sign(user, scheme, src, 4, dst, sizeof(dst))>0, "Signer died during teardown");
        expect(sign(user, scheme, src, 4, dst, 1)<0, "Signer overflow");
        ++signatures;
    }
    TaliteOps ops() {
        TaliteOps o;
        o.disconnect_barrier_verified = true;
        o.create_context = []()->void*{current->log("create");
        return current;
        };
        o.set_log_dir = [](void*c, const char* path) {
            expect(*path == '/', "Relative log dir");
            return at(c).log("log");
        };
        o.set_pki_dir = [](void*c, const char* path) {
            expect(*path == '/', "Relative PKI");
            at(c).pinned_dir = path;
            return at(c).log("pki");
        };
        o.set_client_signer = [](void*c, talite_client_sign_fn f, void* u, const uint16_t*s, size_t n) {
            auto& a = at(c);
            if (f) {
                expect(n == 1, "Scheme count");
                a.sign = f;
                a.user = u;
                a.scheme = *s;
            }
            else a.signature(); // Keep the borrowed pointer to exercise even the destroy path.
            return a.log(f?"signer":"clear-signer");
        };
        o.set_h265_stream_callback = [](void*c, talite_on_h265_stream f) {
            at(c).video_cb = f;
            return at(c).log(f?"video":"-video");
        };
        o.set_state_callback = [](void*c, talite_on_robot_state f) {
            at(c).state_cb = f;
            return at(c).log(f?"state":"-state");
        };
        o.set_error_callback = [](void*c, talite_on_error f) {
            at(c).error_cb = f;
            return at(c).log(f?"error":"-error");
        };
        o.subscribe_channels = [](void* c, uint32_t mask) {
            at(c).channels = mask;
            return at(c).log("subscribe");
        };
        o.connect = [](void*c, const char*) { return at(c).log("connect"); };
        o.connect_listen = [](void*c, const char*, uint16_t, const char*, const char*, const char*) { return at(c).log("listen"); };
        o.disconnect = [](void*c) {
            at(c).signature();
            return at(c).log("disconnect");
        };
        o.destroy_context = [](void*c) {
            at(c).signature();
            at(c).sign = nullptr;
            at(c).user = nullptr;
            return at(c).log("destroy");
        };
        o.wait_ready = [](void*c, uint32_t ms) {
            expect(ms == 0, "Blocking SDK wait");
            return at(c).ready?talite_result_success:talite_result_not_connected;
        };
        o.get_rtt_us = [](void* c, uint32_t* out) {
            *out = 125;
            return at(c).log("rtt");
        };
        o.send_teleop_command = [](void* c, const uint8_t* data, size_t size) {
            auto packet = decode(data, size);
            std::string name = "neutral";
            if (!packet.mask) name = "release";
            else if (!(packet.mask & 3)) name = packet.cmd.chassis ? "chassis" : "grippers";
            else if (packet.cmd.grip[0] != .1f || packet.cmd.grip[1] != .1f) name = "motion";
            return at(c).log(name, packet);
        };
        return o;
    }
    void emit(const talite_state& s) {
        auto bytes = encode_whole_body_state(s);
        talite_robot_state_params params{bytes.data(), bytes.size(), s.recv_time_us};
        state_cb.load()(&params);
    }
    void state(uint64_t seq) {
        talite_state s{};
        s.struct_size = sizeof(s);
        s.seq = seq;
        s.session_epoch = 3;
        s.authority_active = 1;
        s.fsm = talite_fsm_ready;
        s.fresh_mask = 1023;
        s.chassis.fresh = 1;
        for (size_t i = 0; i<2; i++) {
            auto& a = s.arm[i];
            a.joint.dof = 7;
            a.joint.fresh = 1;
            a.ee.orientation[3] = 1;
            std::copy_n(origin.begin()+7*i, 7, a.joint.position);
        }
        emit(s);
    }
};
Fake* Fake::current = nullptr;
Connection conn;
Config config() {
    Config c;
    c.publish = true;
    c.joint_only = true;
    c.chassis = true;
    c.sensor_timeout = 1;
    return c;
}
void connect_ready(TaliteClient& c) {
    c.connect(conn);
    expect(c.wait_ready(0), "Fake SDK handshake failed");
}
uint64_t hold(TaliteClient& c, Fake& f) {
    connect_ready(c);
    f.state(10);
    auto generation = c.admit(3, 10, 0, 1., {0,0}, true, monotonic());
    until([&] { return c.target_reached(); });
    f.state(11);
    expect(!c.confirm(generation), "Hold confirmed on one sample");
    f.state(12);
    expect(c.confirm(generation), "Stable hold rejected");
    return generation;
}
size_t index(const std::vector<Entry>& entries, const std::string& name, size_t start = 0) {
    for (size_t i = start; i<entries.size(); i++) if (entries[i].name == name) return i;
    throw std::runtime_error("missing trace entry "+name);
}
void readonly_and_callbacks() {
    Fake f;
    TaliteClient c({}, f.ops()), second({}, f.ops());
    c.connect(conn);
    auto n = f.trace().size();
    rejected([&] {
        second.connect(conn);
    });
    expect(n == f.trace().size(), "Second instance touched SDK");
    f.state(1);
    auto t = c.state().recv;
    f.state(1);
    expect(c.state().recv == t, "Repeated sequence refreshed");
    rejected([&] {
        c.admit(3, 1, 0, 1., {0,0}, true, monotonic());
    });
    auto cb = f.state_cb.load();
    std::atomic<bool> run{true};
    auto cb_bytes = encode_whole_body_state(talite_state{});
    std::thread callbacks([&] {
        talite_robot_state_params p{cb_bytes.data(), cb_bytes.size(), 0};
        while (run) cb(&p);
    });
    f.ready = false;
    auto waiting = std::async(std::launch::async, [&] { return c.wait_ready(10000); });
    auto reader = std::async(std::launch::async, [&] { return c.take_video_frame(10000); });
    auto closer = std::async(std::launch::async, [&] { return c.close(); });
    expect(c.close().complete && closer.get().complete, "Concurrent close");
    run = false;
    callbacks.join();
    expect(!reader.get() && !waiting.get(), "Close failed to interrupt read");
    auto trace = f.trace();
    expect(f.packets.empty(), "Read-only wrote");
    expect(f.channels == TALITE_CHANNEL_GROUP_DEV && index(trace, "subscribe") < index(trace, "connect"), "Video subscription");
    expect(index(trace, "-error")<index(trace, "disconnect") && index(trace, "clear-signer", index(trace, "disconnect"))<index(trace, "destroy"), "Teardown order");
}
void rollback() {
    for (auto name : {"log", "pki", "clear-signer", "video", "state", "error", "subscribe", "connect"}) {
        Fake f;
        TaliteClient c({}, f.ops());
        f.failure = name;
        f.fail_once = true;
        rejected([&] {
            c.connect(conn);
        });
        expect(f.trace().back().name == "destroy", "Partial init leaked");
    }
}
void queue_test() {
    for (auto policy : {"gop_fifo", "latest_keyframe"}) {
        Fake f;
        Config cfg;
        cfg.max_bytes = 4;
        cfg.max_frames = 2;
        cfg.video_queue = policy;
        TaliteClient c(cfg, f.ops());
        c.connect(conn);
        f.state(1);
        uint8_t bytes[2] {
            7, 9
        };
        talite_h265_stream_params v{};
        v.data = bytes;
        v.size = 2;
        v.key_frame = true;
        v.source = 2;
        f.video_cb.load()(&v);
        bytes[0] = 77;
        auto frame = c.take_video_frame(0);
        expect(frame && frame->bytes[0] == 7 && frame->epoch == 3, "Callback borrowed storage");
        for (int i = 1; i<6; ++i) {
            v.sequence = i;
            v.key_frame = i == 5;
            f.video_cb.load()(&v);
        }
        auto next = c.take_video_frame(0);
        expect(next && next->meta.sequence == 5 && c.queue_stats().dropped >= 3, "Broken GOP delivered");
        auto drops = c.video_drops();
        expect(!drops.empty() && drops.back().header.data == nullptr && c.video_drops().empty(), "Missing queue diagnostics");
        f.error_cb.load()(&f, talite_result_not_connected, "disconnected");
        expect(c.latched() && !c.events().empty(), "Disconnect missed");
    }
}
void partial() {
    for (auto failure : {"neutral", "motion"}) {
        Fake f;
        TaliteClient c(config(), f.ops());
        if (failure == std::string("neutral")) {
            connect_ready(c);
            f.failure = failure;
            f.fail_once = true;
            f.state(1);
            c.admit(3, 1, 0, 1., {0,0}, true, monotonic());
        } else {
            auto g = hold(c, f);
            { std::lock_guard l(f.mu); f.failure = failure; f.fail_once = true; }
            Intent cmd{origin, {.3, .7}, std::array<double,3>{.01, 0, 0}};
            c.submit(g, cmd, 1., monotonic());
        }
        until([&] { return c.latched(); });
        auto r = c.safe_stop();
        auto& release = f.packets.back();
        expect(r.complete && r.commands_attempted && !r.errors.empty() && !r.robot_confirmed, "Send failure hidden");
        expect(!release.mask && release.present == 0x37, "Release omitted an attempted domain");
        expect(c.link_stats().cmd_send_failures == 1, "Failed send count");
    }
}
void late(bool watchdog) {
    Fake f;
    auto cfg = config();
    cfg.progress_timeout = .04;
    TaliteClient c(cfg, f.ops());
    f.block = "neutral";
    connect_ready(c);
    f.state(1);
    c.admit(3, 1, 0, 1., {0,0}, true, monotonic());
    until([&] {
        std::lock_guard l(f.mu);
        return f.blocked;
    });
    const auto blocked_calls = f.trace().size();
    expect(c.session_info().generation == 0, "Active session_info bypassed admission cache");
    c.link_stats();
    expect(f.trace().size() == blocked_calls, "Diagnostics touched ctx during blocked send");
    if (watchdog) until([&] { return c.latched(); }); // Independent of the blocked SDK writer.
    auto r = c.safe_stop(5);
    expect(!r.complete && r.commands_attempted, "Blocked first send missing from pending stop report");
    expect(!c.close(5).complete, "Destroyed context under blocked writer");
    f.unlock();
    expect(c.close(2000).complete, "Late writer never drained");
    auto trace = f.trace();
    auto done = index(trace, "late-return");
    expect(done < index(trace, "release") && index(trace, "release") < index(trace, "destroy"),
           "Late send not revoked before destruction");
    expect(f.packets[1].mask == 0x34 && f.packets[1].present == 0x37 && !c.safe_stop().retry_errors.empty(),
           "First stop packet did not explicitly release unvalidated arms");
}
void summary(std::vector<double> v, const char* title) {
    std::sort(v.begin(), v.end());
    std::cout<<title<<" n="<<v.size();
    for (double p : {.5, .95, .99, 1.}) std::cout<<" "<<v.at(static_cast<size_t>(p*(v.size()-1)));
    std::cout<<"\n";
}
void session_and_stats() {
    Fake f;
    TaliteClient c(config(), f.ops());
    c.connect(conn);
    f.ready = false;
    f.state(10);
    expect(c.session_info().state == talite_session_state_connecting && !c.wait_ready(0), "State bypassed handshake");
    rejected([&]{ c.admit(3, 10, 0, 1., {0,0}, true, monotonic()); });
    f.ready = true;
    expect(c.wait_ready(0), "Session readiness");
    f.state(14);
    auto link = c.link_stats();
    expect(link.rtt_us == 125 && link.state_frames_received == 2 && link.state_frames_lost == 3 &&
           link.last_state_recv_us && link.cmd_frames_sent == 0, "State/RTT counters");
    auto info = c.session_info();
    expect(info.struct_size == 32 && info.state == talite_session_state_ready && info.flags == 31 &&
           info.cmd_rate_hz == 200 && info.arm_dof == 7 && info.session_epoch == 3, "Session capabilities");
    auto s = c.state().value;
    ++s.session_epoch;
    s.seq = 1;
    f.emit(s);
    expect(c.session_info().generation == info.generation+1 && c.session_info().session_epoch == 4,
           "State epoch did not advance session generation");
    f.ready = false;
    expect(!c.wait_ready(0) && c.session_info().state == talite_session_state_connecting, "Stale READY after disconnect");
}
void chassis_wire_axes() {
    auto twist = [](double right, double forward, double ccw) {
        Intent cmd;
        cmd.chassis = std::array<double,3>{right, forward, ccw};
        auto bytes = wire::encode(1, 1, wire::chassis, 0, cmd, 0);
        return decode(bytes.data(), bytes.size()).cmd.chassis.value();
    };
    // Gateway convention: field1=vx=right, field2=vy=forward (verified on S100).
    // round-trip must be identity: {right,forward,ccw} -> encode -> decode -> {right,forward,ccw}.
    expect(twist(0, .25, 0) == std::array<double,3>{0, .25, 0}, "Forward must encode as positive vy_m_s");
    expect(twist(.125, 0, .5) == std::array<double,3>{.125, 0, .5}, "Right/CCW must encode as positive vx_m_s/wz_rad_s");
}
void trajectory() {
    Fake f;
    auto cfg = config();
    cfg.lease = .18;
    TaliteClient c(cfg, f.ops());
    auto gen = hold(c, f);
    Intent cmd;
    cmd.q = origin;
    cmd.q[7] += .025;
    cmd.grip = {0., 1.};
    cmd.chassis = std::array<double, 3>{.01, 0, 0};
    c.submit(gen, cmd, 1., monotonic());
    until([&] { return c.target_reached(); });
    until([&] { return c.latched(); });
    auto r = c.safe_stop();
    auto trace = f.trace();
    expect(r.complete && r.commands_attempted && r.cmd_frames_delta>0 && !r.robot_confirmed, "Lease stop report");
    expect(r.first_hold_sent && r.windows.size() == 2 && r.cmd_frames_delta == 2, "Missing stop evidence");
    auto& release = f.packets.back();
    expect(!release.mask && release.present == 0x37, "Incomplete release");
    const auto end = f.packets.size();
    expect(f.packets[end-2].mask == 0x37 && f.packets[end-2].cmd.chassis == std::array<double,3>{} &&
           f.packets[end-2].cmd.grip[0] == .1f && f.packets[end-2].cmd.q[7] == static_cast<float>(cmd.q[7]),
           "Missing atomic neutral hold before release");
    double prev = static_cast<float>(origin[7]);
    bool intermediate = false, saw_base = false, saw_grips = false;
    for (size_t k = 0; k + 2 < end; ++k) {
        auto& packet = f.packets[k];
        expect(packet.mask == 0x37 && packet.present == 0x37 && !packet.cmd.poses, "Wrong joint+chassis command domains");
        saw_base |= packet.cmd.chassis.value() == std::array<double,3>{.01f,0,0};
        saw_grips |= packet.cmd.grip == std::array<double,2>{0,1};
        for (size_t i = 0; i < 14; ++i) {
            double x = packet.cmd.q[i];
            if (i == 7) {
                expect(x >= prev && x-prev <= cfg.tick*cfg.max_vel+1e-7, "Interpolation jump");
                intermediate |= x > static_cast<float>(origin[7]) && x < static_cast<float>(cmd.q[7]);
                prev = x;
            } else expect(x == static_cast<float>(origin[i]), "Unselected axis changed");
        }
    }
    expect(intermediate && prev == static_cast<float>(cmd.q[7]) && saw_base && saw_grips, "Motion endpoint");
    std::vector<double> jitter;
    double last = 0;
    for (auto& e : trace) if (e.name == "motion") {
        if (last) jitter.push_back(1000*std::abs(e.t-last-cfg.tick));
        last = e.t;
    }
    summary(jitter, "Writer absolute period error ms P50/P95/P99/max");
}
void domain_failures() {
    for (std::string fail : {"motion", "release", "all sends"}) {
        Fake f;
        TaliteClient c(config(), f.ops());
        auto g = hold(c, f);
        { std::lock_guard l(f.mu); f.failure = fail; }
        Intent cmd;
        cmd.q = origin;
        cmd.grip = {.3, .7};
        cmd.chassis = std::array<double, 3>{0, .02, 0};
        if (fail == "motion") {
            c.submit(g, cmd, .8, monotonic());
            until([&] { return c.latched(); });
        }
        auto r = c.safe_stop();
        expect(!r.errors.empty() && r.complete && r.commands_attempted, "Failure hidden");
        auto& w = r.windows.back();
        expect(w.phase == "release" && f.packets.back().present == 0x37, "Release skipped");
        if (fail != "motion") {
            expect(w.failures == 3 && w.sent == 0 && r.errors.back().find("unresolved") != std::string::npos,
                   "Missing release retries");
        }
    }
}
void pose_mode() {
    Fake f;
    auto cfg = config();
    cfg.pose = true;
    cfg.ee_workspace_min[1] = .2; // The joint-referenced pose probe has its own deviation bounds.
    TaliteClient c(cfg, f.ops());
    auto g = hold(c, f);
    Intent cmd;
    cmd.q = origin;
    cmd.chassis = std::array<double, 3>{};
    cmd.poses = std::array<std::array<double, 7>, 2>{};
    for (auto& pose : *cmd.poses) {
        pose[0] = .001;
        pose[6] = 1.;
    }
    c.submit(g, cmd, .5, monotonic());
    until([&] { return c.target_reached(); });
    {
        std::lock_guard l(f.mu);
        for (auto& packet : f.packets) {
            expect(packet.mask == 0x37 && packet.cmd.poses, "Pose hold/target must include EE and chassis");
        }
        const auto& pose = f.packets.back().cmd.poses.value()[1];
        expect(pose[0] == .001f && pose[6] == 1., "Pose mode/xyzw ABI");
    }
    (*cmd.poses)[1][6] = .1;
    rejected([&] {
        c.submit(g, cmd, .5, monotonic());
    });
    expect(c.latched(), "Invalid quaternion accepted");
}
Config ee_config() {
    auto cfg = config();
    cfg.chassis = false;
    cfg.ee_only = true;
    cfg.pose = true;
    cfg.require_authority_flag = false;
    cfg.allowed_fsm.push_back(0);
    return cfg;
}
talite_state ee_state(bool authority = false) {
    talite_state s{};
    s.struct_size = sizeof(s);
    s.seq = 1;
    s.sample_time_us = 1;
    s.fresh_mask = 3; // S100 EE feedback only, state epoch zero.
    s.authority_active = authority;
    for (int i = 0; i < 2; ++i) {
        s.arm[i].ee.position[1] = .23*(1-2*i);
        s.arm[i].ee.orientation[3] = 1.00001;
        s.arm[i].joint.position[0] = NAN; // Unavailable joints cannot participate in EE admission.
    }
    return s;
}
void next_ee_sample(Fake& f, talite_state& s) {
    ++s.seq;
    ++s.sample_time_us;
    f.emit(s);
}
uint64_t ee_admit(TaliteClient& c, Fake& f, talite_state s) {
    connect_ready(c);
    f.emit(s);
    f.emit(s); // Identical duplicate including unavailable joint data.
    auto g = c.admit(s.session_epoch, 1, 0, 1., {0,0}, true, monotonic());
    until([&] { return c.target_reached(); });
    return g;
}
uint64_t ee_hold(TaliteClient& c, Fake& f, bool authority = false) {
    auto s = ee_state(authority);
    auto g = ee_admit(c, f, s);
    next_ee_sample(f, s);
    expect(!c.confirm(g), "Early EE hold confirmation");
    next_ee_sample(f, s);
    expect(c.confirm(g), "EE hold not confirmed");
    return g;
}
void ee_trajectory(bool ramp) {
    Fake f;
    auto cfg = ee_config();
    cfg.ee_interpolate = ramp;
    cfg.ramp = .06;
    TaliteClient c(cfg, f.ops());
    auto g = ee_hold(c, f);
    auto target = c.last_pose_command();
    for (auto side : {0, 1}) {
        expect(target[side][1] == .23*(1-2*side) && target[side][6] == 1., "Wrong frozen EE admission pose");
        target[side][0] = .01;
        const double half_angle = side ? .00001 : .24;
        target[side][5] = -std::sin(half_angle);
        target[side][6] = -std::cos(half_angle);
    }
    if (!ramp) std::this_thread::sleep_for(60ms);
    c.submit_pose(g, target, {.2, .4}, .5, monotonic());
    until([&] { return c.target_reached() || c.latched(); });
    if (c.latched()) throw std::runtime_error(c.safe_stop().errors.at(0));
    // A second policy waypoint names exactly the same rotations with the opposite quaternion sign.
    auto same = c.last_pose_command();
    for (auto& pose : same) for (size_t j = 3; j < 7; ++j) pose[j] = -pose[j];
    c.submit_pose(g, same, {.2, .4}, .5, monotonic());
    until([&] { return c.target_reached(); });
    auto report = c.safe_stop();
    expect(report.complete && report.errors.empty() && report.first_hold_sent &&
           report.windows.size() == 2 && report.cmd_frames_delta == 2, "EE revoke send evidence");
    bool intermediate = false;
    std::array<double, 2> previous{};
    for (size_t i = 0; i+2 < f.packets.size(); ++i) {
        const auto& packet = f.packets[i];
        expect(packet.mask == 0x33 && packet.cmd.poses, "Expected EE target");
        for (unsigned side = 0; side < 2; ++side) {
            const auto& pose = packet.cmd.poses.value()[side];
            double x = pose[0], fraction = x/.01;
            expect(x >= previous[side] && x <= .01f && pose[1] == .23f*(1-2*int(side)), "EE position ramp");
            double expected_grip = .1 + fraction*(side ? .3 : .1);
            expect(std::abs(packet.cmd.grip[side]-expected_grip) < 1e-6, "EE gripper ramp");
            double half_angle = fraction*(side ? .00001 : .24);
            expect(std::abs(pose[5]-std::sin(half_angle)) < 1e-7 &&
                   std::abs(pose[6]-std::cos(half_angle)) < 1e-7, "EE shortest arc SLERP");
            intermediate |= x > 0 && x < .01f;
            previous[side] = x;
        }
    }
    expect(intermediate == ramp && previous[0] == .01f && previous[1] == .01f, "EE ramp endpoint");
    const auto& hold = f.packets[f.packets.size()-2];
    expect(hold.cmd.poses && hold.cmd.poses.value()[0][0] == previous[0] && hold.cmd.grip[1] == .1f,
           "EE stop hold");
    expect(!f.packets.back().mask && f.packets.back().present == 0x33, "EE release");
}
void ee_rejections() {
    for (std::string fault : {"workspace", "step", "angle step", "speed", "angular speed", "distance", "angle",
                              "quaternion", "NaN", "trigger", "expired", "lease", "sensor", "fault", "reject",
                              "epoch", "duplicate xyz", "duplicate xyzw", "tracking", "fresh mask", "feedback quaternion",
                              "feedback workspace", "FSM", "joint submission", "authority", "machine error", "angular tracking"}) {
        Fake f;
        auto cfg = ee_config();
        if (fault == "step") cfg.ee_max_step = .001;
        if (fault == "angle step") cfg.ee_max_angle_step = .001;
        if (fault == "speed") cfg.ee_max_speed = .01;
        if (fault == "angular speed") cfg.ee_max_angular_speed = .01;
        if (fault == "distance" || fault == "tracking") cfg.ee_max_tracking_distance = .001;
        if (fault == "angle") cfg.ee_max_tracking_angle = .001;
        if (fault == "authority") cfg.require_authority_flag = true;
        if (fault == "lease") cfg.lease = .05;
        if (fault == "sensor" || fault == "fresh mask") cfg.sensor_timeout = .12;
        TaliteClient c(cfg, f.ops());
        auto g = ee_hold(c, f, cfg.require_authority_flag);
        auto target = c.last_pose_command();
        auto s = c.state().value;
        ++s.seq;
        if (fault == "fault") s.fault_active = true;
        else if (fault == "authority") s.authority_active = 0;
        else if (fault == "machine error") s.machine_error_code = 1;
        else if (fault == "angular tracking") {
            s.arm[1].ee.orientation[3] = 0.;
            s.arm[1].ee.orientation[0] = 1.;
        }
        else if (fault == "reject") s.arm[0].last_reject = talite_reject_collision;
        else if (fault == "epoch") s.session_epoch = 3;
        else if (fault == "duplicate xyz") { --s.seq; s.arm[1].ee.position[1] += .001; }
        else if (fault == "duplicate xyzw") { --s.seq; s.arm[0].ee.orientation[3] = 0.; s.arm[0].ee.orientation[0] = 1.; }
        else if (fault == "tracking") s.arm[1].ee.position[0] = .004;
        else if (fault == "fresh mask") {
            s.fresh_mask = 1;
            // A single transient FK fresh_mask blip must not latch; persistent loss past sensor_timeout must latch.
            f.emit(s);
            expect(!c.latched(), "Single transient EE fresh_mask blip latched");
            for (int i = 0; i < 6 && !c.latched(); ++i) {
                std::this_thread::sleep_for(30ms);
                ++s.seq;
                f.emit(s);
                try { c.refresh_health(cfg.sensor_timeout, {0, 0}, monotonic()); } catch (...) {}
            }
        }
        else if (fault == "feedback quaternion") s.arm[1].ee.orientation[3] = 0;
        else if (fault == "feedback workspace") s.arm[0].ee.position[2] = 2.;
        else if (fault == "FSM") s.fsm = talite_fsm_left_arm_only;
        else if (fault == "joint submission") rejected([&] { c.submit(g, {}, .5, monotonic()); });
        else {
            double issued = monotonic();
            std::array<double, 2> grip{.1, .1};
            if (fault == "workspace") target[1][0] = 1.;
            if (fault == "step" || fault == "speed" || fault == "distance") target[1][0] = .01;
            if (fault == "angle step" || fault == "angular speed" || fault == "angle") {
                target[0][3] = std::sin(.05);
                target[0][6] = std::cos(.05);
            }
            if (fault == "quaternion") target[0][6] = 0.;
            if (fault == "NaN") target[1][0] = NAN;
            if (fault == "trigger") grip[1] = 1.1;
            if (fault == "expired") issued -= 1.;
            auto submit = [&] { c.submit_pose(g, target, grip, .5, issued); };
            if (fault == "lease" || fault == "sensor") {
                submit();
                until([&] { return c.latched(); });
            } else rejected(submit);
        }
        f.emit(s);
        expect(c.latched(), fault.c_str());
        expect(c.safe_stop().complete, "EE stop did not drain");
    }
}
void ee_in_flight_revoke() {
    for (std::string reason : {"expiry", "cancel", "tracking"}) {
        Fake f;
        auto cfg = ee_config();
        cfg.ee_interpolate = false;
        cfg.ee_max_tracking_distance = .02;
        cfg.progress_timeout = 1.;
        TaliteClient c(cfg, f.ops());
        auto g = ee_hold(c, f);
        auto hold = c.last_pose_command();
        auto target = hold;
        target[1][0] += .015;
        {
            std::lock_guard l(f.mu);
            f.block = "motion";
        }
        size_t stop_begin = 0;
        try {
            c.submit_pose(g, target, {.3, .3}, .1, monotonic());
            until([&] { std::lock_guard l(f.mu); return f.blocked; });
            stop_begin = f.packets.size();
            expect(f.packets.back().cmd.poses.value()[1][0] == .015f, "Wrong in-flight EE target");
            // Newer goal and lease must not hide an older packet blocked in send.
            std::this_thread::sleep_for(5ms); // Allow a legal waypoint interval for the return.
            c.submit_pose(g, hold, {.1, .1}, .8, monotonic());
            if (reason == "tracking") {
                auto s = c.state().value;
                ++s.seq;
                s.arm[1].ee.position[0] = -.015; // Within .02 of hold, outside .02 of in-flight target.
                f.emit(s);
                expect(c.latched(), "In-flight EE tracking failure lost");
            } else if (reason == "cancel") {
                c.request_cancel();
            } else {
                until([&] { return c.latched(); });
            }
            expect(!c.safe_stop(5).complete && !c.close(5).complete, "Blocked EE send reported drained");
        } catch (...) {
            f.unlock();
            throw;
        }
        f.unlock();
        auto report = c.close(2000);
        expect(report.complete && report.commands_attempted, "EE writer not drained before close");
        auto trace = f.trace();
        size_t returned = index(trace, "late-return");
        auto released = index(trace, "release", returned);
        index(trace, "destroy", released);
        expect(std::none_of(trace.begin()+returned, trace.end(), [](auto& e) { return e.name == "motion"; }),
               "EE send resumed after revoke");
        const auto& stop = f.packets.at(stop_begin);
        expect(f.packets.size() == stop_begin+2 && !f.packets.back().mask && stop.mask == 0x33 &&
               stop.cmd.poses == f.packets.front().cmd.poses,
               "Stop hold retransmitted an invalidated in-flight pose");
    }
}
void ee_swept_clearance() {
    for (bool move_feedback : {false, true}) {
        Fake f;
        auto cfg = ee_config();
        cfg.ee_right_to_left_pose = Pose{0, 0, 0, 0, 0, 0, 1};
        TaliteClient c(cfg, f.ops());
        auto s = ee_state();
        s.arm[0].ee.position[0] = .079;
        s.arm[0].ee.position[1] = .018;
        s.arm[1].ee.position[1] = 0;
        auto g = ee_admit(c, f, s);
        for (int i = 0; i < 2; ++i) next_ee_sample(f, s);
        expect(c.confirm(g), "81 mm endpoint rejected");
        if (move_feedback) {
            ++s.seq;
            s.arm[0].ee.position[1] = -.018;
            f.emit(s);
        } else {
            auto target = c.last_pose_command();
            target[0][1] = -.018;
            rejected([&]{ c.submit_pose(g, target, {.1,.1}, .5, monotonic()); });
        }
        expect(c.latched(), "Accepted 79 mm swept clearance between two 81 mm endpoints");
        expect(c.safe_stop().errors.at(0) == "TCP path violates minimum arm separation", "Wrong swept clearance failure");
    }

    // Both segments move. Their interiors intersect only after rotating and
    // translating the right shoulder coordinates into the left frame.
    Fake f;
    auto cfg = ee_config();
    cfg.ee_min_separation = .005;
    cfg.ee_separation_margin = .002;
    cfg.ee_right_to_left_pose = Pose{.3, -.2, .006, 0, 0, std::sqrt(.5), std::sqrt(.5)};
    auto s = ee_state();
    s.arm[0].ee.position[0] = .27;
    s.arm[0].ee.position[1] = -.2;
    s.arm[1].ee.position[0] = -.045;
    s.arm[1].ee.position[1] = 0;
    TaliteClient c(cfg, f.ops());
    auto g = ee_admit(c, f, s);
    for (int i = 0; i < 2; ++i) next_ee_sample(f, s);
    expect(c.confirm(g), "Transformed hold");
    auto target = c.last_pose_command();
    target[0][0] = .33;
    target[1][0] = .015;
    rejected([&]{ c.submit_pose(g, target, {.1,.1}, .5, monotonic()); });
    expect(c.latched(), "Missed transformed interior closest points and margin");
    expect(c.safe_stop().errors.at(0) == "TCP path violates minimum arm separation", "Wrong transformed clearance failure");
}
void ee_hold_and_takeoff() {
    for (bool angular : {false, true}) {
        Fake f;
        auto cfg = ee_config();
        cfg.ee_max_angle_step = .25;
        cfg.ee_takeoff_angle = .25;
        TaliteClient c(cfg, f.ops());
        auto s = ee_state();
        auto g = ee_admit(c, f, s);
        auto emit = [&](double drift) {
            if (angular) {
                s.arm[0].ee.orientation[2] = std::sin(drift/2);
                s.arm[0].ee.orientation[3] = std::cos(drift/2);
            } else s.arm[0].ee.position[0] = drift;
            next_ee_sample(f, s);
        };
        emit(0);
        emit(angular ? -.35 : -.14);
        expect(!c.confirm(g), "Hold confirmed across unconverged feedback");
        emit(0);
        expect(!c.confirm(g), "Non-consecutive hold confirmation");
        emit(0);
        expect(c.confirm(g), "Converged hold rejected");
        emit(angular ? -.2 : -.14);
        auto target = c.last_pose_command();
        if (angular) {
            target[0][5] = std::sin(.1/2);
            target[0][6] = std::cos(.1/2);
        } else target[0][0] = .08;
        rejected([&]{ c.submit_pose(g, target, {.1,.1}, .5, monotonic()); });
        expect(c.latched(), "Accepted excessive measured first takeoff");
        expect(c.safe_stop().errors.at(0) == "Measured EE takeoff step exceeded", "Wrong first takeoff failure");
    }
}
void ee_mixed_staging_clearance(bool drift_after_submit) {
    Fake f;
    auto cfg = ee_config();
    cfg.ee_interpolate = false;
    cfg.ee_right_to_left_pose = Pose{0, 0, 0, 0, 0, 0, 1};
    TaliteClient c(cfg, f.ops());
    auto s = ee_state();
    s.arm[0].ee.position[1] = 0;
    s.arm[1].ee.position[0] = .040;
    s.arm[1].ee.position[1] = .040;
    s.arm[1].ee.position[2] = .079;
    auto g = ee_admit(c, f, s);
    auto emit = [&]{ next_ee_sample(f, s); };
    emit(); emit();
    expect(c.confirm(g), "Mixed-pair hold failed");
    auto target = c.last_pose_command();
    target[1][1] = -.040;
    auto first = Clock::now();
    c.submit_pose(g, target, {.2,.2}, .8, monotonic());
    until([&]{ return c.latched() || c.last_pose_command()[1][1] == -.040; });
    if (c.latched()) throw std::runtime_error(c.safe_stop().errors.at(0));
    // In mm, the mixed sweep crosses (40,0,0) on the left and (40,0,79)
    // on the right. All three full-pair sweeps clear the 80 mm minimum.
    target[0][0] = .080;
    target[1][0] = .120;
    target[1][1] = 0;
    if (drift_after_submit) {
        s.arm[1].ee.position[1] = -.040;
        emit();
        { std::lock_guard l(f.mu); f.block = "motion"; }
    }
    std::this_thread::sleep_until(first + std::chrono::duration<double>(cfg.ramp));
    if (drift_after_submit) {
        f.while_blocked([&]{
            c.submit_pose(g, target, {.2,.2}, .8, monotonic());
            s.arm[1].ee.position[1] = .040;
            emit();
        });
        until([&]{ return c.latched(); });
    } else {
        rejected([&]{ c.submit_pose(g, target, {.2,.2}, .8, monotonic()); });
    }
    expect(c.safe_stop().errors.at(0) == "TCP path violates minimum arm separation", "Mixed sweep missed");
    for (const auto& pkt : f.packets)
        if (pkt.cmd.poses) expect((*pkt.cmd.poses)[0][0] == 0, "Unsafe left target staged");
}
void ee_takeoff_drift_before_write() {
    Fake f;
    auto cfg = ee_config();
    cfg.ee_max_step = .01;
    cfg.ee_takeoff_distance = .01;
    TaliteClient c(cfg, f.ops());
    auto g = ee_hold(c, f);
    auto target = c.last_pose_command();
    target[0][0] = .008;
    { std::lock_guard l(f.mu); f.block = "neutral"; }
    f.while_blocked([&]{
        c.submit_pose(g, target, {.2,.2}, .8, monotonic());
        auto s = c.state().value;
        ++s.seq;
        s.arm[0].ee.position[0] = -.005;
        f.emit(s);
    });
    until([&]{ return c.latched(); });
    expect(c.safe_stop().errors.at(0) == "Measured EE takeoff step exceeded", "Writer missed takeoff drift");
    for (const auto& pkt : f.packets) if (pkt.cmd.poses) expect(!(*pkt.cmd.poses)[0][0], "Staged drifted takeoff");
}
void ee_hold_sample_clock() {
    Fake f;
    auto cfg = ee_config();
    cfg.sensor_timeout = .12;
    TaliteClient c(cfg, f.ops());
    auto s = ee_state();
    s.sample_time_us = 100;
    auto g = ee_admit(c, f, s);
    auto sample = [&](uint64_t stamp){ ++s.seq; s.sample_time_us = stamp; f.emit(s); };
    // Equal adjacent timestamps (50 Hz broadcast vs 45 Hz FK) confirm hold while fresh.
    sample(101); sample(101);
    expect(c.confirm(g), "Equal adjacent timestamps within sensor_timeout blocked hold");
    // A clock that stops advancing beyond sensor_timeout still latches as frozen.
    for (int i = 0; i < 6 && !c.latched(); ++i) {
        std::this_thread::sleep_for(30ms);
        sample(101);
        try { c.refresh_health(cfg.sensor_timeout, {0, 0}, monotonic()); } catch (...) {}
    }
    expect(c.latched(), "Frozen positive sample clock failed to latch");
    expect(c.safe_stop().errors.at(0) == "Frozen robot sample clock", "Wrong frozen-clock failure");
}
void ee_hold_requires_fresh_poses() {
    Fake f;
    TaliteClient c(ee_config(), f.ops());
    auto s = ee_state();
    auto g = ee_admit(c, f, s);
    s.fresh_mask = 0;
    next_ee_sample(f, s);
    next_ee_sample(f, s);
    expect(!c.confirm(g), "Post-hold frames without fresh EE used cached pre-hold poses");
    s.fresh_mask = TALITE_STATE_SRC_LEFT_EE | TALITE_STATE_SRC_RIGHT_EE;
    next_ee_sample(f, s);
    expect(!c.confirm(g), "One fresh bimanual sample completed EE hold");
    next_ee_sample(f, s);
    expect(c.confirm(g), "Fresh bimanual feedback failed to confirm EE hold");
}
void ee_hold_zero_sample_clock() {
    Fake f;
    TaliteClient c(ee_config(), f.ops());
    auto s = ee_state();
    s.sample_time_us = 0;
    auto g = ee_admit(c, f, s);
    auto zero_sample = [&] {
        ++s.seq;
        s.sample_time_us = 0;
        f.emit(s);
    };
    // Firmware leaving sample_time_us=0 still confirms hold on fresh state frames.
    zero_sample();
    zero_sample();
    expect(c.confirm(g), "Zero sample_time_us firmware blocked EE hold");
    // Once a positive timestamp is observed, regressing back to 0 latches.
    next_ee_sample(f, s);
    const auto previous = s.sample_time_us;
    zero_sample();
    expect(c.latched(), "Regression to a zero timestamp failed to latch");
    expect(c.safe_stop().errors.at(0) == "Robot sample clock regressed: sample=0, previous=" + std::to_string(previous),
           "Wrong zero-clock failure");
}
void ee_takeoff_drift_during_send() {
    Fake f;
    auto cfg = ee_config();
    cfg.ee_interpolate = false;
    cfg.ee_max_step = .01;
    cfg.ee_takeoff_distance = .01;
    TaliteClient c(cfg, f.ops());
    auto g = ee_hold(c, f);
    auto target = c.last_pose_command();
    target[0][0] = target[1][0] = .008;
    { std::lock_guard l(f.mu); f.pause_packet = [](const Packet& p){ return p.cmd.poses && (*p.cmd.poses)[0][0] != 0; }; }
    c.submit_pose(g, target, {.2,.2}, .8, monotonic());
    f.while_blocked([&] {
        auto s = c.state().value;
        s.arm[1].ee.position[0] = -.005;
        next_ee_sample(f, s);
    });
    until([&]{ return c.latched(); });
    expect(c.safe_stop().errors.at(0) == "Measured EE takeoff step exceeded", "Missed drift during send");
    expect(f.packets.back().mask == 0 && f.packets.back().present == 0x33, "In-flight arm command not released");
}
// Replay the Python zero planner's actual xyz/xyzw/trigger rows with fake SDK I/O.
void replay_zero_path(const char* filename, bool interpolate) {
    Fake f;
    auto cfg = ee_config();
    cfg.ee_interpolate = interpolate;
    cfg.ee_max_acceleration = cfg.ee_max_angular_acceleration = 1.;
    TaliteClient c(cfg, f.ops());
    std::ifstream path(filename);
    Poses poses;
    std::array<double, 2> grip;
    auto read = [&]{
        for (int side : {0, 1}) {
            for (double& x : poses[side]) expect(bool(path >> x), "Invalid zero pose row");
            expect(bool(path >> grip[side]), "Missing zero trigger");
        }
    };
    read();
    auto s = ee_state();
    s.sample_time_us = 1;
    for (int side : {0, 1}) {
        std::copy_n(poses[side].begin(), 3, s.arm[side].ee.position);
        std::copy_n(poses[side].begin()+3, 4, s.arm[side].ee.orientation);
    }
    auto g = ee_admit(c, f, s);
    auto emit = [&] {
        ++s.seq;
        s.sample_time_us += static_cast<uint64_t>(cfg.ramp*1e6);
        f.emit(s);
    };
    emit(); emit();
    expect(c.confirm(g), "Zero path hold failed");
    while (path >> std::ws && !path.eof()) {
        read();
        emit();
        c.refresh_health(.8, {0,0}, monotonic());
        c.submit_pose(g, poses, grip, .8, monotonic());
        std::this_thread::sleep_for(std::chrono::duration<double>(cfg.ramp));
    }
    until([&]{ return c.target_reached() || c.latched(); });
    expect(c.target_reached() && c.last_pose_command() == poses, "Zero path did not reach final waypoint");
    expect(c.safe_stop().errors.empty(), "Zero path stop failed");
}
void ee_acceleration() {
    for (bool angular : {false, true}) {
        Fake f;
        auto cfg = ee_config();
        cfg.ramp = .10;
        if (angular) cfg.ee_max_angular_acceleration = 5.;
        else cfg.ee_max_acceleration = 5.;
        TaliteClient c(cfg, f.ops());
        auto g = ee_hold(c, f);
        auto target = c.last_pose_command();
        auto move = [&](double position) {
            if (angular) {
                target[1][4] = std::sin(position/2);
                target[1][6] = std::cos(position/2);
            } else target[1][0] = position;
            c.submit_pose(g, target, {.1,.1}, .5, monotonic());
        };
        move(.002); // 0.02 units/s, 4 units/s^2 at a 5 ms corner.
        until([&]{ return c.target_reached(); });
        move(.004);
        until([&]{
            auto p = c.last_pose_command()[1];
            return (angular ? 2*std::asin(p[4]) : p[0]) > .0026;
        });
        // Reverse direction mid-ramp. Both speeds are legal from rest, but
        // the change relative to the already staged velocity exceeds the cap.
        rejected([&]{ move(.0015); });
        expect(c.latched(), "Missed command velocity reversal");
        expect(c.safe_stop().errors.at(0) == "EE acceleration exceeded", "Wrong reversal failure");
    }
    for (bool interpolate : {false, true}) {
        Fake f;
        auto cfg = ee_config();
        cfg.ee_interpolate = interpolate;
        cfg.ee_max_acceleration = 1.;
        TaliteClient c(cfg, f.ops());
        auto g = ee_hold(c, f);
        auto target = c.last_pose_command();
        target[0][0] += .004;
        rejected([&]{ c.submit_pose(g, target, {.1,.1}, .5, monotonic()); });
        expect(c.latched(), "Accepted excessive acceleration from rest");
    }
}
void ee_in_flight_acceleration() {
    Fake f;
    auto cfg = ee_config();
    cfg.ee_interpolate = false;
    cfg.tick = .020;
    cfg.ramp = .060;
    cfg.ee_max_acceleration = 1.1;
    TaliteClient c(cfg, f.ops());
    auto g = ee_hold(c, f);
    auto hold = c.last_pose_command(), target = hold;
    target[1][0] = .0004; // Nominal acceleration of 1 m/s^2 from rest.
    { std::lock_guard l(f.mu); f.block = "motion"; }
    try {
        c.submit_pose(g, target, {.3,.3}, .5, monotonic());
        until([&]{ std::lock_guard l(f.mu); return f.blocked; });
        // A newer submission must account for the velocity of the in-flight packet.
        std::this_thread::sleep_for(2ms);
        rejected([&]{ c.submit_pose(g, hold, {.1,.1}, .5, monotonic()); });
    } catch (...) { f.unlock(); throw; }
    f.unlock();
    until([&]{ return c.latched(); });
    const auto errors = c.safe_stop().errors;
    expect(errors.front() == "EE acceleration exceeded", "Missed in-flight velocity reversal");
}
void ee_stalled_send(bool interpolate) {
    Fake f;
    auto cfg = ee_config();
    cfg.ee_interpolate = interpolate;
    cfg.ee_max_speed = 1.;
    TaliteClient c(cfg, f.ops());
    auto g = ee_hold(c, f);
    auto target = c.last_pose_command();
    { std::lock_guard l(f.mu); f.pause_packet = [](const Packet& p){ return p.cmd.poses && (*p.cmd.poses)[0][0] != 0; }; }
    target[0][0] = target[1][0] = .020;
    c.submit_pose(g, target, {.2,.2}, .8, monotonic());
    f.while_blocked([&]{
        std::this_thread::sleep_for(25ms);
        if (!interpolate) {
            target[1][0] += .020;
            c.submit_pose(g, target, {.2,.2}, .8, monotonic());
        }
    });
    until([&]{ return c.latched(); });
    expect(c.safe_stop().errors.at(0) == "EE speed exceeded", "Stalled send credited time to next step");
    for (const auto& pkt : f.packets)
        if (pkt.cmd.poses) expect((*pkt.cmd.poses)[1][0] < target[1][0], "Staged compressed right-arm update");
}
void ee_submit_during_send() {
    Fake f;
    auto cfg = ee_config();
    cfg.ee_interpolate = false;
    cfg.ee_max_step = .012;
    TaliteClient c(cfg, f.ops());
    auto g = ee_hold(c, f);
    auto target = c.last_pose_command();
    { std::lock_guard l(f.mu); f.block = "motion"; }
    target[0][0] = .010;
    c.submit_pose(g, target, {.2,.2}, .8, monotonic());
    f.while_blocked([&]{
        std::this_thread::sleep_for(23ms);
        target[0][0] += .010;
        c.submit_pose(g, target, {.2,.2}, .8, monotonic());
    });
    until([&]{ return c.target_reached(); });
    expect(c.last_pose_command()[0][0] == .020, "Legal consecutive in-flight EE step lost");
}
void ee_waypoint_cadence(bool interpolate) {
    Fake f;
    auto cfg = ee_config();
    cfg.ee_interpolate = interpolate;
    cfg.ee_max_step = .093; // Also exercise a legal waypoint near its step bound.
    TaliteClient c(cfg, f.ops());
    auto g = ee_hold(c, f);
    auto target = c.last_pose_command();
    // Submit A inside a hold send. Delay its return to put subsequent 45 Hz
    // submissions between writer ticks with several milliseconds of phase lag.
    { std::lock_guard l(f.mu); f.block = "neutral"; }
    until([&]{ std::lock_guard l(f.mu); return f.blocked; });
    auto submitted = Clock::now();
    try {
        target[0][0] = .092;
        c.submit_pose(g, target, {.1,.1}, .8, monotonic());
        std::this_thread::sleep_for(3ms);
    } catch (...) { f.unlock(); throw; }
    f.unlock();
    std::this_thread::sleep_until(submitted + std::chrono::duration<double>(cfg.ramp) + 200us);
    const auto second = Clock::now();
    target[0][0] = .184;
    c.submit_pose(g, target, {.1,.1}, .8, monotonic());
    until([&]{ return c.latched() || c.target_reached(); });
    if (c.latched()) throw std::runtime_error(c.safe_stop().errors.at(0));
    expect(c.last_pose_command()[0][0] == .184, "Writer phase dropped a legal 45 Hz waypoint");
    std::this_thread::sleep_until(second + std::chrono::duration<double>(cfg.ramp));
    target[0][0] -= .085;
    c.submit_pose(g, target, {.1,.1}, .8, monotonic());
    target[0][0] += .04;
    rejected([&]{ c.submit_pose(g, target, {.1,.1}, .8, monotonic()); });
    expect(c.latched(), "Accepted overspeed double submission");
    expect(c.safe_stop().errors.at(0) == "EE speed exceeded", "Wrong rapid submission failure");
}
void revision_wire_evidence() {
    Fake f;
    auto cfg = ee_config();
    cfg.ramp = .06;
    TaliteClient c(cfg, f.ops());
    auto g = ee_hold(c, f);
    auto target = c.last_pose_command();
    target[0][0] = .03;
    // Stop the third endpoint packet inside send(). The baseline and one repeat have succeeded.
    {
        std::lock_guard lock(f.mu);
        f.pause_packet = [endpoint_calls = 0](const Packet& p) mutable {
            return p.cmd.poses && (*p.cmd.poses)[0][0] == .03f && ++endpoint_calls == 3;
        };
    }
    c.submit_pose(g, target, {.1,.1}, .8, monotonic());
    expect(!c.target_reached(), "New revision inherited hold send evidence");
    f.while_blocked([&] {
        expect(c.last_pose_command()[0][0] == .03 && !c.target_reached(), "Early target confirmation");
        expect(c.link_stats().cmd_frames_sent + 1 == f.packets.size(), "In-flight send counted early");
    });
    until([&]{ return c.target_reached(); });
}
void transient_release() {
    Fake f;
    TaliteClient c(config(), f.ops());
    auto g = hold(c, f);
    Intent cmd{origin, {.1, .1}, std::array<double,3>{.01, 0, 0}};
    c.submit(g, cmd, 1., monotonic());
    until([&] { return c.target_reached(); });
    { std::lock_guard l(f.mu); f.failure = "release"; f.fail_once = true; }
    auto r = c.safe_stop();
    expect(r.complete && r.errors.empty() && r.retry_errors.size() == 1 && r.cmd_frames_delta == 2 &&
           r.windows.back().failures == 1 && r.windows.back().sent == 1, "Recovered release accounting");
    for (size_t i = f.packets.size()-2; i < f.packets.size(); ++i)
        expect(!f.packets[i].mask && f.packets[i].present == 0x37, "Release retry lost domains");
}
void chassis_endpoint_and_cancel() {
    Fake f;
    TaliteClient c(config(), f.ops());
    auto g = hold(c, f);
    {
        std::lock_guard l(f.mu);
        for (const auto& p : f.packets)
            expect(p.mask == 0x37 && p.present == 0x37 && p.cmd.chassis == std::array<double,3>{},
                   "Joint+chassis hold must send single-frame 0x37 with zero velocity");
    }

    Intent move{origin, {.1, .1}, std::array<double,3>{0, .01, 0}};
    {
        std::lock_guard lock(f.mu);
        f.blocked = f.unblock = false;
        f.pause_packet = [base_calls = 0](const Packet& p) mutable {
            return p.mask == 0x37 && (*p.cmd.chassis)[1] == .01f && ++base_calls == 3;
        };
    }
    const size_t before_move = f.packets.size();
    c.submit(g, move, 1., monotonic());
    f.while_blocked([&] {
        expect(!c.target_reached(), "Partial third tick confirmed chassis move");
    });
    until([&]{ return c.target_reached(); });
    {
        std::lock_guard l(f.mu);
        for (size_t i = before_move; i < f.packets.size(); ++i)
            expect(f.packets[i].mask == 0x37 && f.packets[i].present == 0x37, "Unexpected non-0x37 frame");
    }

    Intent cmd;
    cmd.q = origin;
    cmd.q[0] += .02;
    cmd.chassis = std::array<double,3>{0,.02,0};
    {
        std::lock_guard lock(f.mu);
        f.blocked = f.unblock = false;
        f.pause_packet = [](const Packet& p) { return p.mask == 0x37 && (*p.cmd.chassis)[1] == .02f; };
    }
    c.submit(g, cmd, 1., monotonic());
    f.while_blocked([&]{
        const auto& inflight = f.packets.back();
        expect(inflight.mask == 0x37 && inflight.cmd.q != f.packets.front().cmd.q &&
               (*inflight.cmd.chassis)[1] == .02f, "Expected simultaneous joint+chassis target");
        expect(!c.target_reached(), "In-flight joint+chassis goal confirmed");
        c.request_cancel();
    });
    expect(c.safe_stop().complete, "Cancelled 0x37 send failed to drain");
    const auto& stop_hold = f.packets.at(f.packets.size()-2);
    expect(stop_hold.mask == 0x37 && stop_hold.cmd.q == f.packets.front().cmd.q &&
           stop_hold.cmd.chassis == std::array<double,3>{},
           "Stop hold retransmitted cancelled joint target or nonzero chassis");
}
void robot_sample_clock() {
    for (bool regress : {false, true}) {
        Fake f;
        auto cfg = ee_config();
        cfg.sensor_timeout = .10;
        TaliteClient c(cfg, f.ops());
        ee_hold(c, f);
        auto s = c.state().value;
        s.sample_time_us = 100;
        for (int i = 0; !c.latched() && i < 60; ++i) {
            ++s.seq;
            s.recv_time_us = static_cast<uint64_t>(monotonic()*1e6);
            if (regress && i == 2) --s.sample_time_us;
            f.emit(s);
            if (!c.latched()) {
                // Keep sensor lease fresh so only the robot clock can trip.
                try { c.refresh_health(.1, {0,0}, monotonic()); }
                catch (...) { if (!c.latched()) throw; }
            }
            std::this_thread::sleep_for(4ms);
        }
        expect(c.latched(), "Fresh seq/receive time hid stalled robot sample time");
        auto errors = c.safe_stop().errors;
        auto reason = regress ? "Robot sample clock regressed: sample=99, previous=100" : "Frozen robot sample clock";
        expect(std::find(errors.begin(), errors.end(), reason) != errors.end(), "Wrong sample clock failure");
    }
}
void duplicate_pose_scope() {
    for (int mode = 0; mode < 3; ++mode) {
        Fake f;
        auto cfg = mode == 0 ? ee_config() : config();
        cfg.pose = mode != 1;
        TaliteClient c(cfg, f.ops());
        c.connect(conn);
        f.state(10);
        auto s = c.state().value;
        s.arm[1].ee.orientation[3] = -1.;
        f.emit(s);
        expect(!c.latched(), "Antipodal duplicate quaternion rejected");
        s.arm[1].ee.orientation[0] = std::sin(.01);
        s.arm[1].ee.orientation[3] = std::cos(.01);
        f.emit(s);
        expect(c.latched() == cfg.pose, "Duplicate EE contradiction in wrong mode");
    }
}
void native_admission_faults() {
    for (int mode = 0; mode<7; ++mode) {
        Fake f;
        TaliteClient c(config(), f.ops());
        connect_ready(c);
        f.state(1);
        auto s = c.state().value;
        ++s.seq;
        // A new epoch must not supply the missing right arm from the previous epoch.
        if (mode < 2) ++s.session_epoch;
        std::string reason;
        switch (mode) {
            case 0:s.arm[1].joint.dof = 6;
            break;
            case 1:
                s.arm[1].joint.fresh = 0;
                s.fresh_mask &= ~TALITE_STATE_SRC_RIGHT_JOINTS;
                reason = "Joint feedback unavailable";
                break;
            case 2:s.fsm = talite_fsm_right_arm_only;
                reason = "Dual-arm FSM (seq=2, fsm=" + std::to_string(s.fsm);
            break;
            case 3:s.arm[0].tracking_error = -0.75;
                reason = "Tracking error (side=left, tracking_error=-0.750000, limit=0.500000)";
            break;
            case 4:s.arm[0].last_reject = talite_reject_collision;
            break;
            case 5:
            case 6:
                s.arm[0].joint.position[3] = mode == 5 ? 0. : NAN;
                reason = "Invalid measured joint (joint=3, value=" + std::to_string(s.arm[0].joint.position[3]) +
                         ", limit=[0.230000, 2.220000]";
            break;
        }
        f.emit(s);
        rejected([&] {
            c.admit(s.session_epoch, s.seq, c.session_info().generation, 1., {0,0}, true, monotonic());
        }, reason);
        expect(!c.safe_stop().commands_attempted, "Invalid native admission touched control");
    }
}
void partial_joint_feedback() {
    Fake f;
    auto cfg = config();
    cfg.chassis = false;
    cfg.sensor_timeout = .15;
    TaliteClient c(cfg, f.ops());
    connect_ready(c);
    f.state(1);
    auto s = c.state().value;
    Q expected = origin;
    for (int side : {0, 1}) {
        ++s.seq;
        s.fresh_mask = 64u << side;
        expected[side*7] += .1;
        s.arm[side].joint.position[0] = expected[side*7];
        s.arm[1-side].joint.position[0] = NAN;
        f.emit(s);
    }
    auto g = c.admit(3, s.seq, 0, cfg.sensor_timeout, {0,0}, true, monotonic());
    expect(c.last_command() == expected, "Hold did not use each arm's latest fresh joints");
    until([&] { return c.target_reached(); });
    auto sample = [&](uint32_t mask) {
        ++s.seq;
        s.fresh_mask = mask;
        f.emit(s);
    };
    sample(TALITE_STATE_SRC_LEFT_EE);
    sample(TALITE_STATE_SRC_LEFT_EE);
    expect(!c.confirm(g), "Cached pre-hold joints confirmed hold");
    s.arm[0].joint.position[0] = expected[0];
    sample(TALITE_STATE_SRC_LEFT_JOINTS);
    sample(TALITE_STATE_SRC_RIGHT_JOINTS);
    sample(TALITE_STATE_SRC_LEFT_EE);
    expect(!c.confirm(g), "One fresh pair confirmed hold twice");
    sample(TALITE_STATE_SRC_RIGHT_JOINTS);
    sample(TALITE_STATE_SRC_LEFT_JOINTS);
    expect(c.confirm(g), "Alternating fresh arms failed to confirm hold");
    // Keep the left arm and sensor lease live while the right arm ages out.
    until([&] {
        sample(TALITE_STATE_SRC_LEFT_JOINTS);
        if (!c.latched()) {
            try { c.refresh_health(cfg.sensor_timeout, {0,0}, monotonic()); }
            catch (...) { if (!c.latched()) throw; }
        }
        return c.latched();
    });
    auto errors = c.safe_stop().errors;
    expect(std::find(errors.begin(), errors.end(), "Joint feedback unavailable") != errors.end(),
           "Missing right arm did not expire independently");
}
void native_deadlines() {
    for (int mode = 0; mode < 4; ++mode) {
        Fake f;
        auto cfg = config();
        if (mode == 0) cfg.initial_timeout = .06;
        if (mode == 1) cfg.sensor_timeout = .06;
        if (mode == 2) {
            cfg.progress_timeout = .06;

        }
        TaliteClient client(cfg, f.ops());
        hold(client, f);
        if (mode == 2) { std::lock_guard lock(f.mu); f.block = "neutral"; }
        if (mode == 3) {
            auto fault = client.state().value;
            fault.seq = 13;
            fault.fault_active = 1;
            f.emit(fault);
            f.state(14); // A later healthy frame cannot erase a transient fault.
        }
        until([&] { return client.latched(); });
        f.unlock();
        expect(client.safe_stop().commands_attempted, "Missing watchdog revocation");
    }
}
void interrupt_stop_wait() {
    Fake fake;
    TaliteClient client(config(), fake.ops());
    hold(client, fake);
    { std::lock_guard lock(fake.mu); fake.block = "release"; }
    auto waiter = std::async(std::launch::async, [&] { return client.safe_stop(); });
    fake.while_blocked([&] {
        client.request_cancel();
        auto interrupted = waiter.get();
        expect(interrupted.interrupted && interrupted.commands_attempted && !interrupted.complete, "Stop waiter cancellation");
    });
    expect(client.close().complete && fake.packets.back().mask == 0, "Interrupted stop abandoned release");
}
void invalid_targets() {
    for (int mode = 0; mode<9; mode++) {
        Fake f;
        auto cfg = config();
        if (mode == 7) cfg.takeoff_vel = .45;
        if (mode == 8) cfg.takeoff = .01;
        TaliteClient c(cfg, f.ops());
        auto g = hold(c, f);
        Intent cmd;
        cmd.q = origin;
        cmd.chassis = std::array<double, 3>{};
        double issued = monotonic();
        std::string reason;
        switch (mode) {
            case 0:cmd.q[0] = NAN;
            break;
            case 1:cmd.q[10] = 0;
                reason = "Joint limit (joint=10 [r_joint4], value=0.000000, limit=[-2.200000, -0.250000])";
            break;
            case 2:cmd.q[0] += .16;
                reason = "Joint step/velocity (joint=0 [l_joint1], delta=0.160000, limit=0.150000)";
            break;
            case 3:cmd.grip[1] = INFINITY;
            break;
            case 4:issued -= 2;
            break;
            case 5:++g;
            break;
            case 6:cmd.chassis = std::array<double, 3>{0, 1, 0};
            break;
            case 7:
            case 8:
                cmd.q[13] += .02;
                reason = std::string(mode == 7 ? "Slow takeoff velocity" : "Command-to-feedback deviation") +
                         " (joint=13 [r_joint7], delta=0.020000, limit=0.010000)";
                break;
        }
        rejected([&] {
            c.submit(g, cmd, .2, issued);
        }, reason);
        expect(c.latched(), "Invalid submission failed open");
    }
}
void health_and_generation() {
    for (int mode = 0; mode < 5; ++mode) {
        Fake f;
        auto cfg = config();
        cfg.joint_only = false;
        cfg.strict_video_continuity = (mode == 1 || mode == 2);
        cfg.sensor_timeout = .20;
        if (mode == 3) cfg.initial_timeout = .085;
        TaliteClient c(cfg, f.ops());
        connect_ready(c);
        f.state(1);
        uint8_t payload = 1;
        talite_h265_stream_params v{};
        v.data = &payload;
        v.size = 1;
        v.source = 2;
        v.key_frame = true;
        f.video_cb.load()(&v);
        auto start = monotonic();
        auto g = c.admit(3, 1, 0, mode == 0 ? .085 : .20, {0,0}, false, start);
        until([&]{ return c.target_reached(); });
        f.state(2);
        f.state(3);
        expect(c.confirm(g), "Callback-based consecutive authority");
        if (mode == 1) {
            v.sequence = 5;
            f.video_cb.load()(&v);
        } else if (mode == 2) c.decoder_reset(1);
        else if (mode == 4) {
            auto s = c.state().value;
            ++s.session_epoch;
            f.emit(s);
        }
        uint64_t seq = 3;
        while (!c.latched() && monotonic()-start < .35) {
            f.state(++seq); // Healthy joints alone cannot renew initial video evidence.
            if (mode == 3 && !c.latched()) {
                ++v.sequence;
                f.video_cb.load()(&v);
                try { c.refresh_health(.20, {0,0}, monotonic()); }
                catch (const std::exception&) { expect(c.latched(), "Unexpected refresh error"); }
            }
            std::this_thread::sleep_for(2ms);
        }
        expect(c.latched() && monotonic()-start < .20, "Native health/initial/identity deadline missed");
    }
    // Default strict_video_continuity=false allows a transient single dropped video frame to self-heal.
    {
        Fake f;
        auto cfg = config();
        cfg.joint_only = false;
        cfg.strict_video_continuity = false;
        cfg.sensor_timeout = .30;
        TaliteClient c(cfg, f.ops());
        connect_ready(c);
        f.state(1);
        uint8_t payload = 1;
        talite_h265_stream_params v{};
        v.data = &payload;
        v.size = 1;
        v.source = 2;
        v.key_frame = true;
        f.video_cb.load()(&v);
        auto start = monotonic();
        auto g = c.admit(3, 1, 0, .30, {0,0}, false, start);
        until([&]{ return c.target_reached(); });
        f.state(2);
        f.state(3);
        expect(c.confirm(g), "Confirm hold before transient video drop");
        v.sequence = 5;
        f.video_cb.load()(&v);
        c.decoder_reset(1);
        c.refresh_health(.30, {1, 1}, monotonic());
        expect(!c.latched(), "Transient video drop latched in default non-strict mode");
        expect(c.safe_stop().complete, "Clean stop after video recovery");
    }
}
void joint_only_queue() {
    Fake f;
    TaliteClient c(config(), f.ops());
    c.connect(conn);
    uint8_t data = 1;
    talite_h265_stream_params video{};
    video.data = &data;
    video.size = 1;
    video.key_frame = true;
    video.source = 2;
    f.video_cb.load()(&video);
    auto stats = c.queue_stats();
    expect(stats.queued == 0 && stats.bytes == 0 && stats.last_copy_us == 0, "Joint-only copied video");
    expect(f.channels == (TALITE_CHANNEL_DEV_CONTROL | TALITE_CHANNEL_DEV_STATE), "Control-only subscription");
}
void state_edges() {
    for (int mode = 0; mode < 5; ++mode) {
        Fake f;
        auto cfg = config();
        if (mode == 2) cfg.require_authority_flag = true;
        TaliteClient c(cfg, f.ops());
        connect_ready(c);
        f.state(10);
        if (mode < 2) {
            if (!mode) f.state(9);
            else {
                auto duplicate = c.state().value;
                duplicate.fault_active = 1;
                f.emit(duplicate);
            }
            expect(c.latched(), "Unsafe pre-admission state survived");
            rejected([&]{ c.admit(3,10,0,1.,{0,0},true,monotonic()); });
        } else {
            auto gen = c.admit(3,10,0,1.,{0,0},true,monotonic());
            until([&]{ return c.target_reached(); });
            f.state(11);
            auto s = c.state().value;
            ++s.seq;
            if (mode == 2) s.authority_active = 0;
            else if (mode == 3) s.arm[1].last_reject = talite_reject_collision;
            else s.fault_active = 1;
            f.emit(s);
            expect(c.latched(), "Callback failed to latch synchronously");
            auto reason = c.events().back();
            if (mode == 2) expect(reason.find("authority=0") != std::string::npos, reason.c_str());
            if (mode == 3) expect(reason.find("right_reject=" + std::to_string(s.arm[1].last_reject)) != std::string::npos, reason.c_str());
            if (mode == 4) expect(reason.find("fault=1") != std::string::npos, reason.c_str());
            f.state(13);
            rejected([&]{ c.confirm(gen); });
        }
    }
    // Malformed 0x33 WholeBodyState protobuf must fail closed synchronously.
    {
        Fake f;
        TaliteClient c(config(), f.ops());
        connect_ready(c);
        f.state(10);
        const uint8_t bad[] = {0xff, 0xff};
        talite_robot_state_params p{bad, sizeof(bad), 0};
        f.state_cb.load()(&p);
        expect(c.latched(), "Corrupted raw state frame did not latch");
    }
}
void missing_domains() {
    for (bool chassis : {true, false}) {
        Fake f;
        auto cfg = config();
        cfg.chassis = chassis;
        TaliteClient c(cfg, f.ops());
        auto gen = hold(c, f);
        Intent cmd;
        cmd.q = origin;
        if (!chassis) cmd.chassis = std::array<double,3>{};
        rejected([&]{ c.submit(gen,cmd,.5,monotonic()); });
        expect(c.latched(), "Missing or unexpected chassis accepted");
    }
}
void hold_without_send() {
    Fake f;
    f.block = "neutral";
    f.failure = "all sends";
    TaliteClient c(config(), f.ops());
    connect_ready(c);
    f.state(10);
    auto g = c.admit(3, 10, 0, 1., {0,0}, true, monotonic());
    f.while_blocked([&] {
        f.state(11); f.state(12);
        expect(!c.confirm(g) && !c.target_reached(), "Authority samples confirmed an unsent hold");
    });
    until([&]{ return c.latched(); });
    auto r = c.safe_stop();
    auto link = c.link_stats();
    expect(r.complete && !r.first_hold_sent && r.cmd_frames_delta == 0 && !r.errors.empty() &&
           link.cmd_frames_sent == 0 && link.cmd_send_failures == f.packets.size(), "Missing failed sends");
}
void bounded_connect_close() {
    Fake f;
    f.block = "pki";
    TaliteClient c({}, f.ops());
    auto connecting = std::async(std::launch::async,[&]{ rejected([&]{ c.connect(conn); }); });
    until([&]{ std::lock_guard l(f.mu); return f.blocked; });
    auto start = monotonic();
    auto r = c.close(20);
    expect(!r.complete && r.local_latched && monotonic()-start < .15, "Close exceeded connection lock budget");
    f.unlock();
    connecting.get();
    auto trace = f.trace();
    expect(std::none_of(trace.begin(),trace.end(),[](auto& e){ return e.name=="connect" || e.name=="video"; }),
           "Cancelled initialization continued");
    expect(c.close().complete && !fs::exists(f.pinned_dir), "Cancelled connection not reclaimed");
}
void perf() {
    Fake f;
    TaliteClient c({}, f.ops());
    c.connect(conn);
    f.state(1);
    std::vector<uint8_t> data(64*1024);
    talite_h265_stream_params v{};
    v.data = data.data();
    v.size = data.size();
    v.source = 2;
    v.key_frame = true;
    std::vector<double> times;
    for (int i = 0; i<256; i++) {
        v.sequence = i;
        f.video_cb.load()(&v);
        times.push_back(c.queue_stats().last_copy_us);
        c.take_video_frame(0);
    }
    summary(times, "64 KiB callback copy us P50/P95/P99/max");
}
fs::path fixture_identity;
void failed_pair(const CertOptions& o) {
    fs::copy_file(fixture_identity/"key.pem", o.key_path);
    throw std::runtime_error("Injected failure between key and certificate rename");
}
void good_pair(const CertOptions& o) {
    fs::copy_file(fixture_identity/"key.pem", o.key_path);
    fs::copy_file(fixture_identity/"cert.pem", o.cert_path);
}
// Exercise the pinned PEM paths with real TLS handshakes entirely in memory.
bool tls_handshake(const fs::path& server_cert, const fs::path& server_key,
                   const fs::path& client_trust, const fs::path& server_trust,
                   const fs::path& client_cert = {}, const fs::path& client_key = {}) {
    using Ctx = std::unique_ptr<SSL_CTX, decltype(&SSL_CTX_free)>;
    using Ssl = std::unique_ptr<SSL, decltype(&SSL_free)>;
    ERR_clear_error();
    Ctx server(SSL_CTX_new(TLS_server_method()), SSL_CTX_free);
    Ctx client(SSL_CTX_new(TLS_client_method()), SSL_CTX_free);
    expect(server && client, "TLS context creation");
    expect(SSL_CTX_use_certificate_chain_file(server.get(), server_cert.c_str()) == 1 &&
           SSL_CTX_use_PrivateKey_file(server.get(), server_key.c_str(), SSL_FILETYPE_PEM) == 1 &&
           SSL_CTX_load_verify_locations(client.get(), server_trust.c_str(), nullptr) == 1, "TLS server fixture");
    SSL_CTX_set_verify(client.get(), SSL_VERIFY_PEER, nullptr);
    if (!client_trust.empty()) {
        expect(SSL_CTX_load_verify_locations(server.get(), client_trust.c_str(), nullptr) == 1 &&
               SSL_CTX_use_certificate_chain_file(client.get(), client_cert.c_str()) == 1 &&
               SSL_CTX_use_PrivateKey_file(client.get(), client_key.c_str(), SSL_FILETYPE_PEM) == 1, "TLS client fixture");
        SSL_CTX_set_verify(server.get(), SSL_VERIFY_PEER | SSL_VERIFY_FAIL_IF_NO_PEER_CERT, nullptr);
    }
    Ssl accept(SSL_new(server.get()),SSL_free), dial(SSL_new(client.get()),SSL_free);
    BIO *a = nullptr, *b = nullptr;
    expect(accept && dial && BIO_new_bio_pair(&a,0,&b,0) == 1, "TLS memory BIOs");
    SSL_set_bio(accept.get(), a, a);
    SSL_set_bio(dial.get(), b, b);
    SSL_set_accept_state(accept.get());
    SSL_set_connect_state(dial.get());
    for (int i=0; i<32; ++i) {
        for (auto* peer : {dial.get(), accept.get()}) {
            ERR_clear_error();
            auto rc = SSL_do_handshake(peer);
            if (rc == 1) continue;
            auto error = SSL_get_error(peer, rc);
            if (error != SSL_ERROR_WANT_READ && error != SSL_ERROR_WANT_WRITE) return false;
        }
        if (SSL_is_init_finished(dial.get()) && SSL_is_init_finished(accept.get())) return true;
    }
    throw std::runtime_error("TLS handshake did not finish");
}
void contradictory_fault_skips_arm_hold() {
    Fake f;
    auto cfg = config();
    cfg.chassis = true;
    TaliteClient c(cfg, f.ops());
    connect_ready(c);
    f.state(1);
    auto g = c.admit(3, 1, 0, .5, {0, 0}, true, monotonic());
    until([&] { return c.target_reached(); });
    f.state(2);
    f.state(3);
    expect(c.confirm(g), "Confirm joint+chassis hold before contradictory fault");
    const size_t before = [&] { std::lock_guard l(f.mu); return f.packets.size(); }();
    talite_state bad = c.state().value;
    bad.fault_active = 1;
    f.emit(bad);
    expect(c.latched(), "Contradictory faulted sequence must latch");
    auto report = c.safe_stop();
    expect(report.complete && !report.retry_errors.empty(), "Skipped unsafe arm hold must be reported");
    {
        std::lock_guard l(f.mu);
        bool saw_release = false;
        for (size_t i = before; i < f.packets.size(); ++i) {
            const auto& p = f.packets[i];
            expect((p.mask & wire::arms) == 0, "Revoke must not send enabled arm hold after contradictory fault");
            if ((p.present & wire::arms) == wire::arms && (p.mask & wire::arms) == 0) saw_release = true;
        }
        expect(saw_release, "Revoke must explicitly release arms after contradictory fault");
    }
    expect(c.close().complete, "Close after contradictory fault");
}
void readiness_loss_and_late_handshake() {
    // 1. Loss of SDK readiness before admission blocks admit().
    {
        Fake f;
        TaliteClient c(config(), f.ops());
        connect_ready(c);
        f.state(1);
        f.ready = false;
        rejected([&] { c.admit(3, 1, 0, .5, {0, 0}, true, monotonic()); });
        expect(c.close().complete, "Close after pre-admission readiness loss");
    }
    // 2. Loss of SDK readiness after confirm latches active motion and rejects submit().
    {
        Fake f;
        TaliteClient c(config(), f.ops());
        connect_ready(c);
        f.state(1);
        auto g = c.admit(3, 1, 0, .5, {0, 0}, true, monotonic());
        until([&] { return c.target_reached(); });
        f.state(2);
        f.state(3);
        expect(c.confirm(g), "Confirm before readiness loss");
        f.ready = false;
        expect(!c.wait_ready(0), "wait_ready(0) must observe readiness loss");
        expect(c.latched(), "Readiness loss during active motion must latch");
        Intent move{origin, {.1, .1}};
        move.q[0] += .01;
        rejected([&] { c.submit(g, move, .5, monotonic()); });
        expect(c.close().complete, "Close after active readiness loss");
    }
    // 3. Observe-only late handshake completion is picked up by session_info().
    {
        Fake f;
        f.ready = false;
        auto cfg = config();
        cfg.publish = false;
        TaliteClient c(cfg, f.ops());
        c.connect(conn);
        expect(!c.wait_ready(10), "Initial wait_ready times out before handshake");
        f.state(1);
        expect(c.session_info().state == talite_session_state_connecting, "Still connecting before handshake");
        f.ready = true;
        expect(c.session_info().state == talite_session_state_ready, "session_info() must refresh late handshake");
        expect(c.close().complete, "Close after late handshake");
    }
}
void signer_lifetime(const fs::path& dir) {
    // Ephemeral self-signed CA and V2 client identity, no external service.
    auto script = dir/"cert.sh";
    std::ofstream(script)<<R"(set -eu
openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:P-256 -nodes -keyout ca.key -out ca.pem -days 1 -subj /CN=offline-ca -addext basicConstraints=critical,CA:TRUE
openssl req -new -newkey ec -pkeyopt ec_paramgen_curve:P-256 -nodes -keyout key.pem -out client.csr -subj /CN=app-123.dexteleop.com
cat > ext <<'EXT'
basicConstraints=critical,CA:FALSE
keyUsage=critical,digitalSignature
extendedKeyUsage=clientAuth
1.3.6.1.4.1.65533.0=ASN1:UTF8String:2.0
1.3.6.1.4.1.65533.2=ASN1:UTF8String:hardware01
1.3.6.1.4.1.65533.3=ASN1:UTF8String:CLIENT_DEV
1.3.6.1.4.1.65533.3.1=ASN1:UTF8String:TEST
1.3.6.1.4.1.65533.3.2=ASN1:UTF8String:PC
EXT
openssl x509 -req -in client.csr -CA ca.pem -CAkey ca.key -CAcreateserial -out cert.pem -days 1 -extfile ext
sed s/clientAuth/serverAuth/ ext > server.ext
openssl x509 -req -in client.csr -CA ca.pem -CAkey ca.key -CAcreateserial -out server.pem -days 1 -extfile server.ext
)";
    expect(std::system(("cd "+dir.string()+" && sh cert.sh >/dev/null 2>&1").c_str()) == 0, "Offline certificate generation failed");
    auto opts = conn;
    opts.certificates.pki_dir = dir;
    setenv("TA2_HARDWARE_ID", "hardware01", 1);
    opts.tls = "mtls";
    Fake f;
    TaliteClient c({}, f.ops());
    c.connect(opts);
    c.close();
    expect(f.signatures == 3, "Signer lifetime contract untested");
    auto custom = opts;
    fs::copy_file(dir/"cert.pem", dir/"explicit.pem");
    custom.certificates.cert_path = dir/"explicit.pem";
    TaliteClient other({}, f.ops());
    other.connect(custom);
    other.close();
    auto dial = opts;
    dial.tls = "one_way_tls";
    TaliteClient one_way({}, f.ops());
    one_way.connect(dial);
    auto pinned = fs::path(f.pinned_dir)/"ca.pem";
    expect(fs::exists(pinned) && !fs::equivalent(pinned,dir/"ca.pem"), "One-way TLS did not pin CA");
    expect(tls_handshake(dir/"server.pem", dir/"key.pem", {}, pinned), "Pinned one-way CA handshake");
    expect(!tls_handshake(dir/"cert.pem", dir/"key.pem", {}, pinned), "Accepted wrong server EKU");
    expect(!tls_handshake(dir/"server.pem", dir/"key.pem", {}, HORUS_ROOT "/pki/ca.pem"), "Accepted wrong server CA");
    one_way.close();
    auto listen = opts;
    listen.listen_port = 4433;
    listen.server_cert = dir/"cert.pem";
    listen.server_key = dir/"key.pem";
    TaliteClient server({}, f.ops());
    rejected([&] { server.connect(listen); });
    listen.server_cert = dir/"server.pem";
    auto listen_ops = f.ops();
    listen_ops.connect_listen = [](void* ctx, const char*, uint16_t, const char* cert, const char* key, const char* ca) {
        auto path = fs::path(Fake::at(ctx).pinned_dir);
        expect(fs::path(cert).parent_path() == path && fs::path(key).parent_path() == path &&
               fs::path(ca).parent_path() == path, "SDK listener received mutable source paths");
        bool ok = tls_handshake(cert, key, ca, path/"ca.pem", fixture_identity/"cert.pem", fixture_identity/"key.pem");
        return ok ? Fake::at(ctx).log("listen") : talite_result_internal_error;
    };
    fixture_identity = dir;
    TaliteClient listener({}, listen_ops);
    auto wrong = listen;
    wrong.certificates.cert_environment = "PROD";
    TaliteClient bad_env({}, f.ops());
    rejected([&]{ bad_env.connect(wrong); });
    listener.connect(listen);
    for (auto file : {"server.pem","server.key","ca.pem","client-ca.pem"})
        expect(fs::exists(fs::path(f.pinned_dir)/file), "Missing pinned listener credential");
    listener.close();
    wrong = listen;
    wrong.client_ca = HORUS_ROOT "/pki/ca.pem";
    TaliteClient wrong_trust({}, listen_ops);
    rejected([&]{ wrong_trust.connect(wrong); });
    index(f.trace(), "listen");
    opts.certificates.cert_environment = "PROD";
    rejected([&] {
        certificates(opts.certificates, false);
    });
    for (auto invalid : {"", "https://IDP-TEST.infra.dexteleop.com:443/other",
                         "https://nexus-test.infra.dexteleop.com/other"}) {
        for (bool login : {true, false}) {
            auto prod = opts.certificates;
            prod.login_url = login ? invalid : "https://example.invalid/login";
            prod.issue_url = login ? "https://example.invalid/issue" : invalid;
            try {
                certificates(prod, true, failed_pair);
                throw std::logic_error("Accepted invalid PROD endpoint");
            } catch (const std::runtime_error& e) {
                expect(std::string(e.what()) == "Explicit PROD enrollment endpoints required", "Wrong endpoint rejection");
            }
        }
    }
    auto wrong_device = opts.certificates;
    wrong_device.cert_environment = "TEST";
    wrong_device.hardware_id = "other-device";
    rejected([&]{ certificates(wrong_device, false); });
    setenv("TA2_HARDWARE_ID", "other-device", 1);
    wrong_device.hardware_id = "hardware01";
    certificates(wrong_device, false);
    wrong_device.hardware_id.clear();
    rejected([&]{ certificates(wrong_device, false); });
    for (auto key : {"TA2_ACCESS_TOKEN", "TA2_USERNAME", "TA2_PASSWORD"}) unsetenv(key);
    try {
        certificates(wrong_device, true, failed_pair);
        throw std::logic_error("Enrolled without credentials");
    } catch (const std::runtime_error& e) {
        std::string reason = e.what();
        expect(reason.find("hardware") != std::string::npos && reason.find("credentials") != std::string::npos,
               "Missing enrollment credentials hid validation failure");
    }
    unsetenv("TA2_HARDWARE_ID");
    int fd = open((dir/".joint-enroll.lock").c_str(), O_CREAT|O_RDWR, 0600);
    expect(fd >= 0 && flock(fd,LOCK_EX|LOCK_NB) == 0, "Test enrollment lock");
    auto locked = opts.certificates;
    locked.cert_environment = "TEST";
    locked.http_timeout_ms = 25;
    auto start = monotonic();
    rejected([&]{ certificates(locked,true); });
    expect(monotonic()-start < .2, "Unbounded enrollment lock");
    ::close(fd);
    auto staged = opts.certificates;
    staged.cert_environment = "TEST";
    auto pki = dir/"staged";
    fs::create_directory(pki);
    fs::copy_file(dir/"ca.pem", pki/"ca.pem");
    staged.pki_dir = pki;
    staged.key_path = pki/"custom.key";
    staged.cert_path = pki/"custom.crt";
    staged.username = "offline";
    staged.password = "fixture";
    fixture_identity = dir;
    {
        std::ofstream(staged.key_path)<<"original key";
        std::ofstream(staged.cert_path)<<"original cert";
    }
    rejected([&] {
        certificates(staged, true, failed_pair);
    });
    expect(fs::file_size(staged.key_path) == 12 && fs::file_size(staged.cert_path) == 13, "Torn enrollment modified originals");
    auto issued = certificates(staged, true, good_pair);
    expect(issued.renewed && certificates(staged, false).key == issued.key, "Pair was not atomically selected");
    expect(!certificates(staged, true, failed_pair).renewed, "Valid pair unnecessarily renewed");
    certificates(staged, false);
    fs::copy_file(HORUS_ROOT "/pki/ca.pem", pki/"ca.pem", fs::copy_options::overwrite_existing);
    rejected([&] {
        certificates(staged, false);
    });

}
void zero_state_epoch_compatibility() {
    Fake f;
    auto cfg = config();
    TaliteClient c(cfg, f.ops());
    connect_ready(c);
    auto send_zero_state = [&](uint64_t seq, uint32_t ep = 0) {
        talite_state s{};
        s.struct_size = sizeof(s);
        s.seq = seq;
        s.session_epoch = ep;
        s.authority_active = 1;
        s.fsm = talite_fsm_ready;
        s.fresh_mask = 1023;
        s.chassis.fresh = 1;
        for (int side = 0; side < 2; ++side) {
            s.arm[side].joint.fresh = 1;
            s.arm[side].joint.dof = 7;
            for (int j = 0; j < 7; ++j) s.arm[side].joint.position[j] = origin[side * 7 + j];
        }
        f.emit(s);
    };
    send_zero_state(1, 0);
    auto g = c.admit(0, 1, 0, .5, {0, 0}, true, monotonic());
    until([&] { return c.target_reached(); });
    send_zero_state(2, 0);
    send_zero_state(3, 0);
    expect(c.confirm(g), "Confirm with real-robot state session_epoch=0");
    send_zero_state(4, 9);
    expect(c.latched(), "Mid-session state epoch drift from 0 to 9 must latch");
    expect(c.close().complete, "Close after zero-epoch drift");
}
void zero_epoch_restart() {
    for (bool publish : {false, true}) {
        Fake f;
        auto cfg = config();
        cfg.publish = publish;
        TaliteClient c(cfg, f.ops());
        connect_ready(c);
        talite_state s{};
        s.struct_size = sizeof(s);
        s.seq = s.sample_time_us = 100;
        f.emit(s);
        s.seq = s.sample_time_us = 1;
        f.emit(s);
        if (publish) {
            expect(c.latched() && c.state().value.seq == 100, "Publishing accepted regressed zero-epoch state");
        } else {
            expect(!c.latched() && c.state().value.seq == 1 && c.session_info().generation == 1,
                   "Observe mode ignored zero-epoch restart");
            ++s.seq;
            f.emit(s);
            expect(c.state().value.seq == 2 && !c.link_stats().state_frames_lost, "New epoch sequence gap");
        }
    }
}
void base_lift_jog_deadman_and_revoke() {
    Fake f;
    auto cfg = config();
    cfg.base_lift_only = true;
    cfg.joint_only = false;
    cfg.chassis = true;
    cfg.chassis_limits = {0.2, 0.2, 0.3};
    cfg.lift_limit = 0.4;
    cfg.jog_lease = 0.08;
    TaliteClient c(cfg, f.ops());
    connect_ready(c);
    f.state(1);
    c.start_base_lift();
    until([&]{ return c.link_stats().cmd_frames_sent > 0; });
    expect(f.channels == TALITE_CHANNEL_GROUP_DEV, "Jog preview subscription");
    uint8_t pixel = 7;
    talite_h265_stream_params video{};
    video.source = TALITE_VIDEO_SOURCE_COMPOSITE;
    video.key_frame = true;
    video.data = &pixel;
    video.size = 1;
    f.video_cb.load()(&video);
    auto frame = c.take_video_frame(0);
    expect(frame && frame->bytes == std::vector<uint8_t>{pixel}, "Jog preview frame missing");
    // Out-of-bounds velocity or lift trigger must be rejected.
    rejected([&] { c.set_base_lift(0.5, 0, 0, false, 0, 0.05); });
    rejected([&] { c.set_base_lift(0, 0, 0, true, 0.6, 0.05); });
    rejected([&] { c.set_base_lift(0, 0, 0, false, 0, 0.5); });
    // Valid jog command moves base and lift, then dead-man timeout auto-zeros both.
    c.set_base_lift(0.1, -0.05, 0.15, true, -0.2, 0.05);
    std::this_thread::sleep_for(30ms);
    f.state(2);
    std::this_thread::sleep_for(90ms);
    f.state(3);
    {
        std::lock_guard lock(f.mu);
        const auto& deadman = f.packets.back();
        expect(deadman.mask == 0x0c && *deadman.cmd.chassis == std::array<double,3>{} && deadman.lift == 0,
               "Expired jog lease did not zero both velocities");
    }
    auto rep = c.close();
    expect(rep.complete && rep.errors.empty(), "Clean base/lift revoke");
    expect(f.packets.front().mask == 4 && f.packets.front().present == 4, "Initial chassis-only jog");
    bool motion = false;
    for (const auto& pkt : f.packets) {
        expect(!(pkt.present & 0x33), "Jog touched arms/grippers");
        if (pkt.mask != 0x0c) continue;
        if (pkt.cmd.chassis.value() == std::array<double,3>{.1f,-.05f,.15f} && pkt.lift == -.2f) motion = true;
    }
    expect(motion, "Jog velocity/trigger missing");
    expect(f.packets.back().mask == 0 && f.packets.back().present == 0x0c, "Base/lift release");
}
void base_lift_freshness() {
    for (bool lift : {false, true}) {
        Fake f;
        auto cfg = config();
        cfg.base_lift_only = true;
        cfg.sensor_timeout = 0.08;
        TaliteClient c(cfg, f.ops());
        connect_ready(c);
        talite_state s{};
        s.struct_size = sizeof(s);
        f.emit(s);
        rejected([&]{ c.start_base_lift(); });
        ++s.seq;
        s.fresh_mask = TALITE_STATE_SRC_CHASSIS;
        f.emit(s);
        c.start_base_lift();
        until([&]{ return c.link_stats().cmd_frames_sent > 0; });
        c.set_base_lift(.01, 0, 0, lift, .1, cfg.jog_lease);
        if (!lift) {
            // A transient single-frame drop in chassis fresh_mask must be tolerated within sensor_timeout.
            ++s.seq;
            s.fresh_mask = 0;
            f.emit(s);
            std::this_thread::sleep_for(20ms);
            expect(!c.latched(), "Single transient chassis fresh_mask drop must not latch");
            // Sustained missing chassis fresh_mask beyond sensor_timeout must still latch.
            for (int i = 0; i < 6 && !c.latched(); ++i) {
                std::this_thread::sleep_for(20ms);
                ++s.seq;
                f.emit(s);
            }
        }
        until([&]{ return c.latched(); });
        auto r = c.safe_stop();
        expect(r.errors.at(0) == (lift ? "Stale lift feedback" : "Stale chassis feedback"), "Wrong jog freshness failure");
        if (lift) for (const auto& pkt : f.packets) expect(!(pkt.present & wire::lift), "Jog sent stale lift target");
    }
}
}
int main(int argc, char** argv) {
    char dir[] = "/tmp/talite-joint-test-XXXXXX";
    if (!mkdtemp(dir)) return 1;
    try {
        conn.address = "offline";
        conn.log_dir = dir;
        conn.tls = "one_way_tls";
        conn.certificates.pki_dir = HORUS_ROOT "/pki";
        if (argc == 4 && std::string(argv[1]) == "--zero-path") {
            replay_zero_path(argv[2], std::string(argv[3]) == "interpolate");
            fs::remove_all(dir);
            return 0;
        }
        readonly_and_callbacks();
        rollback();
        queue_test();
        partial();
        late(false);
        late(true);
        session_and_stats();
        chassis_wire_axes();
        trajectory();
        domain_failures();
        pose_mode();
        ee_trajectory(true);
        ee_trajectory(false);
        ee_rejections();
        ee_swept_clearance();
        ee_mixed_staging_clearance(false);
        ee_mixed_staging_clearance(true);
        ee_hold_and_takeoff();
        ee_takeoff_drift_before_write();
        ee_takeoff_drift_during_send();
        ee_hold_sample_clock();
        ee_hold_requires_fresh_poses();
        ee_hold_zero_sample_clock();
        ee_acceleration();
        ee_in_flight_acceleration();
        ee_stalled_send(true);
        ee_stalled_send(false);
        ee_submit_during_send();
        ee_waypoint_cadence(true);
        ee_waypoint_cadence(false);
        revision_wire_evidence();
        chassis_endpoint_and_cancel();
        transient_release();
        robot_sample_clock();
        duplicate_pose_scope();
        ee_in_flight_revoke();
        native_admission_faults();
        partial_joint_feedback();
        native_deadlines();
        interrupt_stop_wait();
        invalid_targets();
        health_and_generation();
        state_edges();
        joint_only_queue();
        missing_domains();
        hold_without_send();
        bounded_connect_close();
        perf();
        zero_state_epoch_compatibility();
        zero_epoch_restart();
        base_lift_jog_deadman_and_revoke();
        base_lift_freshness();
        contradictory_fault_skips_arm_hold();
        readiness_loss_and_late_handshake();
        signer_lifetime(dir);
        fs::remove_all(dir);
        std::cout<<"PASS native Joint SDK tests\n";
        return 0;
    } catch (const std::exception& e) {
        fs::remove_all(dir);
        std::cerr<<"FAIL: "<<e.what()<<"\n";
        return 1;
    }
}
