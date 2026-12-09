// RobotCmdInfo (dev_client_demo/protocol/robot_cmd_info.proto), bare protobuf on 0x32.
#pragma once
#include <array>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <vector>

namespace joint {
using Q = std::array<double, 14>;
using Pose = std::array<double, 7>;
using Poses = std::array<Pose, 2>;

struct Intent {
    Q q{};
    std::array<double, 2> grip{.1, .1};
    std::optional<std::array<double, 3>> chassis;
    std::optional<Poses> poses;
};

namespace wire {
constexpr uint8_t arms = 0x03, chassis = 0x04, lift = 0x08, grippers = 0x30;
using Bytes = std::vector<uint8_t>;

inline void varint(Bytes& out, size_t n) {
    while (n >= 128) {
        out.push_back(static_cast<uint8_t>(n) | 0x80);
        n >>= 7;
    }
    out.push_back(static_cast<uint8_t>(n));
}
inline void message(Bytes& out, unsigned field, const Bytes& body) {
    out.push_back((field << 3) | 2);
    varint(out, body.size());
    out.insert(out.end(), body.begin(), body.end());
}
template<class UInt> void little_endian(Bytes& out, UInt value) {
    for (size_t i = 0; i < sizeof(value); ++i) {
        out.push_back(static_cast<uint8_t>(value));
        value >>= 8;
    }
}
inline void float32(Bytes& out, float value) {
    uint32_t bits;
    static_assert(sizeof(value) == sizeof(bits));
    std::memcpy(&bits, &value, sizeof(bits));
    little_endian(out, bits);
}
inline void scalar(Bytes& out, unsigned field, float value) {
    out.push_back((field << 3) | 5);
    float32(out, value);
}
inline void packed(Bytes& out, unsigned field, const double* values, size_t count) {
    out.push_back((field << 3) | 2);
    varint(out, count * sizeof(float));
    for (size_t i = 0; i < count; ++i) float32(out, values[i]);
}
inline Bytes arm_target(const Intent& cmd, size_t side) {
    Bytes target, arm;
    if (cmd.poses) {
        const auto& pose = (*cmd.poses)[side];
        target = {0x08, 1}; // SHOULDER_BASE
        packed(target, 2, pose.data(), 3);
        packed(target, 3, pose.data() + 3, 4);
        message(arm, 2, target);
    } else {
        packed(target, 1, cmd.q.data() + 7 * side, 7);
        message(arm, 1, target);
    }
    return arm;
}
// A released domain is present with an empty body. Omitted domains retain their previous intent.
inline Bytes encode(uint64_t time_us, uint64_t sequence, uint8_t enabled, uint8_t released,
                    const Intent& cmd, float lift_trigger) {
    if (((enabled | released) & ~0x3f) || (enabled & released))
        throw std::invalid_argument("Invalid RobotCmdInfo domain mask");
    if ((enabled & arms) && !cmd.poses && (enabled & lift))
        throw std::invalid_argument("Joint targets and lift velocity require separate frames");
    Bytes out, header;
    out.reserve(160);
    header.push_back(0x09);
    little_endian(header, time_us);
    header.push_back(0x11);
    little_endian(header, sequence);
    message(out, 1, header);
    out.insert(out.end(), {0x10, 2, 0x18, enabled}); // source=SDK, optional enable_mask
    const unsigned present = enabled | released;
    for (unsigned side = 0; side < 2; ++side) {
        const unsigned bit = 1u << side;
        if (present & bit) message(out, 4 + side, enabled & bit ? arm_target(cmd, side) : Bytes{});
    }
    for (unsigned side = 0; side < 2; ++side) {
        const unsigned bit = 0x10u << side;
        if (present & bit) {
            Bytes grip;
            if (enabled & bit) scalar(grip, 2, cmd.grip[side]);
            message(out, 6 + side, grip);
        }
    }
    if (present & chassis) {
        Bytes base;
        if (enabled & chassis) {
            Bytes twist;
            const auto& [right, forward, ccw] = cmd.chassis.value();
            scalar(twist, 1, right);    // vx: +right per gateway convention
            scalar(twist, 2, forward);  // vy: +forward per gateway convention
            scalar(twist, 3, ccw);
            message(base, 1, twist);
        }
        message(out, 8, base);
    }
    if (present & lift) {
        Bytes axis;
        if (enabled & lift) scalar(axis, 1, lift_trigger);
        message(out, 9, axis);
    }
    return out;
}
}
}  // namespace joint
