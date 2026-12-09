#pragma once
#include "talite_xrstream.h"
static_assert(sizeof(talite_state) == 688 && offsetof(talite_state, arm) == 64);
static_assert(sizeof(talite_h265_stream_params) == 64 && sizeof(talite_video_stats) == 48);
static_assert(TALITE_ARM_MAX_DOF == 7 && TALITE_ARM_COUNT == 2 && talite_side_left == 0 && talite_side_right == 1);
static_assert(TALITE_STATE_SRC_LEFT_EE == 1 && TALITE_STATE_SRC_RIGHT_EE == 2);
static_assert(TALITE_STATE_SRC_LEFT_GRIPPER == 4 && TALITE_STATE_SRC_RIGHT_GRIPPER == 8);
static_assert(TALITE_STATE_SRC_LIFT == 16 && TALITE_STATE_SRC_CHASSIS == 32);
static_assert(TALITE_STATE_SRC_LEFT_JOINTS == 64 && TALITE_STATE_SRC_RIGHT_JOINTS == 128);
static_assert(TALITE_STATE_SRC_LEFT_TRACKING == 256 && TALITE_STATE_SRC_RIGHT_TRACKING == 512);
static_assert(talite_fsm_ready == 4 && talite_fsm_play_ready == 7 && talite_fsm_play == 8);
static_assert(TALITE_VIDEO_SOURCE_COMPOSITE == 2 && offsetof(talite_h265_stream_params, recv_time_us) == 56);
