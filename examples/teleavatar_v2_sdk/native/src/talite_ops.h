#pragma once
#include "talite_abi_checks.h"

struct TaliteOps {
    decltype(&talite_create_context) create_context = talite_create_context;
    decltype(&talite_set_log_dir) set_log_dir = talite_set_log_dir;
    decltype(&talite_set_pki_dir) set_pki_dir = talite_set_pki_dir;
    decltype(&talite_set_client_signer) set_client_signer = talite_set_client_signer;
    decltype(&talite_set_h265_stream_callback) set_h265_stream_callback = talite_set_h265_stream_callback;
    decltype(&talite_set_state_callback) set_state_callback = talite_set_state_callback;
    decltype(&talite_set_error_callback) set_error_callback = talite_set_error_callback;
    decltype(&talite_connect) connect = talite_connect;
    decltype(&talite_connect_listen) connect_listen = talite_connect_listen;
    decltype(&talite_wait_ready) wait_ready = talite_wait_ready;
    decltype(&talite_get_video_stats) get_video_stats = talite_get_video_stats;
    decltype(&talite_subscribe_channels) subscribe_channels = talite_subscribe_channels;
    decltype(&talite_send_teleop_command) send_teleop_command = talite_send_teleop_command;
    decltype(&talite_get_rtt_us) get_rtt_us = talite_get_rtt_us;
    decltype(&talite_disconnect) disconnect = talite_disconnect;
    decltype(&talite_destroy_context) destroy_context = talite_destroy_context;
    bool disconnect_barrier_verified = false; // Only the offline fake guarantees callback quiescence.
};
