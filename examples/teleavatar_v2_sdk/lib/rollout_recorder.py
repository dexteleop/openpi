"""Compatibility imports and CLI for Joint SDK rollout recording and export."""

# ruff: noqa: F401 -- these imports are the original rollout module's API.
from .lerobot_export import (
    _Encoder, _VideoStats, _aligned, _append_metadata, _crop_yuv, _decode, _export_episode,
    _finalize, _native_rows, _offline_decoder, _ordered_frames, _packet_id, _plane, _probe_video,
    _stage_recovered_jsonl, _step_rows, _transcode, _write_data, create_decoder, main,
)
from .rollout_schema import (
    CODECS, COLOR_TAGS, COLUMNS, CROPS, DATA_PATH, VIDEO_PATH, _dataset_info, _dataset_lock,
    _dump, _features, _finite, _jsonlines, _native_schema, _publish_pending, _update_poses,
    _write_json, gripper_effort_to_trigger, gripper_trigger_to_effort, pack_action, pack_state,
)
from .rollout_spool import (
    MAX_QUEUE_ITEMS, MAX_VIDEO_BYTES, RolloutRecorder, _merge_native,
    _parameter_sets, _preroll_data, _sanitize_floats, _step_json,
)
from .sdk_interface import StepRecord


if __name__ == "__main__":
    main()
