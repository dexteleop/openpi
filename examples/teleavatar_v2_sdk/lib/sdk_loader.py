"""Load the audited Linux SDK from the CMake build tree."""

import functools
import hashlib
import importlib.util
import logging
from pathlib import Path
import re
import subprocess
import sys
import sysconfig
import time

LOGGER = logging.getLogger(__name__)

BUILD_IDS = {
    "libtalite_xrstream.so": "ea77b71d8024e5f98f1cb0a07bd5b42bef6fbdad",
    "lib_quic.so": "81ce33bef4ca0d212f2105786d6b54dcb71722cf",
}
HEADER_SHA256 = "6d500e76003a43979f4f8c2bee9f3dadec982294ffa9d5ea4291da748ff04f90"


def build_id(path):
    try:
        result = subprocess.check_output(["readelf", "-n", str(path)], text=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"Cannot inspect ELF Build-ID for {path}: {exc}") from exc
    match = re.search(r"Build ID: ([0-9a-f]+)", result)
    if not match:
        raise RuntimeError(f"Missing ELF Build-ID for {path}")
    return match[1]


@functools.lru_cache(maxsize=1)
def _extension():
    ext = Path(__file__).resolve().parents[1] / "native/build" / ("_talite_sdk" + sysconfig.get_config_var("EXT_SUFFIX"))
    if not ext.is_file():
        raise ImportError(f"Build the native module with native/build.sh first: {ext}")
    spec = importlib.util.spec_from_file_location("_talite_sdk", ext)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_sdk(*, strict_manifest=False):
    module = _extension()
    verify(module, strict_manifest=strict_manifest)
    sys.modules["_talite_sdk"] = module
    return module


def verify(module, *, strict_manifest=False):
    info = module.abi_metadata()
    if info["sizes"] != [688, 64, 64, 48] or (info["sdk_version"], info["quic_abi"]) != ("1.1.0", 4):
        raise RuntimeError(f"Unqualified SDK ABI: {info}")
    config = Path(__file__).resolve().parents[3] / "arm_config.yml"
    if hashlib.sha256(config.read_bytes()).hexdigest() != info["joint_config_sha256"]:
        msg = "arm_config.yml differs from the compiled default limits (runtime YAML values will be passed to C++)"
        if strict_manifest:
            raise RuntimeError("arm_config.yml differs from the compiled joint limits")
        LOGGER.warning("%s", msg)
    root = Path(info["horus_dir"]) / "sdk"
    header = root / "include/talite_xrstream.h"
    if not header.is_file():
        if strict_manifest:
            raise RuntimeError("Missing SDK header")
    elif hashlib.sha256(header.read_bytes()).hexdigest() != HEADER_SHA256:
        if strict_manifest:
            raise RuntimeError("SDK header mismatch")
        LOGGER.warning("SDK header SHA-256 differs from baseline; relying on ABI size/version checks")
    actual_build_ids = {}
    for field, name in zip(("sdk_path", "quic_path"), BUILD_IDS, strict=True):
        actual = Path(info[field]).resolve()
        try:
            actual_id = build_id(actual)
        except RuntimeError:
            if strict_manifest:
                raise
            actual_id = None
        actual_build_ids[name] = actual_id
        if actual != (root / "lib" / name).resolve() or actual_id != BUILD_IDS[name]:
            if strict_manifest:
                raise RuntimeError(f"Unqualified DSO: {actual}")
            LOGGER.warning("SDK DSO %s (%s) differs from audited baseline", actual, actual_id)
    start = time.monotonic()
    if not start <= module.monotonic() <= time.monotonic():
        raise RuntimeError("Python monotonic clock and native steady_clock differ")
    try:
        ext_id = build_id(module.__file__)
    except RuntimeError:
        ext_id = None
    return {
        **info,
        "extension": module.__file__,
        "extension_build_id": ext_id,
        "build_ids": actual_build_ids,
    }


def offline_self_check(*, strict_manifest=False):
    module = load_sdk(strict_manifest=strict_manifest)
    return {**verify(module, strict_manifest=strict_manifest), "offline_contracts": module.offline_contract()}


if __name__ == "__main__":
    print(offline_self_check())
