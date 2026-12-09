"""EE policy views of the Horus composite HEVC stream."""

from examples.teleavatar_v2_sdk.lib.sdk_video_interface import SDKH265VideoInterface as _CompositeVideo


class SDKH265VideoInterface(_CompositeVideo):
    def __init__(self, robot, *, image_size=224, **kwargs):
        if image_size < 0:
            raise ValueError("image_size must be nonnegative")
        super().__init__(robot, resize=image_size > 0, image_size=image_size, **kwargs)
