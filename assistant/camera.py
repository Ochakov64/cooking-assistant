"""Always-on camera: keeps the newest frame from the Camera Module 3 as a JPEG, so a look never waits for the camera
to start (start-up plus auto-exposure settling takes a few seconds on this board).

The SDP recorder on this board uses the same camera (qtiqmmfsrc camera=0) but only while it records, so the two
can't run at the same moment.

usage (check on the board): .venv/bin/python assistant/camera.py [--test]   # --test: fake video, no camera
"""
import sys
import time

import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402

# 2 frames per second is plenty for questions about food, and keeps JPEG encoding off the CPU's back.
PIPELINE = ("{source} ! videorate drop-only=true max-rate=2 ! videoconvert ! "
            "videocrop left={crop[0]} right={crop[1]} top={crop[2]} bottom={crop[3]} ! jpegenc quality=85 ! "
            "appsink name=sink max-buffers=1 drop=true sync=false")
# This board's camera stack only offers 14 fps (15 and 30 fail to link at any size, tested 2026-12-04).
CAMERA = "qtiqmmfsrc camera={id} ! video/x-raw,format=NV12,width=1280,height=720,framerate=14/1"
TEST = "videotestsrc is-live=true ! video/x-raw,format=NV12,width=1280,height=720,framerate=30/1"


class Camera:
    def __init__(self, camera_id=0, test=False, crop=(0, 0, 0, 0)):
        """crop: pixels cut off the left, right, top and bottom, so the vision model sees just the pan. A closer view
        gave it more detail ("an egg, which is brown and has a hard shell") and took 4 s instead of 7."""
        Gst.init(None)
        source = TEST if test else CAMERA.format(id=camera_id)
        self.pipe = Gst.parse_launch(PIPELINE.format(source=source, crop=crop))
        self.sink = self.pipe.get_by_name("sink")
        if self.pipe.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            raise RuntimeError("camera pipeline would not start (is the SDP recorder recording?)")

    def jpeg(self, timeout_s=3):
        """The newest frame as JPEG bytes (at most half a second old)."""
        sample = self.sink.emit("try-pull-sample", int(timeout_s * Gst.SECOND))
        if sample is None:
            raise RuntimeError("no frame from the camera")
        buf = sample.get_buffer()
        return buf.extract_dup(0, buf.get_size())

    def close(self):
        self.pipe.set_state(Gst.State.NULL)


if __name__ == "__main__":
    t0 = time.perf_counter()
    cam = Camera(test="--test" in sys.argv)
    first = cam.jpeg()
    t1 = time.perf_counter()
    for _ in range(3):
        frame = cam.jpeg()
    assert frame[:2] == b"\xff\xd8", "not a JPEG"
    open("/dev/shm/frame.jpg", "wb").write(frame)
    cam.close()
    print(f"camera ok: first frame after {t1 - t0:.1f} s, {len(frame) // 1024} KB, saved /dev/shm/frame.jpg")
