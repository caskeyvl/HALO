"""Picamera2 helper: BGR frames. Sensor tuning + resolution come from .env (CAMERA_*)."""
from picamera2 import Picamera2

from . import config


def open_camera(size=None):
    size = size or (int(config.get("CAMERA_WIDTH", 1280)), int(config.get("CAMERA_HEIGHT", 720)))
    cam = Picamera2(tuning=Picamera2.load_tuning_file(config.get("CAMERA_TUNING", "imx219_noir.json")))
    # "RGB888" in Picamera2 is BGR byte order, which is what OpenCV wants.
    cam.configure(cam.create_preview_configuration(main={"size": size, "format": "RGB888"}))
    cam.start()
    return cam
