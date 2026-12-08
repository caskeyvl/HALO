"""Camera preview in a web browser, for aiming the camera without a monitor.

    .venv/bin/python preview.py            # then open http://<pi-ip>:8080 on any device on your network
    .venv/bin/python preview.py --faces    # also draw face boxes from the face detector (checks detection range)

Stop the sentry first: only one program can use the camera. Ctrl-C to quit.
"""
import argparse
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

from halo import config, get_engine
from halo.camera import open_camera

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--port", type=int, default=int(config.get("PREVIEW_PORT", 8080)))
ap.add_argument("--faces", action="store_true", help="draw detected faces (uses FACE_BACKEND)")
ap.add_argument("--width", type=int, default=960, help="stream width in pixels (smaller = smoother over WiFi)")
args = ap.parse_args()

cam = open_camera()
eng = get_engine() if args.faces else None
latest = {"jpg": None, "n": 0}
cond = threading.Condition()
running = threading.Event()
running.set()


def grab():
    t, frames, fps = time.time(), 0, 0.0
    while running.is_set():
        frame = cam.capture_array()
        if eng is not None:
            for f in eng.detect(frame):
                x, y, w, h = (int(v) for v in f[:4])
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, f"{w}px", (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        frames += 1
        if time.time() - t >= 1:
            fps, t, frames = frames / (time.time() - t), time.time(), 0
        cv2.putText(frame, f"{fps:.0f} fps", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        h = int(frame.shape[0] * args.width / frame.shape[1])
        jpg = cv2.imencode(".jpg", cv2.resize(frame, (args.width, h)), [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()
        with cond:
            latest["jpg"], latest["n"] = jpg, latest["n"] + 1
            cond.notify_all()


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/stream":
            body = b"<html><body style='margin:0;background:#111'><img src='/stream' style='width:100%'></body></html>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        seen = 0
        try:
            while True:
                with cond:
                    cond.wait_for(lambda: latest["n"] != seen)
                    jpg, seen = latest["jpg"], latest["n"]
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *a):
        pass


grabber = threading.Thread(target=grab, daemon=True)
grabber.start()
print(f"Preview at http://<this Pi's IP>:{args.port}  (Ctrl-C to quit)")
try:
    ThreadingHTTPServer(("0.0.0.0", args.port), Handler).serve_forever()
except KeyboardInterrupt:
    pass
finally:
    running.clear()
    grabber.join(timeout=2)  # let the last frame finish before closing the camera and Hailo
    cam.stop()
    cam.close()
    if eng is not None:
        eng.close()
