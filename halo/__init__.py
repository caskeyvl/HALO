import os

# Launched over SSH → show OpenCV windows on the Pi's own monitor (labwc + Xwayland).
os.environ.setdefault("DISPLAY", ":0")
os.environ.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")


from . import config


def get_engine(backend=None, **kw):
    """backend (default: FACE_BACKEND in .env): 'hailo' (SCRFD + ArcFace on Hailo-8) or 'cpu' (YuNet + SFace via OpenCV)."""
    backend = backend or config.get("FACE_BACKEND", "hailo")
    if backend == "hailo":
        from .face_hailo import FaceEngine
    elif backend == "cpu":
        from .face_cpu import FaceEngine
    else:
        raise ValueError(backend)
    return FaceEngine(**kw)


def enrolled_path(backend=None):
    backend = backend or config.get("FACE_BACKEND", "hailo")
    # Embeddings differ per backend (ArcFace 512-d vs SFace 128-d), so keep separate files.
    return f"models/me_{backend}.npz"
