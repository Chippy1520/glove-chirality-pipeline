from __future__ import annotations

"""
GRIP Factory Live GUI
---------------------

A local GUI around the repository's existing FactoryLiveSession.

The GUI does NOT reimplement Layer 1 / PassageProcessor / Layer 2 inference.
It starts the existing FactoryLiveSession and adds:

- model/config dropdowns
- live-camera OR recorded-video source selection
- camera/serial selection
- recorded-video browse/path input with safe hardware lockout
- LOAD / PLAY / PAUSE / STOP / RESTART transport controls
- seekable video timeline with safe tracker reset on seek
- STOP always rewinds recorded video to the beginning
- cached video models for much faster restart/seek
- lower-latency in-process preview (no JPEG encode/decode loop)
- friendly model labels describing dataset/domain/purpose
- vertically scrollable GUI
- manual Arduino TRIGGER
- automatic RIGHT -> Arduino trigger
- live decision/threshold control
- live Arduino trigger delay in milliseconds
- live serial-port switching without stopping inference
- results table
- backend/run log
- background preview decoding to keep Tk responsive

Important real-time design:
The repository session is started permissively (argmax, threshold=0.0).
The GUI applies the current LEFT/RIGHT decision policy and threshold to each
accepted Layer-2 event. Therefore changing those GUI controls affects the next
event without restarting the inference session.

The Arduino receives only:
    TRIGGER\\n

The Arduino remains responsible for its own pneumatic/actuator timing.
"""

import logging
import queue
import hashlib
import threading
import time
from collections import deque
from io import BytesIO
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import cv2
import numpy as np
import yaml
from PIL import Image, ImageTk, ImageDraw

from glove_chirality.factory_live import (
    FactoryLiveSession,
    scan_cameras,
    device_status,
    _display_preview,
)


def scan_cameras_with_backend(backend_name, indices=range(8)):
    """Enumerate real cameras on the SELECTED API, not a DirectShow-first scan.

    This scan deliberately restricts its probe to one backend so the list's
    backend label reflects the API that actually produced a frame.
    Normal session startup may still fall back; poll_status reports that.
    """
    from glove_chirality.camera import camera_backends, open_camera

    chosen = next((item for item in camera_backends() if item.name == backend_name), None)
    if chosen is None:
        raise RuntimeError(f"Camera backend is not available on this operating system: {backend_name}")
    results = []
    for index in indices:
        try:
            opened = open_camera(index, backends=(chosen,))
        except (RuntimeError, OSError, cv2.error):
            continue
        try:
            width, height, fps = opened.width, opened.height, opened.fps
        finally:
            opened.capture.release()

        hd_available = (width, height) == (1920, 1080)
        if not hd_available:
            try:
                probe = open_camera(
                    index, backends=(chosen,), requested_width=1920,
                    requested_height=1080, preferred_fourcc="MJPG",
                )
            except (RuntimeError, OSError, cv2.error):
                probe = None
            if probe is not None:
                try:
                    hd_available = (probe.width, probe.height) == (1920, 1080)
                finally:
                    probe.capture.release()
        description = (
            "1920x1080 GRIP mode" if (width, height) == (1920, 1080)
            else ("1080p available" if hd_available else "1080p unverified")
        )
        results.append({
            "index": index, "backend": chosen.name, "width": width,
            "height": height, "fps": fps, "hd_available": hd_available,
            "label": f"Camera {index} | {chosen.name} | default {width}x{height} | {description}",
        })
    return results


def existing_paths(items):
    out = []
    seen = set()
    for item in items:
        p = Path(item)
        key = str(p).lower()
        if p.exists() and key not in seen:
            out.append(p)
            seen.add(key)
    return out


WORKDIR = Path.cwd()

# Golden camera-alignment assets. The reference image is intentionally kept
# separate from the inference YAML so historical configs remain reproducible.
CALIBRATION_ROOT = WORKDIR / "calibration" / "oct6_2026_final_enclosure"
DEFAULT_GOLDEN_REFERENCE = CALIBRATION_ROOT / "golden_empty_belt.jpg"
DEFAULT_ALIGNMENT_SCREENSHOT = CALIBRATION_ROOT / "golden_with_overlay.jpg"

VIDEO_EXTENSIONS = {".mkv", ".avi", ".mp4", ".mov", ".m4v", ".webm", ".mpg", ".mpeg"}



def format_media_time(seconds: float) -> str:
    """Format seconds as H:MM:SS or M:SS for the video transport."""
    try:
        seconds = max(0.0, float(seconds))
    except (TypeError, ValueError):
        seconds = 0.0
    total = int(round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


class SeekableVideoCapture:
    """Sequential recorded-video capture with an explicit start position.

    Seeking is implemented by starting a fresh inference session at the target
    media time. This resets passage/tracker state instead of carrying a track
    across an artificial jump in the file.
    """

    ALLOWED_SPEEDS = {0.25, 0.5, 1.0, 2.0}

    def __init__(self, source, *, start_s=0.0, speed=1.0, capture_factory=None):
        from glove_chirality.live import CapturedFrame

        self._CapturedFrame = CapturedFrame
        self.source = str(source)
        self.capture = (capture_factory or cv2.VideoCapture)(self.source)
        if not self.capture.isOpened():
            self.capture.release()
            raise RuntimeError(f"Could not open video source: {self.source}")

        self.fps = float(self.capture.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(self.fps) or self.fps <= 0:
            self.capture.release()
            raise ValueError("Video source must report a positive finite frame rate")

        self.frame_count = max(0, int(round(float(self.capture.get(cv2.CAP_PROP_FRAME_COUNT)))))
        self.duration_s = self.frame_count / self.fps if self.frame_count > 0 else 0.0
        self.start_s = max(0.0, float(start_s))
        if self.duration_s > 0:
            self.start_s = min(self.start_s, max(0.0, self.duration_s - 1.0 / self.fps))
        self.start_frame = max(0, int(round(self.start_s * self.fps)))
        if self.frame_count > 0:
            self.start_frame = min(self.start_frame, self.frame_count - 1)
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, float(self.start_frame))

        self.captured_frames = 0
        self.dropped_frames = 0
        self.finished = threading.Event()
        self._condition = threading.Condition()
        self._paused = False
        self._speed = 1.0
        self._due = None
        self.time_origin = time.monotonic()
        self._last_media_time = self.start_frame / self.fps - 1.0 / self.fps
        self.current_position_s = self.start_frame / self.fps
        self.current_frame_index = self.start_frame
        self.playback(speed=float(speed))

    def start(self):
        self.time_origin = time.monotonic()
        return self

    def playback(self, pause=None, speed=None):
        if pause is not None and not isinstance(pause, bool):
            raise ValueError("pause must be a boolean")
        if speed is not None and (isinstance(speed, bool) or float(speed) not in self.ALLOWED_SPEEDS):
            raise ValueError("speed must be 0.25, 0.5, 1, or 2")
        with self._condition:
            if pause is not None:
                self._paused = bool(pause)
            if speed is not None:
                self._speed = float(speed)
            self._due = None
            self._condition.notify_all()
            return {"paused": self._paused, "speed": self._speed}

    def read(self, timeout=0.1):
        with self._condition:
            if self.finished.is_set():
                return None
            if self._paused:
                self._condition.wait(timeout)
                return None
            if self._due is not None:
                remaining = self._due - time.monotonic()
                if remaining > 0:
                    self._condition.wait(min(timeout, remaining))
                    return None
            ok, image = self.capture.read()
            if not ok or image is None:
                self.finished.set()
                self.capture.release()
                return None
            pos_after = int(round(float(self.capture.get(cv2.CAP_PROP_POS_FRAMES))))
            frame_index = max(self.start_frame, pos_after - 1)
            media_time = frame_index / self.fps
            if media_time <= self._last_media_time:
                media_time = self._last_media_time + 1.0 / self.fps
            self._last_media_time = media_time
            self.current_position_s = media_time
            self.current_frame_index = frame_index
            self.captured_frames += 1
            self._due = time.monotonic() + 1.0 / (self.fps * self._speed)
            return self._CapturedFrame(frame_index, self.time_origin + media_time, image)

    @property
    def exhausted(self):
        return self.finished.is_set()

    @property
    def paused(self):
        with self._condition:
            return self._paused

    def progress(self):
        with self._condition:
            return {
                "position_s": float(self.current_position_s),
                "duration_s": float(self.duration_s),
                "fps": float(self.fps),
                "frame_index": int(self.current_frame_index),
                "frame_count": int(self.frame_count),
                "paused": bool(self._paused),
                "speed": float(self._speed),
            }

    def stop(self):
        with self._condition:
            self.finished.set()
            self._condition.notify_all()
            try:
                self.capture.release()
            except Exception:
                pass


# The production October-6 RIGHT extraction was frozen with these exact bytes.
# Do not select the similarly named working YAML solely by filename:
# that file has been edited since the RIGHT dataset was extracted.
FROZEN_FACTORY_CONFIG = Path(
    str(Path(__file__).resolve().parents[2] / 'configs' / 'factory_v6.yaml')
)
FROZEN_FACTORY_CONFIG_SHA256 = '62151657dbad3a9b0168fb130680581e374e5fdf84b8bea97f26a28378e81e5c'
LATEST_DINOV3_CHECKPOINT = Path(
    str(Path(__file__).resolve().parents[2] / 'checkpoints' / 'production' / 'layer2_chirality.pt')
)


def is_verified_frozen_factory_config(path):
    path = Path(path)
    return (
        path.is_file()
        and hashlib.sha256(path.read_bytes()).hexdigest().upper()
        == FROZEN_FACTORY_CONFIG_SHA256
    )


CONFIG_ROOTS = existing_paths([
    FROZEN_FACTORY_CONFIG.parent,
    WORKDIR / "configs",
    str(Path(__file__).resolve().parents[2] / 'configs'),
    str(Path(__file__).resolve().parents[2] / 'configs'),
])

L1_ROOTS = existing_paths([
    WORKDIR / "checkpoints",
    WORKDIR / "weights",
    str(Path(__file__).resolve().parents[2] / 'checkpoints'),
    str(Path(__file__).resolve().parents[2] / 'runs' / 'layer1_segmentation'),
    str(Path(__file__).resolve().parents[2] / 'checkpoints' / 'legacy'),
    str(Path(__file__).resolve().parents[2] / 'checkpoints' / 'legacy'),
    str(Path(__file__).resolve().parents[2] / 'checkpoints' / 'production'),
])

L2_ROOTS = existing_paths([
    LATEST_DINOV3_CHECKPOINT.parent,
    WORKDIR / "runs" / "layer2_classifier",
    str(Path(__file__).resolve().parents[2] / 'runs' / 'layer2_classifier'),
    str(Path(__file__).resolve().parents[2] / 'checkpoints' / 'legacy'),
    str(Path(__file__).resolve().parents[2] / 'checkpoints'),
])

PREFERRED_L1 = [
    Path(
        str(Path(__file__).resolve().parents[2] / 'checkpoints' / 'production' / 'layer1_glove_seg.pt')
    ),
    Path(
        str(Path(__file__).resolve().parents[2] / 'checkpoints' / 'legacy' / 'yolo11n_seg_glove_seed.pt')
    ),
]

PREFERRED_L2 = [
    # Latest OCT-8 black-glove experiment (8K per class; Oct-6 RIGHT + Oct-8 LEFT).
    LATEST_DINOV3_CHECKPOINT,
    Path(
        str(Path(__file__).resolve().parents[2] / 'checkpoints' / 'legacy' / 'chirality_mobilenet_v3_small_aug27_v1.pt')
    ),
    Path(
        str(Path(__file__).resolve().parents[2] / 'checkpoints' / 'legacy' / 'dinov2_vit_small_standard_seed42.pt')
    ),
    Path(
        str(Path(__file__).resolve().parents[2] / 'checkpoints' / 'legacy' / 'dinov3_convnext_tiny_standard_seed42.pt')
    ),
    Path(
        str(Path(__file__).resolve().parents[2] / 'checkpoints' / 'legacy' / 'mobilenet_v3_small_best.pt')
    ),
    Path(
        str(Path(__file__).resolve().parents[2] / 'checkpoints' / 'legacy' / 'best.pt')
    ),
    Path(
        str(Path(__file__).resolve().parents[2] / 'checkpoints' / 'legacy' / 'best.pt')
    ),
    Path(
        str(Path(__file__).resolve().parents[2] / 'checkpoints' / 'legacy' / 'best.pt')
    ),
    Path(
        str(Path(__file__).resolve().parents[2] / 'checkpoints' / 'legacy' / 'best.pt')
    ),
]


def collect_files(roots, suffixes):
    found = {}
    for root in roots:
        if not root.is_dir():
            continue
        for suffix in suffixes:
            for p in root.rglob(f"*{suffix}"):
                if p.is_file():
                    found[str(p.resolve()).lower()] = p.resolve()
    return sorted(found.values(), key=lambda p: str(p).lower())


def collect_configs():
    configs = []
    seen = set()

    from glove_chirality.config import ExtractionConfig

    for root in CONFIG_ROOTS:
        if not root.is_dir():
            continue

        for p in sorted(root.rglob("*.yaml")) + sorted(root.rglob("*.yml")):
            if not p.is_file():
                continue

            key = str(p.resolve()).lower()
            if key in seen:
                continue

            try:
                ExtractionConfig.from_yaml(p)
            except Exception:
                continue

            configs.append(p.resolve())
            seen.add(key)

    return configs


def ordered(paths, preferred):
    preferred = [
        Path(p).resolve()
        for p in preferred
        if Path(p).is_file()
    ]
    pref_keys = {str(p).lower() for p in preferred}
    rest = [p for p in paths if str(p).lower() not in pref_keys]
    return preferred + rest


def display_path(p: Path) -> str:
    return f"{p.name}    [{p.parent}]"


def friendly_model_label(p: Path, layer: str) -> str:
    """Human-readable model label while keeping the real checkpoint filename/path intact."""
    blob = str(p).replace("\\", "/").lower()
    name = p.name.lower()
    parent = p.parent.name.lower()

    if layer == "l1":
        if "layer1_black_oct8_2026" in blob or "yolo26s_seg_black_oct8_v1" in blob:
            title = "L1 | BLACK | YOLO26s-Seg | Oct06/Oct08 final"
        elif "yolo11n_seg_glove_seed" in name:
            title = "L1 | GREEN | YOLO11n-Seg | historical seed"
        elif "general_glove" in blob:
            title = "L1 | GENERAL GLOVE | segmentation"
        else:
            title = f"L1 | OTHER | {p.stem}"
    else:
        if p.resolve() == LATEST_DINOV3_CHECKPOINT.resolve():
            title = "L2 | BLACK | DINOv3 ConvNeXt-Tiny | OCT8 8K+8K V1 (experimental)"
        elif "chirality_mobilenet_v3_small_aug27_v1" in name:
            title = "L2 | BLACK | MobileNetV3-Small | Aug27 v1"
        elif "final_5000_explicit_v1" in blob:
            arch = parent if name == "best.pt" else p.stem.replace("_best", "")
            pretty = {
                "resnet18": "ResNet18",
                "convnextv2_pico": "ConvNeXtV2-Pico",
                "swin_t": "Swin-T",
                "dinov3_convnext_tiny": "DINOv3 ConvNeXt-Tiny",
                "mobilenet_v3_small": "MobileNetV3-Small",
            }.get(arch, arch)
            title = f"L2 | COMBINED-5K | {pretty} | final explicit v1"
        elif "dinov2_vit_small_standard_seed42" in name:
            title = "L2 | GREEN | DINOv2 ViT-Small | standard seed42"
        elif "dinov3_convnext_tiny_standard_seed42" in name:
            title = "L2 | GREEN | DINOv3 ConvNeXt-Tiny | standard seed42"
        elif "mobilenet_v3_small" in name:
            title = "L2 | MobileNetV3-Small | chirality"
        elif "resnet18" in blob:
            title = "L2 | ResNet18 | chirality"
        elif "convnext" in blob:
            title = "L2 | ConvNeXt | chirality"
        elif "swin" in blob:
            title = "L2 | Swin | chirality"
        elif "dino" in blob:
            title = "L2 | DINO | chirality"
        else:
            title = f"L2 | OTHER | {p.stem}"

    return f"{title}    [{p}]"


def friendly_config_label(p: Path) -> str:
    blob = str(p).replace("\\", "/").lower()
    name = p.name.lower()
    if is_verified_frozen_factory_config(p):
        title = "CFG | VERIFIED OCT06 RIGHT FREEZE | bbox/line/114 gray"
    elif "oct6" in name and "new_enclosure" in name and "passage_v2" not in name:
        title = "CFG | UNVERIFIED Oct06-named working YAML | inspect before using"
    elif "oct6" in name and "passage_v2" in name:
        title = "CFG | EXPERIMENT | Oct06 final enclosure | passage_v2"
    elif "oct3" in name:
        title = "CFG | BLACK | Oct03 historical"
    elif "green" in blob:
        title = "CFG | GREEN | historical"
    else:
        title = f"CFG | {p.stem}"
    return f"{title}    [{p}]"


def make_runtime_config(source_config: Path, l1_checkpoint: Path) -> Path:
    raw = yaml.safe_load(source_config.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Selected config does not contain a YAML mapping")

    detector = raw.setdefault("detector", {})
    detector["backend"] = "yolo"
    detector["yolo_model"] = str(l1_checkpoint).replace("\\", "/")
    detector["yolo_class_id"] = 0
    detector["yolo_use_masks"] = True
    detector["yolo_require_masks"] = True
    detector["yolo_crop_to_roi"] = True

    out_dir = WORKDIR / "outputs" / "factory_live_temp_configs"
    out_dir.mkdir(parents=True, exist_ok=True)

    out = out_dir / f"{source_config.stem}__{l1_checkpoint.stem}.yaml"
    out.write_text(
        yaml.safe_dump(raw, sort_keys=False),
        encoding="utf-8",
    )

    from glove_chirality.config import ExtractionConfig
    ExtractionConfig.from_yaml(out)

    return out


class QueueLogHandler(logging.Handler):
    """Capture backend logging without touching Tk from worker threads."""

    def __init__(self, out_queue):
        super().__init__(logging.INFO)
        self.out_queue = out_queue

    def emit(self, record):
        try:
            message = self.format(record)
            try:
                self.out_queue.put_nowait(message)
            except queue.Full:
                try:
                    self.out_queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self.out_queue.put_nowait(message)
                except queue.Full:
                    pass
        except Exception:
            pass


class FactoryLiveApp:
    def __init__(self, root):
        self.root = root
        self.root.title("GRIP · Factory Live / Recorded Video Evaluation · MSMF V6")
        self.root.geometry("1550x1000")
        self.root.minsize(1150, 760)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self.session = FactoryLiveSession(WORKDIR)

        self.camera_map = {}
        self.l1_map = {}
        self.l2_map = {}
        self.config_map = {}
        self.port_map = {}

        self.running = True
        self.photo = None
        self.preview_stop = threading.Event()
        self.preview_thread = None
        self.preview_lock = threading.Lock()
        self.preview_image = None
        self.preview_raw_image = None
        self.preview_error = None
        self.preview_period_s = 0.055

        self.log_queue = queue.Queue(maxsize=5000)
        self.gui_log_lines = deque(maxlen=2000)
        self.log_handler = QueueLogHandler(self.log_queue)
        self.log_handler.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
                datefmt="%H:%M:%S",
            )
        )
        self.root_logger = logging.getLogger()
        self.old_root_log_level = self.root_logger.level
        self.root_logger.addHandler(self.log_handler)
        if self.root_logger.level > logging.INFO:
            self.root_logger.setLevel(logging.INFO)

        self.trigger_enabled = tk.BooleanVar(value=False)
        self.trigger_count = 0
        self.manual_trigger_count = 0
        self.triggered_events = set()
        self.pending_trigger_events = set()
        self.serial_switching = False

        self.live_decision_var = tk.StringVar(value="argmax")
        self.live_threshold_var = tk.StringVar(value="0.50")
        self.live_reject_var = tk.StringVar(value="right")
        self.trigger_delay_var = tk.StringVar(value="0")
        self.apply_delay_manual_var = tk.BooleanVar(value=False)

        self.source_mode_var = tk.StringVar(value="Live Camera")
        self.camera_backend_var = tk.StringVar(value="Media Foundation")
        self.camera_fourcc_var = tk.StringVar(value="MJPG")
        self.camera_width_var = tk.StringVar(value="1920")
        self.camera_height_var = tk.StringVar(value="1080")
        self._camera_backend_last_report = None
        self.video_path_var = tk.StringVar(value="")
        self.video_speed_var = tk.StringVar(value="1.0x")
        self.source_status_var = tk.StringVar(value="Live camera source selected.")

        self.video_position_var = tk.DoubleVar(value=0.0)
        self.video_time_var = tk.StringVar(value="00:00 / 00:00")
        self.video_playback_state_var = tk.StringVar(value="No video loaded.")
        self.video_loaded_path = None
        self.video_duration_s = 0.0
        self.video_fps = 0.0
        self.video_frame_count = 0
        self.video_slider_dragging = False
        self.active_video_capture = None
        self.video_paused = False
        self._video_restart_generation = 0
        self._video_model_cache = {}
        self._video_model_cache_lock = threading.Lock()
        self._session_start_generation = 0
        self._session_starting = False

        self.last_live_config = None

        # Golden-reference camera alignment state. This affects GUI rendering
        # only; it never changes Layer 1, PassageProcessor, Layer 2, or Arduino.
        self.calibration_reference = None
        self.calibration_reference_path = tk.StringVar(
            value=str(DEFAULT_GOLDEN_REFERENCE)
        )
        self.calibration_overlay_enabled = tk.BooleanVar(value=False)
        self.calibration_show_roi = tk.BooleanVar(value=True)
        self.calibration_show_trigger = tk.BooleanVar(value=True)
        self.calibration_opacity = tk.DoubleVar(value=50.0)
        self.calibration_status_var = tk.StringVar(
            value="Golden reference not loaded yet."
        )

        self.gui_accepted = 0
        self.gui_left_pass = 0
        self.gui_right_reject = 0
        self.gui_uncertain = 0

        self.seen_event_ids = set()
        self.last_backend_status = None
        self.last_backend_fault = None
        self.last_rendered_event_count = -1
        self.last_rendered_event_id = None

        self._build_ui()
        self._on_source_mode_changed()
        self._autoload_calibration_reference()
        self.refresh_catalog()
        self.refresh_cameras()
        self.refresh_ports()

        self._log(
            "INFO",
            "GUI initialized; repository FactoryLiveSession remains responsible "
            "for Layer 1 -> PassageProcessor -> Layer 2 inference.",
        )

        self.root.after(120, self.poll_status)
        self.root.after(100, self.poll_preview)
        self.root.after(150, self.poll_log_queue)
        self.root.after(250, self.poll_live_controls)

        self.start_preview_worker()

    def _log(self, level, message):
        timestamp = time.strftime("%H:%M:%S")
        self.gui_log_lines.append(
            f"{timestamp} | {level.upper():7s} | GUI | {message}"
        )

    def _queue_gui_log(self, level, message):
        try:
            self.log_queue.put_nowait(
                f"{time.strftime('%H:%M:%S')} | {level.upper():7s} "
                f"| GUI-WORKER | {message}"
            )
        except queue.Full:
            try:
                self.log_queue.get_nowait()
            except queue.Empty:
                pass

    def clear_log(self):
        self.gui_log_lines.clear()
        while True:
            try:
                self.log_queue.get_nowait()
            except queue.Empty:
                break

        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    def log_current_state(self):
        try:
            status = self.session.snapshot(reveal_paths=True)
            self._log("INFO", f"Current FactoryLive state: {status}")
        except Exception as exc:
            self._log("ERROR", f"Could not read FactoryLive state: {exc}")

    def poll_log_queue(self):
        if not self.running:
            return

        lines = []

        while True:
            try:
                lines.append(self.log_queue.get_nowait())
            except queue.Empty:
                break

        if self.gui_log_lines:
            lines.extend(self.gui_log_lines)
            self.gui_log_lines.clear()

        if lines:
            self.log_text.configure(state="normal")

            for line in lines:
                self.log_text.insert("end", line + "\n")

            try:
                line_count = int(
                    self.log_text.index("end-1c").split(".")[0]
                )
                if line_count > 2500:
                    self.log_text.delete("1.0", f"{line_count - 1800}.0")
            except Exception:
                pass

            self.log_text.see("end")
            self.log_text.configure(state="disabled")

        self.root.after(150, self.poll_log_queue)

    def _make_scrollable(self, parent):
        canvas = tk.Canvas(parent, highlightthickness=0)
        scrollbar = ttk.Scrollbar(
            parent,
            orient="vertical",
            command=canvas.yview,
        )
        canvas.configure(yscrollcommand=scrollbar.set)

        scrollbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)

        content = ttk.Frame(canvas)
        window_id = canvas.create_window(
            (0, 0),
            window=content,
            anchor="nw",
        )

        def on_content_configure(_event=None):
            canvas.configure(scrollregion=canvas.bbox("all"))

        def on_canvas_configure(event):
            canvas.itemconfigure(window_id, width=event.width)

        content.bind("<Configure>", on_content_configure)
        canvas.bind("<Configure>", on_canvas_configure)

        def wheel(event):
            if event.delta:
                canvas.yview_scroll(int(-event.delta / 120), "units")

        canvas.bind_all("<MouseWheel>", wheel)
        return canvas, content

    @staticmethod
    def _description(parent, text, row, column=0, columnspan=2):
        label = ttk.Label(
            parent,
            text=text,
            wraplength=760,
            justify="left",
            foreground="#555555",
        )
        label.grid(
            row=row,
            column=column,
            columnspan=columnspan,
            sticky="w",
            padx=4,
            pady=(0, 5),
        )
        return label

    def _build_ui(self):
        outer = ttk.Frame(self.root, padding=10)
        outer.pack(fill="both", expand=True)
        _, content = self._make_scrollable(outer)

        controls = ttk.LabelFrame(
            content,
            text="Factory Live controls",
            padding=10,
        )
        controls.pack(fill="x")

        source_frame = ttk.LabelFrame(controls, text="Input source", padding=8)
        source_frame.grid(row=0, column=0, sticky="nsew", padx=5, pady=5)

        ttk.Label(source_frame, text="Source mode").grid(row=0, column=0, sticky="w")
        self.source_mode_box = ttk.Combobox(
            source_frame,
            textvariable=self.source_mode_var,
            values=["Live Camera", "Recorded Video"],
            state="readonly",
            width=20,
        )
        self.source_mode_box.grid(row=0, column=1, sticky="w", padx=5, pady=3)
        self.source_mode_box.bind("<<ComboboxSelected>>", self._on_source_mode_changed)

        self.camera_controls_frame = ttk.Frame(source_frame)
        self.camera_controls_frame.grid(row=1, column=0, columnspan=4, sticky="ew")

        ttk.Label(self.camera_controls_frame, text="Camera").grid(row=0, column=0, sticky="w")
        self.camera_var = tk.StringVar()
        self.camera_box = ttk.Combobox(
            self.camera_controls_frame,
            textvariable=self.camera_var,
            state="readonly",
            width=50,
        )
        self.camera_box.grid(row=0, column=1, padx=5, pady=3)

        self.scan_camera_button = ttk.Button(
            self.camera_controls_frame,
            text="Scan cameras",
            command=self.refresh_cameras,
        )
        self.scan_camera_button.grid(row=0, column=2, padx=5)

        self._description(
            self.camera_controls_frame,
            "Scan cameras for the selected backend. The scan lists only cameras opened"
            " through that backend. Check the actual backend after START.",
            1, 0, 3,
        )

        ttk.Label(self.camera_controls_frame, text="Backend").grid(row=2, column=0, sticky="w")
        self.camera_backend_box = ttk.Combobox(
            self.camera_controls_frame, textvariable=self.camera_backend_var,
            values=["Media Foundation", "DirectShow", "OpenCV default"],
            state="readonly", width=20,
        )
        self.camera_backend_box.grid(row=2, column=1, sticky="w", padx=5)
        self.camera_backend_box.bind(
            "<<ComboboxSelected>>", lambda _event: self.refresh_cameras()
        )

        ttk.Label(self.camera_controls_frame, text="Preset").grid(row=3, column=0, sticky="w")
        self.camera_preset = ttk.Combobox(
            self.camera_controls_frame,
            values=["auto", "grip_1080p", "custom"],
            state="readonly",
            width=18,
        )
        # The grip_1080p preset hardcodes DirectShow in the repository.
        # CUSTOM is necessary to pass the requested Media Foundation backend.
        self.camera_preset.set("custom")
        self.camera_preset.grid(row=3, column=1, sticky="w", padx=5)

        ttk.Label(self.camera_controls_frame, text="FPS").grid(row=4, column=0, sticky="w")
        self.camera_fps = ttk.Combobox(
            self.camera_controls_frame,
            values=["auto", "15", "20", "25", "30", "60"],
            state="readonly",
            width=18,
        )
        self.camera_fps.set("auto")
        self.camera_fps.grid(row=4, column=1, sticky="w", padx=5)

        ttk.Label(self.camera_controls_frame, text="FourCC").grid(row=5, column=0, sticky="w")
        ttk.Combobox(
            self.camera_controls_frame, textvariable=self.camera_fourcc_var,
            values=["MJPG", "YUY2", "Auto"], state="readonly", width=18,
        ).grid(row=5, column=1, sticky="w", padx=5)

        ttk.Label(self.camera_controls_frame, text="Width").grid(row=6, column=0, sticky="w")
        ttk.Entry(
            self.camera_controls_frame, textvariable=self.camera_width_var, width=12
        ).grid(row=6, column=1, sticky="w", padx=5)
        ttk.Label(self.camera_controls_frame, text="Height").grid(row=7, column=0, sticky="w")
        ttk.Entry(
            self.camera_controls_frame, textvariable=self.camera_height_var, width=12
        ).grid(row=7, column=1, sticky="w", padx=5)
        self._description(
            self.camera_controls_frame,
            "CUSTOM selects the actual Media Foundation camera API (MSMF),"
            " 1920x1080, and MJPG. If MSMF is unsupported, actual backend"
            " may fall back and the GUI reports a warning."
            " The grip_1080p preset always requests DirectShow.",
            8, 0, 3,
        )

        self.video_controls_frame = ttk.Frame(source_frame)
        self.video_controls_frame.grid(row=1, column=0, columnspan=4, sticky="ew")

        ttk.Label(self.video_controls_frame, text="Video file").grid(row=0, column=0, sticky="w")
        self.video_path_entry = ttk.Entry(self.video_controls_frame, textvariable=self.video_path_var, width=62)
        self.video_path_entry.grid(row=0, column=1, sticky="ew", padx=5, pady=3)
        self.video_browse_button = ttk.Button(self.video_controls_frame, text="Browse", command=self.browse_video_source)
        self.video_browse_button.grid(row=0, column=2, padx=4)
        self.video_load_button = ttk.Button(self.video_controls_frame, text="LOAD VIDEO", command=self.load_video_source)
        self.video_load_button.grid(row=0, column=3, padx=4)

        self._description(
            self.video_controls_frame,
            "Example: D:\\GRIP_Dataset\\October6_Mixed\\MIXED_2026-10-06_13-29-18.mkv\n"
            "Accepted: .mkv, .avi, .mp4, .mov, .m4v, .webm, .mpg, .mpeg. "
            "Choose a path, STOP inference if necessary, then click LOAD VIDEO. "
            "Recorded-video mode uses the same Layer-1 extraction + Layer-2 pipeline; Arduino triggering is disabled.",
            1, 0, 4,
        )

        ttk.Label(self.video_controls_frame, text="Playback speed").grid(row=2, column=0, sticky="w")
        self.video_speed_box = ttk.Combobox(
            self.video_controls_frame, textvariable=self.video_speed_var,
            values=["0.25x", "0.5x", "1.0x", "2.0x"], state="readonly", width=10,
        )
        self.video_speed_box.grid(row=2, column=1, sticky="w", padx=5, pady=3)
        self.video_speed_box.bind("<<ComboboxSelected>>", self._on_video_speed_changed)
        ttk.Label(self.video_controls_frame, textvariable=self.video_playback_state_var, foreground="#555555").grid(
            row=2, column=2, columnspan=2, sticky="w", padx=5
        )

        transport = ttk.Frame(self.video_controls_frame)
        transport.grid(row=3, column=0, columnspan=4, sticky="ew", pady=(5, 2))
        self.video_play_button = ttk.Button(transport, text="▶ PLAY", command=self.video_play)
        self.video_play_button.pack(side="left", padx=3)
        self.video_pause_button = ttk.Button(transport, text="⏸ PAUSE", command=self.video_pause)
        self.video_pause_button.pack(side="left", padx=3)
        self.video_stop_button = ttk.Button(transport, text="■ STOP", command=self.video_stop)
        self.video_stop_button.pack(side="left", padx=3)
        self.video_restart_button = ttk.Button(transport, text="↶ RESTART", command=self.video_restart)
        self.video_restart_button.pack(side="left", padx=3)
        self.video_time_label = ttk.Label(transport, textvariable=self.video_time_var)
        self.video_time_label.pack(side="right", padx=6)

        self.video_seek_scale = ttk.Scale(
            self.video_controls_frame, from_=0.0, to=1.0, variable=self.video_position_var,
            command=self._on_video_slider_moved,
        )
        self.video_seek_scale.grid(row=4, column=0, columnspan=4, sticky="ew", padx=4, pady=(4, 2))
        self.video_seek_scale.bind("<ButtonPress-1>", self._on_video_slider_press)
        self.video_seek_scale.bind("<ButtonRelease-1>", self._on_video_slider_release)

        self._description(
            self.video_controls_frame,
            "PAUSE/PLAY preserve tracker state. Timeline seek starts a fresh passage/tracking session at the selected time "
            "so stale track identities cannot cross a seek. Cached neural-network models are reused. STOP rewinds to 00:00, "
            "so the next START/PLAY begins from the first frame.",
            5, 0, 4,
        )
        self.video_controls_frame.columnconfigure(1, weight=1)
        ttk.Label(
            source_frame,
            textvariable=self.source_status_var,
            wraplength=700,
            justify="left",
            foreground="#555555",
        ).grid(row=2, column=0, columnspan=4, sticky="w", padx=4, pady=(4, 0))

        source_frame.columnconfigure(1, weight=1)
        self.video_controls_frame.columnconfigure(1, weight=1)
        self.video_controls_frame.grid_remove()

        models = ttk.LabelFrame(
            controls,
            text="Model / extraction selection",
            padding=8,
        )
        models.grid(row=0, column=1, sticky="nsew", padx=5, pady=5)

        ttk.Label(models, text="Layer-1 detector").grid(
            row=0, column=0, sticky="w"
        )
        self.l1_var = tk.StringVar()
        self.l1_box = ttk.Combobox(
            models,
            textvariable=self.l1_var,
            state="readonly",
            width=65,
        )
        self.l1_box.grid(row=0, column=1, padx=5, pady=3)

        ttk.Label(models, text="Layer-2 classifier").grid(
            row=1, column=0, sticky="w"
        )
        self.l2_var = tk.StringVar()
        self.l2_box = ttk.Combobox(
            models,
            textvariable=self.l2_var,
            state="readonly",
            width=65,
        )
        self.l2_box.grid(row=1, column=1, padx=5, pady=3)

        ttk.Label(models, text="Extraction config").grid(
            row=2, column=0, sticky="w"
        )
        self.cfg_var = tk.StringVar()
        self.cfg_box = ttk.Combobox(
            models,
            textvariable=self.cfg_var,
            state="readonly",
            width=65,
        )
        self.cfg_box.grid(row=2, column=1, padx=5, pady=3)

        ttk.Button(
            models,
            text="Refresh catalog",
            command=self.refresh_catalog,
        ).grid(row=3, column=1, sticky="w", padx=5, pady=5)

        self.model_description = ttk.Label(
            models,
            text="Select a model to see its role.",
            wraplength=760,
            justify="left",
            foreground="#555555",
        )
        self.model_description.grid(
            row=4,
            column=0,
            columnspan=2,
            sticky="w",
            padx=5,
            pady=(2, 5),
        )

        self.l1_box.bind(
            "<<ComboboxSelected>>",
            self._update_model_description,
        )
        self.l2_box.bind(
            "<<ComboboxSelected>>",
            self._update_model_description,
        )
        self.cfg_box.bind(
            "<<ComboboxSelected>>",
            self._update_model_description,
        )

        controls.columnconfigure(0, weight=1)
        controls.columnconfigure(1, weight=1)

        calibration = ttk.LabelFrame(
            controls,
            text="Camera alignment / golden reference",
            padding=8,
        )
        calibration.grid(
            row=1,
            column=0,
            columnspan=2,
            sticky="ew",
            padx=5,
            pady=5,
        )

        ttk.Label(calibration, text="Reference image").grid(
            row=0, column=0, sticky="w"
        )
        ttk.Entry(
            calibration,
            textvariable=self.calibration_reference_path,
            width=70,
        ).grid(row=0, column=1, columnspan=3, sticky="ew", padx=5)

        ttk.Button(
            calibration,
            text="Browse",
            command=self.browse_calibration_reference,
        ).grid(row=0, column=4, padx=5)

        ttk.Button(
            calibration,
            text="Load reference",
            command=self.load_calibration_reference,
        ).grid(row=0, column=5, padx=5)

        self.capture_golden_button = ttk.Button(
            calibration,
            text="CAPTURE CURRENT AS GOLDEN",
            command=self.capture_golden_reference,
        )
        self.capture_golden_button.grid(row=1, column=0, padx=5, pady=4, sticky="w")

        self.save_alignment_button = ttk.Button(
            calibration,
            text="Save alignment screenshot",
            command=self.save_alignment_screenshot,
        )
        self.save_alignment_button.grid(row=1, column=1, padx=5, pady=4, sticky="w")

        ttk.Checkbutton(
            calibration,
            text="Ghost reference",
            variable=self.calibration_overlay_enabled,
        ).grid(row=1, column=2, padx=5, sticky="w")

        ttk.Checkbutton(
            calibration,
            text="ROI",
            variable=self.calibration_show_roi,
        ).grid(row=1, column=3, padx=5, sticky="w")

        ttk.Checkbutton(
            calibration,
            text="Trigger",
            variable=self.calibration_show_trigger,
        ).grid(row=1, column=4, padx=5, sticky="w")

        ttk.Label(calibration, text="Ghost opacity").grid(
            row=1, column=5, sticky="e"
        )
        self.calibration_opacity_scale = ttk.Scale(
            calibration,
            from_=0,
            to=100,
            variable=self.calibration_opacity,
            command=self._on_calibration_opacity_changed,
        )
        self.calibration_opacity_scale.grid(
            row=1, column=6, sticky="ew", padx=5
        )
        self.calibration_opacity_label = ttk.Label(calibration, text="50%")
        self.calibration_opacity_label.grid(row=1, column=7, sticky="w")

        ttk.Label(
            calibration,
            textvariable=self.calibration_status_var,
            wraplength=1100,
            justify="left",
            foreground="#555555",
        ).grid(
            row=2, column=0, columnspan=8, sticky="w", padx=4, pady=(2, 4)
        )

        self._description(
            calibration,
            "Alignment workflow: select the final extraction config, START in "
            "preview/shadow with Arduino trigger OFF, load the golden empty-belt "
            "image, enable Ghost reference, then physically align the camera until "
            "fixed enclosure/belt features overlap. CAPTURE CURRENT AS GOLDEN saves "
            "the raw camera frame before GUI ghost/ROI/trigger rendering.",
            3, 0, 8,
        )

        calibration.columnconfigure(1, weight=1)
        calibration.columnconfigure(2, weight=0)
        calibration.columnconfigure(3, weight=0)
        calibration.columnconfigure(4, weight=0)
        calibration.columnconfigure(5, weight=0)
        calibration.columnconfigure(6, weight=1)

        infer = ttk.LabelFrame(
            controls,
            text="LIVE inference + Arduino control",
            padding=8,
        )
        infer.grid(
            row=2,
            column=0,
            columnspan=2,
            sticky="ew",
            padx=5,
            pady=5,
        )

        ttk.Label(infer, text="Device").grid(
            row=0, column=0, sticky="w"
        )
        self.device_var = tk.StringVar(value="cuda")
        self.device_box = ttk.Combobox(
            infer,
            textvariable=self.device_var,
            values=device_status()["choices"],
            state="readonly",
            width=14,
        )
        self.device_box.grid(row=0, column=1, padx=5)

        self.amp_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            infer,
            text="CUDA AMP",
            variable=self.amp_var,
        ).grid(row=0, column=2, padx=10)

        ttk.Label(infer, text="Inference mode").grid(
            row=0, column=3, sticky="w"
        )
        self.mode_var = tk.StringVar(value="shadow")
        self.mode_box = ttk.Combobox(
            infer,
            textvariable=self.mode_var,
            values=["preview", "shadow"],
            state="readonly",
            width=12,
        )
        self.mode_box.grid(row=0, column=4, padx=5)

        ttk.Label(infer, text="LIVE decision").grid(
            row=0, column=5, sticky="w"
        )
        self.decision_box = ttk.Combobox(
            infer,
            textvariable=self.live_decision_var,
            values=["argmax", "right", "left"],
            state="readonly",
            width=12,
        )
        self.decision_box.grid(row=0, column=6, padx=5)

        ttk.Label(infer, text="Threshold").grid(
            row=0, column=7, sticky="w"
        )
        self.threshold_entry = ttk.Entry(
            infer,
            textvariable=self.live_threshold_var,
            width=8,
        )
        self.threshold_entry.grid(row=0, column=8, padx=5)

        ttk.Label(infer, text="Reject class").grid(
            row=0, column=9, sticky="w"
        )
        self.reject_box = ttk.Combobox(
            infer,
            textvariable=self.live_reject_var,
            values=["right", "left"],
            state="readonly",
            width=10,
        )
        self.reject_box.grid(row=0, column=10, padx=5)

        self._description(
            infer,
            "LIVE decision/threshold are read for every new accepted "
            "Layer-2 event. RIGHT/LEFT applies the threshold to that target "
            "class. Argmax uses the classifier's current winning class and "
            "does not threshold it.",
            1, 0, 11,
        )

        ttk.Label(
            infer,
            text="Arduino trigger delay (ms)",
        ).grid(row=2, column=0, sticky="w")

        self.delay_entry = ttk.Entry(
            infer,
            textvariable=self.trigger_delay_var,
            width=10,
        )
        self.delay_entry.grid(row=2, column=1, padx=5, sticky="w")

        ttk.Checkbutton(
            infer,
            text="Apply delay to manual trigger",
            variable=self.apply_delay_manual_var,
        ).grid(row=2, column=2, columnspan=2, padx=5, sticky="w")

        self._description(
            infer,
            "The delay is applied before TRIGGER is sent. It is read when "
            "each trigger is scheduled, so changing it affects subsequent "
            "triggers without restarting inference. Manual trigger can "
            "optionally use the same delay.",
            3, 0, 11,
        )

        ttk.Label(infer, text="Serial port").grid(
            row=4, column=0, sticky="w"
        )
        self.port_var = tk.StringVar()
        self.port_box = ttk.Combobox(
            infer,
            textvariable=self.port_var,
            state="readonly",
            width=22,
        )
        self.port_box.grid(row=4, column=1, padx=5)

        ttk.Button(
            infer,
            text="Refresh ports",
            command=self.refresh_ports,
        ).grid(row=4, column=2, padx=5)

        ttk.Label(infer, text="Baud").grid(
            row=4, column=3, sticky="w"
        )
        self.baud_var = tk.StringVar(value="115200")
        ttk.Entry(
            infer,
            textvariable=self.baud_var,
            width=10,
        ).grid(row=4, column=4, padx=5)

        ttk.Button(
            infer,
            text="Connect",
            command=self.connect_serial,
        ).grid(row=4, column=5, padx=5)

        ttk.Button(
            infer,
            text="Disconnect",
            command=self.disconnect_serial,
        ).grid(row=4, column=6, padx=5)

        ttk.Button(
            infer,
            text="APPLY PORT LIVE",
            command=self.apply_port_live,
        ).grid(row=4, column=7, padx=8)

        self.trigger_check = ttk.Checkbutton(
            infer,
            text="AUTO RIGHT → Arduino",
            variable=self.trigger_enabled,
            command=self._on_trigger_toggle,
        )
        self.trigger_check.grid(
            row=4, column=8, padx=10, sticky="w"
        )

        self.manual_trigger_button = ttk.Button(
            infer,
            text="MANUAL TRIGGER",
            command=self.manual_trigger,
        )
        self.manual_trigger_button.grid(row=4, column=9, padx=8)

        self.start_button = ttk.Button(infer, text="START", command=self.start)
        self.start_button.grid(row=4, column=10, padx=8)

        self.stop_button = ttk.Button(infer, text="STOP", command=self.stop)
        self.stop_button.grid(row=5, column=10, padx=8, pady=4)

        self.manual_trigger_label = ttk.Label(
            infer,
            text="Manual trigger: ready",
        )
        self.manual_trigger_label.grid(
            row=5,
            column=0,
            columnspan=8,
            sticky="w",
            pady=(8, 0),
        )

        self.live_control_label = ttk.Label(
            infer,
            text="LIVE controls: ready",
            foreground="#555555",
        )
        self.live_control_label.grid(
            row=6,
            column=0,
            columnspan=11,
            sticky="w",
            pady=(4, 0),
        )

        self._description(
            infer,
            "APPLY PORT LIVE reconnects only the independent serial "
            "connection. In Recorded Video mode, STOP before LOAD VIDEO or changing models/config. "
            "PLAY/PAUSE work live; timeline seek restarts tracking with cached models. Do not switch "
            "the serial port during an active physical trigger.",
            7, 0, 11,
        )

        view = ttk.LabelFrame(
            content,
            text="Live inspection",
            padding=8,
        )
        view.pack(fill="x", pady=8)

        self.image_label = ttk.Label(
            view,
            text="WAITING FOR CAMERA",
            anchor="center",
        )
        self.image_label.pack(fill="x", expand=True)

        status_frame = ttk.Frame(content)
        status_frame.pack(fill="x")

        self.decision_label = ttk.Label(
            status_frame,
            text="WAITING",
            font=("Segoe UI", 28, "bold"),
        )
        self.decision_label.pack(side="left", padx=15)

        self.status_label = ttk.Label(
            status_frame,
            text="Idle",
        )
        self.status_label.pack(side="left", padx=15)

        self.counter_label = ttk.Label(
            status_frame,
            text=(
                "GUI decisions 0 | LEFT/PASS 0 | "
                "RIGHT/REJECT 0 | Arduino 0 | Manual 0"
            ),
        )
        self.counter_label.pack(side="left", padx=15)

        self.serial_label = ttk.Label(
            status_frame,
            text="Serial disconnected",
        )
        self.serial_label.pack(side="right", padx=15)

        metrics = ttk.LabelFrame(
            content,
            text="Live metrics",
            padding=8,
        )
        metrics.pack(fill="x", pady=5)

        self.metrics_label = ttk.Label(
            metrics,
            text=(
                "Capture FPS — | Processed FPS — | YOLO — ms | "
                "Classifier — ms | Accepted latency — ms | Dropped —"
            ),
        )
        self.metrics_label.pack(anchor="w")

        latest = ttk.LabelFrame(
            content,
            text="Latest result",
            padding=8,
        )
        latest.pack(fill="x", pady=5)

        self.latest_label = ttk.Label(
            latest,
            text="No accepted passage yet.",
            justify="left",
        )
        self.latest_label.pack(anchor="w")

        events_frame = ttk.LabelFrame(
            content,
            text="Recent results",
            padding=8,
        )
        events_frame.pack(fill="x", pady=5)

        columns = (
            "time",
            "event",
            "backend",
            "live",
            "confidence",
            "threshold",
            "result",
            "arduino",
        )

        self.event_tree = ttk.Treeview(
            events_frame,
            columns=columns,
            show="headings",
            height=10,
        )

        headings = {
            "time": "Time",
            "event": "Event ID",
            "backend": "Backend",
            "live": "LIVE decision",
            "confidence": "Confidence",
            "threshold": "Threshold",
            "result": "Result",
            "arduino": "Arduino",
        }

        widths = {
            "time": 165,
            "event": 180,
            "backend": 90,
            "live": 100,
            "confidence": 90,
            "threshold": 90,
            "result": 110,
            "arduino": 130,
        }

        for col in columns:
            self.event_tree.heading(
                col,
                text=headings[col],
            )
            self.event_tree.column(
                col,
                width=widths[col],
                anchor="center",
            )

        self.event_tree.pack(fill="x", expand=True)

        event_scroll = ttk.Scrollbar(
            events_frame,
            orient="vertical",
            command=self.event_tree.yview,
        )
        event_scroll.pack(side="right", fill="y")
        self.event_tree.configure(
            yscrollcommand=event_scroll.set
        )

        log_frame = ttk.LabelFrame(
            content,
            text="Run log · GUI + backend",
            padding=8,
        )
        log_frame.pack(
            fill="both",
            expand=True,
            pady=5,
        )

        log_toolbar = ttk.Frame(log_frame)
        log_toolbar.pack(fill="x", pady=(0, 5))

        ttk.Button(
            log_toolbar,
            text="Clear log",
            command=self.clear_log,
        ).pack(side="left", padx=3)

        ttk.Button(
            log_toolbar,
            text="Log current state",
            command=self.log_current_state,
        ).pack(side="left", padx=3)

        ttk.Label(
            log_toolbar,
            text="Shows GUI actions plus Python backend logging.",
        ).pack(side="left", padx=15)

        self.log_text = tk.Text(
            log_frame,
            height=16,
            wrap="none",
            state="disabled",
            font=("Consolas", 9),
        )
        self.log_text.pack(
            side="left",
            fill="both",
            expand=True,
        )

        log_scroll = ttk.Scrollbar(
            log_frame,
            orient="vertical",
            command=self.log_text.yview,
        )
        log_scroll.pack(side="right", fill="y")
        self.log_text.configure(
            yscrollcommand=log_scroll.set
        )

        self.catalog_label = ttk.Label(
            content,
            text="",
        )
        self.catalog_label.pack(
            anchor="w",
            pady=5,
        )

    def browse_video_source(self):
        current_text = self.video_path_var.get().strip()
        current = Path(current_text) if current_text else WORKDIR
        initial_dir = current.parent if current.is_file() else (current if current.is_dir() else WORKDIR)
        chosen = filedialog.askopenfilename(
            title="Select recorded glove video", initialdir=str(initial_dir),
            filetypes=[("Supported videos", "*.mkv *.avi *.mp4 *.mov *.m4v *.webm *.mpg *.mpeg"), ("All files", "*.*")],
        )
        if chosen:
            self.video_path_var.set(chosen)
            self.source_status_var.set(f"Path selected: {Path(chosen).name} · click LOAD VIDEO after stopping inference.")

    def _is_video_mode(self):
        return self.source_mode_var.get().strip() == "Recorded Video"

    def _on_source_mode_changed(self, _event=None):
        video = self._is_video_mode()
        if video:
            self.camera_controls_frame.grid_remove()
            self.video_controls_frame.grid()
            self.trigger_enabled.set(False)
            self.trigger_check.configure(state="disabled")
            self.manual_trigger_button.configure(state="disabled")
            self.capture_golden_button.configure(state="disabled")
            self.save_alignment_button.configure(state="disabled")
            self.mode_var.set("shadow")
            self.source_status_var.set("Recorded-video mode · Layer-1 + passage/extraction + Layer-2 · Arduino triggering DISABLED.")
            self._log("INFO", "Source mode changed to recorded video; hardware trigger locked out.")
        else:
            self.video_controls_frame.grid_remove()
            self.camera_controls_frame.grid()
            self.trigger_check.configure(state="normal")
            self.manual_trigger_button.configure(state="normal")
            self.capture_golden_button.configure(state="normal")
            self.save_alignment_button.configure(state="normal")
            self.source_status_var.set("Live camera source selected.")
            self._log("INFO", "Source mode changed to live camera.")

    def _requested_video_speed(self):
        return {"0.25x": 0.25, "0.5x": 0.5, "1.0x": 1.0, "2.0x": 2.0}.get(self.video_speed_var.get().strip(), 1.0)

    def load_video_source(self):
        if self.session.running or self._session_starting:
            messagebox.showwarning("Load video", "STOP the current detection session before loading a different video.")
            return
        raw = self.video_path_var.get().strip().strip('"')
        if not raw:
            messagebox.showwarning("Load video", "Choose or type a recorded-video path first.")
            return
        path = Path(raw).expanduser()
        if not path.is_file():
            messagebox.showerror("Load video", f"Video file does not exist:\n{path}")
            return
        if path.suffix.lower() not in VIDEO_EXTENSIONS:
            messagebox.showerror("Load video", "Unsupported video extension. Accepted: " + ", ".join(sorted(VIDEO_EXTENSIONS)))
            return
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release()
            messagebox.showerror("Load video", f"OpenCV could not open:\n{path}")
            return
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(round(float(cap.get(cv2.CAP_PROP_FRAME_COUNT))))
        cap.release()
        if not np.isfinite(fps) or fps <= 0:
            messagebox.showerror("Load video", "The selected file does not report a valid FPS.")
            return
        duration = frame_count / fps if frame_count > 0 else 0.0
        self.video_loaded_path = path.resolve()
        self.video_path_var.set(str(self.video_loaded_path))
        self.video_fps = fps
        self.video_frame_count = frame_count
        self.video_duration_s = duration
        self.video_position_var.set(0.0)
        self.video_seek_scale.configure(to=max(duration, 0.001))
        self.video_time_var.set(f"00:00 / {format_media_time(duration)}")
        self.video_playback_state_var.set(f"Loaded · {frame_count} frames · {fps:.2f} FPS · {format_media_time(duration)}")
        self.source_status_var.set(f"Loaded recorded video: {self.video_loaded_path.name} · hardware trigger DISABLED")
        self._log("INFO", f"Video loaded: {self.video_loaded_path} | frames={frame_count} | fps={fps:.3f} | duration={duration:.3f}s")
        self._preview_video_position(0.0)

    def _preview_video_position(self, position_s):
        path = self.video_loaded_path
        if path is None or self.session.running:
            return
        position_s = max(0.0, min(float(position_s), self.video_duration_s or float(position_s)))
        def worker():
            cap = cv2.VideoCapture(str(path))
            if not cap.isOpened():
                cap.release(); return
            cap.set(cv2.CAP_PROP_POS_MSEC, position_s * 1000.0)
            ok, frame = cap.read(); cap.release()
            if not ok or frame is None:
                return
            h, w = frame.shape[:2]
            scale = min(1180 / max(w, 1), 680 / max(h, 1), 1.0)
            if scale < 1.0:
                frame = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            self.root.after(0, lambda img=image: self._show_static_video_image(img))
        threading.Thread(target=worker, name="grip-video-preview", daemon=True).start()

    def _show_static_video_image(self, image):
        if self.session.running:
            return
        self.photo = ImageTk.PhotoImage(image)
        self.image_label.configure(image=self.photo, text="")

    def _on_video_slider_press(self, _event=None):
        self.video_slider_dragging = True

    def _on_video_slider_moved(self, value=None):
        try:
            position = float(self.video_position_var.get() if value is None else value)
        except (TypeError, ValueError):
            position = 0.0
        self.video_time_var.set(f"{format_media_time(position)} / {format_media_time(self.video_duration_s)}")

    def _on_video_slider_release(self, _event=None):
        self.video_slider_dragging = False
        if self.video_loaded_path is None:
            return
        target = max(0.0, min(float(self.video_position_var.get()), self.video_duration_s))
        if self.session.running and getattr(self.session, "source_type", None) == "video":
            self._restart_video_at(target, resume=not self.video_paused)
        else:
            self._preview_video_position(target)
            self.video_playback_state_var.set(f"Ready to start from {format_media_time(target)}")

    def _on_video_speed_changed(self, _event=None):
        speed = self._requested_video_speed()
        if self.session.running and getattr(self.session, "source_type", None) == "video":
            try:
                self.session.playback(speed=speed)
                self.video_playback_state_var.set(f"{'Paused' if self.video_paused else 'Playing'} · {speed:g}x")
                self._log("INFO", f"Recorded-video speed changed live to {speed:g}x.")
            except Exception as exc:
                self._log("WARNING", f"Could not change video speed: {exc}")

    def video_play(self):
        if not self._is_video_mode():
            return
        if self.video_loaded_path is None:
            self.load_video_source()
            if self.video_loaded_path is None:
                return
        if self.session.running and getattr(self.session, "source_type", None) == "video":
            try:
                self.session.playback(pause=False, speed=self._requested_video_speed())
                self.video_paused = False
                self.video_playback_state_var.set(f"Playing · {self._requested_video_speed():g}x")
            except Exception as exc:
                messagebox.showerror("Video playback", str(exc))
            return
        target = float(self.video_position_var.get())
        if self.video_duration_s > 0 and target >= self.video_duration_s - max(0.05, 1.0 / max(self.video_fps, 1.0)):
            target = 0.0
            self.video_position_var.set(0.0)
        self.start(video_start_s=target)

    def video_pause(self):
        if not (self.session.running and getattr(self.session, "source_type", None) == "video"):
            return
        try:
            self.session.playback(pause=True)
            self.video_paused = True
            self.video_playback_state_var.set("Paused")
            self._log("INFO", "Recorded-video playback paused; passage state is preserved.")
        except Exception as exc:
            messagebox.showerror("Pause", str(exc))

    def video_stop(self):
        self.stop()

    def video_restart(self):
        if self.video_loaded_path is None:
            self.load_video_source()
            if self.video_loaded_path is None:
                return
        self._restart_video_at(0.0, resume=True)

    def _restart_video_at(self, target_s, *, resume=True):
        target_s = max(0.0, min(float(target_s), self.video_duration_s))
        self._video_restart_generation += 1
        generation = self._video_restart_generation
        self._session_start_generation += 1
        try:
            self.session.stop()
        except Exception:
            pass
        self.active_video_capture = None
        self._session_starting = False
        self.video_position_var.set(target_s)
        self.video_time_var.set(f"{format_media_time(target_s)} / {format_media_time(self.video_duration_s)}")
        self.video_playback_state_var.set(f"Seeking to {format_media_time(target_s)} …")
        def wait_until_stopped(attempt=0):
            if generation != self._video_restart_generation:
                return
            thread = getattr(self.session, "_thread", None)
            alive = bool(thread is not None and thread.is_alive())
            if self.session.running or alive:
                if attempt < 80:
                    self.root.after(50, lambda: wait_until_stopped(attempt + 1))
                else:
                    self.video_playback_state_var.set("Could not restart: previous session is still stopping")
                return
            self.start(video_start_s=target_s, start_paused=not resume)
        self.root.after(30, wait_until_stopped)

    def _update_video_progress(self):
        if not self._is_video_mode():
            return
        capture = self.active_video_capture
        if capture is None:
            return
        try:
            progress = capture.progress()
        except Exception:
            return
        position = float(progress.get("position_s", 0.0))
        duration = float(progress.get("duration_s", self.video_duration_s))
        if duration > 0 and abs(duration - self.video_duration_s) > 0.01:
            self.video_duration_s = duration
            self.video_seek_scale.configure(to=max(duration, 0.001))
        if not self.video_slider_dragging:
            self.video_position_var.set(position)
            self.video_time_var.set(f"{format_media_time(position)} / {format_media_time(self.video_duration_s)}")
        self.video_paused = bool(progress.get("paused", False))
        if self.session.running:
            state = "Paused" if self.video_paused else "Playing"
            self.video_playback_state_var.set(f"{state} · {float(progress.get('speed', 1.0)):g}x · frame {int(progress.get('frame_index', 0))}")

    def _apply_video_speed_when_ready(self, speed, attempt=0):
        if not self.running:
            return
        try:
            if getattr(self.session, "source_type", None) == "video":
                self.session.playback(speed=float(speed))
                self._log("INFO", f"Recorded-video playback speed set to {speed}x.")
                return
        except Exception as exc:
            if attempt >= 20:
                self._log("WARNING", f"Could not apply video playback speed: {exc}")
                return
        if attempt < 20:
            self.root.after(150, lambda: self._apply_video_speed_when_ready(speed, attempt + 1))

    def _update_model_description(self, _event=None):
        lines = []

        l1 = self.l1_map.get(self.l1_var.get())
        if l1 is not None:
            blob = str(l1).lower()
            if "layer1_black_oct8_2026" in blob or "yolo26s_seg_black_oct8_v1" in blob:
                purpose = "BLACK-glove Layer-1 segmentation detector; Oct06/Oct08 production candidate."
            elif "yolo11n_seg_glove_seed" in l1.name.lower():
                purpose = "GREEN-glove historical Layer-1 segmentation detector."
            else:
                purpose = "Layer-1 glove detector / segmentation checkpoint."
            lines.append(f"Layer 1: {purpose}\nCheckpoint: {l1}")

        l2 = self.l2_map.get(self.l2_var.get())
        if l2 is not None:
            blob = str(l2).lower()
            name = l2.name.lower()
            if l2.resolve() == LATEST_DINOV3_CHECKPOINT.resolve():
                purpose = ("NEW OCT-8 balanced 8K LEFT/8K RIGHT V1 DINOv3 ConvNeXt-Tiny. "
                           "Validation may be affected by Oct-6/Oct-8 session bias; "
                           "evaluate on held-out Oct-8 mixed/right video.")
            elif "chirality_mobilenet_v3_small_aug27_v1" in name:
                purpose = "BLACK-glove LEFT/RIGHT classifier; MobileNetV3-Small Aug27 v1."
            elif "final_5000_explicit_v1" in blob:
                purpose = "Combined 5k explicit LEFT/RIGHT classifier candidate; compare on the same black mixed video."
            elif "dinov2_vit_small_standard_seed42" in name:
                purpose = "GREEN-glove DINOv2 ViT-Small LEFT/RIGHT classifier; seed42."
            elif "dinov3_convnext_tiny_standard_seed42" in name:
                purpose = "GREEN-glove DINOv3 ConvNeXt-Tiny LEFT/RIGHT classifier; seed42."
            else:
                purpose = "Layer-2 LEFT/RIGHT chirality classifier."
            lines.append(f"Layer 2: {purpose}\nCheckpoint: {l2}")

        cfg = self.config_map.get(self.cfg_var.get())
        if cfg is not None:
            validity = ("SHA-256 VERIFIED against Oct-6 RIGHT freeze"
                        if is_verified_frozen_factory_config(cfg)
                        else "NOT verified against Oct-6 RIGHT freeze")
            lines.append(f"Extraction config: {cfg.name}\nPath: {cfg}\n{validity}")

        self.model_description.config(
            text="\n\n".join(lines) if lines else "Select models/config to see their purpose and exact path."
        )

    def _on_calibration_opacity_changed(self, _value=None):
        try:
            value = int(round(float(self.calibration_opacity.get())))
        except Exception:
            value = 50
        self.calibration_opacity_label.config(text=f"{value}%")

    def _autoload_calibration_reference(self):
        path = Path(self.calibration_reference_path.get())
        if path.is_file():
            self._load_calibration_reference_path(path, silent=True)

    def browse_calibration_reference(self):
        initial = Path(self.calibration_reference_path.get())
        initial_dir = initial.parent if initial.parent.exists() else WORKDIR
        chosen = filedialog.askopenfilename(
            title="Select golden camera reference",
            initialdir=str(initial_dir),
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.webp"),
                ("All files", "*.*"),
            ],
        )
        if chosen:
            self.calibration_reference_path.set(chosen)
            self.load_calibration_reference()

    def load_calibration_reference(self):
        try:
            self._load_calibration_reference_path(
                Path(self.calibration_reference_path.get()),
                silent=False,
            )
        except Exception as exc:
            messagebox.showerror("Camera alignment", str(exc))

    def _load_calibration_reference_path(self, path: Path, silent=False):
        path = Path(path)
        if not path.is_file():
            if silent:
                return False
            raise FileNotFoundError(f"Reference image not found: {path}")

        with Image.open(path) as opened:
            reference = opened.convert("RGB").copy()

        self.calibration_reference = reference
        self.calibration_reference_path.set(str(path))
        self.calibration_overlay_enabled.set(True)
        self.calibration_status_var.set(
            f"Loaded golden reference: {path.name} · {reference.width}x{reference.height}. "
            "Ghost overlay is GUI-only and does not alter inference."
        )
        return True

    def _snapshot_raw_camera_image(self):
        lock = getattr(self.session, "_lock", None)
        if lock is None:
            return None

        with lock:
            frame = getattr(self.session, "_preview_source", None)
            if frame is None:
                return None
            frame = frame.copy()

        if getattr(frame, 'ndim', 0) == 2:
            rgb = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)

    def capture_golden_reference(self):
        if self._is_video_mode():
            messagebox.showwarning(
                "Camera alignment",
                "Golden calibration capture is available only in Live Camera mode.",
            )
            return
        if not self.session.running:
            messagebox.showwarning(
                "Camera alignment",
                "Start Factory Live in preview/shadow mode first. Keep Arduino trigger OFF.",
            )
            return

        raw = self._snapshot_raw_camera_image()
        if raw is None:
            messagebox.showwarning(
                "Camera alignment",
                "No raw camera frame is available yet. Wait for the live preview and try again.",
            )
            return

        path = Path(self.calibration_reference_path.get() or DEFAULT_GOLDEN_REFERENCE)
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            path = path / "golden_empty_belt.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)

        ok = messagebox.askyesno(
            "Capture golden reference",
            "Save the CURRENT RAW camera frame as the golden alignment reference?\n\n"
            "Before continuing, confirm:\n"
            "• no glove is visible\n"
            "• camera/enclosure are in the final physical position\n"
            "• normal production lighting is ON\n"
            "• zoom/focus are final\n\n"
            f"Destination:\n{path}",
        )
        if not ok:
            return

        if path.suffix.lower() in {".jpg", ".jpeg"}:
            raw.save(path, quality=95, subsampling=0)
        else:
            raw.save(path)

        self._load_calibration_reference_path(path, silent=False)
        self.calibration_status_var.set(
            f"GOLDEN CAPTURED: {path.name} · {raw.width}x{raw.height}. "
            "Keep this image with the matching extraction config."
        )
        messagebox.showinfo(
            "Camera alignment",
            f"Golden reference saved:\n{path}",
        )

    def _selected_config_geometry(self):
        label = self.cfg_var.get()
        path = self.config_map.get(label)
        if path is None:
            return None, None
        try:
            raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
            detector = raw.get("detector", {})
            roi = detector.get("roi")
            trigger = detector.get("trigger_zone")
            if not (isinstance(roi, (list, tuple)) and len(roi) == 4):
                roi = None
            if not (isinstance(trigger, (list, tuple)) and len(trigger) == 4):
                trigger = None
            return roi, trigger
        except Exception:
            return None, None

    @staticmethod
    def _draw_normalized_box(draw, box, size, color, label, width=4):
        if box is None:
            return
        w, h = size
        x1, y1, x2, y2 = box
        rect = (
            round(float(x1) * w),
            round(float(y1) * h),
            round(float(x2) * w),
            round(float(y2) * h),
        )
        draw.rectangle(rect, outline=color, width=width)
        tx = max(2, rect[0] + 6)
        ty = max(2, rect[1] + 5)
        draw.text((tx, ty), label, fill=color)

    def _compose_alignment_image(self, base: Image.Image, full_resolution=False):
        image = base.convert("RGB").copy()

        if self.calibration_overlay_enabled.get() and self.calibration_reference is not None:
            reference = self.calibration_reference
            if reference.size != image.size:
                reference = reference.resize(image.size, Image.Resampling.LANCZOS)
            alpha = max(0.0, min(1.0, float(self.calibration_opacity.get()) / 100.0))
            image = Image.blend(image, reference, alpha)

        roi, trigger = self._selected_config_geometry()
        draw = ImageDraw.Draw(image)
        line_width = 6 if full_resolution else 3

        if self.calibration_show_roi.get():
            self._draw_normalized_box(
                draw, roi, image.size, (0, 190, 255), "ROI", width=line_width
            )
        if self.calibration_show_trigger.get():
            self._draw_normalized_box(
                draw, trigger, image.size, (255, 235, 0), "TRIGGER", width=line_width
            )

        return image

    def save_alignment_screenshot(self):
        if not self.session.running:
            messagebox.showwarning(
                "Camera alignment",
                "Start the camera session before saving an alignment screenshot.",
            )
            return

        raw = self._snapshot_raw_camera_image()
        if raw is None:
            messagebox.showwarning(
                "Camera alignment",
                "No raw camera frame is available yet.",
            )
            return

        image = self._compose_alignment_image(raw, full_resolution=True)
        default_path = DEFAULT_ALIGNMENT_SCREENSHOT
        default_path.parent.mkdir(parents=True, exist_ok=True)

        chosen = filedialog.asksaveasfilename(
            title="Save camera alignment screenshot",
            initialdir=str(default_path.parent),
            initialfile=default_path.name,
            defaultextension=".jpg",
            filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png")],
        )
        if not chosen:
            return

        path = Path(chosen)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix.lower() in {".jpg", ".jpeg"}:
            image.save(path, quality=95, subsampling=0)
        else:
            image.save(path)

        self.calibration_status_var.set(
            f"Alignment screenshot saved: {path.name}"
        )

    def refresh_catalog(self):
        def worker():
            try:
                configs = collect_configs()
                l1 = collect_files(L1_ROOTS, [".pt"])
                l2 = collect_files(L2_ROOTS, [".pt"])

                # Put the independently hash-verified production YAML first.
                frozen = [p for p in configs if is_verified_frozen_factory_config(p)]
                configs = frozen + [p for p in configs if p not in frozen]
                l1 = ordered(l1, PREFERRED_L1)
                l2 = ordered(l2, PREFERRED_L2)

                payload = (configs, l1, l2)
                self.root.after(
                    0,
                    lambda: self._apply_catalog(*payload),
                )
            except Exception as exc:
                self._queue_gui_log(
                    "ERROR",
                    f"Catalog scan failed: {exc}",
                )

        threading.Thread(
            target=worker,
            name="grip-catalog-scan",
            daemon=True,
        ).start()

    def _apply_catalog(self, configs, l1, l2):
        self.config_map = {
            friendly_config_label(p): p for p in configs
        }
        self.l1_map = {
            friendly_model_label(p, "l1"): p for p in l1
        }
        self.l2_map = {
            friendly_model_label(p, "l2"): p for p in l2
        }

        self.cfg_box["values"] = list(self.config_map)
        self.l1_box["values"] = list(self.l1_map)
        self.l2_box["values"] = list(self.l2_map)

        # Fail closed instead of silently defaulting to an Oct-6-named YAML
        # that does NOT match the original extraction freeze checksum.
        if self.cfg_var.get() not in self.config_map:
            verified = next((p for p in configs if is_verified_frozen_factory_config(p)), None)
            self.cfg_var.set(friendly_config_label(verified) if verified else "")
            if verified is None:
                self._log("WARNING", "Verified frozen Oct-6 configuration missing; select a config explicitly. Do NOT assume the similarly named working YAML matches.")

        if self.l1_var.get() not in self.l1_map:
            self.l1_var.set(friendly_model_label(l1[0], "l1") if l1 else "")

        # If this checkpoint is missing, force an explicit choice instead of
        # quietly running an older model with misleading results.
        if self.l2_var.get() not in self.l2_map:
            selected = next((p for p in l2 if p.resolve() == LATEST_DINOV3_CHECKPOINT.resolve()), None)
            self.l2_var.set(friendly_model_label(selected, "l2") if selected else "")
            if selected is None:
                self._log("WARNING", f"New DINOv3 8K8K checkpoint not found: {LATEST_DINOV3_CHECKPOINT}. Select the classifier explicitly.")

        self._update_model_description()

        self.catalog_label.config(
            text=(
                f"Catalog: {len(l1)} Layer-1 .pt · "
                f"{len(l2)} Layer-2 .pt · "
                f"{len(configs)} configs"
            )
        )

        self._log(
            "INFO",
            f"Catalog loaded: {len(l1)} Layer-1 models, "
            f"{len(l2)} Layer-2 models, {len(configs)} configs.",
        )

    def refresh_cameras(self):
        selected_backend = self.camera_backend_var.get()
        def worker():
            try:
                cameras = scan_cameras_with_backend(selected_backend)
                self.root.after(
                    0,
                    lambda: self._set_cameras(cameras),
                )
            except Exception as exc:
                self._queue_gui_log(
                    "ERROR",
                    f"Camera scan failed: {exc}",
                )

        threading.Thread(
            target=worker,
            name="grip-camera-scan",
            daemon=True,
        ).start()

    def _set_cameras(self, cameras):
        self.camera_map = {
            item["label"]: str(item["index"])
            for item in cameras
        }
        self.camera_box["values"] = list(self.camera_map)

        if cameras:
            chosen = next(
                (
                    item
                    for item in cameras
                    if item.get("backend") == self.camera_backend_var.get()
                    and item.get("hd_available")
                ),
                cameras[0],
            )
            self.camera_var.set(chosen["label"])

        self._log(
            "INFO",
            f"{self.camera_backend_var.get()} camera scan: {len(cameras)} camera(s).",
        )
        if not cameras:
            self.camera_var.set("")
            self.source_status_var.set(
                f"No camera produced frames on {self.camera_backend_var.get()}. "
                "Close other camera apps or choose another backend, then Scan cameras."
            )

    def refresh_ports(self):
        def worker():
            try:
                ports = self.session.serial_ports()
                self.root.after(
                    0,
                    lambda: self._set_ports(ports),
                )
            except Exception as exc:
                self._queue_gui_log(
                    "ERROR",
                    f"Serial port scan failed: {exc}",
                )

        threading.Thread(
            target=worker,
            name="grip-port-scan",
            daemon=True,
        ).start()

    def _set_ports(self, ports):
        self.port_box["values"] = [
            p["label"] for p in ports
        ]
        self.port_map = {
            p["label"]: p["device"]
            for p in ports
        }

        if ports:
            self.port_var.set(ports[0]["label"])

        self._log(
            "INFO",
            f"Serial port scan complete: {len(ports)} port(s).",
        )

    def connect_serial(self):
        try:
            port = self.port_map.get(
                self.port_var.get(),
                self.port_var.get(),
            )
            if not port:
                raise ValueError("Select a serial port first.")

            baud = int(self.baud_var.get())
            self.session.connect_serial(port, baud)

            self.serial_label.config(
                text=f"Serial connecting: {port}"
            )
            self._log(
                "INFO",
                f"Serial connect requested: {port} @ {baud}.",
            )
        except Exception as exc:
            self._log(
                "ERROR",
                f"Serial connection failed: {exc}",
            )
            messagebox.showerror(
                "Serial connection",
                str(exc),
            )

    def disconnect_serial(self):
        try:
            self.session.disconnect_serial()
            self.serial_label.config(
                text="Serial disconnected"
            )
            self.manual_trigger_label.config(
                text="Manual trigger: serial disconnected"
            )
            self._log("INFO", "Serial disconnected.")
        except Exception as exc:
            self._log(
                "ERROR",
                f"Serial disconnect failed: {exc}",
            )
            messagebox.showerror(
                "Serial",
                str(exc),
            )

    def apply_port_live(self):
        if self.serial_switching:
            self._log(
                "WARNING",
                "A live serial switch is already in progress.",
            )
            return

        port = self.port_map.get(
            self.port_var.get(),
            self.port_var.get(),
        )
        if not port:
            messagebox.showwarning(
                "Serial",
                "Select a serial port first.",
            )
            return

        try:
            baud = int(self.baud_var.get())
        except ValueError:
            messagebox.showerror(
                "Serial",
                "Baud rate must be an integer.",
            )
            return

        def worker():
            self.serial_switching = True
            self._queue_gui_log(
                "INFO",
                f"Live serial switch requested: {port} @ {baud}.",
            )

            try:
                try:
                    self.session.disconnect_serial()
                except Exception as exc:
                    self._queue_gui_log(
                        "WARNING",
                        f"Previous serial disconnect: {exc}",
                    )

                self.session.connect_serial(port, baud)

                self._queue_gui_log(
                    "INFO",
                    f"Live serial switch complete: {port} @ {baud}. "
                    "Inference was not stopped.",
                )
            except Exception as exc:
                self._queue_gui_log(
                    "ERROR",
                    f"Live serial switch failed: {exc}",
                )
            finally:
                self.serial_switching = False

        threading.Thread(
            target=worker,
            name="grip-live-serial-switch",
            daemon=True,
        ).start()

    def _validate_live_controls(self):
        try:
            threshold = float(self.live_threshold_var.get())
        except ValueError:
            return None

        if not 0.0 <= threshold <= 1.0:
            return None

        decision = self.live_decision_var.get().strip().lower()
        reject_class = self.live_reject_var.get().strip().lower()

        if decision not in {"argmax", "right", "left"}:
            return None

        if reject_class not in {"right", "left"}:
            return None

        try:
            delay_ms = int(float(self.trigger_delay_var.get()))
        except ValueError:
            return None

        if not 0 <= delay_ms <= 60000:
            return None

        return threshold, decision, reject_class, delay_ms

    def _live_decide(self, event):
        prediction = str(
            event.get("prediction", "") or ""
        ).lower()

        try:
            confidence = float(event.get("confidence"))
        except (TypeError, ValueError):
            confidence = None

        controls = self._validate_live_controls()
        if controls is None:
            threshold = 0.50
            decision = "argmax"
            reject_class = "right"
        else:
            threshold, decision, reject_class, _ = controls

        if prediction not in {"left", "right"} or confidence is None:
            return {
                "decision": prediction or "unknown",
                "confidence": confidence,
                "threshold": threshold,
                "policy": decision,
                "reject_class": reject_class,
                "trigger": False,
            }

        confidence = max(0.0, min(1.0, confidence))

        if prediction == "right":
            p_right = confidence
        else:
            p_right = 1.0 - confidence

        if decision == "right":
            target_probability = p_right
        elif decision == "left":
            target_probability = 1.0 - p_right
        else:
            target_probability = confidence

        if decision == "argmax":
            final_prediction = prediction
            passes_threshold = True
        else:
            passes_threshold = target_probability >= threshold
            final_prediction = (
                decision
                if passes_threshold
                else ("left" if decision == "right" else "right")
            )

        trigger = (
            final_prediction == reject_class
            and passes_threshold
            and str(event.get("status", "")).lower() == "accepted"
        )

        return {
            "decision": final_prediction,
            "confidence": confidence,
            "threshold": threshold,
            "policy": decision,
            "reject_class": reject_class,
            "trigger": trigger,
            "p_right": p_right,
            "target_probability": target_probability,
        }

    def poll_live_controls(self):
        if not self.running:
            return

        current = (
            self.live_decision_var.get(),
            self.live_reject_var.get(),
            self.live_threshold_var.get(),
            self.trigger_delay_var.get(),
        )

        if current != self.last_live_config:
            self.last_live_config = current
            controls = self._validate_live_controls()

            if controls is None:
                self.live_control_label.config(
                    text=(
                        "LIVE controls: INVALID — "
                        "threshold 0..1; delay 0..60000 ms"
                    ),
                    foreground="#aa0000",
                )
            else:
                threshold, decision, reject_class, delay_ms = controls
                self.live_control_label.config(
                    text=(
                        "LIVE ACTIVE · "
                        f"decision={decision} · "
                        f"threshold={threshold:.3f} · "
                        f"reject={reject_class} · "
                        f"delay={delay_ms} ms"
                    ),
                    foreground="#006400",
                )
                self._log(
                    "INFO",
                    "Live controls changed: "
                    f"decision={decision}, threshold={threshold:.3f}, "
                    f"reject={reject_class}, delay={delay_ms} ms",
                )

        self.root.after(250, self.poll_live_controls)

    def _on_trigger_toggle(self):
        if self._is_video_mode():
            self.trigger_enabled.set(False)
            self._log("WARNING", "AUTO trigger blocked: recorded-video mode is hardware-safe.")
            return
        state = (
            "ENABLED"
            if self.trigger_enabled.get()
            else "DISABLED"
        )
        self._log(
            "INFO",
            f"Automatic Arduino trigger {state}.",
        )

        if self.trigger_enabled.get():
            try:
                serial = self.session._serial_snapshot()
                if not serial.get("connected"):
                    self._log(
                        "WARNING",
                        "AUTO trigger enabled while Arduino is disconnected; "
                        "no command will be sent.",
                    )
            except Exception as exc:
                self._log(
                    "WARNING",
                    f"Could not inspect serial state: {exc}",
                )

    def _send_trigger_now(self, event_id=None, reason="automatic"):
        if self._is_video_mode() or getattr(self.session, "source_type", None) == "video":
            self._log("WARNING", f"{reason.upper()} trigger blocked: recorded-video mode cannot actuate hardware.")
            return False
        if self.serial_switching:
            self._log(
                "WARNING",
                "Trigger blocked while serial port is switching.",
            )
            return False

        try:
            serial = self.session._serial_snapshot()
            if not serial.get("connected"):
                self._log(
                    "WARNING",
                    "Trigger requested but Arduino is disconnected.",
                )
                return False

            self.session._serial_actor().submit("TRIGGER\n")

            if reason == "manual":
                self.manual_trigger_count += 1
            else:
                self.trigger_count += 1

            if event_id:
                self.triggered_events.add(event_id)

            self._log(
                "INFO",
                f"{reason.upper()} TRIGGER sent to Arduino"
                + (f" | event={event_id}" if event_id else ""),
            )

            self.manual_trigger_label.config(
                text=(
                    f"{reason.title()} trigger: TRIGGER sent"
                    + (f" · event {event_id}" if event_id else "")
                )
            )
            return True

        except Exception as exc:
            self._log(
                "ERROR",
                f"Arduino trigger error: {exc}",
            )
            self.manual_trigger_label.config(
                text=f"Trigger error: {exc}"
            )
            return False

    def _schedule_trigger(self, event_id, reason="automatic"):
        if (
            event_id in self.triggered_events
            or event_id in self.pending_trigger_events
        ):
            return

        controls = self._validate_live_controls()
        if controls is None:
            self._log(
                "WARNING",
                "Invalid live trigger settings; trigger suppressed.",
            )
            return

        _, _, _, delay_ms = controls
        self.pending_trigger_events.add(event_id)

        def send():
            self.pending_trigger_events.discard(event_id)
            self._send_trigger_now(
                event_id=event_id,
                reason=reason,
            )

        if delay_ms > 0:
            self._log(
                "INFO",
                f"{reason}: TRIGGER scheduled for event {event_id} "
                f"after {delay_ms} ms.",
            )
            self.root.after(delay_ms, send)
        else:
            send()

    def manual_trigger(self):
        if self._is_video_mode() or getattr(self.session, "source_type", None) == "video":
            messagebox.showwarning(
                "Manual actuator trigger",
                "Hardware triggering is disabled during recorded-video playback.",
            )
            return
        try:
            serial = self.session._serial_snapshot()
            if not serial.get("connected"):
                raise ValueError(
                    "Connect the Arduino serial port first."
                )

            controls = self._validate_live_controls()
            if controls is None:
                raise ValueError(
                    "Invalid Arduino delay. Enter 0..60000 ms."
                )

            _, _, _, delay_ms = controls

            if (
                self.apply_delay_manual_var.get()
                and delay_ms > 0
            ):
                self._log(
                    "INFO",
                    f"Manual TRIGGER scheduled after {delay_ms} ms.",
                )
                self.root.after(
                    delay_ms,
                    lambda: self._send_trigger_now(
                        reason="manual"
                    ),
                )
            else:
                self._send_trigger_now(
                    reason="manual"
                )

        except Exception as exc:
            self.manual_trigger_label.config(
                text=f"Manual trigger error: {exc}"
            )
            self._log(
                "ERROR",
                f"Manual actuator trigger failed: {exc}",
            )
            messagebox.showerror(
                "Manual actuator trigger",
                str(exc),
            )

    def _reset_run_results(self):
        self.triggered_events.clear()
        self.pending_trigger_events.clear()
        self.seen_event_ids.clear()
        self.trigger_count = 0
        self.manual_trigger_count = 0
        self.gui_accepted = 0
        self.gui_left_pass = 0
        self.gui_right_reject = 0
        self.gui_uncertain = 0
        self.last_rendered_event_count = -1
        self.last_rendered_event_id = None
        self.latest_label.config(text="No accepted passage yet.")
        for item in self.event_tree.get_children():
            self.event_tree.delete(item)

    def _video_cache_key(self, runtime_cfg, l1, l2):
        digest = hashlib.sha1(Path(runtime_cfg).read_bytes()).hexdigest()
        return (digest, str(Path(l1).resolve()).lower(), str(Path(l2).resolve()).lower(), self.device_var.get(), bool(self.amp_var.get()))

    def _start_video_with_cached_models(self, *, options, runtime_cfg, l1, l2, capture, start_paused):
        from glove_chirality.config import ExtractionConfig
        from glove_chirality.detection import build_detector
        from glove_chirality.inference import TorchClassifier
        key = self._video_cache_key(runtime_cfg, l1, l2)
        with self._video_model_cache_lock:
            cached = self._video_model_cache.get(key)
        self._session_start_generation += 1
        generation = self._session_start_generation
        self._session_starting = True

        def launch(detector, classifier, loaded_from_cache):
            if generation != self._session_start_generation:
                self._session_starting = False
                return
            try:
                self.active_video_capture = capture
                self.session.start(options, detector=detector, classifier=classifier, capture=capture)
                self._session_starting = False
                self.video_paused = bool(start_paused)
                self.video_playback_state_var.set("Starting paused …" if start_paused else f"Playing · {self._requested_video_speed():g}x")
                if start_paused:
                    self.root.after(120, lambda: self._pause_video_when_ready(0))
                self._log("INFO", "Video session started with " + ("cached models." if loaded_from_cache else "newly loaded models (now cached)."))
            except Exception as exc:
                self._session_starting = False
                self.active_video_capture = None
                self._log("ERROR", f"Could not start video session: {exc}")
                messagebox.showerror("Start recorded video", str(exc))

        if cached is not None:
            detector, classifier = cached
            launch(detector, classifier, True)
            return

        self.video_playback_state_var.set("Loading Layer-1 / Layer-2 models once …")
        self.status_label.config(text="Loading video models in background …")
        device = self.device_var.get()
        amp = bool(self.amp_var.get())
        def worker():
            try:
                config_obj = ExtractionConfig.from_yaml(runtime_cfg)
                detector = build_detector(config_obj.detector)
                classifier = TorchClassifier(str(l2), device=device, amp=amp, decision_class="argmax", decision_threshold=0.0)
                with self._video_model_cache_lock:
                    self._video_model_cache[key] = (detector, classifier)
                self.root.after(0, lambda: launch(detector, classifier, False))
            except Exception as exc:
                msg = str(exc)
                def failed():
                    self._session_starting = False
                    self.active_video_capture = None
                    self._log("ERROR", f"Video model loading failed: {msg}")
                    messagebox.showerror("Load models", msg)
                self.root.after(0, failed)
        threading.Thread(target=worker, name="grip-video-model-loader", daemon=True).start()

    def _pause_video_when_ready(self, attempt):
        if not self.session.running:
            if attempt < 30:
                self.root.after(75, lambda: self._pause_video_when_ready(attempt + 1))
            return
        try:
            if getattr(self.session, "source_type", None) == "video":
                self.session.playback(pause=True)
                self.video_paused = True
                self.video_playback_state_var.set("Paused")
        except Exception:
            if attempt < 30:
                self.root.after(75, lambda: self._pause_video_when_ready(attempt + 1))

    def start(self, video_start_s=None, start_paused=False):
        if self.session.running or self._session_starting:
            messagebox.showwarning("Factory Live", "A session is already running or starting.")
            return
        try:
            source_type = "video" if self._is_video_mode() else "camera"
            if source_type == "camera":
                camera_label = self.camera_var.get()
                source = self.camera_map.get(camera_label, "")
                if not source:
                    raise ValueError("Scan and select a camera first.")
                inference_mode = self.mode_var.get()
                start_s = 0.0
            else:
                typed = self.video_path_var.get().strip().strip('"')
                typed_path = Path(typed).expanduser() if typed else None
                if self.video_loaded_path is None or (typed_path is not None and str(self.video_loaded_path).lower() != str(typed_path).lower()):
                    self.load_video_source()
                if self.video_loaded_path is None:
                    return
                source = str(self.video_loaded_path)
                inference_mode = "shadow"
                self.trigger_enabled.set(False)
                start_s = 0.0 if video_start_s is None else float(video_start_s)

            if self.l1_var.get() not in self.l1_map:
                raise ValueError("Select a Layer-1 model.")
            if self.l2_var.get() not in self.l2_map:
                raise ValueError("Select a Layer-2 model.")
            if self.cfg_var.get() not in self.config_map:
                raise ValueError("Select an extraction config.")
            controls = self._validate_live_controls()
            if controls is None:
                raise ValueError("Invalid LIVE controls. Threshold must be 0..1 and delay must be 0..60000 ms.")
            l1 = self.l1_map[self.l1_var.get()]
            l2 = self.l2_map[self.l2_var.get()]
            cfg = self.config_map[self.cfg_var.get()]
            runtime_cfg = make_runtime_config(cfg, l1)

            if source_type == "camera" and self.trigger_enabled.get():
                serial = self.session._serial_snapshot()
                if not serial.get("connected"):
                    raise ValueError("Connect the Arduino serial port before enabling AUTO RIGHT → Arduino.")
                if not messagebox.askyesno("Enable Arduino trigger", "Automatic reject events will send:\n\nTRIGGER\\n\n\nto the Arduino.\n\nThe Arduino owns the complete actuator sequence.\n\nContinue?"):
                    return

            options = {
                "source": source, "source_type": source_type, "checkpoint": str(l2), "config": str(runtime_cfg),
                "device": self.device_var.get(), "amp": self.amp_var.get(), "mode": inference_mode, "reject_class": "right",
                "decision_class": "argmax", "decision_threshold": 0.0, "belt_direction": "bottom_to_top",
                "trigger_line_enabled": True, "trigger_line_fraction": 0.5, "delay_ms": 0, "confirm_armed": False,
                "camera_preset": self.camera_preset.get(), "camera_fps": self.camera_fps.get(),
                "camera_backend": self.camera_backend_var.get(),
                "camera_width": int(self.camera_width_var.get()),
                "camera_height": int(self.camera_height_var.get()),
                "camera_fourcc": "" if self.camera_fourcc_var.get() == "Auto" else self.camera_fourcc_var.get(),
            }
            self._reset_run_results()
            threshold, decision, reject_class, delay_ms = controls

            if source_type == "video":
                start_s = max(0.0, min(start_s, self.video_duration_s))
                self.video_position_var.set(start_s)
                capture = SeekableVideoCapture(source, start_s=start_s, speed=self._requested_video_speed())
                self.active_video_capture = capture
                self.video_time_var.set(f"{format_media_time(start_s)} / {format_media_time(self.video_duration_s)}")
                self._start_video_with_cached_models(options=options, runtime_cfg=runtime_cfg, l1=l1, l2=l2, capture=capture, start_paused=start_paused)
            else:
                self.active_video_capture = None
                self.session.start(options)

            source_name = Path(source).name if source_type == "video" else f"Camera {source}"
            hardware_text = "HARDWARE DISABLED" if source_type == "video" else "hardware available"
            self.status_label.config(text=f"Starting · {source_name} · L1={l1.name} · L2={l2.name} · LIVE {decision}@{threshold:.2f} · reject={reject_class} · {hardware_text}")
            self._log("INFO", f"Factory Live start requested | source_type={source_type} | source={source} | start_s={start_s:.3f} | L1={l1.name} | L2={l2.name} | config={cfg.name}")
            if source_type == "video":
                self._log("INFO", "Recorded-video safety lock active: RIGHT is evaluation-only (WOULD REJECT).")
        except Exception as exc:
            self._session_starting = False
            self.active_video_capture = None
            self._log("ERROR", f"Start Factory Live failed: {exc}")
            messagebox.showerror("Start Factory Live", str(exc))

    def stop(self):
        self._session_start_generation += 1
        self._session_starting = False
        try:
            self.session.stop()
            self._log("INFO", "Factory Live stopped.")
        except Exception as exc:
            self._log("ERROR", f"Factory Live stop failed: {exc}")
            messagebox.showerror("Stop", str(exc))
        finally:
            self.active_video_capture = None
            if self._is_video_mode():
                self.video_paused = False
                self.video_position_var.set(0.0)
                self.video_time_var.set(f"00:00 / {format_media_time(self.video_duration_s)}")
                self.video_playback_state_var.set("Stopped · rewound to 00:00")
                if self.video_loaded_path is not None:
                    self._preview_video_position(0.0)

    def process_new_events(self, status):
        events = status.get("events", [])
        if not events:
            return

        for event in events:
            event_id = event.get("event_id")
            if not event_id:
                continue

            if event_id in self.seen_event_ids:
                continue

            self.seen_event_ids.add(event_id)

            status_name = str(
                event.get("status", "")
            ).lower()
            backend_prediction = str(
                event.get("prediction", "") or ""
            ).lower()

            if status_name != "accepted":
                self._log(
                    "INFO",
                    f"Event {event_id}: backend status={status_name}, "
                    f"prediction={backend_prediction or '—'}",
                )
                continue

            live = self._live_decide(event)
            final_prediction = live["decision"]

            if final_prediction not in {"left", "right"}:
                self.gui_uncertain += 1
                self._log(
                    "WARNING",
                    f"Event {event_id}: unable to make a LEFT/RIGHT live decision.",
                )
                continue

            self.gui_accepted += 1

            if final_prediction == "right":
                self.gui_right_reject += 1
            else:
                self.gui_left_pass += 1

            trigger_scheduled = False

            if (
                not self._is_video_mode()
                and getattr(self.session, "source_type", None) != "video"
                and self.trigger_enabled.get()
                and final_prediction == self.live_reject_var.get().lower()
            ):
                trigger_scheduled = True
                self._schedule_trigger(
                    event_id,
                    reason="automatic",
                )

            confidence_text = (
                f"{live['confidence']:.3f}"
                if live.get("confidence") is not None
                else "—"
            )

            self._log(
                "INFO",
                f"Event {event_id}: backend={backend_prediction} "
                f"conf={confidence_text} → LIVE={final_prediction} | "
                f"policy={live['policy']} | "
                f"threshold={live['threshold']:.3f} | "
                f"trigger={'scheduled' if trigger_scheduled else ('WOULD REJECT' if self._is_video_mode() and final_prediction == self.live_reject_var.get().lower() else 'no')}",
            )

        if len(self.seen_event_ids) > 3000:
            self.seen_event_ids = set(
                list(self.seen_event_ids)[-1500:]
            )

    def start_preview_worker(self):
        if (
            self.preview_thread
            and self.preview_thread.is_alive()
        ):
            return

        self.preview_stop.clear()
        self.preview_thread = threading.Thread(
            target=self._preview_worker,
            name="grip-gui-preview",
            daemon=True,
        )
        self.preview_thread.start()

    def _preview_worker(self):
        """Lower-latency preview: avoid backend JPEG encode followed by GUI JPEG decode."""
        while not self.preview_stop.is_set():
            try:
                if self.session.running:
                    lock = getattr(self.session, "_lock", None)
                    frame = None; detections = (); rejected = (); config = None; show = False
                    if lock is not None:
                        with lock:
                            self.session._preview_wanted_until = time.monotonic() + 1.0
                            source = getattr(self.session, "_preview_source", None)
                            if source is not None:
                                frame = source.copy()
                            detections = tuple(getattr(self.session, "_preview_detections", ()) or ())
                            rejected = tuple(getattr(self.session, "_preview_rejected", ()) or ())
                            config = getattr(self.session, "_config", None)
                            show = bool(getattr(self.session, "_show_rejected", False))
                    if frame is not None and config is not None:
                        annotated_bgr = _display_preview(frame, config, detections, rejected, show)
                        annotated = Image.fromarray(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB))
                        h, w = frame.shape[:2]
                        scale = min(1180 / max(w, 1), 680 / max(h, 1), 1.0)
                        raw_small = frame
                        if scale < 1.0:
                            raw_small = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
                        raw_preview = Image.fromarray(cv2.cvtColor(raw_small, cv2.COLOR_BGR2RGB))
                        annotated.thumbnail((1180, 680), Image.Resampling.BILINEAR)
                        with self.preview_lock:
                            self.preview_image = annotated.copy()
                            self.preview_raw_image = raw_preview.copy()
                            self.preview_error = None
                else:
                    self.preview_stop.wait(0.05)
            except Exception as exc:
                with self.preview_lock:
                    self.preview_error = str(exc)
            self.preview_stop.wait(self.preview_period_s)

    def poll_preview(self):
        if not self.running:
            return
        try:
            with self.preview_lock:
                annotated = self.preview_image
                raw = self.preview_raw_image
                self.preview_image = None
                self.preview_raw_image = None
                error = self.preview_error
            if annotated is not None:
                if self.calibration_overlay_enabled.get() and raw is not None and not self._is_video_mode():
                    image = self._compose_alignment_image(raw)
                else:
                    image = annotated
                self.photo = ImageTk.PhotoImage(image)
                self.image_label.configure(image=self.photo, text="")
            if error and not self.session.running:
                self.image_label.configure(text=f"Preview error: {error}", image="")
        except Exception as exc:
            self.status_label.config(text=f"Preview GUI error: {exc}")
        self.root.after(60, self.poll_preview)

    def poll_status(self):
        if not self.running:
            return

        try:
            status = self.session.snapshot(
                reveal_paths=True
            )

            self.process_new_events(status)
            self._update_video_progress()

            # Confirm the ACTUAL backend, not simply the one the GUI requested.
            if not self._is_video_mode():
                actual = (status.get("camera_actual") or {}).get("backend")
                requested = self.camera_backend_var.get()
                if actual:
                    report = (actual, requested)
                    if report != self._camera_backend_last_report:
                        self._camera_backend_last_report = report
                        if actual != requested:
                            message = (
                                f"WARNING: requested {requested}, but camera opened on {actual}."
                                " OpenCV fell back; check the device/API or select DirectShow."
                            )
                            self.source_status_var.set(message)
                            self._log("WARNING", message)
                        else:
                            self.source_status_var.set(
                                f"Camera backend verified: {actual} | "
                                f"{(status.get('camera_actual') or {}).get('width', '?')}x"
                                f"{(status.get('camera_actual') or {}).get('height', '?')}"
                            )
                            self._log("INFO", f"Camera opened using {actual}.")

            backend_status = str(
                status.get("status", "idle")
            )
            fault = status.get("fault")

            if fault != self.last_backend_fault:
                if fault:
                    self._log(
                        "ERROR",
                        f"FactoryLive backend FAULT: {fault}",
                    )
                self.last_backend_fault = fault

            if backend_status != self.last_backend_status:
                self._log(
                    "INFO",
                    f"FactoryLive backend status: {backend_status}",
                )
                self.last_backend_status = backend_status

            self.status_label.config(
                text=(
                    backend_status
                    + (f" · FAULT: {fault}" if fault else "")
                )
            )

            decision = self.session.decision()
            self.decision_label.config(
                text=decision.get("phase", "WAITING")
            )

            self.counter_label.config(
                text=(
                    f"GUI decisions {self.gui_accepted} | "
                    f"LEFT/PASS {self.gui_left_pass} | "
                    f"RIGHT/REJECT {self.gui_right_reject} | "
                    f"Uncertain {self.gui_uncertain} | "
                    f"Arduino {self.trigger_count} | "
                    f"Manual {self.manual_trigger_count}"
                )
            )

            serial = status.get("serial", {})
            if serial.get("connected"):
                self.serial_label.config(
                    text=(
                        f"Serial {serial.get('port')} connected · "
                        f"ACK {serial.get('last_ack') or '—'} · "
                        f"last {serial.get('last_command') or '—'}"
                    )
                )
            else:
                self.serial_label.config(
                    text="Serial disconnected"
                )

            metrics = status.get("metrics", {})
            self.metrics_label.config(
                text=(
                    f"Capture FPS {metrics.get('capture_fps', '—')} | "
                    f"Processed FPS {metrics.get('processed_fps', '—')} | "
                    f"YOLO {metrics.get('yolo_ms', '—')} ms | "
                    f"Classifier {metrics.get('classifier_ms', '—')} ms | "
                    f"Accepted latency "
                    f"{metrics.get('accepted_latency_ms', '—')} ms | "
                    f"Dropped {metrics.get('dropped_frames', '—')}"
                )
            )

            latest = status.get("latest")
            if latest:
                self.render_latest(latest)

            events = status.get("events", [])
            event_count = len(events)
            latest_event_id = (
                events[-1].get("event_id")
                if events
                else None
            )

            if (
                event_count != self.last_rendered_event_count
                or latest_event_id != self.last_rendered_event_id
            ):
                self.render_events(events)
                self.last_rendered_event_count = event_count
                self.last_rendered_event_id = latest_event_id

        except Exception as exc:
            self.status_label.config(
                text=f"GUI status error: {exc}"
            )
            self._log(
                "ERROR",
                f"GUI status polling error: {exc}",
            )

        self.root.after(
            180,
            self.poll_status,
        )

    def render_latest(self, latest):
        prediction = latest.get("prediction")
        confidence = latest.get("confidence")
        result = latest.get("result")

        try:
            confidence_text = f"{float(confidence):.3f}"
        except (TypeError, ValueError):
            confidence_text = "—"

        live = self._live_decide(latest)

        self.latest_label.config(
            text=(
                f"Event: {latest.get('event_id', '—')}\n"
                f"Backend prediction: {prediction or '—'}\n"
                f"Backend status: {latest.get('status', '—')}\n"
                f"Confidence: {confidence_text}\n"
                f"LIVE decision: {live.get('decision', '—')}\n"
                f"LIVE policy: {live.get('policy', '—')} @ "
                f"{live.get('threshold', 0.0):.3f}\n"
                f"Result: {result or '—'}\n"
                f"Trigger line crossing: "
                f"{latest.get('trigger_crossing_wall_time_iso', '—')}"
            )
        )

    def render_events(self, events):
        if not events:
            return

        for item in self.event_tree.get_children():
            self.event_tree.delete(item)

        for event in list(events)[-20:][::-1]:
            backend_prediction = (
                event.get("prediction") or "—"
            )

            try:
                confidence_text = (
                    f"{float(event.get('confidence')):.3f}"
                )
            except (TypeError, ValueError):
                confidence_text = "—"

            live = self._live_decide(event)
            event_id = event.get("event_id") or "—"

            if self._is_video_mode() or getattr(self.session, "source_type", None) == "video":
                if live.get("decision") == self.live_reject_var.get().lower():
                    arduino_text = "WOULD REJECT"
                else:
                    arduino_text = "DISABLED"
            elif event_id in self.triggered_events:
                arduino_text = "TRIGGER sent"
            elif event_id in self.pending_trigger_events:
                arduino_text = "TRIGGER delayed"
            elif (
                self.trigger_enabled.get()
                and live.get("decision")
                == self.live_reject_var.get().lower()
            ):
                arduino_text = "eligible"
            else:
                arduino_text = "—"

            self.event_tree.insert(
                "",
                "end",
                values=(
                    event.get("wall_time_iso", "—"),
                    event_id,
                    backend_prediction,
                    live.get("decision", "—"),
                    confidence_text,
                    f"{live.get('threshold', 0.0):.3f}",
                    event.get("result", "—") or "—",
                    arduino_text,
                ),
            )

    def close(self):
        self.running = False
        self.preview_stop.set()

        try:
            self.session.stop()
        except Exception:
            pass

        try:
            self.session.disconnect_serial()
        except Exception:
            pass

        try:
            self.root_logger.removeHandler(self.log_handler)
            self.root_logger.setLevel(self.old_root_log_level)
        except Exception:
            pass

        try:
            self.root.unbind_all("<MouseWheel>")
        except Exception:
            pass

        self.root.destroy()


if __name__ == "__main__":
    app_root = tk.Tk()
    FactoryLiveApp(app_root)
    app_root.mainloop()
