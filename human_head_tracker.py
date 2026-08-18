"""Human head tracking with Google Cloud Vision API and MediaPipe Face Landmarker.

# pip install opencv-python mediapipe pyserial numpy
"""

from __future__ import annotations

import importlib.util
import atexit
import os
import shutil
import sys
import time
import base64
import json
import urllib.request
import urllib.error
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple
from subprocess import run as subprocess_run
from urllib.request import urlretrieve

import cv2
import numpy as np
import serial
from serial.tools import list_ports

def find_python312_executable():
    """Locate a Python 3.12 interpreter on this Windows machine."""
    candidate_paths = (
        Path.home() / "AppData" / "Local" / "Programs" / "Python" / "Python312" / "python.exe",
        Path(r"C:\Program Files\Python312\python.exe"),
        Path(r"C:\Program Files (x86)\Python312\python.exe"),
    )

    for candidate in candidate_paths:
        if candidate.is_file():
            return candidate

    py_launcher = shutil.which("py")
    if py_launcher:
        try:
            result = subprocess_run(
                [py_launcher, "-3.12", "-c", "import sys; print(sys.executable)"],
                capture_output=True,
                text=True,
                check=True,
            )
            candidate = Path(result.stdout.strip())
            if candidate.is_file():
                return candidate
        except Exception:
            pass

    return None


def should_bootstrap_supported_interpreter():
    """Only relaunch when this file is executed directly as a script."""
    try:
        return Path(sys.argv[0]).resolve() == Path(__file__).resolve()
    except Exception:
        return False


def bootstrap_supported_interpreter():
    """Relaunch under Python 3.12 if this process started on 3.13."""
    # Check if we can import mediapipe (and check for numpy conflict)
    try:
        if importlib.util.find_spec("mediapipe") is not None:
            import mediapipe
            return
    except BaseException:
        # If there's an import error (e.g. numpy 2.x conflict), ignore and proceed
        pass

    if sys.version_info >= (3, 13):
        python312 = find_python312_executable()
        if python312 is not None:
            current_executable = Path(sys.executable).resolve()
            target_executable = python312.resolve()
            if target_executable != current_executable:
                print(
                    f"MediaPipe is not available in {current_executable}; "
                    f"relaunching with {target_executable}",
                    flush=True,
                )
                os.execv(str(target_executable), [str(target_executable), *sys.argv])


if should_bootstrap_supported_interpreter():
    bootstrap_supported_interpreter()


def load_env_file():
    """Load environment variables from a local .env file."""
    env_path = Path(__file__).resolve().with_name(".env")
    if env_path.is_file():
        try:
            with open(env_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    if "=" in line:
                        k, v = line.split("=", 1)
                        os.environ[k.strip()] = v.strip()
        except Exception as e:
            print(f"Warning: failed to load .env file: {e}", flush=True)


# Load environmental configurations
load_env_file()

# =========================
# USER CONFIGURATION BLOCK
# =========================
SERIAL_PORT = "auto"  # or "COM3" / "/dev/ttyUSB0"
BAUD_RATE = 115200
CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

HOME_PAN = 90  # servo neutral pan angle
HOME_TILT = 90  # servo neutral tilt angle

# Google Cloud Vision configuration
GOOGLE_CLOUD_VISION_API_KEY = os.environ.get("GOOGLE_CLOUD_VISION_API_KEY", "dda8857bc53e32f6f4f8114ec1acea14400a0aeb")
DETECTION_BACKEND = "local"  # "cloud" or "local" (mediapipe head pose)
CLOUD_DETECTION_INTERVAL_SEC = 1.5  # Time between drift correction updates (seconds)
CLOUD_SEARCH_INTERVAL_SEC = 0.5  # Throttling when searching for face (seconds)

# Proportional Tracking Parameters
KP_X = 0.08  # Configurable proportional gain for X-axis (pan)
KP_Y = 0.08  # Configurable proportional gain for Y-axis (tilt)
DEAD_ZONE_X = 20  # Dead zone in pixels for X axis
DEAD_ZONE_Y = 20  # Dead zone in pixels for Y axis
MAX_STEP_PER_FRAME = 8.0  # Max servo angle change per frame for smooth movement
LOST_FACE_TIMEOUT_SEC = 2.0  # Hold position for this long after losing face
RETURN_TO_HOME_AFTER_LOST = False  # Hold last position when no head is detected
RETURN_HOME_SPEED = 3.0  # Smooth return home speed

# Camera-to-Servo Geometry Offset
R_MM = 30.0  # 3 cm vertical offset from tilt pivot to camera
FACE_WIDTH_MM = 140.0  # Typical physical face width in mm
FOCAL_LENGTH_PX = 1280.0  # Camera focal length in pixels (approx. frame width)

PAN_DIRECTION = -1  # 1 = standard direction, -1 = inverted
TILT_DIRECTION = -1  # 1 = standard direction, -1 = inverted
SWAP_SERVO_AXES = True  # True = Swap X (Pan) and Y (Tilt) servo outputs

PAN_SENSITIVITY = 1.8  # Sensitivity multiplier
TILT_SENSITIVITY = 1.8  # Sensitivity multiplier

ANGLE_THRESHOLD = 1  # degrees: min change before sending update
KEEPALIVE_SEC = 0.01  # Fast update rate
EMA_ALPHA = 0.20  # Smooth response factor
MODEL_PATH = "auto"  # or absolute path to a .task model bundle

PAN_CENTER = 90
TILT_CENTER = 90
PAN_MIN = 10
PAN_MAX = 170
TILT_MIN = 10
TILT_MAX = 170
SERVO_MIN = 0
SERVO_MAX = 180
YAW_RANGE = 45  # degrees: max expected yaw left/right
PITCH_RANGE = 30  # degrees: max expected pitch up/down


# =========================
# INTERNAL TUNING
# =========================
STARTUP_WAIT_SEC = 2.0
SERIAL_READ_TIMEOUT = 0.05
SERIAL_WRITE_TIMEOUT = 0.5
WINDOW_NAME = "Human Head Tracker"
FACE_LOST_RESET_SEC = 0.75
POSE_AXIS_LENGTH = 50.0
FACE_LANDMARK_IDS = (1, 152, 263, 33, 287, 57)
FACE_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
PORT_PREFERRED_TOKENS = (
    "arduino",
    "nano",
    "ch340",
    "cp210",
    "silicon labs",
    "silabs",
    "ftdi",
    "usb serial",
    "usb-sserial",
    "serial",
)

MODEL_POINTS = np.array(
    [
        [0.0, 0.0, 0.0],  # Nose tip
        [0.0, -63.6, -12.5],  # Chin
        [-43.3, 32.7, -26.0],  # Left eye corner
        [43.3, 32.7, -26.0],  # Right eye corner
        [-28.9, -28.9, -24.1],  # Left mouth corner
        [28.9, -28.9, -24.1],  # Right mouth corner
    ],
    dtype=np.float64,
)

POSE_AXIS_POINTS = np.array(
    [
        [0.0, 0.0, 0.0],
        [POSE_AXIS_LENGTH, 0.0, 0.0],
        [0.0, POSE_AXIS_LENGTH, 0.0],
        [0.0, 0.0, POSE_AXIS_LENGTH],
    ],
    dtype=np.float64,
)


@dataclass
class HeadPose:
    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    rvec: np.ndarray
    tvec: np.ndarray
    image_points: np.ndarray


@dataclass
class TrackingState:
    yaw_ema: Optional[float] = None
    pitch_ema: Optional[float] = None
    last_face_seen_time: Optional[float] = None
    last_sent_pan: int = HOME_PAN
    last_sent_tilt: int = HOME_TILT
    last_sent_time: float = 0.0


def clamp_servo(angle, minimum=SERVO_MIN, maximum=SERVO_MAX):
    return int(np.clip(int(round(angle)), minimum, maximum))


def ema_update(previous, sample, alpha=EMA_ALPHA):
    if previous is None:
        return float(sample)
    return (alpha * sample) + ((1 - alpha) * previous)


def open_camera(index=0):
    """Try a few Windows-friendly camera backends before falling back."""
    backends = []
    if hasattr(cv2, "CAP_DSHOW"):
        backends.append(("DirectShow", cv2.CAP_DSHOW))
    if hasattr(cv2, "CAP_MSMF"):
        backends.append(("Media Foundation", cv2.CAP_MSMF))
    backends.append(("Default", None))

    for backend_name, backend in backends:
        cap = cv2.VideoCapture(index) if backend is None else cv2.VideoCapture(index, backend)
        if cap.isOpened():
            print(f"Opened camera with {backend_name} backend", flush=True)
            if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap
        cap.release()

    return None


def detect_serial_port(exclude_port=None):
    """Guess the most likely Arduino/Nano serial port."""
    ports = list(list_ports.comports())
    if not ports:
        return None

    exclude_port = (exclude_port or "").lower()
    ranked_ports = []
    for index, port in enumerate(ports):
        description = (port.description or "").lower()
        device = (port.device or "").lower()
        manufacturer = (getattr(port, "manufacturer", "") or "").lower()
        product = (getattr(port, "product", "") or "").lower()

        if "bluetooth" in description:
            continue
        if exclude_port and device == exclude_port:
            continue

        text = " ".join(part for part in (device, description, manufacturer, product) if part)
        score = sum(1 for token in PORT_PREFERRED_TOKENS if token in text)
        ranked_ports.append((score, -index, port.device))

    if not ranked_ports:
        return None

    ranked_ports.sort(reverse=True)
    return ranked_ports[0][2]


def resolve_model_path(model_path=MODEL_PATH):
    """Resolve or download the Face Landmarker model bundle."""
    if model_path and str(model_path).lower() != "auto":
        candidate = Path(model_path).expanduser()
        if not candidate.is_file():
            raise FileNotFoundError(f"Face Landmarker model not found: {candidate}")
        return candidate

    cache_dir = Path(__file__).resolve().with_name("models")
    cache_dir.mkdir(exist_ok=True)
    target_path = cache_dir / "face_landmarker.task"
    if not target_path.is_file() or target_path.stat().st_size == 0:
        print(f"Downloading MediaPipe Face Landmarker model to {target_path}...", flush=True)
        try:
            urlretrieve(FACE_LANDMARKER_MODEL_URL, target_path)
        except Exception as exc:
            target_path.unlink(missing_ok=True)
            raise RuntimeError(f"Failed to download Face Landmarker model: {exc}") from exc
    return target_path

YUNET_MODEL_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"

def resolve_yunet_model():
    """Ensure YuNet ONNX model exists locally and return path."""
    cache_dir = Path(__file__).resolve().with_name("models")
    cache_dir.mkdir(exist_ok=True)
    model_path = cache_dir / "face_detection_yunet_2023mar.onnx"
    if not model_path.is_file() or model_path.stat().st_size == 0:
        print(f"Downloading YuNet DNN face detection model to {model_path}...", flush=True)
        try:
            urlretrieve(YUNET_MODEL_URL, model_path)
        except Exception as exc:
            model_path.unlink(missing_ok=True)
            print(f"Warning: Failed to download YuNet model ({exc}).", flush=True)
            return None
    return model_path


def create_face_landmarker(model_path):
    """Create the MediaPipe Face Landmarker task in video mode."""
    try:
        import mediapipe as mp
    except ImportError as exc:
        raise SystemExit(
            "MediaPipe is not installed or has numpy compatibility issues.\n"
            "Please downgrade numpy to 1.x (e.g. `pip install \"numpy<2\"`) or use the 'cloud' backend."
        ) from exc
    base_options = mp.tasks.BaseOptions(model_asset_path=str(model_path))
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=4,
        min_face_detection_confidence=0.6,
        min_face_presence_confidence=0.6,
        min_tracking_confidence=0.6,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )
    return mp.tasks.vision.FaceLandmarker.create_from_options(options)


def open_serial_port(port, baud_rate, startup_wait=0.0, startup_command=None):
    ser = serial.Serial(
        port,
        baud_rate,
        timeout=SERIAL_READ_TIMEOUT,
        write_timeout=SERIAL_WRITE_TIMEOUT,
    )
    try:
        ser.dtr = False
        ser.rts = False
    except Exception:
        pass

    if startup_wait > 0:
        time.sleep(startup_wait)

    ser.reset_input_buffer()
    if startup_command is not None:
        ser.write(startup_command.encode("ascii"))
        ser.flush()

    return ser


def safe_close_serial(ser):
    if ser is None or not getattr(ser, "is_open", False):
        return

    try:
        ser.close()
    except Exception as exc:
        print(f"Warning: failed to close serial port cleanly: {exc}", flush=True)


def safe_release_capture(cap):
    if cap is None or not getattr(cap, "isOpened", lambda: False)():
        return

    try:
        cap.release()
    except Exception as exc:
        print(f"Warning: failed to release camera cleanly: {exc}", flush=True)


def build_camera_matrix(frame_w, frame_h):
    focal_length = float(frame_w)
    return np.array(
        [
            [focal_length, 0.0, frame_w / 2.0],
            [0.0, focal_length, frame_h / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def image_points_from_landmarks(face_landmarks, frame_w, frame_h):
    lm = face_landmarks
    nose_tip, chin, left_eye, right_eye, left_mouth, right_mouth = FACE_LANDMARK_IDS
    return np.array(
        [
            [lm[nose_tip].x * frame_w, lm[nose_tip].y * frame_h],
            [lm[chin].x * frame_w, lm[chin].y * frame_h],
            [lm[left_eye].x * frame_w, lm[left_eye].y * frame_h],
            [lm[right_eye].x * frame_w, lm[right_eye].y * frame_h],
            [lm[left_mouth].x * frame_w, lm[left_mouth].y * frame_h],
            [lm[right_mouth].x * frame_w, lm[right_mouth].y * frame_h],
        ],
        dtype=np.float64,
    )


def estimate_head_pose(face_landmarks, frame_w, frame_h):
    image_points = image_points_from_landmarks(face_landmarks, frame_w, frame_h)
    cam_matrix = build_camera_matrix(frame_w, frame_h)
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    success, rvec, tvec = cv2.solvePnP(
        MODEL_POINTS,
        image_points,
        cam_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        return None

    rmat, _ = cv2.Rodrigues(rvec)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
    pitch_deg = float(angles[0])
    yaw_deg = float(angles[1])
    roll_deg = float(angles[2])

    return HeadPose(
        yaw_deg=yaw_deg,
        pitch_deg=pitch_deg,
        roll_deg=roll_deg,
        rvec=rvec,
        tvec=tvec,
        image_points=image_points,
    )


def pose_to_servo(
    yaw_deg,
    pitch_deg,
    home_pan,
    home_tilt,
    yaw_range,
    pitch_range,
    pan_direction,
    tilt_direction,
    pan_sensitivity,
    tilt_sensitivity,
    servo_min=SERVO_MIN,
    servo_max=SERVO_MAX,
):
    """Map pose angles to servo angles."""
    yaw_deg = float(np.clip(yaw_deg, -yaw_range, yaw_range))
    pitch_deg = float(np.clip(pitch_deg, -pitch_range, pitch_range))

    pan = home_pan + (yaw_deg * pan_direction * pan_sensitivity)
    tilt = home_tilt + (pitch_deg * tilt_direction * tilt_sensitivity)

    return (
        clamp_servo(pan, servo_min, servo_max),
        clamp_servo(tilt, servo_min, servo_max),
    )


def send_servo_packet(ser, pan, tilt, buzzer=0):
    if globals().get("SWAP_SERVO_AXES", False):
        pan, tilt = tilt, pan
    packet = f"X{pan},Y{tilt},B{buzzer}\n".encode("ascii")
    ser.write(packet)
    ser.flush()
    if getattr(ser, "in_waiting", 0) > 0:
        try:
            ack = ser.readline().decode('ascii', errors='ignore').strip()
            if ack:
                print(f"[RECV] {ack}", flush=True)
        except Exception:
            pass


def draw_landmark_markers(frame, image_points):
    colors = (
        (0, 255, 255),  # nose
        (255, 255, 0),  # chin
        (0, 255, 0),  # left eye
        (0, 0, 255),  # right eye
        (255, 0, 255),  # left mouth
        (255, 165, 0),  # right mouth
    )

    for point, color in zip(image_points, colors):
        x, y = int(round(point[0])), int(round(point[1]))
        cv2.circle(frame, (x, y), 4, color, -1)


def draw_pose_axes(frame, pose, frame_w, frame_h):
    cam_matrix = build_camera_matrix(frame_w, frame_h)
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)
    projected, _ = cv2.projectPoints(POSE_AXIS_POINTS, pose.rvec, pose.tvec, cam_matrix, dist_coeffs)
    pts = projected.reshape(-1, 2).astype(int)

    origin = tuple(pts[0])
    x_axis = tuple(pts[1])
    y_axis = tuple(pts[2])
    z_axis = tuple(pts[3])

    cv2.circle(frame, origin, 4, (255, 255, 255), -1)
    cv2.line(frame, origin, x_axis, (0, 0, 255), 2)
    cv2.line(frame, origin, y_axis, (0, 255, 0), 2)
    cv2.line(frame, origin, z_axis, (255, 0, 0), 2)


def draw_face_id_box(frame, landmarks, frame_w, frame_h, person_id=1, is_target=True):
    """Draw bounding box and Person ID badge over detected face."""
    xs = [lm.x * frame_w for lm in landmarks]
    ys = [lm.y * frame_h for lm in landmarks]

    xmin, xmax = int(min(xs)), int(max(xs))
    ymin, ymax = int(min(ys)), int(max(ys))

    pad_w = int((xmax - xmin) * 0.1)
    pad_h = int((ymax - ymin) * 0.15)
    xmin = max(0, xmin - pad_w)
    xmax = min(frame_w, xmax + pad_w)
    ymin = max(0, ymin - pad_h)
    ymax = min(frame_h, ymax + pad_h)

    color = (0, 255, 0) if is_target else (255, 180, 0)

    # Bounding box
    cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), color, 2)

    # Person ID Badge Banner
    label = f"ID: Person #{person_id}"
    if is_target:
        label += " [TRACKING]"

    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    badge_y1 = max(0, ymin - th - 10)
    badge_y2 = ymin
    cv2.rectangle(frame, (xmin, badge_y1), (xmin + tw + 12, badge_y2), color, -1)
    cv2.putText(
        frame,
        label,
        (xmin + 6, max(th + 2, ymin - 4)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )


def put_status_lines(frame, lines, origin=(20, 30)):
    x, y = origin
    for line in lines:
        cv2.putText(
            frame,
            line,
            (x + 1, y + 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            line,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        y += 26


def find_service_account_json():
    env_path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    if env_path and Path(env_path).is_file():
        return Path(env_path)
    base_dir = Path(__file__).resolve().parent
    for json_file in base_dir.glob("*.json"):
        try:
            with open(json_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                if data.get("type") == "service_account":
                    return json_file
        except Exception:
            pass
    return None


# =========================
# ASYNC CLOUD DETECTOR
# =========================
class CloudVisionDetector:
    def __init__(self, api_key: str = None):
        self.api_key = api_key
        self.creds = None
        sa_path = find_service_account_json()
        if sa_path:
            try:
                from google.oauth2 import service_account
                self.creds = service_account.Credentials.from_service_account_file(
                    str(sa_path),
                    scopes=["https://www.googleapis.com/auth/cloud-platform"]
                )
                print(f"Using Google Service Account JSON for authentication: {sa_path.name}", flush=True)
            except Exception as e:
                print(f"Warning: Failed to load Service Account credentials ({e}). Falling back to API Key.", flush=True)

        self.lock = threading.Lock()
        self.pending_frame = None
        self.result = None
        self.api_error = None
        self.new_result_event = threading.Event()
        self.running = True
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def set_frame(self, frame):
        with self.lock:
            self.pending_frame = frame.copy()

    def get_latest_result(self):
        if self.new_result_event.is_set():
            self.new_result_event.clear()
            return self.result
        return None

    def stop(self):
        self.running = False

    def _worker(self):
        while self.running:
            frame_to_process = None
            with self.lock:
                if self.pending_frame is not None:
                    frame_to_process = self.pending_frame
                    self.pending_frame = None
            
            if frame_to_process is None:
                time.sleep(0.01)
                continue
                
            try:
                success, encoded_img = cv2.imencode('.jpg', frame_to_process)
                if not success:
                    continue
                
                image_bytes = encoded_img.tobytes()
                image_b64 = base64.b64encode(image_bytes).decode('utf-8')
                
                if self.creds:
                    import google.auth.transport.requests
                    if not self.creds.valid:
                        auth_req = google.auth.transport.requests.Request()
                        self.creds.refresh(auth_req)
                    url = "https://vision.googleapis.com/v1/images:annotate"
                    headers = {
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {self.creds.token}"
                    }
                else:
                    url = f"https://vision.googleapis.com/v1/images:annotate?key={self.api_key}"
                    headers = {"Content-Type": "application/json"}

                req_body = {
                    "requests": [
                        {
                            "image": {
                                "content": image_b64
                            },
                            "features": [
                                {
                                    "type": "FACE_DETECTION",
                                    "maxResults": 5
                                }
                            ]
                        }
                    ]
                }
                
                req = urllib.request.Request(
                    url,
                    data=json.dumps(req_body).encode('utf-8'),
                    headers=headers,
                    method='POST'
                )
                
                with urllib.request.urlopen(req, timeout=5) as response:
                    res_body = response.read().decode('utf-8')
                    parsed_res = json.loads(res_body)
                    self.result = parsed_res
                    self.api_error = None
                    self.new_result_event.set()
            except urllib.error.HTTPError as e:
                try:
                    err_body = e.read().decode('utf-8')
                    err_json = json.loads(err_body)
                    msg = err_json.get("error", {}).get("message", str(e))
                    if not self.api_error:
                        print(f"Cloud Vision API notice ({e.code}): {msg} -> Using local face tracking.", flush=True)
                    self.api_error = f"API Error ({e.code}): {msg}"
                except Exception:
                    if not self.api_error:
                        print(f"Cloud Vision API notice: {e} -> Using local face tracking.", flush=True)
                    self.api_error = f"API Error: {e}"
                time.sleep(2.0)
            except Exception as e:
                if not self.api_error:
                    print(f"Cloud Vision API notice: {e} -> Using local face tracking.", flush=True)
                self.api_error = f"API Error: {e}"
                time.sleep(2.0)
            
            time.sleep(0.1)


def parse_cloud_response(response, frame_w, frame_h):
    if not response or "responses" not in response:
        return []
    
    faces = []
    annotations = response["responses"][0].get("faceAnnotations", [])
    for face in annotations:
        poly = face.get("fdBoundingPoly", face.get("boundingPoly", {}))
        vertices = poly.get("vertices", [])
        if len(vertices) < 4:
            continue
        
        # Get x and y coords
        xs = [v.get("x", 0) for v in vertices]
        ys = [v.get("y", 0) for v in vertices]
        
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        
        # Keep inside image bounds
        x1 = max(0, min(x1, frame_w))
        x2 = max(0, min(x2, frame_w))
        y1 = max(0, min(y1, frame_h))
        y2 = max(0, min(y2, frame_h))
        
        width = x2 - x1
        height = y2 - y1
        area = width * height
        
        # Extract nose landmark if available from Cloud Vision
        nose_pt = None
        for lm in face.get("landmarks", []):
            if lm.get("type") in ("NOSE_TIP", "NOSE_BOTTOM_CENTER"):
                pos = lm.get("position", {})
                if "x" in pos and "y" in pos:
                    nose_pt = (pos["x"], pos["y"])
                    break

        faces.append({
            "box": (x1, y1, x2, y2),
            "width": width,
            "height": height,
            "area": area,
            "nose_pt": nose_pt,
            "landmarks": face.get("landmarks", []),
            "panAngle": face.get("panAngle", 0.0),
            "tiltAngle": face.get("tiltAngle", 0.0),
            "rollAngle": face.get("rollAngle", 0.0),
            "detection_confidence": face.get("detectionConfidence", 0.0)
        })
    
    return faces


# =========================
# COORDINATE GEOMETRY MATH
# =========================
def servo_to_rad(servo_angle, home_servo, direction):
    return float(servo_angle - home_servo) * float(direction) * (np.pi / 180.0)

def rad_to_servo(rad, home_servo, direction):
    return home_servo + (rad * (180.0 / np.pi) * float(direction))

def calculate_correct_tilt(y_c, z_c, current_tilt_rad, r_mm=R_MM):
    y_c = float(y_c)
    z_c = float(z_c)
    current_tilt_rad = float(current_tilt_rad)
    
    u = r_mm - y_c
    y_pivot = u * np.cos(current_tilt_rad) + z_c * np.sin(current_tilt_rad)
    z_pivot = -u * np.sin(current_tilt_rad) + z_c * np.cos(current_tilt_rad)
    
    a = y_pivot
    b = z_pivot
    hyp = np.sqrt(a**2 + b**2)
    
    if hyp < r_mm:
        # Fallback to simple angle if too close
        return current_tilt_rad - np.arctan2(y_c, z_c)
        
    phi = np.arctan2(b, a)
    arccos_val = np.arccos(r_mm / hyp)
    target_tilt_rad = -phi + arccos_val
    return target_tilt_rad


# =========================
# MAIN ENTRYPOINT
# =========================
def main():
    home_pan = clamp_servo(HOME_PAN, SERVO_MIN, SERVO_MAX)
    home_tilt = clamp_servo(HOME_TILT, SERVO_MIN, SERVO_MAX)
    pan_direction = 1 if PAN_DIRECTION >= 0 else -1
    tilt_direction = 1 if TILT_DIRECTION >= 0 else -1

    if YAW_RANGE <= 0 or PITCH_RANGE <= 0:
        raise ValueError("YAW_RANGE and PITCH_RANGE must be greater than zero")

    selected_port = SERIAL_PORT
    if isinstance(selected_port, str) and selected_port.lower() == "auto":
        selected_port = detect_serial_port()
        if selected_port is None:
            print("Auto-detect did not find a serial controller. Running in simulation mode.", flush=True)
        else:
            print(f"Auto-detected serial controller port: {selected_port}", flush=True)

    ctrl_ser = None
    if selected_port:
        try:
            ctrl_ser = open_serial_port(
                selected_port,
                BAUD_RATE,
                startup_wait=STARTUP_WAIT_SEC,
                startup_command=f"X{home_pan},Y{home_tilt},B0\n",
            )
            atexit.register(safe_close_serial, ctrl_ser)
            print(f"Connected controller to {selected_port} at {BAUD_RATE} baud", flush=True)
            print(f"Sent startup home command: X{home_pan},Y{home_tilt}", flush=True)
        except serial.SerialException as exc:
            print(f"Could not open serial port {selected_port}: {exc}", flush=True)
            ctrl_ser = None

    cap = open_camera(CAMERA_INDEX)
    if cap is None:
        print("Could not open camera.", flush=True)
        raise SystemExit(1)
    atexit.register(safe_release_capture, cap)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    print(
        "Calibration:",
        f"home=({home_pan},{home_tilt})",
        f"pan_direction={pan_direction}",
        f"tilt_direction={tilt_direction}",
        f"Kp_x={KP_X}",
        f"Kp_y={KP_Y}",
        f"dead_zone=({DEAD_ZONE_X},{DEAD_ZONE_Y})",
        f"offset_R={R_MM}mm",
        flush=True,
    )

    state = TrackingState(
        last_sent_pan=home_pan,
        last_sent_tilt=home_tilt,
        last_sent_time=time.monotonic(),
    )

    if DETECTION_BACKEND == "cloud":
        if not GOOGLE_CLOUD_VISION_API_KEY:
            print("Error: GOOGLE_CLOUD_VISION_API_KEY is not set but DETECTION_BACKEND is 'cloud'.", flush=True)
            raise SystemExit(1)
        detector = CloudVisionDetector(GOOGLE_CLOUD_VISION_API_KEY)
        atexit.register(detector.stop)
        
        yunet_model_path = resolve_yunet_model()
        yunet_detector = None
        if yunet_model_path and hasattr(cv2, 'FaceDetectorYN'):
            try:
                yunet_detector = cv2.FaceDetectorYN.create(
                    model=str(yunet_model_path),
                    config="",
                    input_size=(FRAME_WIDTH, FRAME_HEIGHT),
                    score_threshold=0.6,
                    nms_threshold=0.3,
                    top_k=5,
                )
                print("YuNet Deep Learning Face Detector initialized successfully.", flush=True)
            except Exception as e:
                print(f"Warning: Could not initialize YuNet detector ({e}).", flush=True)

        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        tracker = None
        tracked_bbox = None  # (x, y, w, h)
        last_cloud_request_time = 0.0
        last_face_seen_time = None
        
        print("Using Face Tracking with local AI fallback. Press 'q' to quit.", flush=True)
        
        try:
            while True:
                success, frame = cap.read()
                if not success:
                    print("Failed to read frame", flush=True)
                    break

                frame_h, frame_w = frame.shape[:2]
                now = time.monotonic()
                status_lines = []
                
                # Check for new Cloud Vision results
                cloud_result = detector.get_latest_result()
                if cloud_result:
                    faces = parse_cloud_response(cloud_result, frame_w, frame_h)
                    if faces:
                        best_face = None
                        if tracked_bbox is not None:
                            curr_cx = tracked_bbox[0] + tracked_bbox[2]/2.0
                            curr_cy = tracked_bbox[1] + tracked_bbox[3]/2.0
                            min_dist = float('inf')
                            for face in faces:
                                fx1, fy1, fx2, fy2 = face["box"]
                                fcx = (fx1 + fx2) / 2.0
                                fcy = (fy1 + fy2) / 2.0
                                dist = np.sqrt((fcx - curr_cx)**2 + (fcy - curr_cy)**2)
                                if dist < min_dist:
                                    min_dist = dist
                                    best_face = face
                            if min_dist > 200.0:
                                best_face = max(faces, key=lambda f: f["area"])
                        else:
                            best_face = max(faces, key=lambda f: f["area"])
                        
                        if best_face:
                            fx1, fy1, fx2, fy2 = best_face["box"]
                            w = fx2 - fx1
                            h = fy2 - fy1
                            tracked_bbox = (fx1, fy1, w, h)
                            tracker = cv2.TrackerMIL_create()
                            tracker.init(frame, tracked_bbox)
                            last_face_seen_time = now
                    else:
                        if last_face_seen_time is not None and now - last_face_seen_time > LOST_FACE_TIMEOUT_SEC:
                            tracker = None
                            tracked_bbox = None
                
                # High-Accuracy Local Face Detection (YuNet DNN / Haar Fallback)
                if tracker is None:
                    if yunet_detector is not None:
                        yunet_detector.setInputSize((frame_w, frame_h))
                        _, faces_res = yunet_detector.detect(frame)
                        if faces_res is not None and len(faces_res) > 0:
                            # Filter best face by area
                            best_f = max(faces_res, key=lambda f: f[2]*f[3])
                            fx, fy, fw, fh = int(best_f[0]), int(best_f[1]), int(best_f[2]), int(best_f[3])
                            tracked_bbox = (fx, fy, fw, fh)
                            try:
                                tracker = cv2.TrackerCSRT_create()
                            except Exception:
                                tracker = cv2.TrackerMIL_create()
                            tracker.init(frame, tracked_bbox)
                            last_face_seen_time = now
                    if tracker is None:
                        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        detected_faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
                        if len(detected_faces) > 0:
                            fx, fy, fw, fh = max(detected_faces, key=lambda b: b[2]*b[3])
                            tracked_bbox = (int(fx), int(fy), int(fw), int(fh))
                            try:
                                tracker = cv2.TrackerCSRT_create()
                            except Exception:
                                tracker = cv2.TrackerMIL_create()
                            tracker.init(frame, tracked_bbox)
                            last_face_seen_time = now
                
                # Update local tracker if active
                if tracker is not None:
                    track_ok, bbox = tracker.update(frame)
                    if track_ok:
                        tracked_bbox = (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))
                        last_face_seen_time = now
                    else:
                        tracker = None
                        tracked_bbox = None
                
                # Trigger Cloud Vision detection
                time_since_last_req = now - last_cloud_request_time
                if tracker is not None:
                    if time_since_last_req >= CLOUD_DETECTION_INTERVAL_SEC:
                        detector.set_frame(frame)
                        last_cloud_request_time = now
                else:
                    if time_since_last_req >= CLOUD_SEARCH_INTERVAL_SEC:
                        detector.set_frame(frame)
                        last_cloud_request_time = now
                
                target_pan = state.last_sent_pan
                target_tilt = state.last_sent_tilt
                
                if tracked_bbox is not None:
                    bx, by, bw, bh = tracked_bbox
                    # Human nose position: using nose landmark or anatomical nose center (~48% down face bounding box)
                    bcx = bx + bw / 2.0
                    bcy = by + bh * 0.48
                    
                    cv2.rectangle(frame, (bx, by), (bx+bw, by+bh), (0, 255, 0), 2)
                    cv2.circle(frame, (int(bcx), int(bcy)), 5, (0, 0, 255), -1)  # Red dot on human nose
                    
                    error_x = bcx - (frame_w / 2.0)
                    error_y = bcy - (frame_h / 2.0)
                    
                    dz_x1 = int(frame_w/2.0 - DEAD_ZONE_X)
                    dz_x2 = int(frame_w/2.0 + DEAD_ZONE_X)
                    dz_y1 = int(frame_h/2.0 - DEAD_ZONE_Y)
                    dz_y2 = int(frame_h/2.0 + DEAD_ZONE_Y)
                    cv2.rectangle(frame, (dz_x1, dz_y1), (dz_x2, dz_y2), (255, 255, 0), 1)
                    
                    if abs(error_x) < DEAD_ZONE_X:
                        error_x = 0.0
                    if abs(error_y) < DEAD_ZONE_Y:
                        error_y = 0.0
                        
                    if error_x != 0.0 or error_y != 0.0:
                        # Proportional tracking step: errorX * KP_X and errorY * KP_Y
                        pan_step = (error_x * KP_X) * pan_direction
                        tilt_step = (error_y * KP_Y) * tilt_direction
                        
                        # Apply maximum step limit for smooth movement
                        pan_step = np.clip(pan_step, -MAX_STEP_PER_FRAME, MAX_STEP_PER_FRAME)
                        tilt_step = np.clip(tilt_step, -MAX_STEP_PER_FRAME, MAX_STEP_PER_FRAME)
                        
                        desired_pan = state.last_sent_pan + pan_step
                        desired_tilt = state.last_sent_tilt + tilt_step
                        
                        target_pan = clamp_servo(desired_pan, PAN_MIN, PAN_MAX)
                        target_tilt = clamp_servo(desired_tilt, TILT_MIN, TILT_MAX)
                    
                    status_lines = [
                        f"Face Center: X={int(bcx)} Y={int(bcy)} | Frame Center: X={int(frame_w/2)} Y={int(frame_h/2)}",
                        f"Horiz Error: {int(error_x):+d} px -> X Servo: {target_pan}deg",
                        f"Vert Error:  {int(error_y):+d} px -> Y Servo: {target_tilt}deg",
                    ]
                else:
                    if last_face_seen_time is not None and (now - last_face_seen_time) > LOST_FACE_TIMEOUT_SEC:
                        if RETURN_TO_HOME_AFTER_LOST:
                            diff_pan = home_pan - state.last_sent_pan
                            diff_tilt = home_tilt - state.last_sent_tilt
                            
                            step_pan = np.clip(diff_pan, -RETURN_HOME_SPEED, RETURN_HOME_SPEED)
                            step_tilt = np.clip(diff_tilt, -RETURN_HOME_SPEED, RETURN_HOME_SPEED)
                            
                            target_pan = clamp_servo(state.last_sent_pan + step_pan, SERVO_MIN, SERVO_MAX)
                            target_tilt = clamp_servo(state.last_sent_tilt + step_tilt, SERVO_MIN, SERVO_MAX)
                            status_lines = [
                                "Face lost. Returning to home position...",
                                f"Servo: X{target_pan} Y{target_tilt}",
                                "Cloud Tracking: SEARCHING"
                            ]
                        else:
                            status_lines = [
                                "Face lost. Holding last position.",
                                f"Servo: X{target_pan} Y{target_tilt}",
                                "Cloud Tracking: SEARCHING"
                            ]
                    else:
                        status_lines = [
                            "Searching for face...",
                            f"Servo hold: X{target_pan} Y{target_tilt}",
                            "Cloud Tracking: SEARCHING"
                        ]
                
                pan_changed = abs(target_pan - state.last_sent_pan) >= ANGLE_THRESHOLD
                tilt_changed = abs(target_tilt - state.last_sent_tilt) >= ANGLE_THRESHOLD
                keepalive_due = (now - state.last_sent_time) >= KEEPALIVE_SEC
                
                # Send serial commands on angle change or keepalive tick
                if pan_changed or tilt_changed or keepalive_due:
                    if ctrl_ser is not None:
                        try:
                            send_servo_packet(ctrl_ser, target_pan, target_tilt, buzzer=0)
                            state.last_sent_pan = target_pan
                            state.last_sent_tilt = target_tilt
                            state.last_sent_time = now
                            print(f"[SEND] X{target_pan},Y{target_tilt},B0", flush=True)
                        except serial.SerialException as exc:
                            print(f"Serial write failed: {exc}", flush=True)
                            safe_close_serial(ctrl_ser)
                            ctrl_ser = None
                    else:
                        print(f"[SIM] X{target_pan},Y{target_tilt},B0", flush=True)
                        state.last_sent_pan = target_pan
                        state.last_sent_tilt = target_tilt
                        state.last_sent_time = now
                
                put_status_lines(
                    frame,
                    [
                        status_lines[0] if len(status_lines) > 0 else "",
                        status_lines[1] if len(status_lines) > 1 else "",
                        f"Home: X{home_pan} Y{home_tilt}",
                        "Press 'q' to quit",
                    ],
                )
                
                cv2.imshow(WINDOW_NAME, frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            if ctrl_ser is not None:
                try:
                    send_servo_packet(ctrl_ser, home_pan, home_tilt, buzzer=0)
                except Exception:
                    pass
            safe_release_capture(cap)
            safe_close_serial(ctrl_ser)
            cv2.destroyAllWindows()
            
    else:
        # Fallback to local MediaPipe Face Landmarker
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise SystemExit(
                "MediaPipe is not installed or has numpy compatibility issues.\n"
                "Please downgrade numpy to 1.x (e.g. `pip install \"numpy<2\"`) or use the 'cloud' backend."
            ) from exc
        model_path = resolve_model_path(MODEL_PATH)
        print(f"Using Face Landmarker model: {model_path}", flush=True)
        print("Tracking faces with MediaPipe Face Landmarker. Press 'q' to quit.", flush=True)

        try:
            with create_face_landmarker(model_path) as face_landmarker:
                last_timestamp_ms = 0
                while True:
                    success, frame = cap.read()
                    if not success:
                        print("Failed to read frame", flush=True)
                        break

                    frame_h, frame_w = frame.shape[:2]
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    rgb_frame.flags.writeable = False
                    mp_image = mp.Image(mp.ImageFormat.SRGB, rgb_frame)
                    timestamp_ms = max(last_timestamp_ms + 1, int(time.monotonic() * 1000))
                    results = face_landmarker.detect_for_video(mp_image, timestamp_ms)
                    last_timestamp_ms = timestamp_ms
                    now = time.monotonic()

                    target_pan = state.last_sent_pan
                    target_tilt = state.last_sent_tilt
                    status_lines = []
                    pose = None

                    if results.face_landmarks:
                        state.last_face_seen_time = now

                        # Draw ID badges for all detected persons
                        for idx, face_lm in enumerate(results.face_landmarks):
                            draw_face_id_box(frame, face_lm, frame_w, frame_h, person_id=idx+1, is_target=(idx == 0))

                        # Target the primary face (person #1) for servo tracking
                        primary_face = results.face_landmarks[0]
                        pose = estimate_head_pose(primary_face, frame_w, frame_h)

                        # Compute face center in pixel coordinates (using nose landmark #1)
                        bcx = primary_face[1].x * frame_w
                        bcy = primary_face[1].y * frame_h

                        # Map frame coordinates directly to 0..180 servo range
                        norm_x = (bcx - (frame_w / 2.0)) / (frame_w / 2.0)  # -1.0 (left) to +1.0 (right)
                        norm_y = (bcy - (frame_h / 2.0)) / (frame_h / 2.0)  # -1.0 (top) to +1.0 (bottom)

                        # FOV mapping angles
                        raw_pan = HOME_PAN + (norm_x * 45.0 * pan_direction)
                        raw_tilt = HOME_TILT + (norm_y * 35.0 * tilt_direction)

                        # Smooth with EMA filter
                        target_pan = clamp_servo(ema_update(state.last_sent_pan, raw_pan, 0.25), PAN_MIN, PAN_MAX)
                        target_tilt = clamp_servo(ema_update(state.last_sent_tilt, raw_tilt, 0.25), TILT_MIN, TILT_MAX)

                        if pose is not None:
                            draw_landmark_markers(frame, pose.image_points)
                            draw_pose_axes(frame, pose, frame_w, frame_h)

                        status_lines = [
                            f"Assigned ID: Person #1 [TARGET] (Total Faces: {len(results.face_landmarks)})",
                            f"Face Center: X={int(bcx)} Y={int(bcy)} | Norm: X={norm_x:+.2f} Y={norm_y:+.2f}",
                            f"Target Servo: X{target_pan} Y{target_tilt}",
                        ]
                    else:
                        if state.last_face_seen_time is not None and (now - state.last_face_seen_time) > FACE_LOST_RESET_SEC:
                            state.yaw_ema = None
                            state.pitch_ema = None
                            state.last_face_seen_time = None

                        status_lines = [
                            "No face detected",
                            f"Servo hold: X{state.last_sent_pan} Y{state.last_sent_tilt}",
                        ]

                    pan_changed = abs(target_pan - state.last_sent_pan) >= ANGLE_THRESHOLD
                    tilt_changed = abs(target_tilt - state.last_sent_tilt) >= ANGLE_THRESHOLD

                    if pan_changed or tilt_changed:
                        if ctrl_ser is not None:
                            try:
                                send_servo_packet(ctrl_ser, target_pan, target_tilt, buzzer=0)
                                state.last_sent_pan = target_pan
                                state.last_sent_tilt = target_tilt
                                state.last_sent_time = now
                                print(f"[SEND] X{target_pan},Y{target_tilt},B0", flush=True)
                            except serial.SerialException as exc:
                                print(f"Serial write failed: {exc}", flush=True)
                                safe_close_serial(ctrl_ser)
                                ctrl_ser = None
                        else:
                            print(f"[SIM] X{target_pan},Y{target_tilt},B0", flush=True)
                            state.last_sent_pan = target_pan
                            state.last_sent_tilt = target_tilt
                            state.last_sent_time = now

                    put_status_lines(
                        frame,
                        [
                            status_lines[0] if len(status_lines) > 0 else "",
                            status_lines[1] if len(status_lines) > 1 else "",
                            f"Home: X{home_pan} Y{home_tilt}",
                            "Press 'q' to quit",
                        ],
                    )

                    cv2.imshow(WINDOW_NAME, frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        finally:
            if ctrl_ser is not None:
                try:
                    send_servo_packet(ctrl_ser, home_pan, home_tilt, buzzer=0)
                except Exception:
                    pass
            safe_release_capture(cap)
            safe_close_serial(ctrl_ser)
            cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted by user.", flush=True)
