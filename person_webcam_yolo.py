import argparse
import datetime as dt
import math
import shutil
import sqlite3
import ssl
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


MODEL_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.onnx"


class AnalyticsStore:
    def __init__(self, db_path: Path, camera: int, model: str, line_position: float):
        self.db_path = db_path
        # Dashboard uses a worker thread for frame processing; allow cross-thread DB access.
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.lock = threading.RLock()
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self._init_schema()
        self.session_id = self._start_session(camera, model, line_position)
        self.event_buffer: list[tuple] = []
        self.snapshot_buffer: list[tuple] = []

    def _init_schema(self) -> None:
        with self.lock:
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    camera_index INTEGER NOT NULL,
                    model_path TEXT NOT NULL,
                    line_position REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS crossing_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL,
                    event_time TEXT NOT NULL,
                    frame_idx INTEGER NOT NULL,
                    direction TEXT NOT NULL,
                    track_id INTEGER NOT NULL,
                    confidence REAL NOT NULL,
                    distance_category TEXT NOT NULL,
                    center_x INTEGER NOT NULL,
                    center_y INTEGER NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES sessions(session_id)
                );

                CREATE TABLE IF NOT EXISTS count_snapshots (
                    snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL,
                    snapshot_time TEXT NOT NULL,
                    frame_idx INTEGER NOT NULL,
                    visible_people INTEGER NOT NULL,
                    entries_total INTEGER NOT NULL,
                    exits_total INTEGER NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES sessions(session_id)
                );

                CREATE INDEX IF NOT EXISTS idx_crossing_events_session_time
                    ON crossing_events(session_id, event_time);

                CREATE INDEX IF NOT EXISTS idx_count_snapshots_session_time
                    ON count_snapshots(session_id, snapshot_time);
                """
            )
            self.conn.commit()
            # Migrate: add image_path column if it does not exist yet
            cols = {row[1] for row in self.conn.execute("PRAGMA table_info(crossing_events)")}
            if "image_path" not in cols:
                self.conn.execute(
                    "ALTER TABLE crossing_events ADD COLUMN image_path TEXT DEFAULT NULL"
                )
                self.conn.commit()

    def _start_session(self, camera: int, model: str, line_position: float) -> int:
        now = dt.datetime.now().isoformat(timespec="seconds")
        with self.lock:
            cur = self.conn.execute(
                """
                INSERT INTO sessions(started_at, camera_index, model_path, line_position)
                VALUES(?, ?, ?, ?)
                """,
                (now, camera, model, line_position),
            )
            self.conn.commit()
            return int(cur.lastrowid)

    def add_crossing_event(
        self,
        frame_idx: int,
        direction: str,
        track_id: int,
        confidence: float,
        distance_category: str,
        center_x: int,
        center_y: int,
        image_path: str | None = None,
    ) -> None:
        now = dt.datetime.now().isoformat(timespec="seconds")
        self.event_buffer.append(
            (
                self.session_id,
                now,
                frame_idx,
                direction,
                track_id,
                confidence,
                distance_category,
                center_x,
                center_y,
                image_path,
            )
        )

    def add_snapshot(
        self,
        frame_idx: int,
        visible_people: int,
        entries_total: int,
        exits_total: int,
    ) -> None:
        now = dt.datetime.now().isoformat(timespec="seconds")
        self.snapshot_buffer.append(
            (
                self.session_id,
                now,
                frame_idx,
                visible_people,
                entries_total,
                exits_total,
            )
        )

    def flush(self) -> None:
        with self.lock:
            if self.event_buffer:
                self.conn.executemany(
                    """
                    INSERT INTO crossing_events(
                        session_id, event_time, frame_idx, direction, track_id,
                        confidence, distance_category, center_x, center_y, image_path
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    self.event_buffer,
                )
                self.event_buffer.clear()

            if self.snapshot_buffer:
                self.conn.executemany(
                    """
                    INSERT INTO count_snapshots(
                        session_id, snapshot_time, frame_idx, visible_people,
                        entries_total, exits_total
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    self.snapshot_buffer,
                )
                self.snapshot_buffer.clear()

            self.conn.commit()

    def close(self) -> None:
        with self.lock:
            self.flush()
            now = dt.datetime.now().isoformat(timespec="seconds")
            self.conn.execute(
                "UPDATE sessions SET ended_at = ? WHERE session_id = ?",
                (now, self.session_id),
            )
            self.conn.commit()
            self.conn.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run YOLO person detection on a webcam using ONNX Runtime."
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index.")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models") / "yolo11n.onnx",
        help="Path to the YOLO ONNX model.",
    )
    parser.add_argument(
        "--imgsz", type=int, default=640, help="Inference image size in pixels."
    )
    parser.add_argument(
        "--conf", type=float, default=0.45, help="Confidence threshold."
    )
    parser.add_argument(
        "--nms", type=float, default=0.45, help="NMS IoU threshold."
    )
    parser.add_argument(
        "--process-every",
        type=int,
        default=2,
        help="Run inference every N frames to reduce CPU load.",
    )
    parser.add_argument(
        "--display",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Show live preview window.",
    )
    parser.add_argument(
        "--save-snapshots",
        action="store_true",
        help="Save a snapshot when a person is detected.",
    )
    parser.add_argument(
        "--snapshot-interval",
        type=float,
        default=2.0,
        help="Minimum seconds between snapshots while person is present.",
    )
    parser.add_argument(
        "--save-video",
        action="store_true",
        help="Record video clips while person is present.",
    )
    parser.add_argument(
        "--video-stop-delay",
        type=float,
        default=1.5,
        help="Seconds to wait before stopping a clip after person disappears.",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=Path("captures"),
        help="Directory where snapshots and clips are stored.",
    )
    parser.add_argument(
        "--max-duration",
        type=float,
        default=0.0,
        help="Optional limit in seconds for runtime (0 = no limit).",
    )
    parser.add_argument(
        "--download-model",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Download the default model automatically if it is missing.",
    )
    parser.add_argument(
        "--line-position",
        type=float,
        default=0.5,
        help="Horizontal counting line position as ratio of frame height (0-1).",
    )
    parser.add_argument(
        "--track-max-distance",
        type=float,
        default=80.0,
        help="Max centroid distance in pixels to match same person across frames.",
    )
    parser.add_argument(
        "--track-max-missed",
        type=int,
        default=12,
        help="Max processed frames a track can be unmatched before removal.",
    )
    parser.add_argument(
        "--crossing-cooldown",
        type=int,
        default=8,
        help="Min processed frames before the same track can be counted again.",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=Path("analytics.db"),
        help="SQLite database path for analytics persistence.",
    )
    parser.add_argument(
        "--save-db",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Persist counting analytics to SQLite database.",
    )
    parser.add_argument(
        "--db-flush-interval",
        type=int,
        default=20,
        help="Flush buffered analytics to DB every N processed frames.",
    )
    parser.add_argument(
        "--snapshot-interval-frames",
        type=int,
        default=15,
        help="Store aggregate count snapshots every N processed frames.",
    )
    return parser.parse_args()


def now_stamp() -> str:
    return dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def create_video_writer(out_path: Path, fps: float, width: int, height: int) -> cv2.VideoWriter:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))


def ensure_model(model_path: Path, download_model: bool) -> None:
    if model_path.exists() and model_path.stat().st_size > 0:
        return

    if not download_model:
        raise FileNotFoundError(f"Model not found: {model_path}")

    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading model to {model_path} ...")

    try:
        with urllib.request.urlopen(MODEL_URL) as response, model_path.open("wb") as handle:
            shutil.copyfileobj(response, handle)
    except urllib.error.URLError as exc:
        reason_text = str(getattr(exc, "reason", exc))
        if "CERTIFICATE_VERIFY_FAILED" not in reason_text:
            raise

        print("WARNING: SSL certificate verification failed, retrying download without verification.")
        insecure_context = ssl._create_unverified_context()
        with urllib.request.urlopen(MODEL_URL, context=insecure_context) as response, model_path.open("wb") as handle:
            shutil.copyfileobj(response, handle)


def load_session(model_path: Path) -> ort.InferenceSession:
    return ort.InferenceSession(
        str(model_path),
        providers=["CPUExecutionProvider"],
    )


def letterbox(image: np.ndarray, new_size: int) -> tuple[np.ndarray, float, int, int]:
    height, width = image.shape[:2]
    scale = min(new_size / width, new_size / height)
    resized_w = int(round(width * scale))
    resized_h = int(round(height * scale))
    resized = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)

    canvas = np.full((new_size, new_size, 3), 114, dtype=np.uint8)
    pad_x = (new_size - resized_w) // 2
    pad_y = (new_size - resized_h) // 2
    canvas[pad_y : pad_y + resized_h, pad_x : pad_x + resized_w] = resized
    return canvas, scale, pad_x, pad_y


def prepare_input(frame: np.ndarray, imgsz: int) -> tuple[np.ndarray, float, int, int]:
    padded, scale, pad_x, pad_y = letterbox(frame, imgsz)
    blob = cv2.dnn.blobFromImage(
        padded,
        scalefactor=1.0 / 255.0,
        size=(imgsz, imgsz),
        swapRB=True,
        crop=False,
    )
    return blob, scale, pad_x, pad_y


def decode_outputs(
    output: np.ndarray,
    frame_shape: tuple[int, int, int],
    scale: float,
    pad_x: int,
    pad_y: int,
    conf_threshold: float,
    nms_threshold: float,
) -> list[tuple[int, int, int, int, float]]:
    rows = output.squeeze()
    if rows.ndim != 2:
        raise RuntimeError(f"Unexpected output shape: {output.shape}")

    if rows.shape[0] < rows.shape[1]:
        rows = rows.T

    boxes = []
    scores = []
    frame_h, frame_w = frame_shape[:2]

    for row in rows:
        if row.shape[0] < 6:
            continue

        class_scores = row[4:]
        class_id = int(np.argmax(class_scores))
        confidence = float(class_scores[class_id])

        if class_id != 0 or confidence < conf_threshold:
            continue

        x_center, y_center, width, height = row[:4]
        x1 = (x_center - (width / 2) - pad_x) / scale
        y1 = (y_center - (height / 2) - pad_y) / scale
        x2 = (x_center + (width / 2) - pad_x) / scale
        y2 = (y_center + (height / 2) - pad_y) / scale

        x1 = max(0, min(frame_w - 1, int(round(x1))))
        y1 = max(0, min(frame_h - 1, int(round(y1))))
        x2 = max(0, min(frame_w - 1, int(round(x2))))
        y2 = max(0, min(frame_h - 1, int(round(y2))))

        if x2 <= x1 or y2 <= y1:
            continue

        boxes.append([x1, y1, x2 - x1, y2 - y1])
        scores.append(confidence)

    if not boxes:
        return []

    kept = cv2.dnn.NMSBoxes(boxes, scores, conf_threshold, nms_threshold)
    if len(kept) == 0:
        return []

    detections = []
    for idx in np.array(kept).reshape(-1):
        x, y, w, h = boxes[int(idx)]
        detections.append((x, y, x + w, y + h, scores[int(idx)]))

    return detections


def run_inference(
    session: ort.InferenceSession,
    frame: np.ndarray,
    imgsz: int,
    conf_threshold: float,
    nms_threshold: float,
) -> list[tuple[int, int, int, int, float]]:
    blob, scale, pad_x, pad_y = prepare_input(frame, imgsz)
    input_name = session.get_inputs()[0].name
    output = session.run(None, {input_name: blob})[0]
    return decode_outputs(output, frame.shape, scale, pad_x, pad_y, conf_threshold, nms_threshold)


def bbox_centroid(det: tuple[int, int, int, int, float]) -> tuple[int, int]:
    x1, y1, x2, y2, _ = det
    return ((x1 + x2) // 2, (y1 + y2) // 2)


def distance_category(det: tuple[int, int, int, int, float], frame_height: int) -> str:
    _, y1, _, y2, _ = det
    ratio = (y2 - y1) / max(1, frame_height)
    if ratio >= 0.45:
        return "near"
    if ratio >= 0.25:
        return "medium"
    return "far"


def side_of_line(cy: int, line_y: int) -> int:
    return -1 if cy < line_y else 1


def centroid_distance(a: tuple[int, int], b: tuple[int, int]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def main() -> int:
    args = parse_args()

    if args.process_every < 1:
        print("ERROR: --process-every must be >= 1", file=sys.stderr)
        return 2
    if not (0.0 <= args.line_position <= 1.0):
        print("ERROR: --line-position must be between 0 and 1", file=sys.stderr)
        return 2
    if args.db_flush_interval < 1:
        print("ERROR: --db-flush-interval must be >= 1", file=sys.stderr)
        return 2
    if args.snapshot_interval_frames < 1:
        print("ERROR: --snapshot-interval-frames must be >= 1", file=sys.stderr)
        return 2

    if args.save_snapshots or args.save_video:
        args.save_dir.mkdir(parents=True, exist_ok=True)

    try:
        ensure_model(args.model, args.download_model)
        print(f"Loading model: {args.model}")
        session = load_session(args.model)
    except Exception as exc:
        print(f"ERROR: Failed to prepare model: {exc}", file=sys.stderr)
        return 1

    print(f"Opening webcam index {args.camera}...")
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(
            "ERROR: Could not open webcam. Try --camera 1 or check Windows camera permissions.",
            file=sys.stderr,
        )
        return 1

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 1.0 or fps > 120.0:
        fps = 30.0

    person_present = False
    last_snapshot_at = 0.0
    last_seen_at = 0.0
    writer = None
    writer_path = None
    last_detections: list[tuple[int, int, int, int, float]] = []

    line_y = int(height * args.line_position)
    entries_total = 0
    exits_total = 0

    tracks: dict[int, dict[str, object]] = {}
    next_track_id = 1
    processed_idx = 0

    db_store = None
    if args.save_db:
        args.db_path.parent.mkdir(parents=True, exist_ok=True)
        db_store = AnalyticsStore(args.db_path, args.camera, str(args.model), args.line_position)
        print(f"Saving analytics to DB: {args.db_path}")

    frame_idx = 0
    start_time = time.time()

    print("Started. Press 'q' in the preview window to quit.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("WARNING: Failed to read frame from webcam.")
                break

            frame_idx += 1
            should_process = frame_idx % args.process_every == 0

            if should_process:
                processed_idx += 1
                last_detections = run_inference(
                    session,
                    frame,
                    args.imgsz,
                    args.conf,
                    args.nms,
                )

                used_detections = set()
                new_tracks: dict[int, dict[str, object]] = {}

                track_items = list(tracks.items())
                track_items.sort(key=lambda item: item[1]["last_seen"], reverse=True)

                for track_id, track in track_items:
                    prev_centroid = track["centroid"]
                    best_idx = -1
                    best_dist = args.track_max_distance

                    for det_idx, det in enumerate(last_detections):
                        if det_idx in used_detections:
                            continue
                        dist = centroid_distance(prev_centroid, bbox_centroid(det))
                        if dist < best_dist:
                            best_dist = dist
                            best_idx = det_idx

                    if best_idx >= 0:
                        det = last_detections[best_idx]
                        used_detections.add(best_idx)
                        cx, cy = bbox_centroid(det)
                        new_side = side_of_line(cy, line_y)
                        prev_side = track["side"]
                        last_cross = track["last_cross"]

                        if prev_side != new_side and (processed_idx - last_cross) >= args.crossing_cooldown:
                            confidence = det[4]
                            category = distance_category(det, height)
                            direction = "entry" if prev_side < new_side else "exit"

                            if direction == "entry":
                                entries_total += 1
                            else:
                                exits_total += 1

                            print(
                                f"[{dt.datetime.now().isoformat(timespec='seconds')}] "
                                f"{direction.upper()} track={track_id} conf={confidence:.2f} dist={category} "
                                f"total={entries_total + exits_total}"
                            )

                            if db_store is not None:
                                db_store.add_crossing_event(
                                    frame_idx=frame_idx,
                                    direction=direction,
                                    track_id=track_id,
                                    confidence=confidence,
                                    distance_category=category,
                                    center_x=cx,
                                    center_y=cy,
                                )

                            last_cross = processed_idx

                        new_tracks[track_id] = {
                            "centroid": (cx, cy),
                            "side": new_side,
                            "last_seen": processed_idx,
                            "last_cross": last_cross,
                        }
                    else:
                        missed = processed_idx - track["last_seen"]
                        if missed <= args.track_max_missed:
                            new_tracks[track_id] = track

                for det_idx, det in enumerate(last_detections):
                    if det_idx in used_detections:
                        continue
                    cx, cy = bbox_centroid(det)
                    new_tracks[next_track_id] = {
                        "centroid": (cx, cy),
                        "side": side_of_line(cy, line_y),
                        "last_seen": processed_idx,
                        "last_cross": -10_000,
                    }
                    next_track_id += 1

                tracks = new_tracks

                if db_store is not None:
                    if processed_idx % args.snapshot_interval_frames == 0:
                        db_store.add_snapshot(
                            frame_idx=frame_idx,
                            visible_people=len(last_detections),
                            entries_total=entries_total,
                            exits_total=exits_total,
                        )

                    if processed_idx % args.db_flush_interval == 0:
                        db_store.flush()

            has_person = len(last_detections) > 0
            now = time.time()

            if should_process and has_person and not person_present:
                print(f"[{dt.datetime.now().isoformat(timespec='seconds')}] PERSON APPEARED")

            if should_process and (not has_person) and person_present:
                print(f"[{dt.datetime.now().isoformat(timespec='seconds')}] PERSON DISAPPEARED")

            if should_process:
                person_present = has_person
                if has_person:
                    last_seen_at = now

            for x1, y1, x2, y2, confidence in last_detections:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
                dist_cat = distance_category((x1, y1, x2, y2, confidence), height)
                label = f"person {confidence:.2f} {dist_cat}"
                cv2.putText(
                    frame,
                    label,
                    (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 220, 0),
                    2,
                    cv2.LINE_AA,
                )

            status_text = "PERSON: YES" if person_present else "PERSON: NO"
            status_color = (0, 210, 0) if person_present else (0, 0, 220)
            cv2.putText(
                frame,
                status_text,
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                status_color,
                2,
                cv2.LINE_AA,
            )

            cv2.line(frame, (0, line_y), (width, line_y), (255, 120, 0), 2)
            cv2.putText(
                frame,
                f"ENTRY: {entries_total} EXIT: {exits_total} TOTAL: {entries_total + exits_total}",
                (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 220, 0),
                2,
                cv2.LINE_AA,
            )

            if args.save_snapshots and person_present:
                if (now - last_snapshot_at) >= args.snapshot_interval:
                    shot_path = args.save_dir / f"snapshot_{now_stamp()}.jpg"
                    cv2.imwrite(str(shot_path), frame)
                    print(f"Saved snapshot: {shot_path}")
                    last_snapshot_at = now

            if args.save_video:
                should_record = person_present or ((now - last_seen_at) <= args.video_stop_delay)
                if should_record and writer is None:
                    writer_path = args.save_dir / f"clip_{now_stamp()}.mp4"
                    writer = create_video_writer(writer_path, fps, width, height)
                    print(f"Started clip: {writer_path}")

                if writer is not None:
                    writer.write(frame)

                if (not should_record) and writer is not None:
                    writer.release()
                    print(f"Stopped clip: {writer_path}")
                    writer = None
                    writer_path = None

            if args.display:
                cv2.imshow("YOLO Webcam Person Detection", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break

            if args.max_duration > 0 and (now - start_time) >= args.max_duration:
                print("Reached max duration, stopping.")
                break

    finally:
        if writer is not None:
            writer.release()
        if db_store is not None:
            db_store.close()
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
