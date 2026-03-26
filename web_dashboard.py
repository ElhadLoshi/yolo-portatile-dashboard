import argparse
import datetime as dt
import sqlite3
import sys
import threading
import time
import webbrowser
from pathlib import Path

import cv2
from flask import Flask, Response, jsonify, request

from person_webcam_yolo import (
    AnalyticsStore,
    bbox_centroid,
    centroid_distance,
    distance_category,
    ensure_model,
    load_session,
    run_inference,
    side_of_line,
)


class LiveProcessor:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.lock = threading.RLock()
        self.running = False
        self.yolo_enabled = True
        self.worker = None

        self.frame_jpeg = None
        self.start_time = 0.0
        self.frame_idx = 0
        self.processed_idx = 0

        self.visible_people = 0
        self.entries_total = 0
        self.exits_total = 0
        self.dist_counts = {"near": 0, "medium": 0, "far": 0}

        self.tracks = {}
        self.next_track_id = 1

        self.session = None
        self.cap = None
        self.width = 0
        self.height = 0
        self.line_y = 0
        self.db_store = None
        self.capture_backend_name = "unknown"

    def _create_db_store(self) -> AnalyticsStore:
        self.args.db_path.parent.mkdir(parents=True, exist_ok=True)
        return AnalyticsStore(
            db_path=self.args.db_path,
            camera=self.args.camera,
            model=str(self.args.model),
            line_position=self.args.line_position,
        )

    def _open_capture(self):
        attempts = []
        if sys.platform.startswith("win"):
            attempts = [
                ("msmf", cv2.CAP_MSMF),
                ("dshow", cv2.CAP_DSHOW),
                ("any", cv2.CAP_ANY),
            ]
        else:
            attempts = [("any", cv2.CAP_ANY)]

        for name, backend in attempts:
            cap = cv2.VideoCapture(self.args.camera, backend)
            if cap.isOpened():
                self.capture_backend_name = name
                print(f"Camera opened with backend={name} index={self.args.camera}")
                return cap
            cap.release()

        return None

    def start(self) -> None:
        ensure_model(self.args.model, True)
        self.session = load_session(self.args.model)

        self.cap = self._open_capture()
        if self.cap is None or not self.cap.isOpened():
            raise RuntimeError(f"Could not open webcam index {self.args.camera}")

        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        self.line_y = int(self.height * self.args.line_position)

        if self.args.save_db:
            self.db_store = self._create_db_store()

        self.running = True
        self.start_time = time.time()
        self.worker = threading.Thread(target=self._loop, daemon=True)
        self.worker.start()

    def stop(self) -> None:
        self.running = False
        if self.worker is not None:
            self.worker.join(timeout=2.0)

        if self.db_store is not None:
            self.db_store.close()

        if self.cap is not None:
            self.cap.release()

    def _update_tracks(self, detections):
        used_detections = set()
        new_tracks = {}

        track_items = list(self.tracks.items())
        track_items.sort(key=lambda item: item[1]["last_seen"], reverse=True)

        for track_id, track in track_items:
            prev_centroid = track["centroid"]
            best_idx = -1
            best_dist = self.args.track_max_distance

            for det_idx, det in enumerate(detections):
                if det_idx in used_detections:
                    continue
                dist = centroid_distance(prev_centroid, bbox_centroid(det))
                if dist < best_dist:
                    best_dist = dist
                    best_idx = det_idx

            if best_idx >= 0:
                det = detections[best_idx]
                used_detections.add(best_idx)
                cx, cy = bbox_centroid(det)

                new_side = side_of_line(cy, self.line_y)
                prev_side = track["side"]
                last_cross = track["last_cross"]

                if prev_side != new_side and (self.processed_idx - last_cross) >= self.args.crossing_cooldown:
                    direction = "entry" if prev_side < new_side else "exit"
                    if direction == "entry":
                        self.entries_total += 1
                    else:
                        self.exits_total += 1

                    if self.db_store is not None:
                        self.db_store.add_crossing_event(
                            frame_idx=self.frame_idx,
                            direction=direction,
                            track_id=track_id,
                            confidence=float(det[4]),
                            distance_category=distance_category(det, self.height),
                            center_x=cx,
                            center_y=cy,
                        )

                    last_cross = self.processed_idx

                new_tracks[track_id] = {
                    "centroid": (cx, cy),
                    "side": new_side,
                    "last_seen": self.processed_idx,
                    "last_cross": last_cross,
                }
            else:
                missed = self.processed_idx - track["last_seen"]
                if missed <= self.args.track_max_missed:
                    new_tracks[track_id] = track

        for det_idx, det in enumerate(detections):
            if det_idx in used_detections:
                continue

            cx, cy = bbox_centroid(det)
            new_tracks[self.next_track_id] = {
                "centroid": (cx, cy),
                "side": side_of_line(cy, self.line_y),
                "last_seen": self.processed_idx,
                "last_cross": -10_000,
            }
            self.next_track_id += 1

        self.tracks = new_tracks

    def _loop(self) -> None:
        detections = []
        failed_reads = 0
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                failed_reads += 1
                if failed_reads >= 12:
                    print("WARNING: webcam read failed repeatedly, trying to reopen capture...")
                    try:
                        self.cap.release()
                    except Exception:
                        pass
                    self.cap = self._open_capture()
                    failed_reads = 0
                time.sleep(0.05)
                continue

            failed_reads = 0

            self.frame_idx += 1
            should_process = self.frame_idx % self.args.process_every == 0
            yolo_enabled = self.yolo_enabled

            if yolo_enabled and should_process:
                self.processed_idx += 1
                detections = run_inference(
                    self.session,
                    frame,
                    self.args.imgsz,
                    self.args.conf,
                    self.args.nms,
                )
                self._update_tracks(detections)

                near_count = 0
                medium_count = 0
                far_count = 0
                for det in detections:
                    cat = distance_category(det, self.height)
                    if cat == "near":
                        near_count += 1
                    elif cat == "medium":
                        medium_count += 1
                    else:
                        far_count += 1

                self.visible_people = len(detections)
                self.dist_counts = {
                    "near": near_count,
                    "medium": medium_count,
                    "far": far_count,
                }

                if self.db_store is not None:
                    if self.processed_idx % self.args.snapshot_interval_frames == 0:
                        self.db_store.add_snapshot(
                            frame_idx=self.frame_idx,
                            visible_people=self.visible_people,
                            entries_total=self.entries_total,
                            exits_total=self.exits_total,
                        )
                    if self.processed_idx % self.args.db_flush_interval == 0:
                        self.db_store.flush()
                    elif not yolo_enabled:
                      detections = []

            for x1, y1, x2, y2, conf in detections:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (30, 175, 84), 2)
                cv2.putText(
                    frame,
                    f"person {conf:.2f} {distance_category((x1, y1, x2, y2, conf), self.height)}",
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (20, 220, 90),
                    2,
                    cv2.LINE_AA,
                )

            cv2.line(frame, (0, self.line_y), (self.width, self.line_y), (255, 150, 0), 2)
            cv2.putText(
                frame,
                f"ENTRY {self.entries_total}  EXIT {self.exits_total}",
                (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 230, 120),
                2,
                cv2.LINE_AA,
            )

            ok_enc, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok_enc:
                continue

            with self.lock:
                self.frame_jpeg = buffer.tobytes()

    def get_stats(self) -> dict:
        with self.lock:
            uptime = max(0.0, time.time() - self.start_time)
            fps = self.processed_idx / max(1e-6, uptime)
            return {
                "visible_people": self.visible_people,
                "entries_total": self.entries_total,
                "exits_total": self.exits_total,
                "total_crossings": self.entries_total + self.exits_total,
                "yolo_enabled": self.yolo_enabled,
                "distance_counts": self.dist_counts.copy(),
                "uptime_seconds": uptime,
                "estimated_fps": fps,
                "frame_count": self.frame_idx,
                "processed_frames": self.processed_idx,
                "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
            }

    def set_yolo_enabled(self, enabled: bool) -> dict:
        with self.lock:
            self.yolo_enabled = bool(enabled)
            if not self.yolo_enabled:
                self.visible_people = 0
                self.dist_counts = {"near": 0, "medium": 0, "far": 0}
                self.tracks = {}
            return {
                "ok": True,
                "yolo_enabled": self.yolo_enabled,
                "message": "YOLO running" if self.yolo_enabled else "YOLO paused",
            }

    def get_frame_bytes(self):
        with self.lock:
            return self.frame_jpeg

    def get_settings(self) -> dict:
      with self.lock:
        return {
          "camera": int(self.args.camera),
          "model": str(self.args.model),
          "imgsz": int(self.args.imgsz),
          "conf": float(self.args.conf),
          "nms": float(self.args.nms),
          "process_every": int(self.args.process_every),
          "line_position": float(self.args.line_position),
          "track_max_distance": float(self.args.track_max_distance),
          "track_max_missed": int(self.args.track_max_missed),
          "crossing_cooldown": int(self.args.crossing_cooldown),
          "save_db": bool(self.args.save_db),
          "db_path": str(self.args.db_path),
          "db_flush_interval": int(self.args.db_flush_interval),
          "snapshot_interval_frames": int(self.args.snapshot_interval_frames),
          "restart_required_keys": ["camera", "model", "db_path", "host", "port"],
        }

    def apply_settings(self, payload: dict) -> dict:
      with self.lock:
        current = self.get_settings()
        restart_needed = []

        if "camera" in payload and int(payload["camera"]) != current["camera"]:
          restart_needed.append("camera")
        if "model" in payload and str(payload["model"]) != current["model"]:
          restart_needed.append("model")
        if "db_path" in payload and str(payload["db_path"]) != current["db_path"]:
          restart_needed.append("db_path")

        if restart_needed:
          return {
            "ok": False,
            "message": "These settings require restart to apply: " + ", ".join(restart_needed),
            "restart_required": restart_needed,
            "settings": current,
          }

        try:
          if "imgsz" in payload:
            value = int(payload["imgsz"])
            if value < 224:
              raise ValueError("imgsz must be >= 224")
            self.args.imgsz = value

          if "conf" in payload:
            value = float(payload["conf"])
            if not (0.0 <= value <= 1.0):
              raise ValueError("conf must be between 0 and 1")
            self.args.conf = value

          if "nms" in payload:
            value = float(payload["nms"])
            if not (0.0 <= value <= 1.0):
              raise ValueError("nms must be between 0 and 1")
            self.args.nms = value

          if "process_every" in payload:
            value = int(payload["process_every"])
            if value < 1:
              raise ValueError("process_every must be >= 1")
            self.args.process_every = value

          if "line_position" in payload:
            value = float(payload["line_position"])
            if not (0.0 <= value <= 1.0):
              raise ValueError("line_position must be between 0 and 1")
            self.args.line_position = value
            self.line_y = int(self.height * value)

          if "track_max_distance" in payload:
            value = float(payload["track_max_distance"])
            if value <= 0.0:
              raise ValueError("track_max_distance must be > 0")
            self.args.track_max_distance = value

          if "track_max_missed" in payload:
            value = int(payload["track_max_missed"])
            if value < 0:
              raise ValueError("track_max_missed must be >= 0")
            self.args.track_max_missed = value

          if "crossing_cooldown" in payload:
            value = int(payload["crossing_cooldown"])
            if value < 0:
              raise ValueError("crossing_cooldown must be >= 0")
            self.args.crossing_cooldown = value

          if "db_flush_interval" in payload:
            value = int(payload["db_flush_interval"])
            if value < 1:
              raise ValueError("db_flush_interval must be >= 1")
            self.args.db_flush_interval = value

          if "snapshot_interval_frames" in payload:
            value = int(payload["snapshot_interval_frames"])
            if value < 1:
              raise ValueError("snapshot_interval_frames must be >= 1")
            self.args.snapshot_interval_frames = value

          if "save_db" in payload:
            new_save_db = bool(payload["save_db"])
            if new_save_db and not self.args.save_db:
              self.args.save_db = True
              self.db_store = self._create_db_store()
            elif (not new_save_db) and self.args.save_db:
              self.args.save_db = False
              if self.db_store is not None:
                self.db_store.close()
                self.db_store = None

        except (TypeError, ValueError) as exc:
          return {
            "ok": False,
            "message": f"Invalid value: {exc}",
            "restart_required": [],
            "settings": self.get_settings(),
          }

        return {
          "ok": True,
          "message": "Settings applied",
          "restart_required": [],
          "settings": self.get_settings(),
        }


def build_html() -> str:
    return """
<!doctype html>
<html lang='en'>
<head>
  <meta charset='utf-8'>
  <meta name='viewport' content='width=device-width, initial-scale=1'>
  <title>YOLO Live Dashboard</title>
  <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=JetBrains+Mono:wght@500;700&display=swap');
    :root {
      --bg-a: #fff9ed;
      --bg-b: #e5f5f2;
      --panel: #ffffffcc;
      --line: #f0d7ae;
      --ink: #132630;
      --accent: #0a8f77;
      --accent-2: #f28f3b;
      --danger: #de4b4b;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: 'Space Grotesk', sans-serif;
      color: var(--ink);
      background: radial-gradient(circle at 10% 10%, #fff6dc 0%, transparent 45%), linear-gradient(135deg, var(--bg-a), var(--bg-b));
      min-height: 100vh;
      padding: 18px;
    }
    .shell {
      max-width: 1320px;
      margin: 0 auto;
      backdrop-filter: blur(6px);
      background: var(--panel);
      border: 1px solid #ffffff;
      border-radius: 18px;
      box-shadow: 0 20px 60px rgba(13, 46, 56, 0.12);
      overflow: hidden;
    }
    .head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 14px 20px;
      border-bottom: 1px solid var(--line);
      background: linear-gradient(90deg, #ffffff 0%, #f4fffb 100%);
    }
    .head h1 { margin: 0; font-size: 1.2rem; }
    .head a {
      text-decoration: none;
      font-weight: 700;
      color: var(--accent);
      border: 1px solid #b7e3d8;
      border-radius: 10px;
      padding: 6px 10px;
      background: #f5fffc;
    }
    .stamp { font-family: 'JetBrains Mono', monospace; font-size: .9rem; opacity: .75; }
    .top-actions {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      margin-right: 10px;
    }
    .btn {
      border: 1px solid #b7e3d8;
      border-radius: 10px;
      padding: 6px 10px;
      font-weight: 700;
      cursor: pointer;
      background: #f5fffc;
      color: var(--ink);
    }
    .btn.start { border-color: #9ddcc8; background: #ebfff8; }
    .btn.stop { border-color: #f0b9b9; background: #fff2f2; }
    .status-chip {
      border-radius: 999px;
      padding: 4px 10px;
      font-size: .8rem;
      font-weight: 700;
      font-family: 'JetBrains Mono', monospace;
      border: 1px solid #b7e3d8;
      background: #ebfff8;
      color: #0a8f77;
    }
    .status-chip.off {
      border-color: #f0b9b9;
      background: #fff2f2;
      color: #b33333;
    }
    .grid {
      display: grid;
      grid-template-columns: 1.45fr 1fr;
      gap: 0;
      min-height: 70vh;
    }
    .video-wrap {
      padding: 14px;
      border-right: 1px solid var(--line);
      background: linear-gradient(180deg, #f6fffc, #eef8ff);
    }
    .video-box {
      height: 100%;
      border-radius: 14px;
      overflow: hidden;
      border: 1px solid #cfe8e2;
      background: #000;
    }
    .video-box img { width: 100%; height: 100%; object-fit: contain; display: block; }
    .panel {
      padding: 14px;
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 12px;
      align-content: start;
    }
    .card {
      background: #fff;
      border: 1px solid #e7f1ef;
      border-radius: 12px;
      padding: 12px;
      min-height: 96px;
      box-shadow: 0 8px 22px rgba(13, 46, 56, 0.07);
    }
    .card h3 { margin: 0 0 8px; font-size: .85rem; opacity: .75; text-transform: uppercase; letter-spacing: .04em; }
    .value {
      font-family: 'JetBrains Mono', monospace;
      font-weight: 700;
      font-size: 1.7rem;
      line-height: 1;
    }
    .accent { color: var(--accent); }
    .accent2 { color: var(--accent-2); }
    .danger { color: var(--danger); }
    .wide { grid-column: 1 / -1; }
    .split3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-top: 6px; }
    .pill {
      border-radius: 10px;
      padding: 8px;
      text-align: center;
      background: #f3fbf8;
      border: 1px solid #d9efe8;
    }
    .pill small { display: block; opacity: .7; font-size: .72rem; }
    .pill b { font-family: 'JetBrains Mono', monospace; font-size: 1.2rem; }
    @media (max-width: 980px) {
      .grid { grid-template-columns: 1fr; }
      .video-wrap { border-right: 0; border-bottom: 1px solid var(--line); }
    }
  </style>
</head>
<body>
  <div class='shell'>
    <div class='head'>
      <h1>YOLO Live Dashboard</h1>
      <div>
        <span class='top-actions'>
          <button class='btn start' id='start-yolo' type='button'>Start YOLO</button>
          <button class='btn stop' id='stop-yolo' type='button'>Stop YOLO</button>
          <span class='status-chip' id='yolo-status'>RUNNING</span>
        </span>
        <a href='/history'>History</a>
        <a href='/settings'>Settings</a>
        <span class='stamp' id='stamp'>--</span>
      </div>
    </div>
    <div class='grid'>
      <section class='video-wrap'>
        <div class='video-box'><img src='/video_feed' alt='live feed'></div>
      </section>
      <section class='panel'>
        <article class='card'>
          <h3>Visible People</h3>
          <div class='value accent' id='visible'>0</div>
        </article>
        <article class='card'>
          <h3>Total Crossings</h3>
          <div class='value accent2' id='total_crossings'>0</div>
        </article>
        <article class='card'>
          <h3>Entry</h3>
          <div class='value accent' id='entries'>0</div>
        </article>
        <article class='card'>
          <h3>Exit</h3>
          <div class='value danger' id='exits'>0</div>
        </article>
        <article class='card wide'>
          <h3>Distance Distribution</h3>
          <div class='split3'>
            <div class='pill'><small>Near</small><b id='near'>0</b></div>
            <div class='pill'><small>Medium</small><b id='medium'>0</b></div>
            <div class='pill'><small>Far</small><b id='far'>0</b></div>
          </div>
        </article>
        <article class='card wide'>
          <h3>Runtime</h3>
          <div class='split3'>
            <div class='pill'><small>FPS</small><b id='fps'>0.0</b></div>
            <div class='pill'><small>Processed</small><b id='processed'>0</b></div>
            <div class='pill'><small>Uptime (s)</small><b id='uptime'>0</b></div>
          </div>
        </article>
      </section>
    </div>
  </div>
  <script>
    async function refreshStats() {
      try {
        const res = await fetch('/api/stats');
        const data = await res.json();
        document.getElementById('stamp').textContent = data.timestamp;
        document.getElementById('visible').textContent = data.visible_people;
        document.getElementById('entries').textContent = data.entries_total;
        document.getElementById('exits').textContent = data.exits_total;
        document.getElementById('total_crossings').textContent = data.total_crossings;
        document.getElementById('near').textContent = data.distance_counts.near;
        document.getElementById('medium').textContent = data.distance_counts.medium;
        document.getElementById('far').textContent = data.distance_counts.far;
        document.getElementById('fps').textContent = data.estimated_fps.toFixed(1);
        document.getElementById('processed').textContent = data.processed_frames;
        document.getElementById('uptime').textContent = Math.floor(data.uptime_seconds);
        const chip = document.getElementById('yolo-status');
        const on = Boolean(data.yolo_enabled);
        chip.textContent = on ? 'RUNNING' : 'PAUSED';
        chip.classList.toggle('off', !on);
      } catch (_) {}
    }

    async function controlYolo(enabled) {
      try {
        await fetch('/api/yolo/control', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ enabled })
        });
      } catch (_) {}
      refreshStats();
    }

    document.getElementById('start-yolo').addEventListener('click', () => controlYolo(true));
    document.getElementById('stop-yolo').addEventListener('click', () => controlYolo(false));
    refreshStats();
    setInterval(refreshStats, 900);
  </script>
</body>
</html>
"""


def load_history_data(db_path: Path, limit: int = 20) -> dict:
    if not db_path.exists():
        return {
            "ok": True,
            "summary": {
                "session_count": 0,
                "crossing_count": 0,
                "entries_total": 0,
                "exits_total": 0,
            },
            "distance_counts": {"near": 0, "medium": 0, "far": 0},
            "sessions": [],
            "events": [],
        }

    conn = sqlite3.connect(str(db_path))
    try:
        session_count = conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
        crossing_count = conn.execute("SELECT COUNT(*) FROM crossing_events").fetchone()[0]

        direction_rows = conn.execute(
            "SELECT direction, COUNT(*) FROM crossing_events GROUP BY direction"
        ).fetchall()
        direction_counts = {"entry": 0, "exit": 0}
        for direction, total in direction_rows:
            direction_counts[str(direction)] = int(total)

        distance_rows = conn.execute(
            "SELECT distance_category, COUNT(*) FROM crossing_events GROUP BY distance_category"
        ).fetchall()
        distance_counts = {"near": 0, "medium": 0, "far": 0}
        for category, total in distance_rows:
            distance_counts[str(category)] = int(total)

        sessions = conn.execute(
            """
            SELECT session_id, started_at, ended_at, camera_index, line_position,
                   COALESCE((SELECT COUNT(*) FROM crossing_events ce WHERE ce.session_id = s.session_id), 0) AS crossings,
                   COALESCE((SELECT COUNT(*) FROM crossing_events ce WHERE ce.session_id = s.session_id AND ce.direction = 'entry'), 0) AS entries,
                   COALESCE((SELECT COUNT(*) FROM crossing_events ce WHERE ce.session_id = s.session_id AND ce.direction = 'exit'), 0) AS exits
            FROM sessions s
            ORDER BY session_id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

        events = conn.execute(
            """
            SELECT event_time, direction, track_id, confidence, distance_category, frame_idx
            FROM crossing_events
            ORDER BY event_id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    finally:
        conn.close()

    return {
        "ok": True,
        "summary": {
            "session_count": int(session_count),
            "crossing_count": int(crossing_count),
            "entries_total": int(direction_counts.get("entry", 0)),
            "exits_total": int(direction_counts.get("exit", 0)),
        },
        "distance_counts": distance_counts,
        "sessions": [
            {
                "session_id": row[0],
                "started_at": row[1],
                "ended_at": row[2],
                "camera_index": row[3],
                "line_position": row[4],
                "crossings": row[5],
                "entries": row[6],
                "exits": row[7],
            }
            for row in sessions
        ],
        "events": [
            {
                "event_time": row[0],
                "direction": row[1],
                "track_id": row[2],
                "confidence": row[3],
                "distance_category": row[4],
                "frame_idx": row[5],
            }
            for row in events
        ],
    }


def build_history_html() -> str:
    return """
<!doctype html>
<html lang='en'>
<head>
  <meta charset='utf-8'>
  <meta name='viewport' content='width=device-width, initial-scale=1'>
  <title>YOLO History</title>
  <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=JetBrains+Mono:wght@500;700&display=swap');
    :root {
      --bg-a: #eef7ff;
      --bg-b: #fff4e8;
      --panel: #ffffffdd;
      --line: #d9e8e2;
      --ink: #132630;
      --accent: #0a8f77;
      --accent-2: #f28f3b;
      --danger: #de4b4b;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: 'Space Grotesk', sans-serif;
      color: var(--ink);
      background: linear-gradient(135deg, var(--bg-a), var(--bg-b));
      min-height: 100vh;
      padding: 18px;
    }
    .shell {
      max-width: 1380px;
      margin: 0 auto;
      background: var(--panel);
      border-radius: 18px;
      border: 1px solid #fff;
      overflow: hidden;
      box-shadow: 0 20px 60px rgba(13, 46, 56, 0.12);
    }
    .head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 14px 18px;
      border-bottom: 1px solid var(--line);
      background: linear-gradient(90deg, #ffffff 0%, #f4fffb 100%);
    }
    .head-nav { display: flex; gap: 8px; }
    .head a {
      text-decoration: none;
      font-weight: 700;
      color: var(--accent);
      border: 1px solid #b7e3d8;
      border-radius: 10px;
      padding: 6px 10px;
      background: #f5fffc;
    }
    .content { padding: 14px; }
    .cards {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 12px;
      margin-bottom: 14px;
    }
    .card {
      background: #fff;
      border: 1px solid #e7f1ef;
      border-radius: 12px;
      padding: 12px;
      box-shadow: 0 8px 22px rgba(13, 46, 56, 0.07);
    }
    .card h3 { margin: 0 0 8px; font-size: .85rem; opacity: .75; text-transform: uppercase; }
    .value { font-family: 'JetBrains Mono', monospace; font-size: 1.7rem; font-weight: 700; }
    .grid { display: grid; grid-template-columns: 1.2fr 1fr; gap: 12px; }
    table { width: 100%; border-collapse: collapse; }
    th, td { text-align: left; padding: 10px 8px; border-bottom: 1px solid #eef4f2; font-size: .92rem; }
    th { font-size: .82rem; text-transform: uppercase; opacity: .72; }
    .mono { font-family: 'JetBrains Mono', monospace; }
    .pill-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
    .pill { border-radius: 10px; padding: 10px; text-align: center; background: #f3fbf8; border: 1px solid #d9efe8; }
    .empty { opacity: .7; padding: 12px 0; }
    @media (max-width: 1080px) {
      .cards { grid-template-columns: repeat(2, 1fr); }
      .grid { grid-template-columns: 1fr; }
    }
    @media (max-width: 680px) {
      .cards { grid-template-columns: 1fr; }
      .pill-row { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <div class='shell'>
    <div class='head'>
      <h1>History</h1>
      <div class='head-nav'>
        <a href='/'>Dashboard</a>
        <a href='/settings'>Settings</a>
      </div>
    </div>
    <div class='content'>
      <section class='cards'>
        <article class='card'><h3>Total Sessions</h3><div class='value' id='session-count'>0</div></article>
        <article class='card'><h3>Total Crossings</h3><div class='value' id='crossing-count'>0</div></article>
        <article class='card'><h3>Total Entries</h3><div class='value' id='entries-total'>0</div></article>
        <article class='card'><h3>Total Exits</h3><div class='value' id='exits-total'>0</div></article>
      </section>
      <section class='card' style='margin-bottom: 14px;'>
        <h3>Distance Breakdown</h3>
        <div class='pill-row'>
          <div class='pill'><div>Near</div><div class='value' id='dist-near'>0</div></div>
          <div class='pill'><div>Medium</div><div class='value' id='dist-medium'>0</div></div>
          <div class='pill'><div>Far</div><div class='value' id='dist-far'>0</div></div>
        </div>
      </section>
      <section class='grid'>
        <article class='card'>
          <h3>Recent Sessions</h3>
          <div id='sessions-wrap'></div>
        </article>
        <article class='card'>
          <h3>Recent Crossing Events</h3>
          <div id='events-wrap'></div>
        </article>
      </section>
    </div>
  </div>
  <script>
    function renderTable(containerId, columns, rows, emptyText) {
      const root = document.getElementById(containerId);
      if (!rows.length) {
        root.innerHTML = `<div class="empty">${emptyText}</div>`;
        return;
      }
      const thead = columns.map(col => `<th>${col.label}</th>`).join('');
      const tbody = rows.map(row => `<tr>${columns.map(col => `<td class="${col.className || ''}">${row[col.key] ?? ''}</td>`).join('')}</tr>`).join('');
      root.innerHTML = `<table><thead><tr>${thead}</tr></thead><tbody>${tbody}</tbody></table>`;
    }

    async function loadHistory() {
      const res = await fetch('/api/history');
      const data = await res.json();

      document.getElementById('session-count').textContent = data.summary.session_count;
      document.getElementById('crossing-count').textContent = data.summary.crossing_count;
      document.getElementById('entries-total').textContent = data.summary.entries_total;
      document.getElementById('exits-total').textContent = data.summary.exits_total;
      document.getElementById('dist-near').textContent = data.distance_counts.near;
      document.getElementById('dist-medium').textContent = data.distance_counts.medium;
      document.getElementById('dist-far').textContent = data.distance_counts.far;

      renderTable('sessions-wrap', [
        { key: 'session_id', label: 'ID', className: 'mono' },
        { key: 'started_at', label: 'Started', className: 'mono' },
        { key: 'ended_at', label: 'Ended', className: 'mono' },
        { key: 'crossings', label: 'Crossings', className: 'mono' },
        { key: 'entries', label: 'Entry', className: 'mono' },
        { key: 'exits', label: 'Exit', className: 'mono' }
      ], data.sessions, 'No saved sessions yet.');

      renderTable('events-wrap', [
        { key: 'event_time', label: 'Time', className: 'mono' },
        { key: 'direction', label: 'Direction' },
        { key: 'track_id', label: 'Track', className: 'mono' },
        { key: 'confidence', label: 'Conf', className: 'mono' },
        { key: 'distance_category', label: 'Distance' },
        { key: 'frame_idx', label: 'Frame', className: 'mono' }
      ], data.events.map(item => ({ ...item, confidence: Number(item.confidence).toFixed(2) })), 'No crossing events yet.');
    }

    loadHistory();
  </script>
</body>
</html>
"""


def build_settings_html() -> str:
    return """
<!doctype html>
<html lang='en'>
<head>
  <meta charset='utf-8'>
  <meta name='viewport' content='width=device-width, initial-scale=1'>
  <title>YOLO Settings</title>
  <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=JetBrains+Mono:wght@500;700&display=swap');
    :root {
      --bg-a: #f4fbff;
      --bg-b: #fff5e9;
      --ink: #132630;
      --accent: #0a8f77;
      --warn: #d97c2b;
      --ok: #0a8f77;
      --panel: #ffffff;
      --line: #d8ebe5;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: 'Space Grotesk', sans-serif;
      color: var(--ink);
      background: linear-gradient(140deg, var(--bg-a), var(--bg-b));
      min-height: 100vh;
      padding: 18px;
    }
    .shell {
      max-width: 1120px;
      margin: 0 auto;
      background: #ffffffdd;
      border: 1px solid #ffffff;
      border-radius: 18px;
      overflow: hidden;
      box-shadow: 0 20px 60px rgba(13, 46, 56, 0.12);
    }
    .head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 14px 18px;
      border-bottom: 1px solid var(--line);
      background: linear-gradient(90deg, #ffffff 0%, #f4fffb 100%);
    }
    .head a {
      text-decoration: none;
      font-weight: 700;
      color: var(--accent);
      border: 1px solid #b7e3d8;
      border-radius: 10px;
      padding: 6px 10px;
      background: #f5fffc;
    }
    .wrap {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 14px;
      padding: 14px;
    }
    .card {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 12px;
    }
    .card h2 { margin: 0 0 10px; font-size: 1.05rem; }
    .grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
    }
    label {
      display: block;
      font-weight: 600;
      margin-bottom: 4px;
      font-size: .92rem;
    }
    small { opacity: .72; display: block; margin-top: 3px; }
    input, select {
      width: 100%;
      border: 1px solid #c8ded8;
      border-radius: 9px;
      padding: 8px 10px;
      font: inherit;
      background: #fcfffe;
    }
    .wide { grid-column: 1 / -1; }
    .tips {
      border-left: 4px solid var(--warn);
      background: #fff6ef;
      padding: 10px;
      border-radius: 8px;
      font-size: .94rem;
    }
    ul { margin: 8px 0; padding-left: 18px; }
    .actions {
      display: flex;
      gap: 10px;
      margin-top: 10px;
    }
    button {
      border: 0;
      background: var(--accent);
      color: #fff;
      padding: 10px 14px;
      border-radius: 10px;
      font-weight: 700;
      cursor: pointer;
    }
    .ghost {
      background: #fff;
      color: var(--ink);
      border: 1px solid #c8ded8;
    }
    .msg {
      margin-top: 8px;
      font-family: 'JetBrains Mono', monospace;
      color: var(--ok);
      min-height: 1.3em;
    }
    @media (max-width: 980px) {
      .wrap { grid-template-columns: 1fr; }
      .grid { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <div class='shell'>
    <div class='head'>
      <h1>Settings</h1>
      <div style='display:flex; gap:8px;'>
        <a href='/'>Dashboard</a>
        <a href='/history'>History</a>
      </div>
    </div>
    <div class='wrap'>
      <section class='card'>
        <h2>Runtime Settings</h2>
        <div class='grid'>
          <div>
            <label for='imgsz'>Input Size (imgsz)</label>
            <input id='imgsz' type='number' min='224' step='32'>
            <small>Lower value => more FPS, but less detail.</small>
          </div>
          <div>
            <label for='process_every'>Process Every N Frames</label>
            <input id='process_every' type='number' min='1' step='1'>
            <small>Higher value => more FPS and lower CPU usage.</small>
          </div>
          <div>
            <label for='conf'>Confidence Threshold</label>
            <input id='conf' type='number' min='0' max='1' step='0.01'>
            <small>Higher value can reduce boxes and processing cost.</small>
          </div>
          <div>
            <label for='nms'>NMS IoU Threshold</label>
            <input id='nms' type='number' min='0' max='1' step='0.01'>
            <small>Adjust overlap suppression aggressiveness.</small>
          </div>
          <div>
            <label for='line_position'>Line Position (0..1)</label>
            <input id='line_position' type='number' min='0' max='1' step='0.01'>
            <small>Counting line vertical position.</small>
          </div>
          <div>
            <label for='track_max_distance'>Track Max Distance</label>
            <input id='track_max_distance' type='number' min='1' step='1'>
            <small>Higher value tracks faster movement.</small>
          </div>
          <div>
            <label for='track_max_missed'>Track Max Missed</label>
            <input id='track_max_missed' type='number' min='0' step='1'>
            <small>How long to keep lost tracks.</small>
          </div>
          <div>
            <label for='crossing_cooldown'>Crossing Cooldown</label>
            <input id='crossing_cooldown' type='number' min='0' step='1'>
            <small>Avoids duplicate crossing events.</small>
          </div>
          <div>
            <label for='db_flush_interval'>DB Flush Interval</label>
            <input id='db_flush_interval' type='number' min='1' step='1'>
            <small>Lower value writes to DB more often.</small>
          </div>
          <div>
            <label for='snapshot_interval_frames'>Snapshot Interval</label>
            <input id='snapshot_interval_frames' type='number' min='1' step='1'>
            <small>Frames between aggregate DB snapshots.</small>
          </div>
          <div>
            <label for='save_db'>Save DB</label>
            <select id='save_db'>
              <option value='true'>Enabled</option>
              <option value='false'>Disabled</option>
            </select>
            <small>Disable to maximize throughput.</small>
          </div>
          <div class='wide'>
            <label for='camera'>Camera Index (restart required)</label>
            <input id='camera' type='number' min='0' step='1'>
            <small>Changing camera/model/db path requires app restart.</small>
          </div>
          <div class='wide'>
            <label for='model'>Model Path (restart required)</label>
            <input id='model' type='text'>
          </div>
          <div class='wide'>
            <label for='db_path'>DB Path (restart required)</label>
            <input id='db_path' type='text'>
          </div>
        </div>
        <div class='actions'>
          <button id='apply'>Apply Settings</button>
          <button id='reload' class='ghost'>Reload From Server</button>
        </div>
        <div id='msg' class='msg'></div>
      </section>

      <section class='card'>
        <h2>How to Get More FPS</h2>
        <div class='tips'>
          Start with these changes in this exact order:
          <ul>
            <li>Increase <b>Process Every N Frames</b>: from 2 to 3 or 4.</li>
            <li>Lower <b>Input Size</b>: from 640 to 512 (or 448).</li>
            <li>Disable <b>Save DB</b> if analytics writes are not needed.</li>
            <li>Raise <b>Confidence</b> slightly (for example 0.45 to 0.55).</li>
          </ul>
          Expected effect: less CPU load and higher FPS, with some loss in detection granularity.
        </div>
      </section>
    </div>
  </div>
  <script>
    const ids = [
      'camera', 'model', 'imgsz', 'conf', 'nms', 'process_every', 'line_position',
      'track_max_distance', 'track_max_missed', 'crossing_cooldown', 'save_db',
      'db_path', 'db_flush_interval', 'snapshot_interval_frames'
    ];

    function getPayload() {
      const payload = {};
      payload.camera = Number(document.getElementById('camera').value);
      payload.model = document.getElementById('model').value;
      payload.imgsz = Number(document.getElementById('imgsz').value);
      payload.conf = Number(document.getElementById('conf').value);
      payload.nms = Number(document.getElementById('nms').value);
      payload.process_every = Number(document.getElementById('process_every').value);
      payload.line_position = Number(document.getElementById('line_position').value);
      payload.track_max_distance = Number(document.getElementById('track_max_distance').value);
      payload.track_max_missed = Number(document.getElementById('track_max_missed').value);
      payload.crossing_cooldown = Number(document.getElementById('crossing_cooldown').value);
      payload.save_db = document.getElementById('save_db').value === 'true';
      payload.db_path = document.getElementById('db_path').value;
      payload.db_flush_interval = Number(document.getElementById('db_flush_interval').value);
      payload.snapshot_interval_frames = Number(document.getElementById('snapshot_interval_frames').value);
      return payload;
    }

    function fillForm(data) {
      for (const key of ids) {
        const el = document.getElementById(key);
        if (!el) continue;
        if (key === 'save_db') {
          el.value = data[key] ? 'true' : 'false';
        } else {
          el.value = data[key];
        }
      }
    }

    async function loadSettings() {
      const res = await fetch('/api/settings');
      const data = await res.json();
      fillForm(data.settings);
      document.getElementById('msg').textContent = 'Settings loaded';
    }

    async function applySettings() {
      const payload = getPayload();
      const res = await fetch('/api/settings', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      const data = await res.json();
      fillForm(data.settings);
      document.getElementById('msg').textContent = data.message;
      document.getElementById('msg').style.color = data.ok ? '#0a8f77' : '#d33939';
    }

    document.getElementById('apply').addEventListener('click', applySettings);
    document.getElementById('reload').addEventListener('click', loadSettings);
    loadSettings();
  </script>
</body>
</html>
"""


def create_app(processor: LiveProcessor) -> Flask:
    app = Flask(__name__)

    @app.get("/")
    def index():
        return build_html()

    @app.get("/api/stats")
    def api_stats():
        return jsonify(processor.get_stats())

    @app.get("/settings")
    def settings_page():
      return build_settings_html()

    @app.get("/history")
    def history_page():
        return build_history_html()

    @app.get("/api/settings")
    def api_settings_get():
      return jsonify({"ok": True, "settings": processor.get_settings()})

    @app.get("/api/history")
    def api_history():
        return jsonify(load_history_data(processor.args.db_path))

    @app.post("/api/settings")
    def api_settings_post():
      payload = request.get_json(silent=True) or {}
      result = processor.apply_settings(payload)
      return jsonify(result)

    @app.post("/api/yolo/control")
    def api_yolo_control():
      payload = request.get_json(silent=True) or {}
      enabled = bool(payload.get("enabled", True))
      return jsonify(processor.set_yolo_enabled(enabled))

    @app.get("/video_feed")
    def video_feed():
        def stream():
            while True:
                frame = processor.get_frame_bytes()
                if frame is None:
                    time.sleep(0.05)
                    continue

                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
                )
                time.sleep(0.02)

        return Response(stream(), mimetype="multipart/x-mixed-replace; boundary=frame")

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Web dashboard with live feed and live analytics")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Dashboard host")
    parser.add_argument("--port", type=int, default=8080, help="Dashboard port")
    parser.add_argument(
      "--open-browser",
      action=argparse.BooleanOptionalAction,
      default=True,
      help="Open browser automatically on startup",
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index")
    parser.add_argument("--model", type=Path, default=Path("models") / "yolo11n.onnx", help="Model path")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--conf", type=float, default=0.45, help="Confidence threshold")
    parser.add_argument("--nms", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--process-every", type=int, default=2, help="Inference every N frames")
    parser.add_argument("--line-position", type=float, default=0.5, help="Line position ratio 0-1")
    parser.add_argument("--track-max-distance", type=float, default=80.0, help="Track match distance")
    parser.add_argument("--track-max-missed", type=int, default=12, help="Track max missed frames")
    parser.add_argument("--crossing-cooldown", type=int, default=8, help="Crossing cooldown")
    parser.add_argument("--save-db", action=argparse.BooleanOptionalAction, default=True, help="Save to sqlite")
    parser.add_argument("--db-path", type=Path, default=Path("analytics.db"), help="SQLite DB path")
    parser.add_argument("--db-flush-interval", type=int, default=20, help="DB flush every N processed frames")
    parser.add_argument("--snapshot-interval-frames", type=int, default=15, help="DB snapshot interval")
    return parser.parse_args()


def main() -> int:
  processor = None
  try:
    args = parse_args()

    if args.process_every < 1:
      print("ERROR: --process-every must be >= 1")
      return 2
    if not (0.0 <= args.line_position <= 1.0):
      print("ERROR: --line-position must be between 0 and 1")
      return 2

    processor = LiveProcessor(args)
    processor.start()

    app = create_app(processor)
    url = f"http://{args.host}:{args.port}"
    print(f"Dashboard available at {url}")

    if args.open_browser:
      threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    app.run(host=args.host, port=args.port, debug=False, threaded=True)
    return 0
  except Exception as exc:
    print(f"ERROR: {exc}")
    if getattr(sys, "frozen", False):
      try:
        input("Press Enter to close...")
      except EOFError:
        pass
    return 1
  finally:
    if processor is not None:
      processor.stop()


if __name__ == "__main__":
    raise SystemExit(main())
