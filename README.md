# YOLO Webcam Person Analytics

Real-time person detection from your PC webcam using YOLO11 ONNX on CPU.

## What it does

- Detects only the `person` class
- Shows live webcam preview with bounding boxes
- Counts people crossing a virtual horizontal line
- Splits crossings into `ENTRY` and `EXIT`
- Adds coarse distance category for each person: `near`, `medium`, `far`
- Stores analytics in a local SQLite database (`analytics.db` by default)
- Can still save snapshots and video clips while people are visible

## Run

From this folder, run:

```powershell
.\.venv\Scripts\python.exe person_webcam_yolo.py --display --save-snapshots --save-video --save-db
```

Press `q` in the preview window to stop.

## Useful options

```powershell
# Change webcam index
.\.venv\Scripts\python.exe person_webcam_yolo.py --camera 1

# Better speed on CPU
.\.venv\Scripts\python.exe person_webcam_yolo.py --process-every 3 --imgsz 512

# Move counting line (0.0 = top, 1.0 = bottom)
.\.venv\Scripts\python.exe person_webcam_yolo.py --line-position 0.6

# Tune tracking sensitivity for line crossing
.\.venv\Scripts\python.exe person_webcam_yolo.py --track-max-distance 100 --crossing-cooldown 10

# Change database file path
.\.venv\Scripts\python.exe person_webcam_yolo.py --db-path .\data\analytics.db

# Disable DB writes
.\.venv\Scripts\python.exe person_webcam_yolo.py --no-save-db
```

## Database schema

Default file: `analytics.db`

Tables:

- `sessions`: run metadata (`started_at`, `ended_at`, camera, model, line position)
- `crossing_events`: one row per crossing event (`entry` or `exit`) with timestamp, track id, confidence, distance category, centroid
- `count_snapshots`: periodic aggregate snapshots (`visible_people`, total entries, total exits)

## Quick SQLite checks

```powershell
sqlite3 .\analytics.db "SELECT session_id, started_at, ended_at FROM sessions ORDER BY session_id DESC LIMIT 5;"
sqlite3 .\analytics.db "SELECT direction, COUNT(*) FROM crossing_events GROUP BY direction;"
sqlite3 .\analytics.db "SELECT distance_category, COUNT(*) FROM crossing_events GROUP BY distance_category;"
```

## Easy report viewer

You can view a compact report without writing SQL:

```powershell
.\.venv\Scripts\python.exe .\view_analytics.py --db .\analytics.db --limit 10
```

This shows:

- recent sessions
- crossing totals by direction (`entry` / `exit`)
- crossing totals by distance category (`near` / `medium` / `far`)
- latest crossing events

## Web dashboard (live feed + live data)

Launch the modern browser dashboard:

```powershell
.\.venv\Scripts\python.exe .\web_dashboard.py --host 127.0.0.1 --port 8080
```

Or run the generated Windows executable:

```powershell
.\dist\yolo_dashboard.exe --host 127.0.0.1 --port 8080
```

Then open:

- `http://127.0.0.1:8080`

The dashboard shows:

- live webcam feed (with boxes and counting line)
- `Start YOLO` / `Stop YOLO` buttons: pause/resume detection without closing the page
- live counters (`visible`, `entry`, `exit`, `total crossings`)
- live distance split (`near`, `medium`, `far`)
- runtime info (`fps`, processed frames, uptime)
- settings page at `http://127.0.0.1:8080/settings` to edit all parameters with FPS-oriented tips
- history page at `http://127.0.0.1:8080/history` with organized past sessions and crossing events

You can use the same tuning flags as the CLI detector, for example:

```powershell
.\.venv\Scripts\python.exe .\web_dashboard.py --camera 1 --process-every 3 --imgsz 512 --line-position 0.6
```

## Files

- `models/yolo11n.onnx`: downloaded automatically on first run
- `captures/`: snapshots and clips
- `analytics.db`: local SQLite analytics database
- `view_analytics.py`: quick console report for database data
- `web_dashboard.py`: browser UI for live feed and live analytics

## Notes for your hardware

On an i5 10th gen CPU, start with:

- `--imgsz 640`
- `--process-every 2` (or `3` if you want smoother thermal behavior)

If FPS drops, lower `--imgsz` to `512` before changing other options.
