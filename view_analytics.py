import argparse
import sqlite3
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="View YOLO analytics from SQLite.")
    parser.add_argument("--db", type=Path, default=Path("analytics.db"), help="Path to analytics database.")
    parser.add_argument("--limit", type=int, default=10, help="How many recent rows to show.")
    return parser.parse_args()


def print_sessions(conn: sqlite3.Connection, limit: int) -> None:
    rows = conn.execute(
        """
        SELECT session_id, started_at, ended_at, camera_index, model_path, line_position
        FROM sessions
        ORDER BY session_id DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()

    print("\nRecent sessions")
    print("session_id | started_at           | ended_at             | camera | line")
    print("-" * 78)
    for session_id, started_at, ended_at, camera_index, _model_path, line_pos in rows:
        print(f"{session_id:9d} | {started_at:20s} | {str(ended_at):20s} | {camera_index:6d} | {line_pos:.2f}")


def print_direction_stats(conn: sqlite3.Connection) -> None:
    rows = conn.execute(
        """
        SELECT direction, COUNT(*)
        FROM crossing_events
        GROUP BY direction
        ORDER BY direction
        """
    ).fetchall()

    print("\nCrossings by direction")
    print("direction | total")
    print("-" * 20)
    if not rows:
        print("(no rows)")
        return

    for direction, total in rows:
        print(f"{direction:9s} | {total}")


def print_distance_stats(conn: sqlite3.Connection) -> None:
    rows = conn.execute(
        """
        SELECT distance_category, COUNT(*)
        FROM crossing_events
        GROUP BY distance_category
        ORDER BY distance_category
        """
    ).fetchall()

    print("\nCrossings by distance")
    print("category | total")
    print("-" * 20)
    if not rows:
        print("(no rows)")
        return

    for category, total in rows:
        print(f"{category:8s} | {total}")


def print_recent_events(conn: sqlite3.Connection, limit: int) -> None:
    rows = conn.execute(
        """
        SELECT event_time, direction, track_id, confidence, distance_category
        FROM crossing_events
        ORDER BY event_id DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()

    print("\nRecent crossing events")
    print("time                 | direction | track | conf  | distance")
    print("-" * 66)
    if not rows:
        print("(no rows)")
        return

    for event_time, direction, track_id, confidence, distance_category in rows:
        print(f"{event_time:20s} | {direction:9s} | {track_id:5d} | {confidence:0.2f} | {distance_category}")


def main() -> int:
    args = parse_args()
    if not args.db.exists():
        print(f"Database not found: {args.db}")
        return 1

    conn = sqlite3.connect(str(args.db))
    try:
        print_sessions(conn, args.limit)
        print_direction_stats(conn)
        print_distance_stats(conn)
        print_recent_events(conn, args.limit)
    finally:
        conn.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
