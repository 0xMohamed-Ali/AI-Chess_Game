"""
database.py — SQLite persistence layer
Tables: games, moves, ai_learning_state
"""
import sqlite3
import json
import os
from datetime import datetime
from typing import Optional, List, Dict, Any

DB_PATH = "chess_ai.db"


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create tables if they don't exist."""
    with get_connection() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS games (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            start_time      TEXT    NOT NULL,
            end_time        TEXT,
            result          TEXT,           -- 'player_win' | 'ai_win' | 'draw'
            player_color    TEXT    NOT NULL, -- 'white' | 'black'
            ai_depth        INTEGER NOT NULL,
            total_moves     INTEGER DEFAULT 0,
            duration_sec    REAL    DEFAULT 0,
            player_avg_time REAL    DEFAULT 0,
            ai_avg_time     REAL    DEFAULT 0,
            player_captures INTEGER DEFAULT 0,
            ai_captures     INTEGER DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS moves (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            game_id      INTEGER NOT NULL,
            move_number  INTEGER NOT NULL,
            move_san     TEXT    NOT NULL,
            move_uci     TEXT    NOT NULL,
            fen_before   TEXT    NOT NULL,
            time_taken   REAL    NOT NULL,
            is_capture   INTEGER DEFAULT 0,  -- 1 = capture move
            is_check     INTEGER DEFAULT 0,  -- 1 = gives check
            is_player    INTEGER NOT NULL,   -- 1 = player, 0 = AI
            FOREIGN KEY (game_id) REFERENCES games(id)
        );

        -- Single-row table that stores the AI's entire learned state as JSON.
        -- id is always 1 (enforced by CHECK constraint + UPSERT).
        CREATE TABLE IF NOT EXISTS ai_learning_state (
            id         INTEGER PRIMARY KEY CHECK (id = 1),
            state_json TEXT    NOT NULL,
            updated_at TEXT    NOT NULL
        );
        """)


# ── Game CRUD ─────────────────────────────────────────────────────────────────

def create_game(player_color: str, ai_depth: int) -> int:
    """Insert a new game row and return its id."""
    with get_connection() as conn:
        cur = conn.execute(
            "INSERT INTO games (start_time, player_color, ai_depth) VALUES (?, ?, ?)",
            (datetime.utcnow().isoformat(), player_color, ai_depth),
        )
        return cur.lastrowid


def finish_game(
    game_id: int,
    result: str,
    total_moves: int,
    duration_sec: float,
    player_avg_time: float,
    ai_avg_time: float,
    player_captures: int,
    ai_captures: int,
):
    with get_connection() as conn:
        conn.execute(
            """UPDATE games
               SET end_time=?, result=?, total_moves=?, duration_sec=?,
                   player_avg_time=?, ai_avg_time=?,
                   player_captures=?, ai_captures=?
               WHERE id=?""",
            (
                datetime.utcnow().isoformat(),
                result,
                total_moves,
                duration_sec,
                player_avg_time,
                ai_avg_time,
                player_captures,
                ai_captures,
                game_id,
            ),
        )


# ── Move CRUD ─────────────────────────────────────────────────────────────────

def record_move(
    game_id: int,
    move_number: int,
    move_san: str,
    move_uci: str,
    fen_before: str,
    time_taken: float,
    is_capture: bool,
    is_check: bool,
    is_player: bool,
):
    with get_connection() as conn:
        conn.execute(
            """INSERT INTO moves
               (game_id, move_number, move_san, move_uci, fen_before,
                time_taken, is_capture, is_check, is_player)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (
                game_id,
                move_number,
                move_san,
                move_uci,
                fen_before,
                time_taken,
                int(is_capture),
                int(is_check),
                int(is_player),
            ),
        )


# ── AI Learning State ─────────────────────────────────────────────────────────

def save_ai_learning_state(state: dict) -> None:
    """
    Persist the AI's complete learned state (weights, depth, opening book,
    position memory, player model) to the database.

    Uses UPSERT so there is always exactly one row (id = 1).
    This is called after every game ends so learning survives Python restarts.
    """
    try:
        state_json = json.dumps(state, ensure_ascii=False)
        with get_connection() as conn:
            conn.execute(
                """INSERT INTO ai_learning_state (id, state_json, updated_at)
                   VALUES (1, ?, ?)
                   ON CONFLICT(id) DO UPDATE
                     SET state_json = excluded.state_json,
                         updated_at = excluded.updated_at""",
                (state_json, datetime.utcnow().isoformat()),
            )
    except Exception as exc:
        print(f"[DB] Warning: could not save AI learning state: {exc}")


def load_ai_learning_state() -> Optional[dict]:
    """
    Load the AI's learned state from the database.

    Returns None if no state has been saved yet (first-ever run).
    Gracefully returns None on any error so the AI simply starts fresh.
    """
    try:
        with get_connection() as conn:
            row = conn.execute(
                "SELECT state_json FROM ai_learning_state WHERE id = 1"
            ).fetchone()
        if row is None:
            return None
        state = json.loads(row["state_json"])
        print(f"[DB] Loaded AI learning state — "
              f"games_learned={state.get('total_games', 0)}, "
              f"depth={state.get('current_depth', '?')}, "
              f"book_positions={len(state.get('opening_book', {}))}, "
              f"pos_memory={len(state.get('winning_positions', {}))}")
        return state
    except Exception as exc:
        print(f"[DB] Warning: could not load AI learning state: {exc}")
        return None


# ── Query helpers ─────────────────────────────────────────────────────────────

def fetch_all_games() -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM games WHERE result IS NOT NULL ORDER BY id DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def fetch_game_moves(game_id: int) -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM moves WHERE game_id=? ORDER BY move_number",
            (game_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def fetch_player_summary() -> Dict[str, Any]:
    """Aggregate stats across all finished games."""
    with get_connection() as conn:
        row = conn.execute(
            """SELECT
                COUNT(*)                                        AS total_games,
                SUM(CASE WHEN result='player_win' THEN 1 END)  AS wins,
                SUM(CASE WHEN result='ai_win'     THEN 1 END)  AS losses,
                SUM(CASE WHEN result='draw'       THEN 1 END)  AS draws,
                AVG(player_avg_time)                            AS avg_move_time,
                AVG(duration_sec)                               AS avg_duration,
                AVG(total_moves)                                AS avg_moves,
                AVG(CAST(player_captures AS REAL) /
                    NULLIF(total_moves/2,0))                    AS avg_capture_rate
               FROM games WHERE result IS NOT NULL"""
        ).fetchone()
    return dict(row) if row else {}


def fetch_recent_player_times(n: int = 5) -> List[float]:
    """Return the last N player_avg_time values."""
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT player_avg_time FROM games WHERE result IS NOT NULL "
            "ORDER BY id DESC LIMIT ?",
            (n,),
        ).fetchall()
    return [r["player_avg_time"] for r in rows if r["player_avg_time"] is not None]


def fetch_recent_capture_rate(n: int = 5) -> float:
    """Return the average capture rate of the last N games."""
    with get_connection() as conn:
        row = conn.execute(
            """SELECT AVG(CAST(player_captures AS REAL) / NULLIF(total_moves/2,0))
               FROM (SELECT player_captures, total_moves FROM games
                     WHERE result IS NOT NULL ORDER BY id DESC LIMIT ?)""",
            (n,),
        ).fetchone()
    return row[0] or 0.0
