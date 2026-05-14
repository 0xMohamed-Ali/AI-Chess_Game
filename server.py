"""
server.py — Flask backend for Adaptive AI Chess
Run:  python server.py
Then open http://localhost:5000

Changes from v1
───────────────
• api_start()  : loads persisted AI learning state from DB before each game
• _do_finish() : calls ai.learn() then saves updated state back to DB
• _board_state(): exposes new learning metrics (depth, opening book size,
                  position memory, streak, learned style) to the frontend
"""
from flask import Flask, jsonify, request, session, render_template
import chess, uuid, time, os

import database as db
from chess_engine import ChessGame
from ai_engine    import AdaptiveChessAI

app = Flask(__name__)
app.secret_key = os.urandom(24)

db.init_db()

# ── In-memory game store (keyed by session id) ────────────────────────────────
GAMES: dict = {}


def _get_session() -> dict:
    sid = session.get("sid")
    if not sid or sid not in GAMES:
        sid = str(uuid.uuid4())
        session["sid"] = sid
        GAMES[sid] = {
            "game":         ChessGame(),
            "ai":           AdaptiveChessAI("Medium"),
            "game_id":      None,
            "player_color": chess.WHITE,
            "game_active":  False,
            "difficulty":   "Medium",
        }
    return GAMES[sid]


def _player_color_chess(s: dict) -> chess.Color:
    return s["player_color"]

def _ai_color(s: dict) -> chess.Color:
    return chess.BLACK if s["player_color"] == chess.WHITE else chess.WHITE

def _is_player_turn(s: dict) -> bool:
    g = s["game"]
    return (s["game_active"]
            and not g.is_game_over()
            and g.board.turn == s["player_color"])


def _board_state(s: dict) -> dict:
    """Full state snapshot sent to the browser after every action."""
    g   = s["game"]
    st2 = g.stats()
    dur = int(st2["duration"])

    legal = []
    if _is_player_turn(s):
        legal = [m.uci() for m in g.board.legal_moves]

    last_uci = g.move_log[-1][0].uci() if g.move_log else None

    move_history = []
    for i, (mv, t, is_p) in enumerate(g.move_log):
        move_history.append({
            "num":  i // 2 + 1,
            "side": "player" if is_p else "ai",
            "uci":  mv.uci(),
            "time": round(t, 1),
        })

    ai_obj = s["ai"]
    p      = ai_obj.profile

    return {
        "fen":          g.board.fen(),
        "legal_moves":  legal,
        "last_move":    last_uci,
        "status":       g.status_message(),
        "game_active":  s["game_active"],
        "game_over":    g.is_game_over(),
        "player_color": "white" if s["player_color"] == chess.WHITE else "black",
        "is_my_turn":   _is_player_turn(s),
        "move_history": move_history,
        "stats": {
            "player_moves":    st2["player_moves"],
            "ai_moves":        st2["ai_moves"],
            "player_avg_time": round(st2["player_avg_time"], 1),
            "duration":        f"{dur//60}:{dur%60:02d}",
        },
        # ── AI profile now includes learning metrics ────────────────────────
        "ai_profile": {
            # core
            "depth":          ai_obj.current_depth,
            "difficulty":     s["difficulty"],
            "avg_move_time":  round(p["avg_move_time"], 1),
            "capture_rate":   round(p["capture_rate"] * 100),
            "win_rate":       round(p["player_win_rate"] * 100),
            "games_played":   p["games_played"],
            # learning
            "games_learned":       ai_obj._total_games,
            "ai_wins":             ai_obj._ai_wins,
            "player_wins":         ai_obj._player_wins,
            "draws":               ai_obj._draws,
            "streak":              p.get("streak", 0),
            "learned_style":       p.get("style", "balanced"),
            "opening_positions":   len(ai_obj._opening_book),
            "position_memory":     len(ai_obj._winning_positions),
            # current weights (useful for the college demo)
            "w_material":    round(ai_obj._w_material,    3),
            "w_position":    round(ai_obj._w_position,    3),
            "w_mobility":    round(ai_obj._w_mobility,    3),
            "w_king_safety": round(ai_obj._w_king_safety, 3),
        },
    }


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/state")
def api_state():
    return jsonify(_board_state(_get_session()))


@app.route("/api/start", methods=["POST"])
def api_start():
    data = request.get_json(force=True)
    s    = _get_session()
    g    = s["game"]

    # If a game was in progress, resign it first
    if s["game_active"] and s["game_id"]:
        _do_finish(s, force_result="draw")

    s["player_color"] = chess.WHITE if data.get("color", "white") == "white" else chess.BLACK
    s["difficulty"]   = data.get("difficulty", "Medium")
    s["ai"]           = AdaptiveChessAI(s["difficulty"])

    # ── Load persisted learning state ─────────────────────────────────────────
    # The AI knows everything it learned in all previous sessions because the
    # state (weights, opening book, position memory, player model) was saved to
    # the database at the end of every previous game.
    saved_state = db.load_ai_learning_state()
    if saved_state:
        s["ai"].load_state(saved_state)
        # Re-apply the chosen difficulty as the new base (player may have
        # switched from Easy to Hard) then recalculate current_depth.
        s["ai"].base_depth = AdaptiveChessAI.DIFFICULTY.get(s["difficulty"], 3)
        s["ai"]._adapt_depth_and_weights()

    g.reset()
    s["game_active"] = True
    s["game_id"] = db.create_game(
        "white" if s["player_color"] == chess.WHITE else "black",
        s["ai"].current_depth,
    )

    state = _board_state(s)

    # If player chose black, AI (white) moves first
    if not _is_player_turn(s) and not g.is_game_over():
        _do_ai_move(s)
        state = _board_state(s)

    return jsonify(state)


@app.route("/api/move", methods=["POST"])
def api_move():
    data = request.get_json(force=True)
    uci  = data.get("move", "")
    s    = _get_session()

    if not _is_player_turn(s):
        return jsonify({"error": "not your turn"}), 400

    ok = _do_player_move(s, uci)
    if not ok:
        return jsonify({"error": "illegal move"}), 400

    state = _board_state(s)

    if s["game_active"] and not s["game"].is_game_over() and not _is_player_turn(s):
        _do_ai_move(s)
        state = _board_state(s)

    return jsonify(state)


@app.route("/api/resign", methods=["POST"])
def api_resign():
    s = _get_session()
    if s["game_active"] and s["game_id"]:
        _do_finish(s, force_result="ai_win")
    return jsonify(_board_state(s))


@app.route("/api/analytics")
def api_analytics():
    games   = db.fetch_all_games()
    summary = db.fetch_player_summary()
    # Include current AI learning snapshot in analytics
    ai_state = db.load_ai_learning_state() or {}
    return jsonify({
        "games":    games,
        "summary":  summary,
        "ai_state": {
            "total_games":       ai_state.get("total_games", 0),
            "current_depth":     ai_state.get("current_depth", 3),
            "w_material":        ai_state.get("w_material", 1.0),
            "w_position":        ai_state.get("w_position", 1.0),
            "w_mobility":        ai_state.get("w_mobility", 0.3),
            "w_king_safety":     ai_state.get("w_king_safety", 1.0),
            "opening_positions": len(ai_state.get("opening_book", {})),
            "position_memory":   len(ai_state.get("winning_positions", {})),
            "profile":           ai_state.get("profile", {}),
        },
    })


# ── Game helpers ──────────────────────────────────────────────────────────────

def _do_player_move(s: dict, uci: str) -> bool:
    g     = s["game"]
    board = g.board
    try:
        move = chess.Move.from_uci(uci)
    except Exception:
        return False

    if move not in board.legal_moves:
        promo = chess.Move.from_uci(uci[:4] + "q")
        if promo in board.legal_moves:
            move = promo
        else:
            return False

    is_cap   = board.is_capture(move)
    is_check = board.gives_check(move)
    move_num = len(g.move_log) + 1
    fen_b    = board.fen()
    san      = board.san(move)

    ok, elapsed = g.make_move(move, is_player=True)
    if not ok:
        return False

    db.record_move(s["game_id"], move_num, san, move.uci(),
                   fen_b, elapsed, is_cap, is_check, is_player=True)

    if g.is_game_over():
        _do_finish(s)
    return True


def _do_ai_move(s: dict):
    g    = s["game"]
    move = s["ai"].get_best_move(g.board, _ai_color(s))
    if not move:
        return

    board    = g.board
    is_cap   = board.is_capture(move)
    is_check = board.gives_check(move)
    move_num = len(g.move_log) + 1
    fen_b    = board.fen()
    san      = board.san(move)

    ok, elapsed = g.make_move(move, is_player=False)
    if not ok:
        return

    db.record_move(s["game_id"], move_num, san, move.uci(),
                   fen_b, elapsed, is_cap, is_check, is_player=False)

    if g.is_game_over():
        _do_finish(s)


def _do_finish(s: dict, force_result: str = None):
    g   = s["game"]
    st2 = g.stats()
    result = force_result or g.result_label(s["player_color"]) or "draw"

    db.finish_game(
        game_id         = s["game_id"],
        result          = result,
        total_moves     = st2["total_moves"],
        duration_sec    = st2["duration"],
        player_avg_time = st2["player_avg_time"],
        ai_avg_time     = st2["ai_avg_time"],
        player_captures = st2["player_captures"],
        ai_captures     = st2["ai_captures"],
    )

    # ── Full learning step ────────────────────────────────────────────────────
    # The AI learns from this game: updates its player model, weights, opening
    # book and position memory, then we persist everything to the database so
    # the next session picks up exactly where this one left off.
    s["ai"].learn(
        result       = result,
        player_stats = st2,
        move_log     = g.move_log,
        player_color = s["player_color"],
    )
    db.save_ai_learning_state(s["ai"].get_state())

    s["game_active"] = False


def _win_rate() -> float:
    summary = db.fetch_player_summary()
    if not summary or not summary.get("total_games"):
        return 0.5
    return (summary.get("wins") or 0) / summary["total_games"]


if __name__ == "__main__":
    print("♟  Adaptive AI Chess (Learning Edition) — http://localhost:5000")
    app.run(debug=True, port=5000)
