"""
ai_engine.py — Self-Learning Adaptive Chess AI
===============================================

Learning pipeline (runs after every game and persists to SQLite)
─────────────────────────────────────────────────────────────────
1.  EMA Player Model  → smooth running averages of move speed, aggression, win rate
2.  Streak Tracker    → consecutive results accelerate depth shifts
3.  Weight Tuning     → gradient-free update of evaluation coefficients after each result
4.  Opening Book      → record player's first N half-moves; counter positions where player wins
5.  Position Memory   → hash early-game positions from AI-won games; bonus at eval time
6.  Full Persistence  → entire learned state serialised to SQLite via database.py so
                        learning accumulates across Python restarts and browser sessions

How depth grows over time
──────────────────────────
  Base depth comes from difficulty preset (Easy=2, Medium=3, Hard=4).
  Learning delta (–2 … +3) is added on top based on:
    • Player's average move time   (fast thinker → delta +1 or +2)
    • Player win rate              (winning a lot → delta +1)
    • Streak                       (3-game player streak → delta +1 extra)
  Depth is clamped to [1, 6].
"""
import chess
import random
from typing import Optional, List, Tuple, Dict

# ── Piece values ──────────────────────────────────────────────────────────────
PIECE_VALUES = {
    chess.PAWN:   100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK:   500,
    chess.QUEEN:  900,
    chess.KING:  20000,
}

# ── Piece-square tables (White perspective, rank-8 first; index 0 = a8) ──────
_PAWN_PST = [
     0,  0,  0,  0,  0,  0,  0,  0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
     5,  5, 10, 25, 25, 10,  5,  5,
     0,  0,  0, 20, 20,  0,  0,  0,
     5, -5,-10,  0,  0,-10, -5,  5,
     5, 10, 10,-20,-20, 10, 10,  5,
     0,  0,  0,  0,  0,  0,  0,  0,
]
_KNIGHT_PST = [
    -50,-40,-30,-30,-30,-30,-40,-50,
    -40,-20,  0,  0,  0,  0,-20,-40,
    -30,  0, 10, 15, 15, 10,  0,-30,
    -30,  5, 15, 20, 20, 15,  5,-30,
    -30,  0, 15, 20, 20, 15,  0,-30,
    -30,  5, 10, 15, 15, 10,  5,-30,
    -40,-20,  0,  5,  5,  0,-20,-40,
    -50,-40,-30,-30,-30,-30,-40,-50,
]
_BISHOP_PST = [
    -20,-10,-10,-10,-10,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5, 10, 10,  5,  0,-10,
    -10,  5,  5, 10, 10,  5,  5,-10,
    -10,  0, 10, 10, 10, 10,  0,-10,
    -10, 10, 10, 10, 10, 10, 10,-10,
    -10,  5,  0,  0,  0,  0,  5,-10,
    -20,-10,-10,-10,-10,-10,-10,-20,
]
_ROOK_PST = [
     0,  0,  0,  0,  0,  0,  0,  0,
     5, 10, 10, 10, 10, 10, 10,  5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
     0,  0,  0,  5,  5,  0,  0,  0,
]
_QUEEN_PST = [
    -20,-10,-10, -5, -5,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5,  5,  5,  5,  0,-10,
     -5,  0,  5,  5,  5,  5,  0, -5,
      0,  0,  5,  5,  5,  5,  0, -5,
    -10,  5,  5,  5,  5,  5,  0,-10,
    -10,  0,  5,  0,  0,  0,  0,-10,
    -20,-10,-10, -5, -5,-10,-10,-20,
]
_KING_MIDDLE_PST = [
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -20,-30,-30,-40,-40,-30,-30,-20,
    -10,-20,-20,-20,-20,-20,-20,-10,
     20, 20,  0,  0,  0,  0, 20, 20,
     20, 30, 10,  0,  0, 10, 30, 20,
]
_KING_END_PST = [
    -50,-40,-30,-20,-20,-30,-40,-50,
    -30,-20,-10,  0,  0,-10,-20,-30,
    -30,-10, 20, 30, 30, 20,-10,-30,
    -30,-10, 30, 40, 40, 30,-10,-30,
    -30,-10, 30, 40, 40, 30,-10,-30,
    -30,-10, 20, 30, 30, 20,-10,-30,
    -30,-30,  0,  0,  0,  0,-30,-30,
    -50,-30,-30,-30,-30,-30,-30,-50,
]
_PST_MAP = {
    chess.PAWN:   _PAWN_PST,
    chess.KNIGHT: _KNIGHT_PST,
    chess.BISHOP: _BISHOP_PST,
    chess.ROOK:   _ROOK_PST,
    chess.QUEEN:  _QUEEN_PST,
    chess.KING:   _KING_MIDDLE_PST,
}


def _pst_index(square: int, is_white: bool) -> int:
    rank = chess.square_rank(square)
    file = chess.square_file(square)
    return (7 - rank) * 8 + file if is_white else rank * 8 + file


# ── Learning hyper-parameters ────────────────────────────────────────────────
_EMA_ALPHA        = 0.30   # exponential moving average factor for player metrics
_LR_WEIGHTS       = 0.08   # per-game learning rate for evaluation weights
_MIN_DEPTH        = 1
_MAX_DEPTH        = 6
_OPENING_HALFMOVES = 10    # how many half-moves count as the "opening"
_POS_MEM_CAPACITY = 600    # max entries in position memory
_POS_MEM_BONUS    = 18     # max eval bonus for a remembered winning position
_POS_MEM_INC      = 4      # bonus increment per additional game that saw this pos


# ═════════════════════════════════════════════════════════════════════════════
class AdaptiveChessAI:
    """
    Minimax chess AI with alpha-beta pruning that **learns** from every game.

    Key learning axes
    ──────────────────
    depth       Grows as the player demonstrates strength (fast play, winning).
    weights     Evaluation coefficients (material, position, mobility, king safety)
                shift each game toward countering how the player just played.
    opening book After a few games the AI recognises the player's favourite
                 openings and steers toward positions where the player has
                 historically done badly.
    position mem Positions from AI-won games get a persistent eval bonus so the
                 AI gravitates toward "winning territory" it already knows.

    State is fully serialisable (get_state / load_state) so it survives restarts.
    """

    DIFFICULTY = {"Easy": 2, "Medium": 3, "Hard": 4}

    def __init__(self, difficulty: str = "Medium"):
        self.base_depth: int    = self.DIFFICULTY.get(difficulty, 3)
        self.current_depth: int = self.base_depth

        # ── Evaluation weights (modified by learning) ─────────────────────────
        self._w_material:    float = 1.0
        self._w_position:    float = 1.0
        self._w_mobility:    float = 0.3
        self._w_king_safety: float = 1.0

        # ── Player model (EMA-smoothed) ───────────────────────────────────────
        self.profile: dict = {
            "avg_move_time":   10.0,
            "capture_rate":     0.3,
            "player_win_rate":  0.5,
            "games_played":     0,
            "streak":           0,       # +N AI winning streak  / -N player winning
            "style":        "balanced",  # "aggressive" | "passive" | "balanced"
        }

        # ── Opening book ──────────────────────────────────────────────────────
        # Structure: { fen_key: { move_uci: { "n": count, "pw": player_wins } } }
        # fen_key = "pieces turn" (ignores castling/ep for better position grouping)
        self._opening_book: Dict[str, Dict[str, dict]] = {}

        # ── Position memory ───────────────────────────────────────────────────
        # { fen_key: bonus_score }  — positions from AI-won games
        self._winning_positions: Dict[str, int] = {}

        # ── Accumulated record ────────────────────────────────────────────────
        self._total_games:  int = 0
        self._ai_wins:      int = 0
        self._player_wins:  int = 0
        self._draws:        int = 0

    # ══════════════════════════════════════════════════════════════════════════
    # Public API
    # ══════════════════════════════════════════════════════════════════════════

    def get_best_move(self, board: chess.Board, ai_color: chess.Color
                      ) -> Optional[chess.Move]:
        if board.is_game_over():
            return None
        moves = self._ordered_moves(board)
        if not moves:
            return None

        maximising = (ai_color == chess.WHITE)
        best_move  = moves[0]
        best_score = float("-inf") if maximising else float("inf")
        alpha, beta = float("-inf"), float("inf")

        for move in moves:
            board.push(move)
            score = self._minimax(board, self.current_depth - 1,
                                  alpha, beta, not maximising)
            board.pop()
            if maximising:
                if score > best_score:
                    best_score, best_move = score, move
                alpha = max(alpha, best_score)
            else:
                if score < best_score:
                    best_score, best_move = score, move
                beta = min(beta, best_score)

        return best_move

    # ── Backward-compat shim (server calls this between games) ───────────────
    def adapt(self, avg_move_time: float, capture_rate: float,
              player_win_rate: float):
        """Legacy interface — kept so server.py works without changes."""
        a = _EMA_ALPHA
        p = self.profile
        p["avg_move_time"]   = a * avg_move_time   + (1 - a) * p["avg_move_time"]
        p["capture_rate"]    = a * capture_rate    + (1 - a) * p["capture_rate"]
        p["player_win_rate"] = a * player_win_rate + (1 - a) * p["player_win_rate"]
        self._adapt_depth_and_weights()

    # ── Main learning entry-point (call after every game) ────────────────────
    def learn(
        self,
        result:       str,            # "player_win" | "ai_win" | "draw"
        player_stats: dict,           # ChessGame.stats() dict
        move_log:     List[Tuple],    # ChessGame.move_log  [(move, elapsed, is_player), …]
        player_color: chess.Color,
    ):
        """
        Full learning step — integrates all six learning mechanisms.
        Call once when a game finishes, then persist with get_state() → save to DB.
        """
        self._total_games += 1
        p = self.profile
        p["games_played"] += 1

        # 1. Win/loss counters & streak
        if result == "ai_win":
            self._ai_wins  += 1
            p["streak"] = max(0, p["streak"]) + 1
        elif result == "player_win":
            self._player_wins += 1
            p["streak"] = min(0, p["streak"]) - 1
        else:
            self._draws += 1
            p["streak"] = 0

        # 2. EMA update of player metrics
        a        = _EMA_ALPHA
        pm_moves = max(player_stats.get("player_moves", 1), 1)
        avg_t    = player_stats.get("player_avg_time",  p["avg_move_time"])
        cap_rate = player_stats.get("player_captures",  0) / pm_moves
        win_rate = self._player_wins / max(self._total_games, 1)

        p["avg_move_time"]   = a * avg_t    + (1 - a) * p["avg_move_time"]
        p["capture_rate"]    = a * cap_rate + (1 - a) * p["capture_rate"]
        p["player_win_rate"] = a * win_rate + (1 - a) * p["player_win_rate"]
        p["style"]           = self._classify_style(p["capture_rate"],
                                                    p["avg_move_time"])

        # 3. Depth adaptation (uses updated profile)
        self._adapt_depth_and_weights()

        # 4. Evaluation-weight tuning
        self._update_weights(result, p["style"])

        # 5. Opening book
        self._update_opening_book(move_log, result, player_color)

        # 6. Position memory (only for AI wins)
        if result == "ai_win":
            self._record_winning_positions(move_log)

        self._log_learning(result)

    # ── State serialisation ───────────────────────────────────────────────────
    def get_state(self) -> dict:
        """Return a JSON-serialisable snapshot of everything the AI has learned."""
        return {
            "base_depth":        self.base_depth,
            "current_depth":     self.current_depth,
            "w_material":        self._w_material,
            "w_position":        self._w_position,
            "w_mobility":        self._w_mobility,
            "w_king_safety":     self._w_king_safety,
            "profile":           self.profile,
            "opening_book":      self._opening_book,
            "winning_positions": self._winning_positions,
            "total_games":       self._total_games,
            "ai_wins":           self._ai_wins,
            "player_wins":       self._player_wins,
            "draws":             self._draws,
        }

    def load_state(self, state: dict):
        """Restore all learned knowledge from a previously saved snapshot."""
        self.current_depth      = state.get("current_depth",     self.base_depth)
        self._w_material        = state.get("w_material",        1.0)
        self._w_position        = state.get("w_position",        1.0)
        self._w_mobility        = state.get("w_mobility",        0.3)
        self._w_king_safety     = state.get("w_king_safety",     1.0)
        self.profile            = state.get("profile",           self.profile)
        self._opening_book      = state.get("opening_book",      {})
        self._winning_positions = state.get("winning_positions", {})
        self._total_games       = state.get("total_games",       0)
        self._ai_wins           = state.get("ai_wins",           0)
        self._player_wins       = state.get("player_wins",       0)
        self._draws             = state.get("draws",             0)

    # ══════════════════════════════════════════════════════════════════════════
    # Internal: learning helpers
    # ══════════════════════════════════════════════════════════════════════════

    def _classify_style(self, cap_rate: float, avg_time: float) -> str:
        if cap_rate > 0.45:
            return "aggressive"
        if cap_rate < 0.20 and avg_time > 15:
            return "passive"
        return "balanced"

    def _adapt_depth_and_weights(self):
        """Recalculate current_depth from player model + streak."""
        p     = self.profile
        delta = 0

        # Speed heuristic: fast thinker likely means strong player
        if   p["avg_move_time"] <  5:  delta += 2
        elif p["avg_move_time"] < 10:  delta += 1
        elif p["avg_move_time"] > 30:  delta -= 1

        # Win-rate heuristic
        if   p["player_win_rate"] > 0.65:  delta += 1
        elif p["player_win_rate"] < 0.25:  delta -= 1

        # Streak heuristic
        streak = p.get("streak", 0)
        if   streak <= -3:  delta += 1   # player on ≥3 game win streak → harder
        elif streak >=  3:  delta -= 1   # AI dominating → ease off slightly

        self.current_depth = max(_MIN_DEPTH,
                                 min(_MAX_DEPTH, self.base_depth + delta))

    def _update_weights(self, result: str, style: str):
        """
        Gradient-free weight update based on outcome and player style.

        Win  → reinforce weights (small pull toward neutral = stable strategy).
        Loss → shift weights toward what should counter this player's style.
        Draw → nudge toward playing harder.
        """
        lr = _LR_WEIGHTS
        if result == "ai_win":
            # Gentle re-centering keeps winning strategy stable
            self._w_material    += lr * (1.0 - self._w_material) * 0.25
            self._w_position    += lr * (1.0 - self._w_position) * 0.25

        elif result == "player_win":
            if style == "aggressive":
                # Player is tactical/attacking → AI needs better king safety
                self._w_king_safety += lr * 0.50
                self._w_position    -= lr * 0.15
                self._w_mobility    -= lr * 0.10
            elif style == "passive":
                # Player is positional → AI needs more space + mobility
                self._w_mobility    += lr * 0.40
                self._w_position    += lr * 0.20
                self._w_king_safety -= lr * 0.10
            else:  # balanced
                self._w_material    += lr * 0.10
                self._w_position    += lr * 0.10
                self._w_king_safety += lr * 0.15

        else:  # draw
            # Draws are ok but push AI to play a bit harder next time
            self._w_material    += lr * 0.05
            self._w_king_safety += lr * 0.05

        # Hard clamps — keep weights in a physically meaningful range
        self._w_material    = max(0.70, min(1.60, self._w_material))
        self._w_position    = max(0.50, min(2.00, self._w_position))
        self._w_mobility    = max(0.10, min(1.00, self._w_mobility))
        self._w_king_safety = max(0.50, min(2.50, self._w_king_safety))

    # ── FEN key helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _fen_key(board: chess.Board) -> str:
        """
        Compact position key: "pieces side-to-move".
        Ignoring castling rights and en-passant square gives better
        generalisation — the AI recognises similar positions it has seen.
        """
        parts = board.fen().split()
        return parts[0] + " " + parts[1]

    # ── Opening book ──────────────────────────────────────────────────────────

    def _update_opening_book(self, move_log: List[Tuple],
                              result: str, player_color: chess.Color):
        """
        Walk through the opening phase and record every player move
        together with the game outcome.
        """
        board = chess.Board()
        for i, (move, _elapsed, is_player) in enumerate(move_log):
            if i >= _OPENING_HALFMOVES:
                break
            if is_player:
                fk   = self._fen_key(board)
                book = self._opening_book.setdefault(fk, {})
                slot = book.setdefault(move.uci(), {"n": 0, "pw": 0})
                slot["n"] += 1
                if result == "player_win":
                    slot["pw"] += 1
            try:
                board.push(move)
            except Exception:
                break

    def _opening_bias(self, board: chess.Board, move: chess.Move) -> float:
        """
        After the AI plays *move*, what position does the player face?
        If the player historically does badly from that position, this is
        a bonus for the AI (positive return = prefer this move).
        Only active during the opening phase.
        """
        if board.fullmove_number > 6:   # skip after move 6 (12 half-moves)
            return 0.0
        board.push(move)
        fk = self._fen_key(board)
        board.pop()
        book = self._opening_book.get(fk, {})
        if not book:
            return 0.0
        total_n  = sum(v["n"]  for v in book.values())
        total_pw = sum(v["pw"] for v in book.values())
        if total_n < 3:          # need ≥3 observations to be meaningful
            return 0.0
        # Bonus proportional to how poorly the player did from this position
        player_win_rate_here = total_pw / total_n
        return (0.5 - player_win_rate_here) * 50   # range ≈ ±25

    # ── Position memory ───────────────────────────────────────────────────────

    def _record_winning_positions(self, move_log: List[Tuple]):
        """
        Store FEN keys of the first ~30 half-moves from AI-won games.
        Each subsequent time a position appears its bonus grows (capped).
        When memory is full the weakest entries are evicted.
        """
        if len(self._winning_positions) >= _POS_MEM_CAPACITY:
            # Evict the bottom third by bonus value
            sorted_keys = sorted(self._winning_positions,
                                 key=lambda k: self._winning_positions[k])
            for k in sorted_keys[:_POS_MEM_CAPACITY // 3]:
                del self._winning_positions[k]

        board = chess.Board()
        for i, (move, _elapsed, _is_p) in enumerate(move_log):
            if i > 30:
                break
            fk = self._fen_key(board)
            old = self._winning_positions.get(fk, 0)
            self._winning_positions[fk] = min(_POS_MEM_BONUS, old + _POS_MEM_INC)
            try:
                board.push(move)
            except Exception:
                break

    # ── Terminal logging (helps with college demo) ────────────────────────────

    def _log_learning(self, result: str):
        emoji = {"ai_win": "🤖 AI wins", "player_win": "👤 Player wins",
                 "draw": "🤝 Draw"}.get(result, result)
        p = self.profile
        print(
            f"[Learn] {emoji} | "
            f"Games={self._total_games} "
            f"(AI {self._ai_wins} / Player {self._player_wins} / Draw {self._draws}) | "
            f"depth={self.current_depth}  "
            f"streak={p['streak']:+d}  "
            f"style={p['style']}  "
            f"w_ks={self._w_king_safety:.2f}  "
            f"w_mob={self._w_mobility:.2f}  "
            f"book_pos={len(self._opening_book)}  "
            f"pos_mem={len(self._winning_positions)}"
        )

    # ══════════════════════════════════════════════════════════════════════════
    # Minimax + alpha-beta
    # ══════════════════════════════════════════════════════════════════════════

    def _minimax(self, board: chess.Board, depth: int,
                 alpha: float, beta: float, maximising: bool) -> float:
        if depth == 0 or board.is_game_over():
            return self._evaluate(board)

        if maximising:
            value = float("-inf")
            for move in self._ordered_moves(board):
                board.push(move)
                value = max(value,
                            self._minimax(board, depth - 1, alpha, beta, False))
                board.pop()
                alpha = max(alpha, value)
                if beta <= alpha:
                    break
            return value
        else:
            value = float("inf")
            for move in self._ordered_moves(board):
                board.push(move)
                value = min(value,
                            self._minimax(board, depth - 1, alpha, beta, True))
                board.pop()
                beta = min(beta, value)
                if beta <= alpha:
                    break
            return value

    # ── Move ordering ──────────────────────────────────────────────────────────

    def _ordered_moves(self, board: chess.Board):
        def score(move: chess.Move) -> int:
            s = 0
            if board.is_capture(move):
                victim   = board.piece_at(move.to_square)
                attacker = board.piece_at(move.from_square)
                if victim and attacker:
                    s += 10 * PIECE_VALUES[victim.piece_type] \
                             - PIECE_VALUES[attacker.piece_type]
                s += 500
            if move.promotion:
                s += PIECE_VALUES.get(move.promotion, 0)
            if board.gives_check(move):
                s += 100
            # Opening book: prefer moves that lead to historically bad positions
            # for the player (computed lazily, skipped after opening phase)
            s += int(self._opening_bias(board, move))
            return s

        return sorted(board.legal_moves, key=score, reverse=True)

    # ── Static evaluation ──────────────────────────────────────────────────────

    def _evaluate(self, board: chess.Board) -> float:
        if board.is_checkmate():
            return -30000 if board.turn == chess.WHITE else 30000
        if board.is_game_over():
            return 0.0

        score      = 0.0
        is_endgame = self._is_endgame(board)
        king_pst   = _KING_END_PST if is_endgame else _KING_MIDDLE_PST

        # ── Material + positional score ───────────────────────────────────────
        for sq in chess.SQUARES:
            piece = board.piece_at(sq)
            if piece is None:
                continue
            pst = (king_pst if piece.piece_type == chess.KING
                   else _PST_MAP[piece.piece_type])
            idx = _pst_index(sq, piece.color == chess.WHITE)
            val = (PIECE_VALUES[piece.piece_type] * self._w_material
                   + pst[idx]                     * self._w_position)
            score += val if piece.color == chess.WHITE else -val

        # ── Mobility ──────────────────────────────────────────────────────────
        if self._w_mobility > 0:
            score += self._mobility_score(board) * self._w_mobility

        # ── King safety ───────────────────────────────────────────────────────
        score += self._king_safety_score(board) * self._w_king_safety

        # ── Position memory bonus ─────────────────────────────────────────────
        # Positions the AI won before get a bonus from White's perspective.
        fk  = self._fen_key(board)
        mem = self._winning_positions.get(fk, 0)
        if mem:
            # board.turn is the side ABOUT TO MOVE; bonus helps the side that
            # just moved into this position (the other side).
            score += mem if board.turn == chess.BLACK else -mem

        return score

    # ── Endgame detection ─────────────────────────────────────────────────────

    def _is_endgame(self, board: chess.Board) -> bool:
        queens = (len(board.pieces(chess.QUEEN,  chess.WHITE))
                + len(board.pieces(chess.QUEEN,  chess.BLACK)))
        rooks  = (len(board.pieces(chess.ROOK,   chess.WHITE))
                + len(board.pieces(chess.ROOK,   chess.BLACK)))
        minors = (len(board.pieces(chess.BISHOP, chess.WHITE))
                + len(board.pieces(chess.BISHOP, chess.BLACK))
                + len(board.pieces(chess.KNIGHT, chess.WHITE))
                + len(board.pieces(chess.KNIGHT, chess.BLACK)))
        return queens == 0 or (queens == 2 and rooks + minors <= 2)

    # ── Mobility ──────────────────────────────────────────────────────────────

    def _mobility_score(self, board: chess.Board) -> float:
        if board.turn == chess.WHITE:
            w_mob = board.legal_moves.count()
            board.push(chess.Move.null())
            b_mob = board.legal_moves.count()
            board.pop()
        else:
            b_mob = board.legal_moves.count()
            board.push(chess.Move.null())
            w_mob = board.legal_moves.count()
            board.pop()
        return float((w_mob - b_mob) * 10)

    # ── King safety ───────────────────────────────────────────────────────────

    def _king_safety_score(self, board: chess.Board) -> float:
        score  = 0.0
        w_king = board.king(chess.WHITE)
        b_king = board.king(chess.BLACK)
        if w_king is not None:
            score -= len(board.attackers(chess.BLACK, w_king)) * 25
        if b_king is not None:
            score += len(board.attackers(chess.WHITE, b_king)) * 25
        return score
