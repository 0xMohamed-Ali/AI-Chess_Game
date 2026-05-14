"""
chess_engine.py — Thin wrapper around python-chess that tracks timing,
                  captures, and generates SVG board images.
"""
import chess
import chess.svg
import time
from typing import Optional, List, Tuple


class ChessGame:
    def __init__(self):
        self.board = chess.Board()
        self._start_time: float = time.time()
        self._last_move_time: float = time.time()

        # Each entry: (chess.Move, elapsed_seconds, is_player: bool)
        self.move_log: List[Tuple[chess.Move, float, bool]] = []

    # ── Lifecycle ──────────────────────────────────────────────────────────────

    def reset(self):
        self.board = chess.Board()
        self._start_time = time.time()
        self._last_move_time = time.time()
        self.move_log.clear()

    # ── Move helpers ───────────────────────────────────────────────────────────

    def legal_from_squares(self) -> List[int]:
        return sorted(set(m.from_square for m in self.board.legal_moves))

    def legal_to_squares(self, from_sq: int) -> List[chess.Move]:
        """Return legal moves originating from *from_sq*, queen-promotion only."""
        seen: set = set()
        result: List[chess.Move] = []
        for m in self.board.legal_moves:
            if m.from_square != from_sq:
                continue
            key = m.to_square
            if key in seen:
                continue
            # Default pawn promotion → queen
            if m.promotion and m.promotion != chess.QUEEN:
                continue
            seen.add(key)
            # Attach queen promotion flag where needed
            if m.promotion is None and self._needs_promotion(m):
                m = chess.Move(m.from_square, m.to_square, chess.QUEEN)
            result.append(m)
        return result

    def _needs_promotion(self, move: chess.Move) -> bool:
        piece = self.board.piece_at(move.from_square)
        if piece and piece.piece_type == chess.PAWN:
            rank = chess.square_rank(move.to_square)
            return rank in (0, 7)
        return False

    def make_move(self, move: chess.Move, is_player: bool) -> Tuple[bool, float]:
        """Push move onto board. Returns (success, elapsed_seconds)."""
        # Re-check legality (promotion normalisation may differ)
        legal = {m.uci(): m for m in self.board.legal_moves}
        canonical = legal.get(move.uci())
        if canonical is None:
            return False, 0.0
        now = time.time()
        elapsed = now - self._last_move_time
        self._last_move_time = now
        self.move_log.append((canonical, elapsed, is_player))
        self.board.push(canonical)
        return True, elapsed

    # ── State queries ──────────────────────────────────────────────────────────

    def is_game_over(self) -> bool:
        return self.board.is_game_over()

    def result_label(self, player_color: chess.Color) -> Optional[str]:
        """Return 'player_win' | 'ai_win' | 'draw' | None."""
        if not self.board.is_game_over():
            return None
        outcome = self.board.outcome()
        if outcome is None or outcome.winner is None:
            return "draw"
        return "player_win" if outcome.winner == player_color else "ai_win"

    def status_message(self) -> str:
        b = self.board
        if b.is_checkmate():
            loser = "White" if b.turn == chess.WHITE else "Black"
            return f"♚ Checkmate — {loser} loses!"
        if b.is_stalemate():
            return "🤝 Stalemate — draw."
        if b.is_insufficient_material():
            return "🤝 Draw by insufficient material."
        if b.is_fifty_moves():
            return "🤝 Draw by 50-move rule."
        if b.is_repetition():
            return "🤝 Draw by repetition."
        if b.is_check():
            return "⚠️ Check!"
        turn = "White" if b.turn == chess.WHITE else "Black"
        return f"🎯 {turn}'s turn"

    # ── SVG board ──────────────────────────────────────────────────────────────

    def board_svg(
        self,
        size: int = 440,
        perspective: chess.Color = chess.WHITE,
        highlight_squares: Optional[chess.SquareSet] = None,
    ) -> str:
        last = self.move_log[-1][0] if self.move_log else None
        arrows = []
        if last:
            arrows = [chess.svg.Arrow(last.from_square, last.to_square, color="#3b82f6aa")]
        return chess.svg.board(
            self.board,
            size=size,
            orientation=perspective,
            lastmove=last,
            squares=highlight_squares,
            arrows=arrows,
        )

    # ── Stats ──────────────────────────────────────────────────────────────────

    def stats(self) -> dict:
        player_entries = [(m, t) for m, t, p in self.move_log if p]
        ai_entries = [(m, t) for m, t, p in self.move_log if not p]

        def avg(lst):
            return sum(t for _, t in lst) / len(lst) if lst else 0.0

        def captures(lst):
            return sum(1 for m, _ in lst if self._was_capture(m))

        return {
            "total_moves": len(self.move_log),
            "player_moves": len(player_entries),
            "ai_moves": len(ai_entries),
            "player_avg_time": avg(player_entries),
            "ai_avg_time": avg(ai_entries),
            "player_captures": len([m for m, t, p in self.move_log
                                    if p and self.board.is_capture(m)]),
            "ai_captures": len([m for m, t, p in self.move_log
                                 if not p and self.board.is_capture(m)]),
            "duration": time.time() - self._start_time,
            "player_times": [t for _, t, p in self.move_log if p],
        }

    def _was_capture(self, move: chess.Move) -> bool:
        # After push we lose context; approximate via move history
        return self.board.is_capture(move)
