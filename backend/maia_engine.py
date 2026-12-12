"""Maia-3 (5M) human-move inference wrapper with Elo conditioning.

Two modes, transparently reported via ``status()``:

1. **Official Maia-3 torch weights (real model)** -- via the CSSLab
   ``maia3`` package (https://github.com/CSSLab/maia3, cloned to
   ``../third_party/maia3`` and installed editable). Alias from
   ``MAIA3_MODEL`` (default ``maia3-5m``; also 23m/79m), local ``.pt``
   checkpoint from ``MAIA_WEIGHTS_PATH``, device from ``MAIA_DEVICE``.
   Checkpoint auto-downloads from Hugging Face (`UofTCSSLab/Maia3-5M`)
   into the HF cache on first use. Uses ``Maia3UCIEngine.score_moves()``:
   legal-masked policy probabilities + value-head WDL per candidate.

2. **Deterministic heuristic fallback (if torch/maia3/checkpoint unavailable)** --
   a small human-like model: 1-ply evaluation (material + piece-square
   tables + mobility + SEE-lite hanging-piece penalties), Elo-scaled
   softmax temperature and Elo-scaled noise, plus a beginner "greediness"
   bias toward captures/checks. Lower Elo => flatter move distribution
   (more human-like mistakes); higher Elo => sharper distribution.
   Fully deterministic per (fen, elo) via a seeded RNG.
"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path

import chess
import numpy as np

SUPPORTED_ELOS = [800, 1100, 1500, 1900, 2200]
PIECE_VALUES = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
                chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 20000}

# Piece-square tables (white perspective, a8..h1 order as in chess.Board rank 8 -> 1)
_PST = {
    chess.PAWN: [0,0,0,0,0,0,0,0, 50,50,50,50,50,50,50,50, 10,10,20,30,30,20,10,10,
                 5,5,10,25,25,10,5,5, 0,0,0,20,20,0,0,0, 5,-5,-10,0,0,-10,-5,5,
                 5,10,10,-20,-20,10,10,5, 0,0,0,0,0,0,0,0],
    chess.KNIGHT: [-50,-40,-30,-30,-30,-30,-40,-50, -40,-20,0,0,0,0,-20,-40,
                   -30,0,10,15,15,10,0,-30, -30,5,15,20,20,15,5,-30,
                   -30,0,15,20,20,15,0,-30, -30,5,10,15,15,10,5,-30,
                   -40,-20,0,5,5,0,-20,-40, -50,-40,-30,-30,-30,-30,-40,-50],
    chess.BISHOP: [-20,-10,-10,-10,-10,-10,-10,-20, -10,0,0,0,0,0,0,-10,
                   -10,0,5,10,10,5,0,-10, -10,5,5,10,10,5,5,-10,
                   -10,0,10,10,10,10,0,-10, -10,10,10,10,10,10,10,-10,
                   -10,5,0,0,0,0,5,-10, -20,-10,-10,-10,-10,-10,-10,-20],
    chess.ROOK: [0,0,0,0,0,0,0,0, 5,10,10,10,10,10,10,5, -5,0,0,0,0,0,0,-5,
                 -5,0,0,0,0,0,0,-5, -5,0,0,0,0,0,0,-5, -5,0,0,0,0,0,0,-5,
                 -5,0,0,0,0,0,0,-5, 0,0,0,5,5,0,0,0],
    chess.QUEEN: [-20,-10,-10,-5,-5,-10,-10,-20, -10,0,0,0,0,0,0,-10,
                  -10,0,5,5,5,5,0,-10, -5,0,5,5,5,5,0,-5,
                  0,0,5,5,5,5,0,-5, -10,5,5,5,5,5,0,-10,
                  -10,0,5,0,0,0,0,-10, -20,-10,-10,-5,-5,-10,-10,-20],
    chess.KING: [-30,-40,-40,-50,-50,-40,-40,-30, -30,-40,-40,-50,-50,-40,-40,-30,
                 -30,-40,-40,-50,-50,-40,-40,-30, -30,-40,-40,-50,-50,-40,-40,-30,
                 -20,-30,-30,-40,-40,-30,-30,-20, -10,-20,-20,-20,-20,-20,-20,-10,
                 20,20,0,0,0,0,20,20, 20,30,10,0,0,10,30,20],
}


def _pst(board: chess.Board) -> float:
    score = 0.0
    for sq, piece in board.piece_map().items():
        table = _PST[piece.piece_type]
        # Tables are written rank8->rank1 (a8 first); python-chess a1=0..h8=63.
        # White: mirror square -> a1 maps to table a8-row entry. Black: as-is is
        # already the vertical mirror of White's table.
        idx = chess.square_mirror(sq) if piece.color == chess.WHITE else sq
        v = PIECE_VALUES[piece.piece_type] + table[idx]
        score += v if piece.color == chess.WHITE else -v
    return score


def evaluate(board: chess.Board) -> float:
    """Centipawns from White's perspective (1-ply, no search)."""
    if board.is_checkmate():
        return -100000.0 if board.turn == chess.WHITE else 100000.0
    if board.is_stalemate() or board.is_insufficient_material():
        return 0.0
    score = _pst(board)
    score += 3.0 * (len(list(board.legal_moves)) if board.turn == chess.WHITE else 0)
    return score


def _seeded_rng(*parts: str) -> np.random.Generator:
    h = hashlib.sha256("|".join(parts).encode()).hexdigest()
    return np.random.default_rng(int(h[:8], 16))


def _temperature(elo: int) -> float:
    # 800 -> flat (human-like mistakes), 2200 -> sharp near-best play.
    return float(np.interp(elo, [400, 800, 1100, 1500, 1900, 2200, 2800],
                           [420, 340, 260, 185, 125, 85, 60]))


def _noise_scale(elo: int) -> float:
    return float(np.interp(elo, [400, 800, 1500, 2200, 2800], [55, 40, 22, 11, 6]))


def _greed(elo: int) -> float:
    """Beginners over-value immediate captures/checks."""
    return float(np.interp(elo, [400, 800, 1500, 2200], [90, 65, 30, 8]))


def move_scores(board: chess.Board, elo: int) -> list[tuple[chess.Move, float]]:
    """(move, score_cp_from_mover_perspective) for every legal move."""
    rng = _seeded_rng(board.fen(), str(elo))
    greed = _greed(elo)
    out: list[tuple[chess.Move, float]] = []
    turn_sign = 1.0 if board.turn == chess.WHITE else -1.0
    for move in board.legal_moves:
        is_cap = board.is_capture(move)
        victim = board.piece_at(move.to_square)
        moving_before = board.piece_at(move.from_square)
        board.push(move)
        score = turn_sign * evaluate(board)
        if board.is_checkmate():
            score += 100000.0
        elif board.is_check():
            score += 25.0 + (greed if elo < 1200 else 0.0)
        if is_cap and victim:
            score += greed * (PIECE_VALUES[victim.piece_type] / 900.0)
            # hanging-piece recapture refund (SEE-lite): piece we took was defended?
            if board.is_attacked_by(board.turn, move.to_square):
                score -= 0.35 * PIECE_VALUES[victim.piece_type] * (greed / 90.0 + 0.2)
        if move.promotion:
            score += PIECE_VALUES[move.promotion] - 100.0
        # Opening-principle flavour (1-ply eval cannot tell e4 from h3 otherwise):
        # humans fight for the centre and develop knights early.
        if moving_before and moving_before.piece_type == chess.PAWN:
            if move.to_square in (chess.D4, chess.E4, chess.D5, chess.E5):
                score += 22.0
            if abs(chess.square_rank(move.to_square) - chess.square_rank(move.from_square)) == 2:
                score += 10.0
        if moving_before and moving_before.piece_type == chess.KNIGHT:
            if move.to_square in (chess.C3, chess.F3, chess.C6, chess.F6):
                score += 8.0
        # Tactical attack bonus: moved piece hitting valuable targets (fork!)
        # 1-ply eval alone cannot see "attack queen+king, win queen next move".
        moved_piece = board.piece_at(move.to_square)
        if moved_piece and moved_piece.piece_type != chess.PAWN:
            hits = [board.piece_at(sq) for sq in board.attacks(move.to_square)]
            hits = [p for p in hits if p and p.color != moved_piece.color]
            has_king = any(p.piece_type == chess.KING for p in hits)
            has_queen = any(p.piece_type == chess.QUEEN for p in hits)
            has_rook = any(p.piece_type == chess.ROOK for p in hits)
            if has_king and (has_queen or has_rook):
                score += 420.0
            elif has_queen:
                score += 180.0
            elif has_rook:
                score += 70.0
            if any(p.piece_type == chess.BISHOP for p in hits):
                score += 90.0  # tempo on an enemy bishop
            # Double-attacked pawn (e.g. Ng5+Bc4 hitting f7 defended only by the King)
            for sq in board.attacks(move.to_square):
                tp = board.piece_at(sq)
                if tp and tp.color != moved_piece.color and tp.piece_type == chess.PAWN:
                    if len(board.attackers(moved_piece.color, sq)) >= 2:
                        score += 45.0
            # Pin created by the moved slider (piece in front of enemy queen/king)
            if moved_piece.piece_type in (chess.BISHOP, chess.ROOK, chess.QUEEN):
                enemy_color = not moved_piece.color
                ends = [board.king(enemy_color)] + [s for s, pp in board.piece_map().items()
                                                    if pp.color == enemy_color and pp.piece_type == chess.QUEEN]
                for end_sq in ends:
                    if end_sq is None or not _aligned(move.to_square, end_sq):
                        continue
                    between = chess.SquareSet.between(move.to_square, end_sq) & board.occupied
                    if between and len(between) == 1:
                        only = board.piece_at(next(iter(between)))
                        if only and only.color == enemy_color:
                            score += 120.0
                            break
        board.pop()
        score += float(rng.normal(0.0, _noise_scale(elo)))
        out.append((move, score))
    return out


def _motifs(before: chess.Board, move: chess.Move) -> list[str]:
    """Tactical motifs created by `move` (fork/pin/back-rank/discovered/...)."""
    motifs: list[str] = []
    board = before.copy()
    san = board.san(move)
    moving = board.piece_at(move.from_square)
    board.push(move)
    if board.is_checkmate():
        motifs.append("checkmate" if "#" not in san else "back-rank mate")
        return motifs
    # Fork: moved piece attacks >=2 targets among {king, queen, rook}
    targets = board.attacks(move.to_square)
    valuable = [sq for sq in targets if (p := board.piece_at(sq)) and p.piece_type in
                (chess.KING, chess.QUEEN, chess.ROOK)]
    if len(valuable) >= 2:
        motifs.append("royal fork" if any(board.piece_at(s).piece_type == chess.KING for s in valuable) else "fork")
    # Back-rank flavour: check on 1st/8th rank vs king boxed in by its own pawns
    if board.is_check():
        ksq = board.king(board.turn)
        if ksq is not None and chess.square_rank(ksq) in (0, 7):
            pawn_rank = 1 if chess.square_rank(ksq) == 7 else 6
            blockers = sum(1 for f in range(max(0, chess.square_file(ksq) - 1),
                                           min(7, chess.square_file(ksq) + 1) + 1)
                           if (p := board.piece_at(chess.square(f, pawn_rank)))
                           and p.piece_type == chess.PAWN and p.color == board.turn)
            if blockers >= 2:
                motifs.append("back-rank attack")
    # Pin created: the moved slider now lines through one enemy piece to their queen/king
    enemy = board.turn
    if moving and moving.piece_type in (chess.BISHOP, chess.ROOK, chess.QUEEN):
        ends = [board.king(enemy)] + [s for s, p in board.piece_map().items()
                                      if p.color == enemy and p.piece_type == chess.QUEEN]
        for end_sq in ends:
            if end_sq is None or not _aligned(move.to_square, end_sq):
                continue
            between = chess.SquareSet.between(move.to_square, end_sq) & board.occupied
            if between:
                only = next(iter(between))
                pinned = board.piece_at(only)
                if pinned and pinned.color == enemy and len(between) == 1:
                    motifs.append("pin")
                    break
    if move.promotion:
        motifs.append("promotion")
    if before.is_capture(move):
        v = before.piece_at(move.to_square)
        if v and v.piece_type >= chess.ROOK:
            motifs.append("winning capture")
    return list(dict.fromkeys(motifs))[:3]


def _aligned(a: int, b: int) -> bool:
    return (chess.square_file(a) == chess.square_file(b)
            or chess.square_rank(a) == chess.square_rank(b)
            or abs(chess.square_file(a) - chess.square_file(b)) == abs(chess.square_rank(a) - chess.square_rank(b)))


def _band_label(elo: int) -> str:
    return ("Beginner" if elo < 1000 else "Casual" if elo < 1300 else
            "Club" if elo < 1700 else "Advanced" if elo < 2050 else "Expert" if elo < 2150 else "Master")


class MaiaEngine:
    """Elo-conditioned human move distribution.

    Primary: official CSSLab Maia-3 torch package (`maia3`, cloned to
    third_party/maia3 and pip-installed editable). Uses
    `Maia3UCIEngine.score_moves()` directly — legal-masked policy
    probabilities + value-head WDL per candidate. Alias via MAIA3_MODEL
    (default maia3-5m; also maia3-23m / maia3-79m), local .pt checkpoint
    via MAIA_WEIGHTS_PATH, device via MAIA_DEVICE (auto cuda/cpu).
    Falls back to the deterministic heuristic below if torch/maia3 or the
    checkpoint is unavailable (status() reports which mode is live).
    """

    def __init__(self) -> None:
        import threading
        self._lock = threading.Lock()
        self._maia = None
        self._load_error = None
        self.checkpoint_path = None
        self.device = None
        self.model_alias = os.environ.get("MAIA3_MODEL", "maia3-5m")
        self.mode = "heuristic-fallback"
        self._try_load_maia3()

    def _try_load_maia3(self) -> None:
        try:
            import torch
            from maia3.uci import Maia3UCIEngine, parse_args

            device = os.environ.get("MAIA_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
            argv = ["--model", self.model_alias, "--device", device,
                    "--temperature", "0", "--multipv", "20"]
            weights_env = os.environ.get("MAIA_WEIGHTS_PATH")
            if weights_env:
                p = Path(weights_env).expanduser()
                if p.exists() and p.suffix.lower() in (".pt", ".pth", ".ckpt", ".bin"):
                    argv += ["--checkpoint-path", str(p)]
            args = parse_args(argv)
            eng = Maia3UCIEngine(args)
            eng.ensure_model_loaded()  # downloads checkpoint from HF on first run
            self._maia = eng
            self.checkpoint_path = getattr(args, "checkpoint_path", None)
            self.device = device
            self.mode = f"maia3-torch ({self.model_alias})"
        except Exception as e:  # torch/maia3 missing or download failed -> fallback
            self._maia = None
            self._load_error = f"{type(e).__name__}: {e}"
            self.mode = "heuristic-fallback"

    def status(self) -> dict:
        loaded = self._maia is not None
        return {
            "model": self.model_alias if loaded else f"{self.model_alias} (heuristic fallback)",
            "loaded": loaded,
            "mode": self.mode,
            "checkpoint_path": self.checkpoint_path,
            "weights_path": os.environ.get("MAIA_WEIGHTS_PATH") or self.checkpoint_path,
            "weights_found": bool(self.checkpoint_path and Path(self.checkpoint_path).exists()),
            "device": self.device,
            "load_error": self._load_error,
            "supported_elos": SUPPORTED_ELOS,
        }

    # -- official Maia-3 (torch) path ---------------------------------------
    def _analyse_maia3(self, board: chess.Board, elo: int, top_n: int) -> dict:
        eng = self._maia
        with self._lock:  # engine holds mutable board/history state
            eng.board = board.copy(stack=False)
            eng._reset_history()
            eng.self_elo = elo
            eng.oppo_elo = elo
            eng.temperature = 0.0
            eng.multipv = 20
            _chosen, tops = eng.score_moves()
        if not tops:
            raise RuntimeError("maia3 returned no moves")
        top = []
        for t in tops[:top_n]:
            m = t["move"]
            top.append({"uci": m.uci(), "san": board.san(m),
                        "prob": round(float(t["policy"]) * 100.0, 1),
                        "wdl": [int(x) for x in t["wdl"]],
                        "from_square": chess.square_name(m.from_square),
                        "to_square": chess.square_name(m.to_square)})
        chosen = tops[0]["move"]
        win_p, _draw_p, loss_p = (int(x) for x in tops[0]["wdl"])  # mover perspective, permille
        win_prob_white = (win_p if board.turn == chess.WHITE else loss_p) / 1000.0
        cp_mover = win_p - loss_p
        motifs = _motifs(board, chosen)
        return {"fen": board.fen(), "elo": elo, "top_moves": top,
                "chosen_move": {**top[0], "motifs": motifs},
                "win_prob": round(float(win_prob_white), 4),
                "evaluation_cp": float(cp_mover if board.turn == chess.WHITE else -cp_mover),
                "wdl_top": [int(x) for x in tops[0]["wdl"]],
                "coach_comment": self._coach(board, chosen, top, elo, motifs),
                "motifs": motifs, "is_checkmate": board.is_checkmate(),
                "is_stalemate": board.is_stalemate(), "model_mode": self.mode,
                "_ranked": [(t["move"].uci(), float(t["policy"])) for t in tops],
                "_scored": {}}

    # -- public API -----------------------------------------------------------
    def analyse(self, fen: str, elo: int, top_n: int = 5) -> dict:
        """Top-N human-like moves for the side to move in `fen` at `elo`."""
        board = chess.Board(fen)
        elo = int(max(400, min(2800, elo)))
        moves = list(board.legal_moves)
        if not moves:
            cp = evaluate(board)
            return {"fen": fen, "elo": elo, "top_moves": [], "chosen_move": None,
                    "win_prob": 1.0 if cp > 50000 else 0.0 if cp < -50000 else 0.5 if abs(cp) < 1 else
                    1 / (1 + math.exp(-cp / 350.0)),
                    "coach_comment": "Game over — " + ("checkmate!" if board.is_checkmate() else "stalemate."),
                    "is_checkmate": board.is_checkmate(), "is_stalemate": board.is_stalemate(),
                    "model_mode": self.mode}
        if self._maia is not None:
            try:
                return self._analyse_maia3(board, elo, top_n)
            except Exception:
                pass  # fall through to heuristic for this position
        scored = move_scores(board, elo)
        move_list = [m for m, _ in scored]
        logits = np.array([s for _, s in scored]) / _temperature(elo)
        probs = np.exp(logits - logits.max())
        probs = probs / probs.sum()
        order = np.argsort(-probs)
        top = []
        scored_map = {m.uci(): s for m, s in scored}
        for idx in order[:top_n]:
            m = move_list[idx]
            top.append({"uci": m.uci(), "san": board.san(m),
                        "prob": round(float(probs[idx]) * 100.0, 1),
                        "from_square": chess.square_name(m.from_square),
                        "to_square": chess.square_name(m.to_square)})
        chosen = move_list[int(order[0])]
        cp = evaluate(board)
        win_prob = (1.0 if cp > 90000 else 0.0 if cp < -90000
                    else 1 / (1 + math.exp(-cp / 350.0)))
        motifs = _motifs(board, chosen)
        comment = self._coach(board, chosen, top, elo, motifs)
        return {"fen": fen, "elo": elo, "top_moves": top,
                "chosen_move": {**top[0], "motifs": motifs},
                "win_prob": round(float(win_prob), 4),
                "evaluation_cp": round(float(cp), 1),
                "coach_comment": comment, "motifs": motifs,
                "is_checkmate": board.is_checkmate(), "is_stalemate": board.is_stalemate(),
                "model_mode": self.mode, "_ranked": [(move_list[i].uci(), float(probs[i])) for i in order],
                "_scored": scored_map}

    # -- user Elo estimation from their played moves --------------------------
    def estimate_elo(self, moves: list[dict], prior_elo: int | None = None) -> dict:
        """Max-likelihood Elo band for the player who played `moves`.

        moves: [{"fen": <position before the move>, "uci": <move played>}, ...]
        For each Elo band we score sum(log P(move | position, band)) under the
        Maia policy, add a Gaussian prior around prior_elo (or 1500), and
        return the posterior-weighted Elo. Real Maia-3 uses one batched
        forward pass over (moves x bands); the heuristic fallback loops over
        its ranked distributions.
        """
        bands = [800, 1100, 1500, 1900, 2200]
        valid: list[tuple[chess.Board, str]] = []
        skipped = 0
        for mv in moves or []:
            try:
                b = chess.Board(mv["fen"])
                uci = str(mv["uci"]).strip().lower()
                if chess.Move.from_uci(uci) in b.legal_moves:
                    valid.append((b, uci))
                else:
                    skipped += 1
            except Exception:
                skipped += 1
        if not valid:
            return {"estimated_elo": prior_elo or 1500, "bands": [], "moves_used": 0,
                    "skipped": skipped, "confidence": "none",
                    "note": "No legal sample moves supplied."}

        probs: dict[int, list[float]] = {band: [] for band in bands}  # band -> per-move P(user move)
        if self._maia is not None:
            from collections import deque

            import torch
            from maia3.dataset import get_historical_tokens, get_legal_moves_mask, tokenize_board
            from maia3.utils import mirror_move

            eng = self._maia
            cfg = eng.cfg
            tokens, masks, idxs = [], [], []
            for b, uci in valid:
                hist = deque([tokenize_board(b)], maxlen=cfg.history)
                tokens.append(get_historical_tokens(hist, cfg, 0.0, 0.0, 0.0, 0.0))
                masks.append(get_legal_moves_mask(b, eng.all_moves_dict))
                vocab = uci if b.turn == chess.WHITE else mirror_move(uci)
                idxs.append(eng.all_moves_dict.get(vocab))
            with self._lock, torch.no_grad():
                for start in range(0, len(valid), 25):
                    chunk = valid[start:start + 25]
                    batch_tokens, self_elos, oppo_elos, batch_masks = [], [], [], []
                    for i in range(start, start + len(chunk)):
                        for band in bands:
                            batch_tokens.append(tokens[i])
                            batch_masks.append(masks[i])
                            self_elos.append(band)
                            oppo_elos.append(band)
                    t = torch.stack(batch_tokens).to(cfg.device)
                    logits_move, _, _ = eng.model(
                        t,
                        torch.tensor(self_elos, dtype=torch.long, device=cfg.device),
                        torch.tensor(oppo_elos, dtype=torch.long, device=cfg.device))
                    masked = logits_move.float().masked_fill(
                        ~torch.stack(batch_masks).to(cfg.device), float("-inf"))
                    all_probs = torch.softmax(masked, dim=-1).cpu()
                    for local_i in range(len(chunk)):
                        gi = start + local_i
                        for j, band in enumerate(bands):
                            row = local_i * len(bands) + j
                            idx = idxs[gi]
                            probs[band].append(float(all_probs[row, idx]) if idx is not None else 0.0)
        else:
            for band in bands:
                for b, uci in valid:
                    ranked = dict(self.analyse(b.fen(), band, top_n=5).get("_ranked", []))
                    probs[band].append(ranked.get(uci, 0.0))

        floor = 1e-4
        loglik = {band: float(sum(math.log(max(p, floor)) for p in probs[band])) for band in bands}
        center = float(prior_elo) if prior_elo else 1500.0
        sigma = 500.0 if prior_elo else 700.0
        logpost = {b: loglik[b] - 0.5 * ((b - center) / sigma) ** 2 for b in bands}
        mx = max(logpost.values())
        weights = {b: math.exp(logpost[b] - mx) for b in bands}
        total = sum(weights.values()) or 1.0
        posterior = {b: w / total for b, w in weights.items()}
        estimate = sum(b * posterior[b] for b in bands)
        entropy = -sum(p * math.log(p) for p in posterior.values() if p > 0)
        n = len(valid)
        confidence = ("high" if n >= 15 and entropy < 1.1 else
                      "medium" if n >= 6 and entropy < 1.45 else "low")
        return {
            "estimated_elo": int(round(estimate / 10.0) * 10),
            "best_band": max(bands, key=lambda b: posterior[b]),
            "bands": [{"elo": b, "log_likelihood": round(loglik[b], 2),
                       "posterior": round(posterior[b], 4)} for b in bands],
            "moves_used": n, "skipped": skipped, "confidence": confidence,
            "prior_elo": prior_elo, "model_mode": self.mode,
        }

    def _coach(self, board: chess.Board, chosen: chess.Move, top: list[dict], elo: int, motifs: list[str]) -> str:
        san = board.san(chosen)
        prob = top[0]["prob"] if top else 0
        band = _band_label(elo)
        motif_txt = {"royal fork": "a royal fork — hitting King and Queen together",
                     "fork": "a fork (two targets, one piece)",
                     "pin": "a pin against the Queen/King",
                     "back-rank attack": "back-rank pressure — the King is boxed in by its own pawns",
                     "back-rank mate": "checkmate on the back rank",
                     "checkmate": "checkmate",
                     "promotion": "promotion to a Queen",
                     "winning capture": "a winning capture"}.get(motifs[0], "") if motifs else ""
        if motifs and motifs[0] in ("checkmate", "back-rank mate"):
            return f"{san} is mate! {band} players ({elo}) find back-rank mates in {prob:.0f}% of games like this. Brilliant pattern-spotting!"
        if motif_txt:
            return (f"At {elo} Elo ({band}), {prob:.0f}% of humans play {san} — it creates {motif_txt}. "
                    f"Train the pattern: forcing moves (checks, captures) are what humans spot first.")
        if elo < 1100:
            return (f"{san} is the natural human try at {elo} Elo — developing a piece toward the centre. "
                    f"{prob:.0f}% of {band} players choose it. Next level up: look for checks/captures first!")
        if elo < 1700:
            return (f"{san} ({prob:.0f}% of {elo} Elo humans) develops with purpose and keeps options open. "
                    f"Club players love moves that improve the worst piece AND threaten something.")
        return (f"{san} is the {elo} Elo human choice ({prob:.0f}%) — quiet but precise. "
                f"Strong humans balance forcing tactics with long-term pressure.")


def analyse(fen: str, elo: int, top_n: int = 5) -> dict:
    return ENGINE.analyse(fen, elo, top_n)


ENGINE = MaiaEngine()
