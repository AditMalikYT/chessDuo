"""Maia Chess Duo — FastAPI backend.

Run:  uvicorn main:app --reload --port 8000   (from this backend/ folder)
Serves the frontend at http://localhost:8000/ as well as the JSON API.
Endpoints:
  GET  /api/health
  GET  /api/lessons
  GET  /api/evaluate?fen=...&elo=1500
  POST /api/move  {fen, elo, last_user_move?}
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import chess
import numpy as np
from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from maia_engine import ENGINE, SUPPORTED_ELOS
from puzzles import get_lessons

app = FastAPI(title="Maia Chess Duo", version="1.0.0")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
    allow_headers=["*"], allow_credentials=False)

FRONTEND = Path(__file__).resolve().parent.parent / "frontend" / "index.html"
XP_BY_GRADE = {"Brilliant": 30, "Great": 20, "Inaccuracy": 5, "Blunder": 0}


class MoveRequest(BaseModel):
    fen: str = Field(..., examples=["rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"])
    elo: int = Field(1500, ge=400, le=2800)
    last_user_move: str | None = Field(None, examples=["e2e4"],
                                       description="UCI move the user just played (from-square+to-square[+promotion]). Omit to only evaluate.")


def _clean(result: dict) -> dict:
    return {k: v for k, v in result.items() if not k.startswith("_")}


def _grade(user_uci: str, ranked: list[tuple[str, float]], scored: dict[str, float],
           is_mate: bool) -> tuple[str, int, float]:
    """grade, xp, user_prob(0..1)"""
    rank = next((i for i, (u, _) in enumerate(ranked) if u == user_uci), len(ranked))
    prob = next((p for u, p in ranked if u == user_uci), 0.0)
    swing = 0.0
    if scored and user_uci in scored:
        swing = max(scored.values()) - scored[user_uci]
    if is_mate or (rank == 0 and prob >= 0.65):
        grade = "Brilliant"
    elif rank == 0 or (rank <= 2 and prob >= 0.12) or (rank <= 10 and swing <= 70):
        grade = "Great"
    elif rank <= 10 or swing <= 300:
        grade = "Inaccuracy"
    else:
        grade = "Blunder"
    if swing >= 500 and not is_mate:
        grade = "Blunder"
    return grade, XP_BY_GRADE[grade], prob


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", **ENGINE.status(), "supported_elos": SUPPORTED_ELOS,
            "elo_range": [400, 2800]}


@app.get("/api/lessons")
def lessons() -> dict:
    units = get_lessons()
    return {"units": units,
            "total_puzzles": sum(len(u["puzzles"]) for u in units),
            "supported_elos": SUPPORTED_ELOS}


@app.get("/api/evaluate")
def evaluate(fen: str = Query(...), elo: int = Query(1500, ge=400, le=2800)) -> dict:
    try:
        chess.Board(fen)
    except ValueError as e:
        raise HTTPException(422, f"Invalid FEN: {e}")
    return _clean(ENGINE.analyse(fen, elo))


@app.post("/api/move")
def move(req: MoveRequest) -> dict:
    try:
        board = chess.Board(req.fen)
    except ValueError as e:
        raise HTTPException(422, f"Invalid FEN: {e}")

    base = ENGINE.analyse(req.fen, req.elo)
    response: dict = {
        "fen": req.fen, "elo": req.elo, "model_mode": ENGINE.mode,
        "win_prob": base["win_prob"], "coach_comment": base["coach_comment"],
        "top_moves": base["top_moves"], "chosen_move": base["chosen_move"],
        "motifs": base.get("motifs", []),
    }
    if req.last_user_move is None:
        return response  # pure evaluation of the side to move

    # ---- validate + grade the user's move -------------------------------
    try:
        user_move = chess.Move.from_uci(req.last_user_move.strip().lower())
    except ValueError:
        raise HTTPException(422, f"Malformed UCI move: {req.last_user_move!r}")
    if user_move not in board.legal_moves:
        raise HTTPException(422, f"Illegal move {req.last_user_move} in position {req.fen}")

    user_san = board.san(user_move)
    ranked: list[tuple[str, float]] = base.get("_ranked", [])
    scored: dict[str, float] = base.get("_scored", {})
    board.push(user_move)
    is_mate = board.is_checkmate()
    grade, xp, user_prob = _grade(user_move.uci(), ranked, scored, is_mate)
    response.update({
        "user_move": {"uci": user_move.uci(), "san": user_san,
                      "prob": round(user_prob * 100.0, 1),
                      "rank": next((i + 1 for i, (u, _) in enumerate(ranked) if u == user_move.uci()), None)},
        "grade": grade, "xp_awarded": xp, "hearts_lost": 1 if grade == "Blunder" else 0,
        "is_checkmate": is_mate, "is_stalemate": board.is_stalemate(),
        "fen_after_user_move": board.fen(),
    })

    if grade == "Blunder":
        response["coach_comment"] = (
            f"{user_san} loses ground — only {response['user_move']['prob']:.0f}% of "
            f"{req.elo} Elo humans play it. Maia's humans prefer {base['top_moves'][0]['san']}. "
            f"Look for checks, captures and threats first!")
        return response

    # ---- Maia's reply (sampled from the human distribution) -------------
    if is_mate or board.is_stalemate() or board.is_insufficient_material():
        response["reply_move"] = None
        response["coach_comment"] = (f"{user_san} is checkmate! Brilliant — that is the move "
                                      f"{response['user_move']['prob']:.0f}% of {req.elo} Elo humans find.")
        return response

    reply = ENGINE.analyse(board.fen(), req.elo)
    ranked_reply = reply.get("_ranked", [])
    seed = int(hashlib.sha256(f"{board.fen()}|{req.elo}|{user_move.uci()}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    reply_uci = ranked_reply[0][0] if ranked_reply else reply["chosen_move"]["uci"]
    if len(ranked_reply) > 1:
        weights = np.array([p for _, p in ranked_reply[:5]])
        weights = weights / weights.sum()
        reply_uci = ranked_reply[:5][int(rng.choice(len(weights), p=weights))][0]

    response["reply_move"] = next(m for m in reply["top_moves"]
                                  if m["uci"] == reply_uci) if any(m["uci"] == reply_uci for m in reply["top_moves"]) else \
        {"uci": reply_uci, "san": reply["chosen_move"]["san"], "prob": 0.0}
    if response["reply_move"]["uci"] not in [m["uci"] for m in reply["top_moves"]]:
        rboard = chess.Board(board.fen())
        response["reply_move"] = {"uci": reply_uci, "san": rboard.san(chess.Move.from_uci(reply_uci)),
                                  "prob": round(float(dict(ranked_reply).get(reply_uci, 0.0)) * 100.0, 1)}
    response["reply_top_moves"] = reply["top_moves"]
    b2 = chess.Board(board.fen()); b2.push(chess.Move.from_uci(reply_uci))
    response["fen_after_reply"] = b2.fen()
    response["coach_comment"] = (
        f"{grade}! {user_san} matches {response['user_move']['prob']:.0f}% of {req.elo} Elo humans. "
        f"Maia replies {response['reply_move']['san']} ({response['reply_move']['prob']:.0f}% at this level) — "
        f"now find the next human move!")
    return response


class MoveSample(BaseModel):
    fen: str = Field(..., description="FEN of the position before the move")
    uci: str = Field(..., description="UCI move that was played, e.g. e2e4")


class EstimateRequest(BaseModel):
    moves: list[MoveSample] = Field(default_factory=list, max_length=60)
    prior_elo: int | None = Field(None, ge=400, le=2800)


@app.post("/api/estimate-elo")
def estimate_elo(req: EstimateRequest) -> dict:
    samples = [{"fen": m.fen, "uci": m.uci} for m in req.moves]
    return ENGINE.estimate_elo(samples, prior_elo=req.prior_elo)


# -- local profile persistence (single-user, stored in backend/data/) -------
PROFILE_FILE = Path(__file__).resolve().parent / "data" / "profile.json"
DEFAULT_PROFILE = {
    "my_elo": None, "xp": 0, "streak": 0, "completed_lessons": [],
    "moves": [], "matches": {"wins": 0, "losses": 0, "draws": 0},
    "maia_elo": 1500, "games_played": 0,
}


def _load_profile() -> dict:
    try:
        if PROFILE_FILE.exists():
            data = json.loads(PROFILE_FILE.read_text())
            return {**DEFAULT_PROFILE, **{k: v for k, v in data.items() if k in DEFAULT_PROFILE}}
    except Exception:
        pass
    return dict(DEFAULT_PROFILE)


@app.get("/api/profile")
def get_profile() -> dict:
    return _load_profile()


@app.post("/api/profile")
def save_profile(payload: dict = Body(...)) -> dict:
    profile = _load_profile()
    for k, v in payload.items():
        if k in DEFAULT_PROFILE:
            profile[k] = v
    if isinstance(profile.get("moves"), list):
        profile["moves"] = profile["moves"][-500:]  # keep the file bounded
    PROFILE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = PROFILE_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(profile, indent=1))
    tmp.replace(PROFILE_FILE)
    return profile


@app.get("/")
def root():
    if FRONTEND.exists():
        return FileResponse(FRONTEND, media_type="text/html")
    return {"status": "ok", "frontend": "not found at ../frontend/index.html",
            "docs": "/docs", "health": "/api/health"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
