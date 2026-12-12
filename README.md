# Maia Chess Duo

Duolingo-style interactive chess trainer powered by a Maia-3 (5M) human-like
move-prediction backend (FastAPI + python-chess). Gamified HUD (XP, streak,
hearts), animated Maia Owl coach, synthesized Web Audio SFX, 15 curated
puzzles across 3 units (Forks & Pins, Back-Rank Tactics, Endgame Fundamentals).

## Layout

```
maia-chess-duo/
├── backend/
│   ├── main.py          # FastAPI: /api/health, /api/lessons, /api/evaluate, /api/move
│   ├── maia_engine.py   # Maia-3 ONNX wrapper + deterministic heuristic fallback
│   ├── puzzles.py       # 15 verified lessons (3 units x 5)
│   └── requirements.txt
├── frontend/
│   └── index.html       # Single-file UI (Tailwind CDN, chess.js, SVG pieces)
└── models/              # drop maia3-5m.onnx here (optional)
```

## Run (single server — backend also serves the frontend)

```bash
cd maia-chess-duo
python3 -m venv .venv
.venv/bin/pip install -r backend/requirements.txt
.venv/bin/pip install -e third_party/maia3   # first run auto-downloads the 5M checkpoint

# terminal 1: backend + frontend on http://localhost:8000/
.venv/bin/uvicorn main:app --app-dir backend --reload --port 8000
```

Open http://localhost:8000/ — the app auto-connects to the backend, loads all
15 lessons from `/api/lessons`, and grades every move via `/api/move`
(the "FastAPI Live" toggle). With the backend off, the built-in simulation
lessons still work fully offline.

Alternatively serve the frontend separately (it talks to
`http://localhost:8000` automatically): any static server, e.g.
`python3 -m http.server 5173 --directory frontend`.

## Real Maia-3 (5M) weights — official CSSLab package (default when installed)

The backend uses the official inference package from
<https://github.com/CSSLab/maia3> (`Maia3UCIEngine.score_moves()`:
legal-masked policy probabilities + value-head WDL). Setup:

```bash
cd maia-chess-duo
git clone https://github.com/CSSLab/maia3.git third_party/maia3
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build
.venv/bin/pip install -e third_party/maia3
.venv/bin/maia3-cache --model maia3-5m   # downloads 20MB checkpoint (UofTCSSLab/Maia3-5M) to HF cache
.venv/bin/uvicorn main:app --app-dir backend --port 8000
curl -s localhost:8000/api/health   # "loaded": true, "mode": "maia3-torch (maia3-5m)"
```

Options (env vars): `MAIA3_MODEL=maia3-23m|maia3-79m`, `MAIA_WEIGHTS_PATH=/path/to/checkpoint.pt`,
`MAIA_DEVICE=cpu|cuda`. Without torch/maia3 installed the app falls back to a
deterministic heuristic engine (`"loaded": false, "mode": "heuristic-fallback"`).

## API

| Endpoint | Description |
|---|---|
| `GET /api/health` | model status (loaded vs fallback), supported Elo bands |
| `GET /api/lessons` | 3 units × 5 puzzles with FENs, solutions, hints |
| `GET /api/evaluate?fen=…&elo=1500` | top-5 human moves + win prob + coach comment for side to move |
| `POST /api/move` | `{fen, elo, last_user_move}` → grade (Brilliant/Great/Inaccuracy/Blunder), XP, Maia's reply move + probabilities. Omit `last_user_move` for pure evaluation. |

```bash
curl -s localhost:8000/api/health
curl -s localhost:8000/api/lessons | head -c 400
curl -s localhost:8000/api/evaluate?elo=1500 --data-urlencode "fen=rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1" -G
curl -s -X POST localhost:8000/api/move -H 'Content-Type: application/json' \
  -d '{"fen":"6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1","elo":1500,"last_user_move":"d1d8"}'
curl -s -X POST localhost:8000/api/move -H 'Content-Type: application/json' \
  -d '{"fen":"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1","elo":800,"last_user_move":"e2e5"}'  # 422 illegal
```

## How Elo conditioning works (fallback engine)

1-ply evaluation (material + piece-square tables + mobility + hanging-piece
SEE-lite penalties + fork/attack bonuses) → Elo-scaled softmax temperature
(800 Elo: flat/human-error-prone → 2200: sharp) + Elo-scaled noise +
beginner greediness bias toward captures/checks. Motif detection (royal fork,
pin, back-rank, promotion…) feeds the coach comments. Deterministic per
`(fen, elo)`.

## Tests performed

- All 15 puzzle solutions asserted legal at import (`puzzles.get_lessons()`),
  mate-in-1s verified by brute force; `Nc7+` fork, `Qh4#`, `Kf7` mate-in-2
  lines verified with python-chess.
- Live server: `/api/health`, `/api/lessons`, `/api/evaluate`, good move
  (Brilliant + reply), blunder move (Blunder, −1 heart info), illegal move
  (422), malformed FEN (422), frontend served at `/`.
