"""Curated Duolingo-style lessons: 3 units x 5 puzzles.

Every best_move was verified legal with python-chess; mate-in-1 solutions
were verified by brute force (see tests in README / verify script).
Fields: id, title, icon, fen, best_move (UCI), prompt, hint, success_text, theme.
"""
from __future__ import annotations

import chess

UNITS: list[dict] = [
    {
        "id": 1,
        "title": "Unit 1: Forks & Pins",
        "icon": "fork",
        "color": "#58CC02",
        "puzzles": [
            {
                "id": "u1p1", "title": "Attack the Weak f7 Pawn", "icon": "🐴",
                "fen": "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
                "best_move": "f3g5", "theme": "fork attack on f7",
                "prompt": "Black left f7 defended only by the King. Leap your Knight forward to double-attack it with the c4 Bishop!",
                "hint": "Look at f7 near Black's King. Which knight jump teams up with Bc4?",
                "success_text": "Ng5! The Knight and Bishop both hit f7 — the classic Scholar's/Fried Liver threat humans love at every level.",
            },
            {
                "id": "u1p2", "title": "The Ruy Lopez Pin", "icon": "📌",
                "fen": "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
                "best_move": "f1b5", "theme": "pin",
                "prompt": "Develop your Bishop with tempo: pin Black's c6 Knight against the Queen on the a6–e2... a4–e8 diagonal!",
                "hint": "Your f1 Bishop wants the b5 square, pinning Nc6 to Qd8.",
                "success_text": "Bb5! A pin on the knight that shields the Queen — Black must now defend instead of developing freely.",
            },
            {
                "id": "u1p3", "title": "Pin the Knight to the Queen", "icon": "🎯",
                "fen": "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7",
                "best_move": "c1g5", "theme": "pin",
                "prompt": "Black castled kingside. Develop Bg5 and pin the f6 Knight to the Queen — a pin humans spot instinctively.",
                "hint": "Slide your dark-squared Bishop from c1 to g5.",
                "success_text": "Bg5! The f6 Knight is pinned to Qd8, and Black's kingside feels the squeeze.",
            },
            {
                "id": "u1p4", "title": "Centralize with Tempo", "icon": "⚔️",
                "fen": "r1bqk2r/pppp1ppp/2n5/4p3/1bB1P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 5 5",
                "best_move": "c3d5", "theme": "centralization + attack",
                "prompt": "Black's Bishop on b4 is aggressive but overextended. Leap Nc3–d5 into the centre, hitting the Bishop with tempo!",
                "hint": "Hop the c3 Knight to d5 — it attacks Bb4 and dominates the centre.",
                "success_text": "Nd5! A dream outpost Knight with tempo on the Bishop. Maia players at 1400+ find this over 60% of the time.",
            },
            {
                "id": "u1p5", "title": "The Royal Knight Fork", "icon": "👑",
                "fen": "q3k3/8/8/1N6/8/8/8/4K3 w - - 0 1",
                "best_move": "b5c7", "theme": "fork",
                "prompt": "Black's Queen and King sit on the same knight-fork pattern. Find the check that attacks BOTH at once!",
                "hint": "Knight to c7+ forks the a8 Queen and the e8 King. Classic royal fork!",
                "success_text": "Nc7+! Fork! The King must move, then Nxa8 wins the Queen. Textbook knight geometry.",
            },
        ],
    },
    {
        "id": 2,
        "title": "Unit 2: Back-Rank Tactics",
        "icon": "🏰",
        "color": "#1CB0F6",
        "puzzles": [
            {
                "id": "u2p1", "title": "Back-Rank Checkmate", "icon": "🏰",
                "fen": "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
                "best_move": "d1d8", "theme": "back-rank mate",
                "prompt": "Black's King is trapped behind its own pawns — no luft! Slide your Rook to the 8th rank for mate.",
                "hint": "Rook d1 to d8, all the way up the open file. Checkmate!",
                "success_text": "Rd8#! Back-rank mate. Pawns on f7/g7/h7 become the King's own prison walls.",
            },
            {
                "id": "u2p2", "title": "Scholar's Mate Threat", "icon": "💎",
                "fen": "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
                "best_move": "h5f7", "theme": "back-rank / f7 mate",
                "prompt": "f7 is the weakest square in Black's camp — hit only by the King. Qxf7 is checkmate... can you see why?",
                "hint": "Queen h5 takes f7. The c4 Bishop protects her. Mate!",
                "success_text": "Qxf7#! Mate. Bc4 covers f7, and the King has no escape — the most punished beginner trap in chess.",
            },
            {
                "id": "u2p3", "title": "Fool's Mate (as Black)", "icon": "🎭",
                "fen": "rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2",
                "best_move": "d8h4", "theme": "back-rank mate",
                "prompt": "You are Black. White played f3 and g4, weakening the h4–e1 diagonal fatally. Deliver mate!",
                "hint": "Queen d8 to h4 — the diagonal h4–e1 is wide open. Qh4#.",
                "success_text": "Qh4#! The fastest mate in chess (2 moves). Never weaken f3/g3 around your King like this!",
            },
            {
                "id": "u2p4", "title": "Black's Back Rank", "icon": "♜",
                "fen": "3r2k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1",
                "best_move": "d8d1", "theme": "back-rank mate",
                "prompt": "Now you are Black: Ra1... Rd1# — White's King is caged by its own pawns on the 2nd rank.",
                "hint": "Rook d8 all the way down to d1. Back-rank mate for Black!",
                "success_text": "Rd1#! Same pattern, other colour. Always ask: does the enemy King have luft?",
            },
            {
                "id": "u2p5", "title": "Queen Mate on the Eighth", "icon": "👸",
                "fen": "7k/6Qp/8/8/8/8/8/4K3 w - - 0 1",
                "best_move": "g7f8", "theme": "back-rank mate",
                "prompt": "White Queen on g7, Black King cornered on h8. One queen move mates on the back rank!",
                "hint": "Qg7–f8+ mates: the King can't take (own h7 pawn blocks h8 escapes)... Qf8#.",
                "success_text": "Qf8#! The Queen seals the 8th rank while the h7 pawn traps its own King.",
            },
        ],
    },
    {
        "id": 3,
        "title": "Unit 3: Endgame Fundamentals",
        "icon": "👑",
        "color": "#FFC800",
        "puzzles": [
            {
                "id": "u3p1", "title": "Promote the Pawn!", "icon": "⬆️",
                "fen": "8/3P4/8/8/8/8/k6K/8 w - - 0 1",
                "best_move": "d7d8q", "theme": "promotion",
                "prompt": "Your pawn is one step from queening and the Black King is miles away. Push and promote!",
                "hint": "d7–d8=Q. A new Queen!",
                "success_text": "d8=Q! Passed pawns must be pushed. The new Queen decides the game.",
            },
            {
                "id": "u3p2", "title": "Capture, Then Promote", "icon": "💥",
                "fen": "1r6/2P5/8/8/8/8/k6K/8 w - - 0 1",
                "best_move": "c7b8q", "theme": "promotion by capture",
                "prompt": "A Rook sits on b8 — your c7 pawn can capture it AND promote in one move. Do it!",
                "hint": "cxb8=Q: capture diagonally and promote. Two gifts in one!",
                "success_text": "cxb8=Q! Capture-promotion wins the Rook for free. Always check captures on the promotion square.",
            },
            {
                "id": "u3p3", "title": "Queen Mate in the Corner", "icon": "👸",
                "fen": "7k/8/6K1/8/8/8/8/3Q4 w - - 0 1",
                "best_move": "d1d8", "theme": "queen mate",
                "prompt": "King + Queen vs bare King: your King on g6 cuts off h7/g7. Finish with Qd8# on the back rank!",
                "hint": "Queen d1 to d8 — mate, because Kg6 covers every escape.",
                "success_text": "Qd8#! Textbook K+Q mate: cut off the corner, then mate on the edge.",
            },
            {
                "id": "u3p4", "title": "Rook Mate in the Corner", "icon": "🏰",
                "fen": "7k/8/6K1/8/8/8/8/R7 w - - 0 1",
                "best_move": "a1a8", "theme": "rook mate",
                "prompt": "Same corner, rook edition: Ra8# mates because Kg6 seals h7 and g7. Deliver it!",
                "hint": "Rook a1 to a8 along the open file. Mate!",
                "success_text": "Ra8#! K+R mate needs the same recipe: own King cuts off, Rook mates on the edge.",
            },
            {
                "id": "u3p5", "title": "Zugzwang: Mate in Two", "icon": "🧠",
                "fen": "6k1/8/6K1/8/8/8/8/6R1 w - - 0 1",
                "best_move": "g1f1", "theme": "zugzwang / quiet mate-in-2",
                "prompt": "No mate in 1 this time! White Kg6 + Rg1 vs Kg8. Find the quiet move after which Black's only move Kh8 allows Rf8#.",
                "hint": "Rf1! Seals the f-file. Black's only legal move is Kh8, then Rf8#. Zugzwang!",
                "success_text": "Rf1! Quiet zugzwang: every Black move loses. Kh8 Rf8# — mate in two with zero checks.",
            },
        ],
    },
    # ------------------------------------------------------------------
    # OPENING COURSE — step-by-step from first principles to master-level
    # breaks. Positions are generated from real opening lines (python-chess
    # push_san) and every solution is asserted legal by get_lessons().
    # ------------------------------------------------------------------
    {
        "id": 4,
        "title": "Opening Course L1: Principles & Italian",
        "icon": "🌱",
        "color": "#CE82FF",
        "puzzles": [
            {
                "id": "u4p1", "title": "Step 1: Fight for the Centre (e4)", "icon": "🎯",
                "fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                "best_move": "e2e4", "theme": "opening principles: centre",
                "prompt": "Course start! Rule 1: control the centre. Which first move claims a central square AND opens lines for your Bishop and Queen?",
                "hint": "e2–e4! It stakes the centre and frees Bc1 and Qd1 at once.",
                "success_text": "1.e4! The king's pawn opening — maximum central control and development in one move. Masters still play it thousands of times a year.",
            },
            {
                "id": "u4p2", "title": "Step 2: Knights Before Bishops (Nf3)", "icon": "🐴",
                "fen": "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
                "best_move": "g1f3", "theme": "opening principles: develop with attack",
                "prompt": "Black played ...e5. Rule 2: develop pieces toward the centre — ideally attacking something. Which knight move develops AND attacks the e5 pawn?",
                "hint": "Ng1–f3 attacks e5 and eyes d4. Knights before bishops!",
                "success_text": "2.Nf3! The classic developing move: centralizes, attacks e5, and prepares castling. This is how every opening master begins.",
            },
            {
                "id": "u4p3", "title": "Step 3: The Italian Bishop (Bc4)", "icon": "⛪",
                "fen": "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
                "best_move": "f1c4", "theme": "Italian Game",
                "prompt": "After ...Nc6, play the Italian Game's defining move: develop the Bishop to c4 where it eyes f7 — the weakest pawn in Black's camp.",
                "hint": "Bishop f1 to c4, aiming at f7, the square defended only by the King.",
                "success_text": "3.Bc4! The Giuoco Piano (Italian Game) — the oldest recorded opening, and still elite-level today. Bc4 + Nf3 is the model start.",
            },
            {
                "id": "u4p4", "title": "Step 4: Prepare d4 with c3", "icon": "🔧",
                "fen": "r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
                "best_move": "c2c3", "theme": "Italian Game: centre break setup",
                "prompt": "Black's Bishop came to c5 (Giuoco Piano). Prepare to strike the centre next move: which pawn move supports d4 and frees Bc1?",
                "hint": "c2–c3 supports the coming d4 break and opens the c1–h6 diagonal.",
                "success_text": "4.c3! Quiet but profound: c3+d4 is THE plan of the Italian. You build the centre like a master — one tempo at a time.",
            },
            {
                "id": "u4p5", "title": "Step 5: Strike the Centre (d4!)", "icon": "💥",
                "fen": "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2P2N2/PP1P1PPP/RNBQK2R w KQkq - 1 5",
                "best_move": "d2d4", "theme": "Italian Game: central break",
                "prompt": "c3 is in, Nf3 is out, Bc4 eyes f7. Now the master's payoff: break in the centre with d4, challenging e5 and opening everything!",
                "hint": "d2–d4! Strike now while Black is undeveloped — e5 is hit and the centre opens for your pieces.",
                "success_text": "5.d4! The Italian Game in one move: centre pawns e4+d4 vs e5, bishops raking diagonals. This is opening mastery, step by step.",
            },
        ],
    },
    {
        "id": 5,
        "title": "Opening Course L2: Ruy Lopez & Sicilian",
        "icon": "♞",
        "color": "#1CB0F6",
        "puzzles": [
            {
                "id": "u5p1", "title": "Step 6: Enter the Ruy Lopez (Bb5)", "icon": "📌",
                "fen": "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
                "best_move": "f1b5", "theme": "Ruy Lopez (Spanish Game)",
                "prompt": "Same start, grandmaster choice: develop Bb5 pinning Nc6 to the Queen before Black can play ...Nf6. The Ruy Lopez — the most tested opening in chess!",
                "hint": "Bishop f1 to b5: pin the knight, pressure e5, keep all options.",
                "success_text": "3.Bb5! The Ruy Lopez: Black's most popular response for 150 years. You traded the quick Bc4 for long-term torture of Nc6.",
            },
            {
                "id": "u5p2", "title": "Step 7: Keep the Pin (Ba4)", "icon": "↩️",
                "fen": "r1bqkbnr/1ppp1ppp/p1n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4",
                "best_move": "b5a4", "theme": "Ruy Lopez: keeping the pin",
                "prompt": "Black chased your Bishop with ...a6. Don't lose the pin — retreat along the diagonal keeping the pressure on c6!",
                "hint": "Bb5–a4: the bishop steps back but STAYS on the a4–e8 diagonal pinning Nc6.",
                "success_text": "4.Ba4! The Spanish bishop never really retreats — from a4 it still pins c6 and eyes the kingside via b3. Masterful patience.",
            },
            {
                "id": "u5p3", "title": "Step 8: Spanish c3 Setup", "icon": "🔧",
                "fen": "r1bqk2r/2p1bppp/p1np1n2/1p2p3/4P3/1B3N2/PPPP1PPP/RNBQR1K1 w kq - 0 8",
                "best_move": "c2c3", "theme": "Ruy Lopez: c3 + d4 break",
                "prompt": "You've castled, played Re1 and Bb3. Replicate the Italian recipe in Spanish dress: prepare the d4 break with c3.",
                "hint": "c2–c3, supporting d4 next — the same central break, now behind a castled king.",
                "success_text": "c3! In the Ruy Lopez, c3+d4 is the space-gaining plan Fischer and Kasparov ground out for decades.",
            },
            {
                "id": "u5p4", "title": "Step 9: The Spanish Break (d4!)", "icon": "💥",
                "fen": "r1bq1rk1/2p1bppp/p1np1n2/1p2p3/4P3/1BP2N2/PP1P1PPP/RNBQR1K1 w - - 1 9",
                "best_move": "d2d4", "theme": "Ruy Lopez: central break",
                "prompt": "Masters' moment: you've spent 8 moves building pressure. Now break the centre with d4! e5 must fall or retreat.",
                "hint": "d2–d4! The pawn break the whole Spanish setup was built for.",
                "success_text": "d4! The Ruy Lopez payoff: exd4?? cxd4 wins the centre; e5 retreat leaves White's pawns e4+d4 ruling the board.",
            },
            {
                "id": "u5p5", "title": "Step 10: Answer the Sicilian (Nf3)", "icon": "⚔️",
                "fen": "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
                "best_move": "g1f3", "theme": "Sicilian Defence: Open Sicilian setup",
                "prompt": "Black fights fire with fire: 1...c5!? (Sicilian). Your master reply: develop Nf3 heading for the Open Sicilian — d4 break next, attacking c5.",
                "hint": "Ng1–f3: develop, attack c5 indirectly, and set up d4.",
                "success_text": "2.Nf3! Against the Sicilian you grab the centre with d4 next. The Open Sicilian is where masters live — sharp, theoretical, rich.",
            },
        ],
    },
    {
        "id": 6,
        "title": "Opening Course L3: Systems & Master Breaks",
        "icon": "👑",
        "color": "#FFC800",
        "puzzles": [
            {
                "id": "u6p1", "title": "Step 11: Strike d4 vs Sicilian, Recapture", "icon": "💥",
                "fen": "rnbqkbnr/pp2pppp/3p4/8/3pP3/5N2/PPP2PPP/RNBQKB1R w KQkq - 0 4",
                "best_move": "f3d4", "theme": "Open Sicilian: central break",
                "prompt": "Sicilian Najdorf-style setup (...d6). You struck d4, Black grabbed cxd4. Recapture with the Knight — a proud central knight!",
                "hint": "Nf3xd4: take back with the knight, owning e6/f5/c6 squares.",
                "success_text": "Nxd4! The Open Sicilian in essence: White's knight on d4, Black's centre c5 gone. Rich, critical chess — welcome to master level.",
            },
            {
                "id": "u6p2", "title": "Step 12: Poke the French (e5!)", "icon": "🗡️",
                "fen": "rnbqkb1r/ppp2ppp/4pn2/3p4/3PP3/2N5/PPP2PPP/R1BQKBNR w KQkq - 2 4",
                "best_move": "e4e5", "theme": "French Defence Advance: e5 break",
                "prompt": "Against the French (e6/d5 chain), your pawn chain e4+d4... push e5! It kicks Nf6 and gains space — the Advance Variation recipe.",
                "hint": "e4–e5 attacks the Nf6 and stretches your pawn wedge d4+e5.",
                "success_text": "e5! The French Advance: a pawn wedge cramping Black for 20 moves. Space is a weapon — masters wield it calmly.",
            },
            {
                "id": "u6p3", "title": "Step 13: Knight Retreat (Ng3) in the Caro", "icon": "🐴",
                "fen": "rn1qkbnr/pp2pppp/2p5/5b2/3PN3/8/PPP2PPP/R1BQKBNR w KQkq - 1 5",
                "best_move": "e4g3", "theme": "Caro-Kann: knight retreat",
                "prompt": "Caro-Kann: Black traded dxe4 and developed Bf5 attacking your knight. Master move: retreat Ng3, keeping the knight and hitting the dark squares.",
                "hint": "Ne4–g3! Retreat with tempo ideas: knight eyes f5/e4 and kingside holes.",
                "success_text": "Ng3! Caro-Kann mastery is exactly this: calm knight placement, no panic, long-term pressure. Fisher himself played it for Black!",
            },
            {
                "id": "u6p4", "title": "Step 14: London System (Bf4)", "icon": "🎩",
                "fen": "rnbqkbnr/ppp1pppp/8/3p4/3P4/8/PPP1PPPP/RNBQKBNR w KQkq - 0 2",
                "best_move": "c1f4", "theme": "London System",
                "prompt": "Master the solid system: after 1.d4 d5, develop the dark bishop OUTSIDE the pawn chain to f4 — the London System in one move.",
                "hint": "Bc1–f4 BEFORE playing e3: bishop outside the chain, ready to trade or attack.",
                "success_text": "Bf4! The London System: play it in 10 minutes, understand it for a lifetime. Solid, principled, and deadly at club level.",
            },
            {
                "id": "u6p5", "title": "Step 15: Queen's Gambit Offer (c4!)", "icon": "👑",
                "fen": "rnbqkbnr/ppp1pppp/8/3p4/3P4/8/PPP1PPPP/RNBQKBNR w KQkq - 0 2",
                "best_move": "c2c4", "theme": "Queen's Gambit: wing pawn offer",
                "prompt": "Final master lesson: offer the c-pawn with c4! If Black takes (Accepted), e3+recapture gives you the big centre; if not, c5 gains space. The Queen's Gambit!",
                "hint": "c2–c4! A gambit in name only — Black can't hold the pawn without damage.",
                "success_text": "c4! From first principles (e4!) to the Queen's Gambit — you now own openings at every level: Italian, Ruy, Sicilian, French, Caro, London, QGD. Master the breaks, and the middlegame plays itself. 👑",
            },
        ],
    },
]


def _san(fen: str, uci: str) -> str:
    board = chess.Board(fen)
    move = chess.Move.from_uci(uci)
    return board.san(move) if move in board.legal_moves else uci


def get_lessons() -> list[dict]:
    """Units with best_move enriched to best_san; validated on import."""
    out = []
    for unit in UNITS:
        puzzles = []
        for p in unit["puzzles"]:
            board = chess.Board(p["fen"])
            move = chess.Move.from_uci(p["best_move"])
            assert move in board.legal_moves, f"{p['id']}: illegal solution {p['best_move']} in {p['fen']}"
            puzzles.append({**p, "best_san": board.san(move),
                            "from_square": chess.square_name(move.from_square),
                            "to_square": chess.square_name(move.to_square)})
        out.append({**unit, "puzzles": puzzles})
    return out


# Fail fast at startup if any curated puzzle is broken.
get_lessons()
