"""ChessML game server. The player is White and ChessML is Black.

Set CHESS_INVITE_CODES (comma separated) and CHESS_ADMIN_PASSWORD, then run:
    python server.py
"""
import json
import os
import secrets
import sys
import time
from pathlib import Path

import chess
import chess.pgn
import torch
import uvicorn
from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse
from starlette.routing import Route

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from search import choose_move_search
from model import ChessModel

DATA_PATH = ROOT / "data" / "games.pgn"
MODEL_PATH = ROOT / "checkpoints" / "chess_model.pt"

INVITE_CODES = {c.strip() for c in os.environ.get("CHESS_INVITE_CODES", "").split(",") if c.strip()}
ADMIN_PASSWORD = os.environ.get("CHESS_ADMIN_PASSWORD", "")

MAX_GAMES_PER_CODE = 3
MAX_REQUESTS_PER_MINUTE = 60

games = {}     # game_id -> game info, lost if the server restarts
requests = {}  # invite code -> recent request times

model = ChessModel()
if MODEL_PATH.exists():
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
model.eval()


def check_code(request):
    code = request.headers.get("x-invite-code", "")
    if code not in INVITE_CODES:
        raise HTTPException(401, "Invalid invite code")

    now = time.time()
    recent = [t for t in requests.get(code, []) if now - t < 60]
    if len(recent) >= MAX_REQUESTS_PER_MINUTE:
        raise HTTPException(429, "Too many requests, wait a minute")
    requests[code] = recent + [now]
    return code


def find_game(request):
    code = check_code(request)
    info = games.get(request.path_params["game_id"])
    if info is None or info["code"] != code:
        raise HTTPException(404, "Game not found")
    return info


def state(game_id, info):
    board = info["board"]
    over = info["result"] is not None
    return {
        "game_id": game_id,
        "fen": board.fen(),
        "legal_moves": [] if over else [m.uci() for m in board.legal_moves],
        "moves": [m.uci() for m in board.move_stack],
        "check": board.is_check(),
        "game_over": over,
        "result": info["result"],
    }


def finish(info, result):
    info["result"] = result
    if not info["board"].move_stack:
        return  # nothing was played, so there is nothing to learn from

    game = chess.pgn.Game.from_board(info["board"])
    game.headers["White"] = "Player"
    game.headers["Black"] = "ChessML"
    game.headers["Result"] = result

    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(DATA_PATH, "a", encoding="utf-8") as file:
        file.write(str(game) + "\n\n")


def finish_if_over(info):
    outcome = info["board"].outcome(claim_draw=True)
    if outcome:
        finish(info, outcome.result())
    return outcome is not None


async def new_game(request):
    code = check_code(request)

    # Keep only a few games per code so memory cannot fill up.
    mine = [gid for gid, info in games.items() if info["code"] == code]
    while len(mine) >= MAX_GAMES_PER_CODE:
        del games[mine.pop(0)]

    game_id = secrets.token_urlsafe(12)
    games[game_id] = {"code": code, "board": chess.Board(), "result": None}
    return JSONResponse(state(game_id, games[game_id]))


async def make_move(request):
    # Read the body first: nothing below pauses, so two moves cannot overlap.
    body = b""
    async for chunk in request.stream():
        body += chunk
        if len(body) > 200:
            raise HTTPException(413, "Request too large")

    info = find_game(request)
    if info["result"] is not None:
        raise HTTPException(409, "Game is already over")

    try:
        move = chess.Move.from_uci(json.loads(body)["move"])
    except (ValueError, KeyError, TypeError, AttributeError):
        raise HTTPException(400, 'Send JSON like {"move": "e2e4"}')

    board = info["board"]
    if move not in board.legal_moves:
        raise HTTPException(400, "Illegal move")

    board.push(move)
    if not finish_if_over(info):
        board.push(choose_move_search(board, model))
        finish_if_over(info)

    return JSONResponse(state(request.path_params["game_id"], info))


async def resign(request):
    info = find_game(request)
    if info["result"] is not None:
        raise HTTPException(409, "Game is already over")
    finish(info, "0-1")
    return JSONResponse(state(request.path_params["game_id"], info))


async def watch(request):
    password = request.headers.get("x-admin-password", "")
    if not ADMIN_PASSWORD or not secrets.compare_digest(password.encode(), ADMIN_PASSWORD.encode()):
        raise HTTPException(401, "Wrong password")
    return JSONResponse([dict(state(gid, info), invite_code=info["code"]) for gid, info in games.items()])


async def error(request, exc):
    return JSONResponse({"error": exc.detail}, status_code=exc.status_code)


app = Starlette(
    routes=[
        Route("/games", new_game, methods=["POST"]),
        Route("/games/{game_id}/move", make_move, methods=["POST"]),
        Route("/games/{game_id}/resign", resign, methods=["POST"]),
        Route("/admin/games", watch, methods=["GET"]),
    ],
    exception_handlers={HTTPException: error},
)


if __name__ == "__main__":
    if not INVITE_CODES:
        sys.exit("Set CHESS_INVITE_CODES before starting the server.")
    # 127.0.0.1 means only this computer can connect.
    uvicorn.run(app, host="127.0.0.1", port=8000)
