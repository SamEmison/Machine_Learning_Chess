
from pathlib import Path
import math
import sys

import chess
import chess.engine
import chess.pgn
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from model import ChessModel
from search import choose_move_search
from elo import load_elo_data, record_game, set_rating


STOCKFISH_PATH = (
    r"C:\Users\blueh\Downloads\stockfish-windows-x86-64-universal"
    r"\stockfish\stockfish-windows-x86-64-universal.exe"
)

MODEL_PATH = ROOT / "checkpoints" / "chess_model.pt"
PGN_PATH = ROOT / "data" / "engine_tests.pgn"

# Four games, with ChessML playing each color twice.
NUMBER_OF_GAMES = 4

# Stockfish's minimum UCI Elo setting from your installation.
STOCKFISH_ELO = 1320

# Prevent games from running indefinitely.
MAX_PLIES = 200


def load_chessml():
    model = ChessModel()

    if not MODEL_PATH.exists():
        print("WARNING: No trained model found.")
        print("Testing the current untrained model instead.")
    else:
        model.load_state_dict(
            torch.load(
                MODEL_PATH,
                map_location="cpu",
                weights_only=True,
            )
        )

    model.eval()
    return model


def play_game(engine, model, chessml_color, game_number):
    board = chess.Board()
    game = chess.pgn.Game()
    game.headers["Event"] = "ChessML Engine Test"
    game.headers["Round"] = str(game_number)
    game.headers["White"] = (
        "ChessML" if chessml_color == chess.WHITE else "Stockfish 19"
    )
    game.headers["Black"] = (
        "Stockfish 19" if chessml_color == chess.WHITE else "ChessML"
    )

    node = game

    while not board.is_game_over(claim_draw=True):
        if board.ply() >= MAX_PLIES:
            print("Move limit reached; recording a draw.")
            result = "1/2-1/2"
            break

        if board.turn == chessml_color:
            move = choose_move_search(board, model)

            if move is None or move not in board.legal_moves:
                raise RuntimeError("ChessML did not produce a legal move.")
        else:
            response = engine.play(
                board,
                chess.engine.Limit(time=0.1),
            )
            move = response.move

        if move is None:
            raise RuntimeError("The chess engine returned no move.")

        board.push(move)
        node = node.add_variation(move)

    else:
        result = board.result(claim_draw=True)

    game.headers["Result"] = result

    if result == "1/2-1/2":
        chessml_result = "draw"
    else:
        chessml_won = (
            (result == "1-0" and chessml_color == chess.WHITE)
            or (result == "0-1" and chessml_color == chess.BLACK)
        )
        chessml_result = "win" if chessml_won else "loss"

    PGN_PATH.parent.mkdir(parents=True, exist_ok=True)

    exporter = chess.pgn.StringExporter(
        headers=True,
        variations=False,
        comments=False,
    )

    with open(PGN_PATH, "a", encoding="utf-8") as file:
        file.write(game.accept(exporter) + "\n\n")

    record_game("engine_test", chessml_result)

    print(
        f"Game {game_number}: ChessML {chessml_result.upper()} "
        f"({result})"
    )

    return chessml_result


def calculate_provisional_rating(results):
    # Count draws as half a point.
    points = (
        results.count("win") + 0.5 * results.count("draw")
    )

    # Smoothing avoids infinite ratings after an all-win or all-loss batch.
    score = (points + 0.5) / (len(results) + 1)

    rating = STOCKFISH_ELO + 400 * math.log10(
        score / (1 - score)
    )

    return round(rating)


def main():
    print("Preparing ChessML for engine testing...")

    model = load_chessml()
    results = []

    try:
        with chess.engine.SimpleEngine.popen_uci(
            STOCKFISH_PATH
        ) as engine:
            engine.configure({
                "Threads": 1,
                "Hash": 128,
                "UCI_LimitStrength": True,
                "UCI_Elo": STOCKFISH_ELO,
            })

            for index in range(NUMBER_OF_GAMES):
                # Alternate ChessML between White and Black.
                chessml_color = (
                    chess.WHITE if index % 2 == 0 else chess.BLACK
                )

                print(
                    f"\nStarting game {index + 1}/"
                    f"{NUMBER_OF_GAMES}..."
                )

                result = play_game(
                    engine,
                    model,
                    chessml_color,
                    index + 1,
                )
                results.append(result)

    except (OSError, chess.engine.EngineError) as error:
        print(f"Stockfish error: {error}")
        print("Check STOCKFISH_PATH and try again.")
        return

    wins = results.count("win")
    draws = results.count("draw")
    losses = results.count("loss")

    print("\n--- Engine Test Results ---")
    print(f"Wins:   {wins}")
    print(f"Draws:  {draws}")
    print(f"Losses: {losses}")
    print(f"Games:  {len(results)}")

    rating = calculate_provisional_rating(results)
    set_rating(
        rating,
        "Provisional estimate from Stockfish 19 test batch (lookahead depth 2, piece values)",
    )

    print(f"\nProvisional ChessML rating: {rating} Elo")
    print(f"PGN saved to: {PGN_PATH}")
    print("This estimate is based on a small test batch.")
    print("Run more games before treating it as reliable.")


if __name__ == "__main__":
    main()
