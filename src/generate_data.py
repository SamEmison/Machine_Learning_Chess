
import argparse
import math
import random
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import numpy as np

from model import encode_board


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

STOCKFISH_PATH = (
    r"C:\Users\blueh\Downloads\stockfish-windows-x86-64-universal"
    r"\stockfish\stockfish-windows-x86-64-universal.exe"
)

BATCH_SIZE = 100
MAX_PLIES = 160
MOVE_TIME = 0.02
ANALYSIS_DEPTH = 8
POSITIONS_PER_GAME = 3
SKILL_LEVEL = 5


def completed_batches():
    count = 0

    while True:
        number = count + 1

        pgn_path = DATA_DIR / f"selfplay_batch_{number:04d}.pgn"
        npz_path = DATA_DIR / f"training_batch_{number:04d}.npz"

        if pgn_path.exists() and npz_path.exists():
            count += 1
        else:
            break

    return count


def play_one_game(engine, game_number):
    board = chess.Board()
    game = chess.pgn.Game()

    game.headers["Event"] = "ChessML Stockfish Self-Play"
    game.headers["Round"] = str(game_number)
    game.headers["White"] = "Stockfish 19"
    game.headers["Black"] = "Stockfish 19"

    node = game
    positions = [board.copy(stack=False)]

    # Random opening moves introduce some variety.
    opening_plies = random.randint(2, 6)

    for _ in range(opening_plies):
        legal_moves = list(board.legal_moves)

        if not legal_moves:
            break

        move = random.choice(legal_moves)
        board.push(move)
        node = node.add_variation(move)
        positions.append(board.copy(stack=False))

    # Let Stockfish play both sides.
    while not board.is_game_over(claim_draw=True):
        if board.ply() >= MAX_PLIES:
            break

        response = engine.play(
            board,
            chess.engine.Limit(time=MOVE_TIME),
        )

        if response.move is None:
            break

        board.push(response.move)
        node = node.add_variation(response.move)
        positions.append(board.copy(stack=False))

    if board.is_game_over(claim_draw=True):
        result = board.result(claim_draw=True)
    else:
        # Keep exceptionally long games bounded.
        result = "1/2-1/2"

    game.headers["Result"] = result

    return game, positions


def evaluate_positions(engine, positions):
    if len(positions) <= 5:
        return [], []

    # Select positions spread across the game.
    candidates = list(range(4, len(positions) - 1))
    count = min(POSITIONS_PER_GAME, len(candidates))

    selected = sorted(
        random.sample(candidates, count)
    )

    features = []
    targets = []

    for index in selected:
        board = positions[index]

        info = engine.analyse(
            board,
            chess.engine.Limit(depth=ANALYSIS_DEPTH),
        )

        score = info["score"].pov(chess.WHITE).score(
            mate_score=1000
        )

        # Convert centipawns to the model's -1 to +1 output range.
        target = math.tanh(score / 600.0)

        features.append(encode_board(board).numpy())
        targets.append(target)

    return features, targets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--games",
        type=int,
        default=100,
        help="Total target number of games to generate.",
    )
    args = parser.parse_args()

    if args.games < 1:
        raise ValueError("--games must be at least 1.")

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    total_batches = math.ceil(args.games / BATCH_SIZE)
    finished = completed_batches()

    if finished >= total_batches:
        print(f"Already have {args.games} games in completed batches.")
        return

    games_done = finished * BATCH_SIZE

    print(f"Target games: {args.games}")
    print(f"Completed batches: {finished}")
    print(f"Starting at game: {games_done + 1}")

    try:
        with chess.engine.SimpleEngine.popen_uci(
            STOCKFISH_PATH
        ) as engine:
            engine.configure({
                "Threads": 1,
                "Hash": 128,
                "Skill Level": SKILL_LEVEL,
            })

            for batch_number in range(finished + 1, total_batches + 1):
                batch_games = min(
                    BATCH_SIZE,
                    args.games - games_done,
                )

                print(
                    f"\nBatch {batch_number}/{total_batches}: "
                    f"{batch_games} games"
                )

                batch_pgn = []
                all_features = []
                all_targets = []

                for offset in range(batch_games):
                    game_number = games_done + offset + 1

                    game, positions = play_one_game(
                        engine,
                        game_number,
                    )

                    features, targets = evaluate_positions(
                        engine,
                        positions,
                    )

                    batch_pgn.append(game)
                    all_features.extend(features)
                    all_targets.extend(targets)

                    if (offset + 1) % 10 == 0:
                        print(
                            f"  Games completed: {offset + 1}/"
                            f"{batch_games}"
                        )

                pgn_path = DATA_DIR / (
                    f"selfplay_batch_{batch_number:04d}.pgn"
                )
                npz_path = DATA_DIR / (
                    f"training_batch_{batch_number:04d}.npz"
                )

                exporter = chess.pgn.StringExporter(
                    headers=True,
                    variations=False,
                    comments=False,
                )

                # Save only after the batch finishes.
                with open(pgn_path, "w", encoding="utf-8") as file:
                    for game in batch_pgn:
                        file.write(game.accept(exporter) + "\n\n")

                np.savez_compressed(
                    npz_path,
                    positions=np.asarray(
                        all_features, dtype=np.float32
                    ),
                    targets=np.asarray(
                        all_targets, dtype=np.float32
                    ),
                )

                games_done += batch_games

                print(f"Saved {pgn_path}")
                print(f"Saved {npz_path}")
                print(f"Total completed games: {games_done}")

    except (OSError, chess.engine.EngineError) as error:
        print(f"\nStockfish error: {error}")
        print("Check STOCKFISH_PATH and your Stockfish installation.")
        return

    print("\nData generation finished.")


if __name__ == "__main__":
    main()
