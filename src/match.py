"""Play two ChessML models against each other to see which is stronger.

Example, from the project folder:
    python src/match.py checkpoints/old_model.pt checkpoints/chess_model.pt

To measure lookahead, use one model twice and search deeper with one side:
    python src/match.py checkpoints/chess_model.pt checkpoints/chess_model.pt --new-depth 2

To measure the piece-value score, give it to one side only:
    python src/match.py checkpoints/chess_model.pt checkpoints/chess_model.pt \
        --old-depth 2 --new-depth 2 --new-material
"""
import argparse
import math
import random
from collections import Counter
from pathlib import Path

import chess
import torch

from game import choose_move
from model import ChessModel
from search import choose_move_search

OPENING_PLIES = 4      # random half-moves before the models take over
MAX_PLIES = 200        # longer games count as draws
MIN_PAIRS_FOR_VERDICT = 20


def load_model(path):
    # Fail on a wrong path, so an untrained model is never tested by accident.
    if not Path(path).is_file():
        raise SystemExit(f"Model file not found: {path}")

    model = ChessModel()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    return model


def random_opening(rng):
    while True:
        board = chess.Board()
        for _ in range(OPENING_PLIES):
            if board.is_game_over():
                break
            board.push(rng.choice(list(board.legal_moves)))

        if not board.is_game_over():
            return board


def pick_move(board, player):
    model, depth, material = player
    # Depth 1 without material is the original move selection.
    if depth == 1 and not material:
        return choose_move(board, model)
    return choose_move_search(board, model, depth, material)


def play_game(opening, white, black):
    """Return White's score (1, 0.5 or 0) and the reason the game ended."""
    board = opening.copy()

    while not board.is_game_over(claim_draw=True) and board.ply() < MAX_PLIES:
        player = white if board.turn == chess.WHITE else black
        board.push(pick_move(board, player))

    outcome = board.outcome(claim_draw=True)

    if outcome is None:
        return 0.5, "move limit"

    reason = outcome.termination.name.lower().replace("_", " ")

    if outcome.winner is None:
        return 0.5, reason

    return (1.0 if outcome.winner == chess.WHITE else 0.0), reason


def elo_difference(score):
    if score <= 0:
        return "-infinity"
    if score >= 1:
        return "+infinity"
    return f"{400 * math.log10(score / (1 - score)):+.0f}"


def summarize(pair_scores):
    """pair_scores holds the new model's average score for each opening."""
    count = len(pair_scores)
    mean = sum(pair_scores) / count

    if count < MIN_PAIRS_FOR_VERDICT:
        return mean, None, None, "Too few games to judge."

    variance = sum((s - mean) ** 2 for s in pair_scores) / (count - 1)
    margin = 1.96 * math.sqrt(variance / count)  # about 95% confidence
    low, high = max(0.0, mean - margin), min(1.0, mean + margin)

    if low > 0.5:
        verdict = "The new model is stronger."
    elif high < 0.5:
        verdict = "The new model is weaker."
    else:
        verdict = "No clear difference. Try more games."

    return mean, low, high, verdict


def main():
    parser = argparse.ArgumentParser(description="Compare two ChessML models.")
    parser.add_argument("old_model")
    parser.add_argument("new_model")
    parser.add_argument("--games", type=int, default=200, help="even number of games")
    parser.add_argument("--seed", type=int, default=1, help="same seed, same openings")
    parser.add_argument("--old-depth", type=int, default=1, help="lookahead for the old player")
    parser.add_argument("--new-depth", type=int, default=1, help="lookahead for the new player")
    parser.add_argument("--old-material", action="store_true", help="old player counts piece values")
    parser.add_argument("--new-material", action="store_true", help="new player counts piece values")
    args = parser.parse_args()

    if args.games < 2 or args.games % 2:
        parser.error("--games must be an even number, at least 2")
    if args.old_depth < 1 or args.new_depth < 1:
        parser.error("depth must be at least 1")

    old = (load_model(args.old_model), args.old_depth, args.old_material)
    new = (load_model(args.new_model), args.new_depth, args.new_material)
    rng = random.Random(args.seed)

    wins = draws = losses = 0
    pair_scores = []

    endings = Counter()

    try:
        for pair in range(1, args.games // 2 + 1):
            opening = random_opening(rng)

            # New player takes White, then Black, from the same position.
            white_score, first_reason = play_game(opening, new, old)
            black_score, second_reason = play_game(opening, old, new)
            scores = [white_score, 1.0 - black_score]

            wins += scores.count(1.0)
            draws += scores.count(0.5)
            losses += scores.count(0.0)
            pair_scores.append(sum(scores) / 2)
            endings.update([first_reason, second_reason])

            if pair % 5 == 0:
                print(f"Games {pair * 2}/{args.games}: {wins}W {draws}D {losses}L", flush=True)
    except KeyboardInterrupt:
        print("\nStopped early. Results from completed pairs:")

    if not pair_scores:
        raise SystemExit("No games were completed.")

    mean, low, high, verdict = summarize(pair_scores)

    print("\n--- New model's results ---")
    print(f"Wins: {wins}  Draws: {draws}  Losses: {losses}")
    print(f"Score: {mean:.1%}  Elo difference: {elo_difference(mean)}")
    if low is not None:
        print(f"Likely score range: {low:.1%} to {high:.1%}")
    print(verdict)

    print("\nHow the games ended:")
    for reason, count in endings.most_common():
        print(f"  {reason}: {count}")


if __name__ == "__main__":
    main()
