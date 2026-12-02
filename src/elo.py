# Calculates the Elo of the chess AI

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ELO_PATH = ROOT / "data" / "elo.json"


def default_elo_data():
    return {
        "rating": None,
        "engine_test_games": 0,
        "engine_test_wins": 0,
        "engine_test_draws": 0,
        "engine_test_losses": 0,
        "website_games": 0,
        "website_wins": 0,
        "website_draws": 0,
        "website_losses": 0,
        "rating_history": [],
    }


def load_elo_data():
    """Load Elo statistics, or return an unrated starting record."""
    if not ELO_PATH.exists():
        return default_elo_data()

    try:
        with open(ELO_PATH, "r", encoding="utf-8") as file:
            data = json.load(file)

        defaults = default_elo_data()
        defaults.update(data)
        return defaults

    except (json.JSONDecodeError, OSError):
        print("Warning: Could not read elo.json. Using default statistics.")
        return default_elo_data()


def save_elo_data(data):
    """Save Elo statistics locally."""
    ELO_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(ELO_PATH, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)



def record_game(source, result):
    """
    Record a ChessML game result.

    source: "engine_test" or "website"
    result: "win", "draw", or "loss"
    """
    if source not in ("engine_test", "website"):
        raise ValueError("Source must be 'engine_test' or 'website'.")

    if result not in ("win", "draw", "loss"):
        raise ValueError("Result must be 'win', 'draw', or 'loss'.")

    data = load_elo_data()

    data[f"{source}_games"] += 1

    result_key = {
        "win": f"{source}_wins",
        "draw": f"{source}_draws",
        "loss": f"{source}_losses",
    }[result]

    data[result_key] += 1

    save_elo_data(data)
    return data



def set_rating(rating, reason):
    """Set ChessML's rating after a completed rating assessment."""
    if not isinstance(rating, int) or rating < 0:
        raise ValueError("Rating must be a non-negative integer.")

    data = load_elo_data()
    previous_rating = data["rating"]

    data["rating"] = rating
    data["rating_history"].append({
        "rating": rating,
        "previous_rating": previous_rating,
        "reason": reason,
    })

    save_elo_data(data)
    return data
