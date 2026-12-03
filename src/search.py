"""Look ahead several half-moves, using the model to judge the final positions.

Depth 2 means: my move, then your best reply.
"""
import chess
import torch

from model import encode_board

MATE = 1000.0  # far above any material or model score

# Hand-written chess knowledge, not something the model learned.
PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}


def choose_move_search(board, model, depth=2, use_material=True):
    model.eval()
    best_move = None
    best_score = float("-inf")

    with torch.no_grad():
        for move in ordered_moves(board):
            board.push(move)
            score = -negamax(board, model, depth - 1, float("-inf"), -best_score, 1, use_material)
            board.pop()

            if score > best_score:
                best_score = score
                best_move = move

    return best_move


def negamax(board, model, depth, alpha, beta, ply, use_material):
    """Score the position for the side to move, with alpha-beta pruning."""
    if not any(board.legal_moves):
        # Subtracting ply from MATE makes the quickest checkmate score best.
        return -(MATE - ply) if board.is_check() else 0.0

    # A position seen before can be repeated again, so treat it as a draw.
    if board.is_insufficient_material() or board.halfmove_clock >= 100 or board.is_repetition(2):
        return 0.0

    if depth <= 0:
        score = evaluate(board, model, use_material)  # from White's point of view
        return score if board.turn == chess.WHITE else -score

    best = float("-inf")

    for move in ordered_moves(board):
        board.push(move)
        score = -negamax(board, model, depth - 1, -beta, -alpha, ply + 1, use_material)
        board.pop()

        best = max(best, score)
        alpha = max(alpha, score)

        if alpha >= beta:
            break  # the opponent would never allow this line

    return best


def evaluate(board, model, use_material):
    """Positive favors White, negative favors Black."""
    score = model(encode_board(board)).item()

    # The model's -1 to +1 score is worth at most one pawn either way, so
    # material counts most and the model chooses between similar positions.
    if use_material:
        score += material_balance(board)

    return score


def material_balance(board):
    return sum(
        value * (len(board.pieces(piece, chess.WHITE)) - len(board.pieces(piece, chess.BLACK)))
        for piece, value in PIECE_VALUES.items()
    )


def ordered_moves(board):
    # Trying captures and promotions first lets alpha-beta skip more lines.
    return sorted(
        board.legal_moves,
        key=lambda move: board.is_capture(move) or move.promotion is not None,
        reverse=True,
    )
