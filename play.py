"""
play.py — Play Connect 4 against the best AC model (ac_iter_010.keras).

Usage:
    python play.py
"""

import os, sys
import numpy as np
import tensorflow as tf

sys.path.insert(0, os.path.dirname(__file__))
from engine.game import new_board, apply_move, check_win, is_draw, valid_moves

MODEL_PATH = os.path.join(os.path.dirname(__file__),
                          "models", "ac_checkpoints", "ac_iter_010.keras")

HUMAN = 0
AI    = 1

def load_model():
    print("Loading model…")
    model = tf.keras.models.load_model(MODEL_PATH)
    print("Ready.\n")
    return model

def display(board):
    """
    board[:,:,0] = human pieces, board[:,:,1] = AI pieces.
    Row 0 is top, row 5 is bottom.
    """
    print()
    for row in range(6):
        line = ""
        for col in range(7):
            if board[row, col, HUMAN] == 1:
                line += " O "
            elif board[row, col, AI] == 1:
                line += " X "
            else:
                line += " . "
        print("|" + line + "|")
    print("+" + "---" * 7 + "+")
    print("  " + "  ".join(str(c + 1) for c in range(7)))
    print()

def ai_move(model, board):
    """Greedy move from the AC model's perspective (AI = channel 0)."""
    board_ai_view = board[:, :, [AI, HUMAN]]
    x = board_ai_view[None, ...].astype(np.float32)
    out = model(x, training=False)
    # AC model returns [actor_probs, value]; handle plain softmax too
    probs = (out[0] if isinstance(out, (list, tuple)) else out).numpy().ravel()
    illegal = board[0].sum(axis=1) > 0
    probs[illegal] = 0.0
    if probs.sum() <= 0:
        return int(np.random.choice(valid_moves(board)))
    return int(np.argmax(probs))

def human_move(board):
    legal = valid_moves(board) + 1  # 1-indexed for display
    while True:
        try:
            col = int(input(f"Your move (columns {list(legal)}): ")) - 1
            if col + 1 not in legal:
                print("  Invalid column. Try again.")
            else:
                return col
        except ValueError:
            print("  Enter a number.")

def play():
    model = load_model()

    answer = input("Do you want to go first? (y/n): ").strip().lower()
    human_first = answer in ("y", "yes", "")
    print()

    board = new_board()
    # board[:,:,0] = human, board[:,:,1] = AI (absolute, fixed perspective)

    turn = HUMAN if human_first else AI

    print("You are O   AI is X\n")
    display(board)

    moves = 0

    while True:
        if turn == HUMAN:
            col = human_move(board)
            apply_move(board, col, HUMAN)
            moves += 1
            display(board)
            if check_win(board, HUMAN):
                print(f"You win! ({moves} moves)\n")
                break
            if is_draw(board):
                print(f"It's a draw. ({moves} moves)\n")
                break
            turn = AI

        else:
            col = ai_move(model, board)
            print(f"AI plays column {col + 1}")
            apply_move(board, col, AI)
            moves += 1
            display(board)
            if check_win(board, AI):
                print(f"AI wins! ({moves} moves)\n")
                break
            if is_draw(board):
                print(f"It's a draw. ({moves} moves)\n")
                break
            turn = HUMAN

if __name__ == "__main__":
    play()
