import numpy as np

def new_board():
    return np.zeros((6, 7, 2), dtype = np.float32)

def valid_moves(board):
    return np.where(board[0].sum(axis = 1) == 0)[0]

def apply_move(board, col, player):
    for row in range(5, -1, -1):
        if board[row, col].sum() == 0:
            board[row, col, player] = 1
            return True
    return False

def check_win(board, player):
    b = board[:, :, player]

    # horizontal
    for r in range(6):
        for c in range(4):
            if np.all(b[r, c:c+4]):
                return True

    # vertical
    for c in range(7):
        for r in range(3):
            if np.all(b[r:r+4, c]):
                return True

    # diagonal down-right
    for r in range(3):
        for c in range(4):
            if all(b[r+i, c+i] for i in range(4)):
                return True

    # diagonal up-right
    for r in range(3, 6):
        for c in range(4):
            if all(b[r-i, c+i] for i in range(4)):
                return True

    return False

def is_draw(board):
    return np.all(board.sum(axis = 2) > 0)