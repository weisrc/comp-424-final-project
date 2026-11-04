"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view)
from constants import *
import numpy as np
import time


@register_agent("student_agent")
class StudentAgent(Agent):
    def __init__(self):
        super().__init__()
        self.name = "StudentAgent"

    def step(self, board, reserves, player, opponent):
        stack = [(True, board_to_state(board, player, opponent),
                  reserves_to_tuple(reserves, player, opponent))]

        obstacle = board_to_obstable_mask(board)

        while stack:
            is_max, state, reserves = stack.pop()

            if reserves[player, SMALL] > 0:
                place_mask = place_small_mask(state, obstacle)


Mask = int  # u16
State = int  # u96


S1, S2, M1, M2, L1, L2 = 0, 16, 32, 48, 64, 80
ALL = 0xffff


def reserves_to_tuple(reserves: np.ndarray, player: int, opponent: int) -> tuple[int, int, int, int, int, int]:
    # make use of python cached ints
    return (int(reserves[player, SMALL]), int(reserves[opponent, SMALL]),
            int(reserves[player, MEDIUM]), int(reserves[opponent, MEDIUM]),
            int(reserves[player, LARGE]), int(reserves[opponent, LARGE]))


def board_to_mask(board: np.ndarray, size: int, player: int) -> Mask:
    out = 0
    for y in range(BOARD_SIZE):
        for x in range(BOARD_SIZE):
            offset = y * BOARD_SIZE + x
            bit = board[y, x, size] == player
            out |= bit << offset
    return out


def board_to_state(board: np.ndarray, player: int, opponent: int) -> State:
    return 0 \
        | board_to_mask(board, SMALL, player) << S1 \
        | board_to_mask(board, SMALL, opponent) << S2 \
        | board_to_mask(board, MEDIUM, player) << M1 \
        | board_to_mask(board, MEDIUM, opponent) << M2 \
        | board_to_mask(board, LARGE, player) << L1 \
        | board_to_mask(board, LARGE, opponent) << L2


def board_to_obstable_mask(board: np.ndarray) -> Mask:
    return board_to_mask(board, SMALL, OBSTACLE)


def place_small_mask(state: State, obstacle: Mask) -> Mask:
    return ~(state >> S1 | state >> S2
             | state >> M1 | state >> M2
             | state >> L1 | state >> L2 | obstacle) & ALL


def place_medium_mask(state: State, obstacle: Mask) -> Mask:
    return ~(state >> M1 | state >> M2
             | state >> L1 | state >> L2 | obstacle) & ALL


def place_large_mask(state: State, obstacle: Mask) -> Mask:
    return ~(state >> L1 | state >> L2 | obstacle) & ALL


def top_player_mask(state: State) -> tuple[Mask, Mask, Mask]:
    top_s = (state >> S1) ^ (state >> M2 | state >> L2)
    top_m = (state >> M1) ^ (state >> L2)
    top_l = (state >> L1)
    return top_s & ALL, top_m & ALL, top_l & ALL


def top_opponent_mask(state: State) -> tuple[Mask, Mask, Mask]:
    top_s = (state >> S2) ^ (state >> M1 | state >> L1)
    top_m = (state >> M2) ^ (state >> L1)
    top_l = (state >> L2)
    return top_s & ALL, top_m & ALL, top_l & ALL


def is_win4(top_mask: Mask) -> bool:
    return 0xf000 & top_mask == 0xf000 \
        or 0x0f00 & top_mask == 0x0f00 \
        or 0x00f0 & top_mask == 0x00f0 \
        or 0x000f & top_mask == 0x000f \
        or 0x8888 & top_mask == 0x8888 \
        or 0x4444 & top_mask == 0x4444 \
        or 0x2222 & top_mask == 0x2222 \
        or 0x1111 & top_mask == 0x1111 \
        or 0x8421 & top_mask == 0x8421 \
        or 0x1248 & top_mask == 0x1248
