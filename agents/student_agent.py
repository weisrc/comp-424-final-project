from agents.agent import Agent
from store import register_agent
from constants import *
import numpy as np


Mask = int  # u16
Move = int  # u48
State = int  # u96


MAX_DEPTH = 7
PS, PM, PL, OS, OM, OL = 0, 16, 32, 48, 64, 80
ALL = 0xffff


@register_agent("student_agent")
class StudentAgent(Agent):
    def __init__(self):
        super().__init__()
        self.name = "StudentAgent"

    def step(self, board: np.ndarray, reserves, player, opponent):
        state = board_to_state(board, player, opponent)
        stock = reserves_to_tuple(reserves, player, opponent)
        obstacle = board_to_obstable_mask(board)


class Stock:
    __slots__ = ("ps", "pm", "pl", "os", "om", "ol")

    def __init__(self, ps: int, pm: int, pl: int, os: int, om: int, ol: int):
        self.ps = ps
        self.pm = pm
        self.pl = pl
        self.os = os
        self.om = om
        self.ol = ol


def max_value(depth: int, state: State, obstacle: Mask, stock: Stock, alpha: int, beta: int) -> int:
    top_s, top_m, top_l = top_player_mask(state)

    if depth > MAX_DEPTH:
        return eval(top_s, top_m, top_l)

    if stock.ps > 0:
        place_s = place_small_mask(state, obstacle)
        for move in list_mask_moves(place_s):
            stock.ps -= 1
            alpha = max(alpha, min_value(depth + 1, state |
                        move << PS, obstacle, stock, alpha, beta))
            stock.ps += 1
            if alpha >= beta:
                return beta

    if stock.pm > 0:
        place_m = place_medium_mask(state, obstacle)
        for move in list_mask_moves(place_m):
            stock.pm -= 1
            alpha = max(alpha, min_value(depth + 1, state |
                        move << PM, obstacle, stock, alpha, beta))
            stock.pm += 1
            if alpha >= beta:
                return beta

    if stock.pl > 0:
        place_l = place_large_mask(state, obstacle)
        for move in list_mask_moves(place_l):
            stock.pl -= 1
            alpha = max(alpha, min_value(depth + 1, state |
                        move << PL, obstacle, stock, alpha, beta))
            stock.pl += 1
            if alpha >= beta:
                return beta

    return alpha


def min_value(depth: int, state: State, obstacle: Mask, stock: Stock, alpha: int, beta: int):
    return beta


def reserves_to_tuple(reserves: np.ndarray, player: int, opponent: int) -> Stock:
    return Stock(int(reserves[player, SMALL]), int(reserves[opponent, SMALL]),
                 int(reserves[player, MEDIUM]), int(
                     reserves[opponent, MEDIUM]),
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
        | board_to_mask(board, SMALL, player) << PS \
        | board_to_mask(board, MEDIUM, player) << PM \
        | board_to_mask(board, LARGE, player) << PL \
        | board_to_mask(board, SMALL, opponent) << OS \
        | board_to_mask(board, MEDIUM, opponent) << OM \
        | board_to_mask(board, LARGE, opponent) << OL


def board_to_obstable_mask(board: np.ndarray) -> Mask:
    return board_to_mask(board, SMALL, OBSTACLE)


def place_small_mask(state: State, obstacle: Mask) -> Mask:
    return ~(state >> PS | state >> OS
             | state >> PM | state >> OM
             | state >> PL | state >> OL | obstacle) & ALL


def place_medium_mask(state: State, obstacle: Mask) -> Mask:
    return ~(state >> PM | state >> OM
             | state >> PL | state >> OL | obstacle) & ALL


def place_large_mask(state: State, obstacle: Mask) -> Mask:
    return ~(state >> PL | state >> OL | obstacle) & ALL


def top_player_mask(state: State) -> tuple[Mask, Mask, Mask]:
    top_s = (state >> PS) & ~(state >> OM | state >> OL)
    top_m = (state >> PM) & ~(state >> OL)
    top_l = (state >> PL)
    return top_s & ALL, top_m & ALL, top_l & ALL


def top_opponent_mask(state: State) -> tuple[Mask, Mask, Mask]:
    top_s = (state >> OS) ^ (state >> PM | state >> PL)
    top_m = (state >> OM) ^ (state >> PL)
    top_l = (state >> OL)
    return top_s & ALL, top_m & ALL, top_l & ALL


def list_place_moves(state: State, obstacle: Mask):
    mask = place_small_mask(state, obstacle) << PS \
        | place_medium_mask(state, obstacle) << PM \
        | place_large_mask(state, obstacle) << PL

    while mask:
        move = mask & -mask
        mask ^= move
        yield move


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


def eval_helper(top_mask: Mask) -> int:
    return 1 << (0xf000 & top_mask).bit_count() \
        + 1 << (0x0f00 & top_mask).bit_count() \
        + 1 << (0x00f0 & top_mask).bit_count() \
        + 1 << (0x000f & top_mask).bit_count() \
        + 1 << (0x8888 & top_mask).bit_count() \
        + 1 << (0x4444 & top_mask).bit_count() \
        + 1 << (0x2222 & top_mask).bit_count() \
        + 1 << (0x1111 & top_mask).bit_count() \
        + 1 << (0x8421 & top_mask).bit_count() \
        + 1 << (0x1248 & top_mask).bit_count()


def eval(top_s: Mask, top_m: Mask, top_l: Mask):
    return eval_helper(top_s) + eval_helper(top_m) * 2 + eval_helper(top_l) * 3
