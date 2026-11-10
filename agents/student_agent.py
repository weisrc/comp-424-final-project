from agents.agent import Agent
from store import register_agent
from constants import *
import numpy as np
import time


HOSTILITY = 3.0

S, M, L, R = 0, 16, 32, 48
US, THEM = 0, 64
US_S, US_M, US_L, US_R = US + S, US + M, US + L, US + R
THEM_S, THEM_M, THEM_L, THEM_R = THEM + S, THEM + M, THEM + L, THEM + R
PATTERNS = (0xf000, 0x0f00, 0x00f0, 0x000f,
            0x8888, 0x4444, 0x2222, 0x1111,
            0x8421, 0x1248)

BOARD_MASK = 0xffff

DECOMPOSITION_LUT: list[list[int]] = []
WIN_LUT: list[bool] = []
SCORE_LUT: list[tuple[float]] = []


@register_agent("student_agent")
class StudentAgent(Agent):
    def __init__(self):
        super().__init__()
        self.name = "StudentAgent"
        init_luts()

    def step(self, board: np.ndarray, reserves, us, them):
        try:
            state = pack_state(board, reserves, us, them)
            obstacle = pack_board(board, SMALL, OBSTACLE)

            start = time.perf_counter()
            deadline = start + STEP_TIME_LIMIT - 0.1
            counter = 0

            while time.perf_counter() < deadline:
                successors(state, obstacle, US)
                counter += 1

            print("counter", counter)

        except Exception as e:
            import traceback
            traceback.print_exc()


def successors(state: int, obstacle: int, player: int) -> list[int]:
    ps, pm, pl = board_masks(state, player)
    os, om, ol = board_masks(state, THEM - player)

    covered = obstacle | pl | ol
    free_l = ~covered & BOARD_MASK
    covered |= pm | om
    free_m = ~covered & BOARD_MASK
    covered |= ps | os
    free_s = ~covered & BOARD_MASK

    successors = []

    if ALLOW_MOVES:
        top_l = pl
        top_m = pm & ~pl & ~ol
        top_s = ps & ~pl & ~ol & ~pm & ~om

        lift_l, lift_m, lift_s = [], [], []
        xor(lift_l, state, top_l, player + L)
        xor(lift_m, state, top_m, player + M)
        xor(lift_s, state, top_s, player + S)

        opponent = THEM - player
        lift_l = [s for s in lift_l if not is_win(s, opponent)]
        lift_m = [s for s in lift_m if not is_win(s, opponent)]

        for s in lift_l:
            xor(successors, s, free_l, player + L)
        for s in lift_m:
            xor(successors, s, free_m, player + M)
        for s in lift_s:
            xor(successors, s, free_s, player + S)

    if state >> (player + R) & 0x11:
        new_state = state - (1 << (player + R))
        xor(successors, new_state, free_s, player + S)

    if state >> (player + R) & 0x1100:
        new_state = state - (1 << (player + R + 2))
        xor(successors, new_state, free_m, player + M)

    if state >> (player + R) & 0x110000:
        new_state = state - (1 << (player + R + 4))
        xor(successors, new_state, free_l, player + L)

    return successors


def is_win(state: int, player: int) -> bool:
    ps, pm, pl = board_masks(state, player)
    return WIN_LUT[ps | pm | pl]


def xor(successors: list[int], state: int, mask: int, offset: int):
    for bit in DECOMPOSITION_LUT[mask]:
        new_state = state ^ (bit << offset)
        successors.append(new_state)


def free_masks(state: int, obstacle: int) -> tuple[int, int, int]:
    obstacle |= state >> US_L | state >> THEM_L
    free_l = ~obstacle & BOARD_MASK
    obstacle |= state >> US_M | state >> THEM_M
    free_m = ~obstacle & BOARD_MASK
    obstacle |= state >> US_S | state >> THEM_S
    free_s = ~obstacle & BOARD_MASK
    return free_s, free_m, free_l


def board_masks(state: int, player: int) -> tuple[int, int, int]:
    return (state >> (player + S) & BOARD_MASK,
            state >> (player + M) & BOARD_MASK,
            state >> (player + L) & BOARD_MASK)


def pack_state(board: np.ndarray, reserves: np.ndarray, us: int, them: int) -> int:
    return (pack_board(board, SMALL, us) << (US + S)
            | pack_board(board, MEDIUM, us) << (US + M)
            | pack_board(board, LARGE, us) << (US + L)
            | pack_reserves(reserves, us) << (US + R)
            | pack_board(board, SMALL, them) << (THEM + S)
            | pack_board(board, MEDIUM, them) << (THEM + M)
            | pack_board(board, LARGE, them) << (THEM + L)
            | pack_reserves(reserves, them) << (THEM + R))


def pack_reserves(reserves: np.ndarray, player: int) -> int:
    return (reserves[player, SMALL] << 0
            | reserves[player, MEDIUM] << 2
            | reserves[player, LARGE] << 4)


def pack_board(board: np.ndarray, size: int, player: int) -> int:
    out = 0
    for y in range(BOARD_SIZE):
        for x in range(BOARD_SIZE):
            offset = y * BOARD_SIZE + x
            bit = board[y, x, size] == player
            out |= bit << offset
    return out


def init_luts():
    for i in range(1 << 16):
        DECOMPOSITION_LUT.append(decomposition_lut_helper(i))
        WIN_LUT.append(win_lut_helper(i))
        SCORE_LUT.append(tuple(score_lut_helper(i, 1 << j) for j in range(16)))


def decomposition_lut_helper(x: int) -> list[int]:
    out = []
    while x:
        bit = x & -x
        out.append(bit)
        x ^= bit
    return out


def win_lut_helper(mask: int) -> bool:
    for pattern in PATTERNS:
        if mask & pattern == pattern:
            return True
    return False


def score_lut_helper(mask: int, obstacle: int) -> float:
    score = 0.0
    for pattern in PATTERNS:
        if pattern & obstacle:
            continue
        overlap = mask & pattern
        score += HOSTILITY ** overlap.bit_count()
    return score
