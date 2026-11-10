from agents.agent import Agent
from store import register_agent
from constants import *
import numpy as np
import time
from helpers import Move


HOSTILITY = 3.0

S, M, L, RS, RM, RL = 0, 16, 32, 48, 50, 52
US, THEM = 0, 64
US_S, US_M, US_L, US_RS = US + S, US + M, US + L, US + RS
THEM_S, THEM_M, THEM_L, THEM_RS = THEM + S, THEM + M, THEM + L, THEM + RS
PATTERNS = (0xf000, 0x0f00, 0x00f0, 0x000f,
            0x8888, 0x4444, 0x2222, 0x1111,
            0x8421, 0x1248)

BOARD_MASK = 0xffff

DECOMPOSITION_LUT: list[list[int]] = []
WIN_LUT: list[bool] = []
SCORE_LUT: list[tuple[float]] = []
LOG2_LUT: list[int] = []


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

            alpha = float("-inf")
            beta = float("inf")
            value = float("-inf")
            next = None

            for s in successors(state, obstacle, US):
                new_value = min_value(s, obstacle, THEM, alpha, beta, 4)
                if new_value > value:
                    value = new_value
                    next = s
                alpha = max(alpha, value)
                if alpha >= beta:
                    break

            move = decode_move(state, next, US)
            print(value, move)
            return move

        except Exception as e:
            import traceback
            traceback.print_exc()


def decode_move(state: int, next: int, player: int) -> Move:
    removed_s, removed_m, removed_l = board_masks(state & ~next, player)
    added_s, added_m, added_l = board_masks(next & ~state, player)

    removed = removed_s | removed_m | removed_l
    added = added_s | added_m | added_l

    if added_s:
        size = SMALL
    elif added_m:
        size = MEDIUM
    elif added_l:
        size = LARGE

    src = LOG2_LUT[removed]
    dst = LOG2_LUT[added]

    if src == -1:
        src = None
    else:
        src = (src // BOARD_SIZE, src % BOARD_SIZE)
    dst = (dst // BOARD_SIZE, dst % BOARD_SIZE)

    return Move(src, dst, size)


def min_value(state: int, obstacle: int, player: int, alpha: float, beta: float, depth: int) -> float:
    opp = THEM - player
    if is_win(state, opp):
        return float("inf")

    if depth <= 0:
        return evaluate(state, obstacle)

    value = float("inf")
    for s in successors(state, obstacle, player):
        value = min(value, max_value(s, obstacle, opp, alpha, beta, depth - 1))
        beta = min(beta, value)
        if alpha >= beta:
            break
    return value


def max_value(state: int, obstacle: int, player: int, alpha: float, beta: float, depth: int) -> float:
    opp = THEM - player
    if is_win(state, opp):
        return float("-inf")

    if depth <= 0:
        return evaluate(state, obstacle)

    value = float("-inf")
    for s in successors(state, obstacle, player):
        value = max(value, min_value(s, obstacle, opp, alpha, beta, depth - 1))
        alpha = max(alpha, value)
        if alpha >= beta:
            break
    return value


def evaluate(state: int, obstacle: int) -> float:
    ps, pm, pl = board_masks(state, US)
    os, om, ol = board_masks(state, THEM)

    obstacle_i = LOG2_LUT[obstacle]
    return SCORE_LUT[ps | pm | pl][obstacle_i] - SCORE_LUT[os | om | ol][obstacle_i]


def successors(state: int, obstacle: int, player: int) -> list[int]:
    ps, pm, pl = board_masks(state, player)
    os, om, ol = board_masks(state, THEM - player)

    covered = obstacle | pl | ol
    free_l = ~covered & BOARD_MASK
    covered |= pm | om
    free_m = ~covered & BOARD_MASK
    covered |= ps | os
    free_s = ~covered & BOARD_MASK

    out = []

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
            xor(out, s, free_l, player + L)
        for s in lift_m:
            xor(out, s, free_m, player + M)
        for s in lift_s:
            xor(out, s, free_s, player + S)

    if state >> (player + RS) & 0b11:
        new_state = state - (1 << (player + RS))
        xor(out, new_state, free_s, player + S)

    if state >> (player + RM) & 0b11:
        new_state = state - (1 << (player + RM))
        xor(out, new_state, free_m, player + M)

    if state >> (player + RL) & 0b11:
        new_state = state - (1 << (player + RL))
        xor(out, new_state, free_l, player + L)

    return out


def is_win(state: int, player: int) -> bool:
    ps, pm, pl = board_masks(state, player)
    _, om, ol = board_masks(state, THEM - player)

    top_l = pl
    top_m = pm & ~pl & ~ol
    top_s = ps & ~pl & ~ol & ~pm & ~om

    return WIN_LUT[top_l | top_m | top_s]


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
    return (pack_board(board, SMALL, us) << US_S
            | pack_board(board, MEDIUM, us) << US_M
            | pack_board(board, LARGE, us) << US_L
            | pack_reserves(reserves, us) << US_RS
            | pack_board(board, SMALL, them) << THEM_S
            | pack_board(board, MEDIUM, them) << THEM_M
            | pack_board(board, LARGE, them) << THEM_L
            | pack_reserves(reserves, them) << THEM_RS)


def pack_reserves(reserves: np.ndarray, player: int) -> int:
    return int(reserves[player, SMALL] << 0
               | reserves[player, MEDIUM] << 2
               | reserves[player, LARGE] << 4)


def pack_board(board: np.ndarray, size: int, player: int) -> int:
    out = 0
    for y in range(BOARD_SIZE):
        for x in range(BOARD_SIZE):
            if board[y, x, size] == player:
                offset = y * BOARD_SIZE + x
                out |= 1 << offset
    return out


def init_luts():
    for i in range(1 << 16):
        DECOMPOSITION_LUT.append(decomposition_lut_helper(i))
        WIN_LUT.append(win_lut_helper(i))
        SCORE_LUT.append(tuple(score_lut_helper(i, 1 << j) for j in range(16)))
        LOG2_LUT.append(i.bit_length() - 1 if i else -1)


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
