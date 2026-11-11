from agents.agent import Agent
from store import register_agent
from constants import *
import numpy as np
import time
from helpers import Move
from typing import Generator


HOSTILITY = 3.0

S, M, L, RS, RM, RL, SIDE = 0, 16, 32, 48, 50, 52, 54
US, THEM = 0, 64
US_S, US_M, US_L, US_RS = US + S, US + M, US + L, US + RS
THEM_S, THEM_M, THEM_L, THEM_RS = THEM + S, THEM + M, THEM + L, THEM + RS
PATTERNS = (0xf000, 0x0f00, 0x00f0, 0x000f,
            0x8888, 0x4444, 0x2222, 0x1111,
            0x8421, 0x1248)

BOARD_MASK = 0xffff
INF = float("inf")

DECOMPOSITION_LUT: list[list[int]] = []
SCORE_LUT: list[list[float]] = []
LOG2_LUT: list[int] = []


TT_NEXT, TT_VALUE, TT_SCORE, TT_FLAG, TT_DEPTH = 0, 1, 2, 3, 4
TT_LOWERBOUND, TT_EXACT, TT_UPPERBOUND = 0, 1, 2


@register_agent("student_agent")
class StudentAgent(Agent):
    def __init__(self):
        super().__init__()
        self.name = "StudentAgent"
        init_luts()

    def step(self, board: np.ndarray, reserves, us, them):
        try:
            table = {}
            state = pack_state(board, reserves, us, them)
            obstacle = pack_board(board, SMALL, OBSTACLE)
            deadline = time.perf_counter() + STEP_TIME_LIMIT - 0.1

            for depth in range(1, MAX_PLIES):
                try:
                    alpha = float("-inf")
                    beta = float("inf")
                    score = evaluate(state, LOG2_LUT[obstacle], US)
                    next_state, value = negamax(table, deadline,
                                                state, score,
                                                obstacle, US,
                                                alpha, beta, depth)
                except TimeoutError:
                    break

            move = decode_move(state, next_state, US)
            print(value, move, depth - 1)
            return move
        except:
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


def order(pairs: Generator[tuple[int, float], None, None]) -> list[tuple[int, float]]:
    return sorted(pairs, key=lambda pair: pair[1])


def negamax(table: dict, deadline: float,
            state: int, score: float,
            obstacle: int, player: int,
            alpha: float, beta: float, depth: int) -> tuple[float, int]:

    if time.perf_counter() > deadline:
        raise TimeoutError()

    previous_alpha = alpha
    hint = None

    tt_entry = table.get((player, state))
    if tt_entry:
        tt_value = tt_entry[TT_VALUE]
        tt_flag = tt_entry[TT_FLAG]
        if tt_entry[TT_DEPTH] >= depth:
            if (tt_flag == TT_EXACT
                    or tt_flag == TT_LOWERBOUND and tt_value >= beta
                    or tt_flag == TT_UPPERBOUND and tt_value <= alpha):
                return tt_entry[TT_NEXT], tt_value
        if tt_flag != TT_UPPERBOUND:
            hint = (tt_entry[TT_NEXT], tt_entry[TT_SCORE])

    if score == INF or score == -INF or depth == 0:
        return state, score

    opponent = THEM - player
    best_state = None
    best_score = None
    best_value = -INF

    pairs = order(successors(state, obstacle, player))

    if hint is not None:
        pairs.append(hint)

    for test_state, test_score in reversed(pairs):
        _, test_value = negamax(table, deadline,
                                test_state, -test_score,
                                obstacle, opponent,
                                -beta, -alpha, depth - 1)
        test_value = -test_value

        if test_value > best_value or best_state is None:
            best_state = test_state
            best_value = test_value
            best_score = test_score

        alpha = max(alpha, best_value)
        if alpha >= beta:
            break

    if best_value <= previous_alpha:
        tt_flag = TT_UPPERBOUND
    elif best_value >= beta:
        tt_flag = TT_LOWERBOUND
    else:
        tt_flag = TT_EXACT

    existing = table.get((player, state))
    if existing is None or existing[TT_DEPTH] < depth:
        table[(player, state)] = (best_state, best_value,
                                  best_score, tt_flag, depth)

    return best_state, best_value


def evaluate(state: int, obstacle_i: int, player: int) -> float:
    ps, pm, pl = board_masks(state, player)
    os, om, ol = board_masks(state, THEM - player)

    not_l = ~pl & ~ol
    not_lm = not_l & ~pm & ~om

    top_p = pl | pm & not_l | ps & not_lm
    top_o = ol | om & not_l | os & not_lm

    return SCORE_LUT[top_p][obstacle_i] - SCORE_LUT[top_o][obstacle_i]


def successors(state: int, obstacle: int, player: int):
    obstacle_i = LOG2_LUT[obstacle]
    ps, pm, pl = board_masks(state, player)
    os, om, ol = board_masks(state, THEM - player)

    covered = obstacle | pl | ol
    free_l = ~covered & BOARD_MASK
    covered |= pm | om
    free_m = ~covered & BOARD_MASK
    covered |= ps | os
    free_s = ~covered & BOARD_MASK

    not_l = ~pl & ~ol
    not_lm = not_l & ~pm & ~om
    top_p = pl | pm & not_l | ps & not_lm
    top_o = ol | om & not_l | os & not_lm

    for size, reserve_offset, free_mask, top_mask in (
        (L, RL, free_l, pl),
        (M, RM, free_m, pm & not_l),
        (S, RS, free_s, ps & not_lm)
    ):
        board_offset = player + size

        if ALLOW_MOVES:
            lift_states = expand_lift(state, top_mask,
                                      player, size, obstacle_i)

            for lift_s, lift_top_p, lift_top_o in lift_states:
                yield from expand_drop(lift_s, free_mask, board_offset,
                                       lift_top_p, lift_top_o, obstacle_i)

        reserve_offset += player
        if state >> reserve_offset & 0b11:
            new_state = state - (1 << reserve_offset)
            yield from expand_drop(new_state, free_mask,
                                   board_offset, top_p, top_o, obstacle_i)


def expand_drop(state: int, mask: int,
                offset: int, top_p: int, top_o: int, obstacle_i: int):
    for part in DECOMPOSITION_LUT[mask]:
        score = (SCORE_LUT[top_p | part][obstacle_i]
                 - SCORE_LUT[top_o & ~part][obstacle_i])
        yield state ^ (part << offset), score


def expand_lift(state: int, mask: int,
                player: int, size: int, obstacle_i: int):

    offset = player + size
    for part in DECOMPOSITION_LUT[mask]:
        new_state = state ^ (part << offset)

        ps, pm, pl = board_masks(new_state, player)
        os, om, ol = board_masks(new_state, THEM - player)

        not_l = ~pl & ~ol
        not_lm = not_l & ~pm & ~om
        top_p = pl | pm & not_l | ps & not_lm
        top_o = ol | om & not_l | os & not_lm

        score = (SCORE_LUT[top_p][obstacle_i]
                 - SCORE_LUT[top_o][obstacle_i])

        if score != INF and score != -INF:
            yield new_state, top_p, top_o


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
        SCORE_LUT.append([score_lut_helper(i, 1 << j) for j in range(16)])
        LOG2_LUT.append(i.bit_length() - 1 if i else -1)


def decomposition_lut_helper(x: int) -> list[int]:
    out = []
    while x:
        bit = x & -x
        out.append(bit)
        x ^= bit
    return out


def score_lut_helper(mask: int, obstacle: int) -> float:
    score = 0.0
    for pattern in PATTERNS:
        if pattern & obstacle:
            continue

        overlap = mask & pattern
        if overlap == pattern:
            return INF

        score += HOSTILITY ** overlap.bit_count()

    return score
