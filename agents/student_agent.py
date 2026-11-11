from agents.agent import Agent
from store import register_agent
from constants import *
import numpy as np
import time
from helpers import Move
from typing import Generator


POWER_S = 2.0
POWER_M = 2.5
POWER_L = 3.0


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
            state = pack_state(board, reserves, us, them)
            obstacle_i = pack_board(board, SMALL, OBSTACLE).bit_length() - 1
            deadline = time.perf_counter() + STEP_TIME_LIMIT - 0.1
            next_state, value, depth = negamax_ids(deadline, state, obstacle_i)
            move = decode_move(state, next_state, US)
            print(value, move, depth)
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

    src = removed.bit_length() - 1
    dst = added.bit_length() - 1

    if src == -1:
        src = None
    else:
        src = (src // BOARD_SIZE, src % BOARD_SIZE)
    dst = (dst // BOARD_SIZE, dst % BOARD_SIZE)

    return Move(src, dst, size)


def all(pairs: Generator[tuple[int, float], None, None]) -> list[tuple[int, float]]:
    return sorted(pairs, key=lambda pair: pair[1])


def best(pairs: Generator[tuple[int, float], None, None]) -> tuple[int, float]:
    return max(pairs, key=lambda pair: pair[1])


def negamax_ids(deadline: float, state: int, obstacle_i: int, max_depth=MAX_PLIES) -> tuple[float, int, int]:
    tt = {}
    for depth in range(1, max_depth + 1):
        try:
            next_state, value = negamax(tt, deadline, depth,
                                        state, 0,
                                        obstacle_i, US,
                                        -INF, INF)
        except TimeoutError:
            break
    return next_state, value, depth-1


def negamax(tt: dict, deadline: float, depth: int,
            state: int, score: float,
            obstacle_i: int, player: int,
            alpha: float, beta: float) -> tuple[float, int]:

    if time.perf_counter() > deadline:
        raise TimeoutError()

    if score == INF or score == -INF:
        return state, score

    if depth == 1:
        return best(successors(state, obstacle_i, player))

    # if depth == 0:
    #     return state, slow_score(state, player, obstacle_i)

    previous_alpha = alpha
    hint = None

    tt_entry = tt.get((player, state))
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

    opponent = THEM - player
    best_state = None
    best_score = None
    best_value = -INF

    pairs = successors(state, obstacle_i, player)
    pairs = all(pairs)

    if hint is not None:
        pairs.append(hint)

    for test_state, test_score in reversed(pairs):
        _, test_value = negamax(tt, deadline, depth - 1,
                                test_state, -test_score,
                                obstacle_i, opponent,
                                -beta, -alpha)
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

    existing = tt.get((player, state))
    if existing is None or existing[TT_DEPTH] < depth:
        tt[(player, state)] = (best_state, best_value,
                               best_score, tt_flag, depth)

    return best_state, best_value


def fast_score(p_top: int, o_top: int, obstacle_i: int) -> float:
    return SCORE_LUT[p_top][obstacle_i] - SCORE_LUT[o_top][obstacle_i]


def slow_score(state: int, player: int, obstacle_i: int) -> float:
    score = 0.0
    obstacle = 1 << obstacle_i

    ps, pm, pl, os, om, ol = tops(state, player)

    for pattern in PATTERNS:
        if pattern & obstacle:
            continue

        ps_count = (ps & pattern).bit_count()
        pm_count = (pm & pattern).bit_count()
        pl_count = (pl & pattern).bit_count()
        os_count = (os & pattern).bit_count()
        om_count = (om & pattern).bit_count()
        ol_count = (ol & pattern).bit_count()

        p_count = ps_count + pm_count + pl_count
        o_count = os_count + om_count + ol_count

        if p_count == BOARD_SIZE:
            return INF
        if o_count == BOARD_SIZE:
            return -INF

        score_p = POWER_S ** ps_count * POWER_M ** pm_count * POWER_L ** pl_count
        score_o = POWER_S ** os_count * POWER_M ** om_count * POWER_L ** ol_count

        score += score_p / score_o - score_o / score_p

    return score


def frees(state: int, player: int, obstacle_i: int) -> tuple[int, int, int]:
    ps, pm, pl = board_masks(state, player)
    os, om, ol = board_masks(state, THEM - player)

    obstacle = 1 << obstacle_i
    covered = obstacle | pl | ol
    free_l = ~covered & BOARD_MASK
    covered |= pm | om
    free_m = ~covered & BOARD_MASK
    covered |= ps | os
    free_s = ~covered & BOARD_MASK

    return free_s, free_m, free_l


def tops(state: int, player: int) -> tuple[int, int, int, int, int, int]:
    ps, pm, pl = board_masks(state, player)
    os, om, ol = board_masks(state, THEM - player)

    not_l = ~pl & ~ol
    not_lm = not_l & ~pm & ~om

    return ps & not_lm, pm & not_l, pl, os & not_lm, om & not_l, ol


def successors(state: int, obstacle_i: int, player: int):
    free_s, free_m, free_l = frees(state, player, obstacle_i)
    p_top_s, p_top_m, p_top_l, o_top_s, o_top_m, o_top_l = tops(state, player)
    p_top = p_top_s | p_top_m | p_top_l
    o_top = o_top_s | o_top_m | o_top_l

    for size, reserve_offset, free_mask, top_mask in (
        (L, RL, free_l, p_top_l),
        (M, RM, free_m, p_top_m),
        (S, RS, free_s, p_top_s)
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
                                   board_offset, p_top, o_top, obstacle_i)


def expand_drop(state: int, mask: int,
                offset: int, p_top: int, o_top: int, obstacle_i: int):
    for part in DECOMPOSITION_LUT[mask]:
        score = fast_score(p_top | part, o_top & ~part, obstacle_i)
        yield state ^ (part << offset), score


def expand_lift(state: int, mask: int,
                player: int, size: int, obstacle_i: int):

    offset = player + size
    for part in DECOMPOSITION_LUT[mask]:
        new_state = state ^ (part << offset)
        ps, pm, pl, os, om, ol = tops(new_state, player)
        p_top = ps | pm | pl
        o_top = os | om | ol
        score = fast_score(p_top, o_top, obstacle_i)
        if score != INF and score != -INF:
            yield new_state, p_top, o_top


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

        score += POWER_S ** overlap.bit_count()

    return score
