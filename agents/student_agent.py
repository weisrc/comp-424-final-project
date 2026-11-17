from agents.agent import Agent
from store import register_agent
from constants import *
import numpy as np
import time
from helpers import Move

HOSTILITY = 3.0
WIN_SCORE = 1e9
WIN_THRESHOLD = 1e6
TIME_MARGIN = 0.05

S, M, L, RS, RM, RL = 0, 16, 32, 48, 50, 52

US, THEM = 0, 64
US_S, US_M, US_L, US_RS = US + S, US + M, US + L, US + RS
THEM_S, THEM_M, THEM_L, THEM_RS = THEM + S, THEM + M, THEM + L, THEM + RS
PATTERNS = (0xf000, 0x0f00, 0x00f0, 0x000f,
            0x8888, 0x4444, 0x2222, 0x1111,
            0x8421, 0x1248)

BOARD_MASK = 0xffff
INF = float("inf")

PART_LUT: list[list[int]] = []
SCORE_LUT: list[list[float]] = []

TT_NEXT, TT_VALUE, TT_SCORE, TT_FLAG, TT_DEPTH = 0, 1, 2, 3, 4
TT_LOWERBOUND, TT_EXACT, TT_UPPERBOUND = 0, 1, 2


@register_agent("student_agent")
class StudentAgent(Agent):
    def __init__(self):
        super().__init__()
        self.name = "StudentAgent"
        print("=========================")
        init_luts()

    def step(self, board: np.ndarray, reserves, us, them):
        try:
            state = pack_state(board, reserves, us, them)
            obstacle_i = pack_board(board, SMALL, OBSTACLE).bit_length() - 1
            deadline = time.perf_counter() + STEP_TIME_LIMIT - TIME_MARGIN
            next_state, value, depth = negascout_ids(
                deadline, state, obstacle_i)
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


def sorted_pairs(pairs: list[tuple[int, float]]) -> list[tuple[int, float]]:
    pairs.sort(key=lambda pair: pair[1])
    return pairs


def best_pair(pairs: list[tuple[int, float]]) -> tuple[int, float]:
    return max(pairs, key=lambda pair: pair[1])


def negascout_ids(deadline: float, state: int, obstacle_i: int, max_depth=MAX_PLIES) -> tuple[float, int, int]:
    tt = {}
    for depth in range(1, max_depth + 1):
        try:
            next_state, value = negascout(tt, deadline, depth,
                                          state, 0,
                                          obstacle_i, US,
                                          -INF, INF)
        except TimeoutError:
            break
    return next_state, value, depth-1


def negascout(tt: dict, deadline: float, depth: int,
              state: int, score: float,
              obstacle_i: int, player: int,
              alpha: float, beta: float) -> tuple[float, int]:

    if time.perf_counter() > deadline:
        raise TimeoutError()

    if score >= WIN_THRESHOLD:
        return state, WIN_SCORE + depth

    if score <= -WIN_THRESHOLD:
        return state, -WIN_SCORE - depth

    if depth == 0:
        return state, score

    previous_alpha = alpha
    hint = None

    tt_key = (state, player)
    tt_entry = tt.get(tt_key)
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

    pairs = successors(state, obstacle_i, player)
    pairs = sorted_pairs(pairs)

    if hint is not None:
        pairs.append(hint)

    best_state = None
    best_score = None
    best_value = -INF

    is_first = True
    for test_state, test_score in reversed(pairs):
        if is_first:
            _, test_value = negascout(tt, deadline, depth - 1,
                                      test_state, -test_score,
                                      obstacle_i, THEM - player,
                                      -beta, -alpha)
            test_value = -test_value
            is_first = False
        else:
            _, test_value = negascout(tt, deadline, depth - 1,
                                      test_state, -test_score,
                                      obstacle_i, THEM - player,
                                      -alpha - 1, -alpha)
            test_value = -test_value
            if alpha < test_value < beta:
                _, test_value = negascout(tt, deadline, depth - 1,
                                          test_state, -test_score,
                                          obstacle_i, THEM - player,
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

    if tt_entry is None or tt_entry[TT_DEPTH] <= depth:
        tt[tt_key] = (best_state, best_value,
                      best_score, tt_flag, depth)

    return best_state, best_value


def tops(state: int, player: int) -> tuple[int, int, int, int, int, int]:
    ps, pm, pl = board_masks(state, player)
    os, om, ol = board_masks(state, THEM - player)

    not_l = ~pl & ~ol
    not_lm = not_l & ~pm & ~om

    return ps & not_lm, pm & not_l, pl, os & not_lm, om & not_l, ol


def successors(state: int, obstacle_i: int, player: int):
    score_lut = SCORE_LUT[obstacle_i]
    p_top_s, p_top_m, p_top_l, o_top_s, o_top_m, o_top_l = tops(state, player)
    p_top = p_top_s | p_top_m | p_top_l
    o_top = o_top_s | o_top_m | o_top_l

    covered = 1 << obstacle_i | p_top_l | o_top_l
    free_l = ~covered & BOARD_MASK
    covered |= p_top_m | o_top_m
    free_m = ~covered & BOARD_MASK
    covered |= p_top_s | o_top_s
    free_s = ~covered & BOARD_MASK

    pairs = []

    for size, reserve_offset, free_mask, top_mask in (
        (L, RL, free_l, p_top_l),
        (M, RM, free_m, p_top_m),
        (S, RS, free_s, p_top_s)
    ):
        board_offset = player + size

        params = []

        if ALLOW_MOVES:
            offset = player + size
            for part in PART_LUT[top_mask]:
                new_state = state ^ (part << offset)
                ps, pm, pl, os, om, ol = tops(new_state, player)
                p_top_lift = ps | pm | pl
                o_top_lift = os | om | ol
                score = score_lut[p_top_lift] - score_lut[o_top_lift]
                if score > -WIN_THRESHOLD:
                    params.append((new_state, p_top_lift, o_top_lift))

        reserve_offset += player
        if state >> reserve_offset & 0b11:
            new_state = state - (1 << reserve_offset)
            params.append((new_state, p_top, o_top))

        free_parts = PART_LUT[free_mask]
        for param_s, param_p_top, param_o_top in params:
            for part in free_parts:
                score = score_lut[param_p_top | part] - \
                    score_lut[param_o_top & ~part]
                pairs.append((param_s ^ (part << board_offset), score))

    return pairs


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
    if PART_LUT:
        return

    for i in range(1 << 16):
        PART_LUT.append(part_lut_helper(i))

    for obstacle_i in range(16):
        obstacle = 1 << obstacle_i
        SCORE_LUT.append([score_lut_helper(mask, obstacle)
                         for mask in range(1 << 16)])


def part_lut_helper(x: int) -> list[int]:
    out = []
    while x:
        part = x & -x
        out.append(part)
        x ^= part
    return out


def score_lut_helper(mask: int, obstacle: int) -> float:
    score = 0.0
    for pattern in PATTERNS:
        if pattern & obstacle:
            continue

        overlap = mask & pattern
        count = overlap.bit_count()

        if count == 4:
            return WIN_SCORE

        score += HOSTILITY ** count

    return score
