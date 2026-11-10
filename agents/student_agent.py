from agents.agent import Agent
from store import register_agent
from constants import *
import numpy as np
import time
from helpers import Move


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
WIN_LUT: list[bool] = []
SCORE_LUT: list[tuple[float]] = []
LOG2_LUT: list[int] = []

TT_LEN = 1 << 22
TT_COUNTER = 0
TT_PLAYER, TT_STATE, TT_NEXT, TT_VALUE, TT_FLAG, TT_DEPTH, TT_GEN = 0, 1, 2, 3, 4, 5, 6
TT_LOWERBOUND, TT_EXACT, TT_UPPERBOUND = 0, 1, 2
TT: list[tuple[int, int, float, int, int, int]] = []


@register_agent("student_agent")
class StudentAgent(Agent):
    def __init__(self):
        super().__init__()
        self.name = "StudentAgent"
        init_tt()
        init_luts()

    def step(self, board: np.ndarray, reserves, us, them):
        try:
            global TT_COUNTER

            state = pack_state(board, reserves, us, them)
            obstacle = pack_board(board, SMALL, OBSTACLE)
            deadline = time.perf_counter() + STEP_TIME_LIMIT - 0.1

            for depth in range(1, MAX_PLIES):
                try:
                    start = time.perf_counter()
                    alpha = float("-inf")
                    beta = float("inf")
                    value = evaluate(state, LOG2_LUT[obstacle], US)
                    next_state, value = negamax(deadline, state, value, obstacle,
                                                US, alpha, beta, depth)
                except TimeoutError:
                    print(
                        f"Depth {depth} took {time.perf_counter() - start:.3f}s")
                    break

            TT_COUNTER += 1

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


def tt_get(player: int, state: int) -> tuple[float, int] | None:
    key = hash(state) & (TT_LEN - 1)
    entry = TT[key]

    if entry is None or entry[TT_STATE] != state \
            or entry[TT_PLAYER] != player:
        return None

    return entry


def tt_set(player: int, state: int, next_state: int, score: float, flag: int, depth: int):
    key = hash(state) & (TT_LEN - 1)
    existing = TT[key]

    if existing is not None and existing[TT_GEN] == TT_COUNTER and existing[TT_DEPTH] > depth:
        return

    TT[key] = (player, state, next_state, score, flag, depth, TT_COUNTER)


def init_tt():
    global TT, TT_COUNTER
    TT = [None] * TT_LEN
    TT_COUNTER = 0


def negamax(deadline: float, state: int, value: float, obstacle: int, player: int,
            alpha: float, beta: float, depth: int) -> tuple[float, int]:

    if time.perf_counter() > deadline:
        raise TimeoutError()

    previous_alpha = alpha
    hint = None

    tt_entry = tt_get(player, state)
    if tt_entry:
        tt_value = tt_entry[TT_VALUE]
        tt_flag = tt_entry[TT_FLAG]
        if tt_entry[TT_GEN] == TT_COUNTER and tt_entry[TT_DEPTH] >= depth:
            if tt_flag == TT_EXACT \
                    or tt_flag == TT_LOWERBOUND and tt_value >= beta \
                    or tt_flag == TT_UPPERBOUND and tt_value <= alpha:
                return tt_entry[TT_NEXT], tt_value
        if tt_flag != TT_UPPERBOUND:
            hint = (tt_entry[TT_NEXT], tt_value)

    if value == INF or value == -INF or depth == 0:
        return state, value

    opponent = THEM - player
    best_state = None
    best_value = -INF
    hint_state = None

    pairs = successors(state, obstacle, player)

    if hint is not None:
        pairs.append(hint)
        hint_state = hint[0]

    for test_state, h_value in reversed(pairs):
        if test_state == hint_state:
            continue

        _, test_value = negamax(deadline, test_state, -h_value, obstacle, opponent,
                                -beta, -alpha, depth - 1)
        test_value = -test_value

        if test_value > best_value or best_state is None:
            best_state = test_state
            best_value = test_value

        alpha = max(alpha, best_value)
        if alpha >= beta:
            break

    if best_value <= previous_alpha:
        tt_flag = TT_UPPERBOUND
    elif best_value >= beta:
        tt_flag = TT_LOWERBOUND
    else:
        tt_flag = TT_EXACT

    tt_set(player, state, best_state, best_value, tt_flag, depth)

    return best_state, best_value


def evaluate(state: int, obstacle_i: int, player: int) -> float:
    ps, pm, pl = board_masks(state, player)
    os, om, ol = board_masks(state, THEM - player)

    p_top = pl
    p_top |= pm & ~pl & ~ol
    p_top |= ps & ~pl & ~ol & ~pm & ~om

    if WIN_LUT[p_top]:
        return float("inf")

    o_top = ol
    o_top |= om & ~pl & ~ol
    o_top |= os & ~pl & ~ol & ~pm & ~om

    if WIN_LUT[o_top]:
        return float("-inf")

    return SCORE_LUT[ps | pm | pl][obstacle_i] - SCORE_LUT[os | om | ol][obstacle_i]


def successors(state: int, obstacle: int, player: int) -> list[tuple[int, float]]:
    obstacle_i = LOG2_LUT[obstacle]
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
        expand(lift_l, state, top_l, player, L, obstacle_i, False)
        expand(lift_m, state, top_m, player, M, obstacle_i, False)
        expand(lift_s, state, top_s, player, S, obstacle_i, False)

        for s in lift_l:
            expand(out, s[0], free_l, player, L, obstacle_i, True)
        for s in lift_m:
            expand(out, s[0], free_m, player, M, obstacle_i, True)
        for s in lift_s:
            expand(out, s[0], free_s, player, S, obstacle_i, True)

    if state >> (player + RS) & 0b11:
        new_state = state - (1 << (player + RS))
        expand(out, new_state, free_s, player, S, obstacle_i, True)

    if state >> (player + RM) & 0b11:
        new_state = state - (1 << (player + RM))
        expand(out, new_state, free_m, player, M, obstacle_i, True)

    if state >> (player + RL) & 0b11:
        new_state = state - (1 << (player + RL))
        expand(out, new_state, free_l, player, L, obstacle_i, True)

    out.sort(key=lambda x: x[1])

    return out


def expand(successors: list[int], state: int, mask: int,
           player: int, size: int, obstacle_i: int,
           allow_terminal: bool):
    offset = player + size
    for bit in DECOMPOSITION_LUT[mask]:
        new_state = state ^ (bit << offset)

        value = evaluate(new_state, obstacle_i, player)
        if allow_terminal or value != INF and value != -INF:
            successors.append((new_state, value))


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
