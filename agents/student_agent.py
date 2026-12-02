import time
from operator import itemgetter

import numpy as np

import constants
from agents.agent import Agent
from constants import BOARD_SIZE, LARGE, MAX_PLIES, MEDIUM, OBSTACLE, SMALL, STEP_TIME_LIMIT
from helpers import LINES, Move, get_valid_moves
from store import register_agent

LINE_WEIGHTS = (0, 2, 8, 26)
LARGE_BLOCKED_THREE_DISCOUNT = 8
WIN_SCORE = 30_000
LOSS_SCORE = -WIN_SCORE
BLOCKER_CHECK_OFFSET = WIN_SCORE + 1024
TIME_MARGIN = 0.05
MAX_SEARCH_DEPTH = 9
TT_MAX_ENTRIES = 150_000

S, M, L, RS, RM, RL = 0, 16, 32, 48, 50, 52

US, THEM = 0, 64
US_S, US_M, US_L, US_RS = US + S, US + M, US + L, US + RS
THEM_S, THEM_M, THEM_L, THEM_RS = THEM + S, THEM + M, THEM + L, THEM + RS

BOARD_CELLS = BOARD_SIZE * BOARD_SIZE
BOARD_MASK = 0xffff
BLOCKER_SLOTS = 1 | (1 << BOARD_CELLS) | (1 << (2 * BOARD_CELLS))
RESERVE_MASK = 0b111111
INF = float("inf")

PART_LUT: list[list[int]] = []
OWNER_CODES: list[tuple[int, list[int], list[int]]] = []
SCORE_LUT: dict[int, dict[int, memoryview]] = {}
THREE_GAPS: list[int] = []

TT_NEXT, TT_VALUE, TT_SCORE, TT_FLAG, TT_DEPTH = 0, 1, 2, 3, 4
TT_LOWERBOUND, TT_EXACT, TT_UPPERBOUND = 0, 1, 2


@register_agent("student_agent")
class StudentAgent(Agent):
    def __init__(self):
        super().__init__()
        self.name = "StudentAgent"
        self.turns_taken = 0
        init_luts()

    def step(self, board: np.ndarray, reserves, player, opponent) -> Move:
        deadline = time.perf_counter() + STEP_TIME_LIMIT - TIME_MARGIN
        state = pack_state(board, reserves, player, opponent)
        obstacle_i = pack_board(board, SMALL, OBSTACLE).bit_length() - 1
        plies_left = None
        if constants.ALLOW_MOVES:
            plies_left = MAX_PLIES - (2 * self.turns_taken + player - 1)
        self.turns_taken += 1
        next_state, _, _ = negascout_ids(deadline, state, obstacle_i, plies_left=plies_left)
        if next_state is None:
            return get_valid_moves(board, reserves, player)[0]
        return decode_move(state, next_state, US)


def decode_move(state: int, next_state: int, player: int) -> Move:
    removed_s, removed_m, removed_l = board_masks(state & ~next_state, player)
    added_s, added_m, added_l = board_masks(next_state & ~state, player)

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


def sorted_pairs(pairs: list[tuple[int, int]], *, reverse: bool = False) -> list[tuple[int, int]]:
    pairs.sort(key=itemgetter(1), reverse=reverse)
    return pairs


def negascout_ids(deadline: float, state: int, obstacle_i: int, max_depth: int = MAX_SEARCH_DEPTH,
                 *, plies_left: int | None = None) -> tuple[int | None, int, int]:
    tt = {}
    next_state, value, completed_depth = None, 0, 0
    if plies_left is not None:
        max_depth = min(max_depth, plies_left)
    for depth in range(1, max_depth + 1):
        draw_at_horizon = depth == plies_left
        if draw_at_horizon:
            tt.clear()
        try:
            next_state, value = negascout(tt, deadline, depth, state, 0,
                                         obstacle_i, US, -INF, INF, draw_at_horizon)
        except TimeoutError:
            break
        completed_depth = depth
        if abs(value) >= WIN_SCORE:
            break
    return next_state, value, completed_depth


negamax_ids = negascout_ids


def negascout(tt: dict, deadline: float, depth: int, state: int, score: int,
              obstacle_i: int, player: int, alpha: float, beta: float,
              draw_at_horizon: bool = False) -> tuple[int | None, int]:
    if time.perf_counter() > deadline:
        raise TimeoutError()

    if score == WIN_SCORE:
        return state, WIN_SCORE + depth

    if score == -WIN_SCORE:
        return state, -WIN_SCORE - depth

    if depth == 0:
        if draw_at_horizon:
            return state, 0
        if not constants.ALLOW_MOVES:
            combined_reserves = (state >> US_RS | state >> THEM_RS) & RESERVE_MASK
            if not can_place(state, obstacle_i, combined_reserves):
                return state, 0
        return state, score

    previous_alpha = alpha
    hint = None

    tt_key = (state, player)
    tt_entry = tt.get(tt_key)
    if tt_entry:
        tt_value = tt_entry[TT_VALUE]
        tt_flag = tt_entry[TT_FLAG]
        if tt_entry[TT_DEPTH] == depth:
            if (tt_flag == TT_EXACT
                    or tt_flag == TT_LOWERBOUND and tt_value >= beta
                    or tt_flag == TT_UPPERBOUND and tt_value <= alpha):
                return tt_entry[TT_NEXT], tt_value
        if tt_flag != TT_UPPERBOUND and tt_entry[TT_NEXT] is not None:
            hint = (tt_entry[TT_NEXT], tt_entry[TT_SCORE])

    if depth == 1 and constants.ALLOW_MOVES:
        pairs = successors(state, obstacle_i, player)
        if not pairs:
            return None, -WIN_SCORE - depth
        best_state, best_score = max(pairs, key=itemgetter(1))
        best_value = best_score
        if draw_at_horizon and abs(best_score) != WIN_SCORE:
            best_value = 0
        tt_flag = TT_EXACT
    else:
        best_state, best_score, best_value = None, 0, -INF
        opponent = THEM - player
        scout_beta = beta
        for test_state, test_score in ordered_successors(state, obstacle_i, player, hint):
            _, child_value = negascout(tt, deadline, depth - 1, test_state, -test_score,
                                       obstacle_i, opponent, -scout_beta, -alpha, draw_at_horizon)
            test_value = -child_value
            if scout_beta < beta and alpha < test_value < beta:
                _, child_value = negascout(tt, deadline, depth - 1, test_state, -test_score,
                                           obstacle_i, opponent, -beta, -test_value, draw_at_horizon)
                test_value = -child_value
            if test_value > best_value:
                best_state, best_score, best_value = test_state, test_score, test_value
            if best_value > alpha:
                alpha = best_value
            if alpha >= beta:
                break
            if depth > 2 or not constants.ALLOW_MOVES:
                scout_beta = alpha + 1

        if best_state is None:
            if constants.ALLOW_MOVES:
                return None, -WIN_SCORE - depth
            opponent_reserves = state >> (opponent + RS) & RESERVE_MASK
            if not can_place(state, obstacle_i, opponent_reserves):
                return None, 0
            _, child_value = negascout(tt, deadline, depth - 1, state, -score, obstacle_i,
                                       opponent, -beta, -alpha, draw_at_horizon)
            return None, -child_value

        if best_value <= previous_alpha:
            tt_flag = TT_UPPERBOUND
        elif best_value >= beta:
            tt_flag = TT_LOWERBOUND
        else:
            tt_flag = TT_EXACT

    if (tt_entry is not None and tt_entry[TT_DEPTH] <= depth
            or tt_entry is None and len(tt) < TT_MAX_ENTRIES):
        tt[tt_key] = (best_state, best_value, best_score, tt_flag, depth)
    return best_state, best_value


def ordered_successors(state: int, obstacle_i: int, player: int, hint: tuple[int, int] | None):
    if hint is not None:
        yield hint
    for pair in sorted_pairs(successors(state, obstacle_i, player), reverse=True):
        if hint is None or pair[0] != hint[0]:
            yield pair


def can_place(state: int, obstacle_i: int, reserve: int) -> bool:
    if not reserve:
        return False
    ps, pm, pl = board_masks(state, US)
    os, om, ol = board_masks(state, THEM)
    blocked = 1 << obstacle_i | pl | ol
    if reserve & 0b110000 and blocked != BOARD_MASK:
        return True
    blocked |= pm | om
    if reserve & 0b001100 and blocked != BOARD_MASK:
        return True
    blocked |= ps | os
    return bool(reserve & 0b000011 and blocked != BOARD_MASK)


def successors(state: int, obstacle_i: int, player: int):
    layout, our_codes, their_codes = OWNER_CODES[obstacle_i]
    scores = SCORE_LUT[constants.WIN_LENGTH][layout]
    ps, pm, pl = board_masks(state, player)
    os, om, ol = board_masks(state, THEM - player)
    not_large = ~(pl | ol)
    not_medium = ~(pm | om)
    p_top_s = ps & not_medium & not_large
    p_top_m = pm & not_large
    p_top = p_top_s | p_top_m | pl
    o_top = (os & not_medium | om) & not_large | ol

    their_large_slots = ol * BLOCKER_SLOTS
    our_large_offset = player + L

    covered = 1 << obstacle_i | pl | ol
    free_l = ~covered & BOARD_MASK
    covered |= pm | om
    free_m = ~covered & BOARD_MASK
    covered |= ps | os
    free_s = ~covered & BOARD_MASK

    allow_moves = constants.ALLOW_MOVES
    pairs = []
    for size, reserve_offset, free_mask, top_mask, exposed_ours, exposed_theirs in (
        (L, RL, free_l, pl, pm | (ps & not_medium), om | (os & not_medium)),
        (M, RM, free_m, p_top_m, ps, os),
        (S, RS, free_s, p_top_s, 0, 0),
    ):
        if not free_mask:
            continue
        board_offset = player + size
        params = []

        if allow_moves:
            for source in PART_LUT[top_mask]:
                lifted_state = state ^ (source << board_offset)
                lifted_ours = (p_top & ~source) | (exposed_ours & source)
                lifted_theirs = o_top | (exposed_theirs & source)
                params.append((lifted_state, lifted_ours, lifted_theirs))

        reserve_offset += player
        if state >> reserve_offset & 0b11:
            new_state = state - (1 << reserve_offset)
            params.append((new_state, p_top, o_top))

        for lifted_state, lifted_ours, lifted_theirs in params:
            opponent_code = their_codes[lifted_theirs]
            for dest in PART_LUT[free_mask & ~lifted_theirs]:
                our_top_after = lifted_ours | dest
                score = scores[our_codes[our_top_after] + opponent_code]
                child = lifted_state ^ (dest << board_offset)
                if score < LOSS_SCORE:
                    score = score_large_blockers(score, child, our_large_offset, their_large_slots,
                                                 our_top_after, lifted_theirs)
                pairs.append((child, score))

            cover_mask = free_mask & lifted_theirs
            if cover_mask:
                index = our_codes[lifted_ours] + opponent_code
                for dest in PART_LUT[cover_mask]:
                    score = scores[index - our_codes[dest]]
                    child = lifted_state ^ (dest << board_offset)
                    if score < LOSS_SCORE:
                        score = score_large_blockers(score, child, our_large_offset, their_large_slots,
                                                     lifted_ours | dest, lifted_theirs ^ dest)
                    pairs.append((child, score))

    return pairs


def score_large_blockers(marked_score: int, state: int, our_large_offset: int, their_large_slots: int,
                         ours: int, theirs: int) -> int:
    our_large_slots = (state >> our_large_offset & BOARD_MASK) * BLOCKER_SLOTS
    our_blocked = (THREE_GAPS[ours] & their_large_slots).bit_count()
    their_blocked = (THREE_GAPS[theirs] & our_large_slots).bit_count()
    return marked_score + BLOCKER_CHECK_OFFSET + LARGE_BLOCKED_THREE_DISCOUNT * (their_blocked - our_blocked)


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
    if not PART_LUT:
        PART_LUT.extend(part_lut_helper(mask) for mask in range(1 << BOARD_CELLS))
        OWNER_CODES.extend(ownership_codes(obstacle) for obstacle in range(BOARD_CELLS))

    win_length = constants.WIN_LENGTH
    if win_length not in SCORE_LUT:
        layouts = {layout for layout, _, _ in OWNER_CODES}
        SCORE_LUT[win_length] = {layout: build_score_table(layout, win_length) for layout in layouts}
    if win_length == 4 and not THREE_GAPS:
        THREE_GAPS.extend(build_three_gaps())


def build_three_gaps() -> list[int]:
    masks = np.arange(1 << BOARD_CELLS, dtype=np.uint64)
    gaps = np.zeros(len(masks), dtype=np.uint64)
    for line in LINES[4]:
        first_row, first_col = line[0]
        last_row, last_col = line[-1]
        if first_row == last_row:
            shift = 0
        elif first_col == last_col:
            shift = BOARD_CELLS
        else:
            shift = 2 * BOARD_CELLS
        line_bits = [1 << (row * BOARD_SIZE + col) for row, col in line]
        line_mask = sum(line_bits)
        owned = masks & line_mask
        for gap in line_bits:
            other_three = line_mask ^ gap
            gaps[owned == other_three] |= gap << shift
    return gaps.tolist()


def part_lut_helper(x: int) -> list[int]:
    out = []
    while x:
        part = x & -x
        out.append(part)
        x ^= part
    return out


def ownership_codes(obstacle: int) -> tuple[int, list[int], list[int]]:
    obstacle_row, obstacle_col = divmod(obstacle, BOARD_SIZE)
    mapped_rows = list(range(BOARD_SIZE))
    mapped_cols = list(range(BOARD_SIZE))
    if obstacle_row >= BOARD_SIZE // 2:
        mapped_rows.reverse()
    if obstacle_col >= BOARD_SIZE // 2:
        mapped_cols.reverse()

    layout_row = mapped_rows[obstacle_row]
    layout_col = mapped_cols[obstacle_col]
    swap_axes = layout_row > layout_col
    if swap_axes:
        layout_row, layout_col = layout_col, layout_row
    layout = layout_row * BOARD_SIZE + layout_col

    layout_weights = [0] * BOARD_CELLS
    weight = 1
    for cell in reversed(range(BOARD_CELLS)):
        if cell != layout:
            layout_weights[cell] = weight
            weight *= 3

    our_codes = [0] * (1 << BOARD_CELLS)
    for cell in range(BOARD_CELLS):
        row, col = divmod(cell, BOARD_SIZE)
        row, col = mapped_rows[row], mapped_cols[col]
        if swap_axes:
            row, col = col, row
        weight = layout_weights[row * BOARD_SIZE + col]
        cell_bit = 1 << cell
        for earlier_cells_mask in range(cell_bit):
            mask_with_cell = earlier_cells_mask | cell_bit
            our_codes[mask_with_cell] = our_codes[earlier_cells_mask] + weight

    their_codes = [2 * code for code in our_codes]
    return layout, our_codes, their_codes


def build_score_table(obstacle: int, win_length: int) -> memoryview:
    line_shape = (3,) * win_length
    line_scores = np.zeros(line_shape, dtype=np.int16)
    line_flags = np.zeros(line_shape, dtype=np.uint8)
    for owners in np.ndindex(line_shape):
        our_count = owners.count(1)
        their_count = owners.count(2)
        if our_count == win_length:
            line_flags[owners] = 1
        elif their_count == win_length:
            line_flags[owners] = 2
        else:
            score = LINE_WEIGHTS[our_count] - LINE_WEIGHTS[their_count]
            if our_count and their_count:
                score //= 2
                if win_length == 4 and max(our_count, their_count) == 3:
                    line_flags[owners] = 4
            line_scores[owners] = score

    playable_cells = [cell for cell in range(BOARD_CELLS) if cell != obstacle]
    axis_by_cell = {cell: axis for axis, cell in enumerate(playable_cells)}
    board_shape = (3,) * len(playable_cells)
    scores = np.zeros(board_shape, dtype=np.int16)
    flags = np.zeros(board_shape, dtype=np.uint8)
    for line in LINES[win_length]:
        line_cells = [row * BOARD_SIZE + col for row, col in line]
        if obstacle in line_cells:
            continue
        line_on_board_shape = [1] * len(playable_cells)
        for cell in line_cells:
            line_on_board_shape[axis_by_cell[cell]] = 3
        scores += line_scores.reshape(line_on_board_shape)
        flags |= line_flags.reshape(line_on_board_shape)

    # flag 4 marks three vs one lines for a blocker size check
    scores[flags == 4] -= BLOCKER_CHECK_OFFSET
    winners = flags & 3
    scores[winners == 1] = WIN_SCORE
    scores[winners >= 2] = -WIN_SCORE
    return memoryview(scores.reshape(-1))
