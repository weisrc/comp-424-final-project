from agents.agent import Agent
from store import register_agent
from constants import *
import numpy as np
import time
from helpers import Move


BEAM_WIDTH = 10000
TEMPERATURE = 0.3
ELITISM = 0.2
DISCOUNT = 0.98

STEP_MARGIN = 0.2
RESERVES = 3
US = 0
THEM = 4
ID = 8

PATTERNS = (0xf000, 0x0f00, 0x00f0, 0x000f,
            0x8888, 0x4444, 0x2222, 0x1111,
            0x8421, 0x1248)


ID_MOVE_FLAG = 0x400
ID_SIZE_OFFSET = 8
ID_SRC_OFFSET = 4
ID_DEST_OFFSET = 0
ID_LEN = 0x800


DECOMPOSITION_LUT: np.ndarray
SCORE_LUT: np.ndarray
WIN_LUT: np.ndarray
BITCOUNT_LUT: np.ndarray
LOG2_LUT: np.ndarray

Beam = np.ndarray
Mask = np.uint16
MaskArray = np.ndarray


@register_agent("student_agent")
class StudentAgent(Agent):
    def __init__(self):
        super().__init__()
        self.name = "StudentAgent"
        init_luts()
        print("======================")

    def step(self, board: np.ndarray, reserves, us, them):
        deadline = time.perf_counter() + STEP_TIME_LIMIT - STEP_MARGIN

        obstacle = pack_board(board, SMALL, OBSTACLE)
        obstacle_index = LOG2_LUT[obstacle]
        beam = pack_state(board, reserves, us, them)

        print(position_values(beam, obstacle_index))

        acc = np.zeros(ID_LEN)
        hits = np.zeros(ID_LEN)

        player = US
        depth = 0

        while time.perf_counter() < deadline and len(beam) > 0:
            beam = next_beam(beam, obstacle, player, depth == 0)
            values = position_values(beam, obstacle_index)

            n = min(BEAM_WIDTH, len(beam))
            k = int(n * ELITISM)
            indices = np.arange(len(beam))
            relative_values = values.copy() if player == US else -values

            elites = np.argpartition(relative_values, -k)[-k:]
            relative_values[elites] = -np.inf
            p = softmax(relative_values, TEMPERATURE)

            randoms = np.random.choice(indices, n - k, True, p)
            indices = np.concatenate((elites, randoms))
            beam = beam[indices]
            values = values[indices]

            np.add.at(acc, beam[:, ID], values * (DISCOUNT ** depth))
            np.add.at(hits, beam[:, ID], 1)

            win = winning(beam, US)
            lose = winning(beam, THEM)

            beam = beam[~win & ~lose]
            player = 4 - player
            depth += 1

        acc[hits == 0] = -np.inf
        acc[hits > 0] /= hits[hits > 0]
        move = unpack_move(acc.argmax())
        print(move, acc.max(), depth)
        return move


def softmax(x: np.ndarray, temperature: float) -> np.ndarray:
    e_x = np.exp((x - np.max(x)) / temperature)
    return e_x / e_x.sum()


def pack_board(board: np.ndarray, size: int, player: int) -> Mask:
    out = 0
    for y in range(BOARD_SIZE):
        for x in range(BOARD_SIZE):
            offset = y * BOARD_SIZE + x
            bit = board[y, x, size] == player
            out |= bit << offset
    return np.uint16(out)


def pack_reserves(reserves: np.ndarray, player: int) -> np.uint16:
    return np.uint16(reserves[player, SMALL] << 0
                     | reserves[player, MEDIUM] << 2
                     | reserves[player, LARGE] << 4)


def pack_state(board: np.ndarray, reserves: np.ndarray, us: int, them: int) -> Beam:
    return np.array([[
        pack_board(board, SMALL, us),
        pack_board(board, MEDIUM, us),
        pack_board(board, LARGE, us),
        pack_reserves(reserves, us),
        pack_board(board, SMALL, them),
        pack_board(board, MEDIUM, them),
        pack_board(board, LARGE, them),
        pack_reserves(reserves, them),
        0]], dtype=np.uint16)


def unpack_move(id: np.uint16) -> Move:
    size = (id >> ID_SIZE_OFFSET) & 0x3
    src = (id >> ID_SRC_OFFSET) & 0xf
    dest = (id >> ID_DEST_OFFSET) & 0xf

    is_move = (id & ID_MOVE_FLAG) != 0
    src = (src // BOARD_SIZE, src % BOARD_SIZE) if is_move else None
    dest = (dest // BOARD_SIZE, dest % BOARD_SIZE)

    return Move(src, dest, size)


def place_masks(beam: Beam, obstacle: Mask) -> tuple[MaskArray, MaskArray, MaskArray]:
    obstacle = np.uint16(obstacle)
    covered = beam[:, US + LARGE] | beam[:, THEM + LARGE]
    mask_l = ~(covered | obstacle)
    covered = covered | beam[:, US + MEDIUM] | beam[:, THEM + MEDIUM]
    mask_m = ~(covered | obstacle)
    covered = covered | beam[:, US + SMALL] | beam[:, THEM + SMALL]
    mask_s = ~(covered | obstacle)
    return mask_s, mask_m, mask_l


def top_masks(beam: Beam, player: int) -> tuple[MaskArray, MaskArray, MaskArray]:
    opponent = 4 - player
    top_s = beam[:, player + SMALL].copy()
    top_s &= ~beam[:, player + MEDIUM]
    top_s &= ~beam[:, player + LARGE]
    top_s &= ~beam[:, opponent + MEDIUM]
    top_s &= ~beam[:, opponent + LARGE]
    top_m = beam[:, player + MEDIUM].copy()
    top_m &= ~beam[:, player + LARGE]
    top_m &= ~beam[:, opponent + LARGE]
    top_l = beam[:, player + LARGE].copy()
    return top_s, top_m, top_l


def player_value(beam: Beam, obstacle_index: int, player: int) -> np.ndarray:
    top_s, top_m, top_l = top_masks(beam, player)
    merged = top_s | top_m | top_l
    return SCORE_LUT[obstacle_index, merged].astype(np.float32)
    return SCORE_LUT[obstacle_index, top_s].astype(np.int32) \
        + SCORE_LUT[obstacle_index, top_m].astype(np.int32) * 2 \
        + SCORE_LUT[obstacle_index, top_l].astype(np.int32) * 3 \
        # + WIN_LUT[top_s | top_m | top_l] * 5


def position_values(beam: Beam, obstacle_index: int) -> np.ndarray:
    return player_value(beam, obstacle_index, US) \
        - player_value(beam, obstacle_index, THEM)


def next_beam(beam: Beam, obstacle: Mask, player: int, set_ids: bool) -> Beam:
    place_s, place_m, place_l = place_masks(beam, obstacle)
    move_beams = ()

    if ALLOW_MOVES:
        top_s, top_m, top_l = top_masks(beam, player)
        other = 4 - player

        move_beam_s = beam_xor(beam, top_s, player, SMALL, False, set_ids)
        move_beam_m = beam_xor(beam, top_m, player, MEDIUM, False, set_ids)
        move_beam_l = beam_xor(beam, top_l, player, LARGE, False, set_ids)

        alive_s = ~winning(move_beam_s, other)
        alive_m = ~winning(move_beam_m, other)
        alive_l = ~winning(move_beam_l, other)

        dest_s = np.repeat(place_s, BITCOUNT_LUT[top_s])[alive_s]
        dest_m = np.repeat(place_m, BITCOUNT_LUT[top_m])[alive_m]
        dest_l = np.repeat(place_l, BITCOUNT_LUT[top_l])[alive_l]

        move_beam_s = move_beam_s[alive_s]
        move_beam_m = move_beam_m[alive_m]
        move_beam_l = move_beam_l[alive_l]

        move_beam_s = beam_xor(move_beam_s, dest_s, player, SMALL, set_ids)
        move_beam_m = beam_xor(move_beam_m, dest_m, player, MEDIUM, set_ids)
        move_beam_l = beam_xor(move_beam_l, dest_l, player, LARGE, set_ids)
        move_beams = (move_beam_s, move_beam_m, move_beam_l)

    reserves = beam[:, player + RESERVES]
    place_s[(reserves & 0b000011) == 0] = 0
    place_m[(reserves & 0b001100) == 0] = 0
    place_l[(reserves & 0b110000) == 0] = 0

    place_beam_s = beam_xor(beam, place_s, player, SMALL, set_ids)
    place_beam_m = beam_xor(beam, place_m, player, MEDIUM, set_ids)
    place_beam_l = beam_xor(beam, place_l, player, LARGE, set_ids)
    place_beam_s[:, player + RESERVES] -= np.uint16(1)
    place_beam_m[:, player + RESERVES] -= np.uint16(1 << 2)
    place_beam_l[:, player + RESERVES] -= np.uint16(1 << 4)
    return np.concatenate((place_beam_s, place_beam_m, place_beam_l, *move_beams))


def beam_xor(beam: Beam, mask: MaskArray, player: int,
             size: int, set_ids: bool, is_move=False) -> Beam:
    moves = DECOMPOSITION_LUT[mask]
    repeats = np.array([len(m) for m in moves], dtype=int)
    if repeats.sum() == 0:
        return np.zeros((0, 9), dtype=np.uint16)

    moves = np.concatenate(list(moves))
    parent = np.repeat(np.arange(len(beam)), repeats)
    out = np.zeros((len(moves), 9), dtype=np.uint16)
    out[:, player + size] = moves
    out ^= beam[parent]
    bit = LOG2_LUT[moves]

    if is_move:
        out[:, ID] |= ID_MOVE_FLAG
        out[:, ID] |= bit << ID_SRC_OFFSET
    elif set_ids:
        out[:, ID] |= np.uint16(size) << ID_SIZE_OFFSET
        out[:, ID] |= bit << ID_DEST_OFFSET
    return out


def winning(beam: Beam, player: int) -> np.ndarray:
    top_s, top_m, top_l = top_masks(beam, player)
    return WIN_LUT[top_s | top_m | top_l]


def init_luts() -> np.ndarray[MaskArray]:
    global DECOMPOSITION_LUT, SCORE_LUT, WIN_LUT, BITCOUNT_LUT, LOG2_LUT
    DECOMPOSITION_LUT = np.empty(2 ** 16, dtype=object)
    SCORE_LUT = np.empty((16, 2 ** 16), dtype=np.uint16)
    WIN_LUT = np.empty(2 ** 16, dtype=bool)
    BITCOUNT_LUT = np.empty(2 ** 16, dtype=np.uint8)
    LOG2_LUT = np.empty(2 ** 16, dtype=np.uint8)

    for i in range(2 ** 16):
        DECOMPOSITION_LUT[i] = decomposition_helper(i)
        WIN_LUT[i] = pattern_helper(i, 0)[1]
        for j in range(16):
            SCORE_LUT[j, i] = pattern_helper(i, 1 << j)[0]
        BITCOUNT_LUT[i] = i.bit_count()
        LOG2_LUT[i] = 0 if i == 0 else i.bit_length() - 1


def decomposition_helper(mask: int) -> MaskArray:
    mask_array = np.zeros(mask.bit_count(), dtype=np.uint16)
    mask_array_len = 0
    while mask:
        bit = mask & -mask
        mask_array[mask_array_len] = bit
        mask ^= bit
        mask_array_len += 1
    return mask_array


def pattern_helper(mask: int, obstacle: int) -> tuple[int, bool]:
    is_win = False
    score = 0
    for pattern in PATTERNS:
        if pattern & obstacle:
            continue
        overlap = pattern & mask
        win_factor = 1 if overlap == pattern else 1
        score += 1 << overlap.bit_count() * win_factor
        is_win = is_win or overlap == pattern
    return score, is_win
