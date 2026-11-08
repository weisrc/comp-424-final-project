from agents.agent import Agent
from store import register_agent
from constants import *
import numpy as np
import time
from helpers import Move


BEAM_WIDTH = 10000
STEP_MARGIN = 0.5
RESERVES = 3
US = 0
THEM = 4
ID = 8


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

    def step(self, board: np.ndarray, reserves, us, them):
        deadline = time.perf_counter() + 1 # STEP_TIME_LIMIT - STEP_MARGIN

        obstacle = pack_board(board, SMALL, OBSTACLE)
        beam = pack_state(board, reserves, us, them)

        tally = np.zeros(ID_LEN, dtype=np.int32)
        player = US
        depth = 0

        while time.perf_counter() < deadline and len(beam) > 0:
            beam = next_beam(beam, obstacle, player, depth == 0)
            beam, values = top_beam(beam, BEAM_WIDTH, player)

            win = winning(beam, US)
            lose = winning(beam, THEM)

            np.add.at(tally, beam[win, ID], 1)
            np.add.at(tally, beam[lose, ID], -1)

            before_len = len(beam)
            beam = beam[~win & ~lose]
            print(before_len, "->", len(beam))
            player = 4 - player
            depth += 1

        move = unpack_move(tally.argmax())
        print("=============", move, tally.mean(), depth)
        return move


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


def player_value(beam: Beam, player: int) -> np.ndarray:
    top_s, top_m, top_l = top_masks(beam, player)
    return SCORE_LUT[top_s].astype(np.int32) \
        + SCORE_LUT[top_m].astype(np.int32) * 2 \
        + SCORE_LUT[top_l].astype(np.int32) * 3 \
        + WIN_LUT[top_s | top_m | top_l] * 5


def position_values(beam: Beam) -> np.ndarray:
    return player_value(beam, US) - player_value(beam, THEM)


def top_beam(beam: Beam, n: int, player: int) -> tuple[Beam, np.ndarray]:
    n = min(n, len(beam))
    values = position_values(beam)

    if player == US:
        indices = np.argpartition(values, -n)[-n:]
    else:
        indices = np.argpartition(values, n - 1)[:n]

    return beam[indices], values[indices]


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
    SCORE_LUT = np.empty(2 ** 16, dtype=np.uint16)
    WIN_LUT = np.empty(2 ** 16, dtype=bool)
    BITCOUNT_LUT = np.empty(2 ** 16, dtype=np.uint8)
    LOG2_LUT = np.empty(2 ** 16, dtype=np.uint8)

    for i in range(2 ** 16):
        DECOMPOSITION_LUT[i] = decomposition_helper(i)
        SCORE_LUT[i] = score_helper(i)
        WIN_LUT[i] = win_helper(i)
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


def score_helper(mask: int) -> int:
    return (1 << (0xf000 & mask).bit_count()) \
        + (1 << (0x0f00 & mask).bit_count()) \
        + (1 << (0x00f0 & mask).bit_count()) \
        + (1 << (0x000f & mask).bit_count()) \
        + (1 << (0x8888 & mask).bit_count()) \
        + (1 << (0x4444 & mask).bit_count()) \
        + (1 << (0x2222 & mask).bit_count()) \
        + (1 << (0x1111 & mask).bit_count()) \
        + (1 << (0x8421 & mask).bit_count()) \
        + (1 << (0x1248 & mask).bit_count())


def win_helper(mask: int) -> bool:
    return (0xf000 & mask) == 0xf000 \
        or (0x0f00 & mask) == 0x0f00 \
        or (0x00f0 & mask) == 0x00f0 \
        or (0x000f & mask) == 0x000f \
        or (0x8888 & mask) == 0x8888 \
        or (0x4444 & mask) == 0x4444 \
        or (0x2222 & mask) == 0x2222 \
        or (0x1111 & mask) == 0x1111 \
        or (0x8421 & mask) == 0x8421 \
        or (0x1248 & mask) == 0x1248
