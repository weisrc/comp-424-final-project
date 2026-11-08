from agents.agent import Agent
from store import register_agent
from constants import *
import numpy as np
from helpers import Move


RESERVES = 3
US = 0
THEM = 4
ID = 8


ID_MOVE_FLAG = 0x1000
ID_SIZE_OFFSET = 8
ID_SRC_OFFSET = 4
ID_DEST_OFFSET = 0


DECOMPOSITION_LUT: np.ndarray
SCORE_LUT: np.ndarray
WIN_LUT: np.ndarray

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
        obstacle = pack_board(board, SMALL, 2)
        beam = pack_state(board, reserves, us, them)
        beam = next_beam(beam, obstacle, us, True)
        beam = top_beam(beam, 10, us)
        return unpack_id(beam[0, ID])


def pack_board(board: np.ndarray, size: int, player: int) -> Mask:
    out = 0
    for y in range(BOARD_SIZE):
        for x in range(BOARD_SIZE):
            offset = y * BOARD_SIZE + x
            bit = board[y, x, size] == player
            out |= bit << offset
    return np.uint16(out)


def pack_reserves(reserves: np.ndarray, player: int) -> np.uint16:
    return np.uint16(
        reserves[player, SMALL] << 0
        | reserves[player, MEDIUM] << 2
        | reserves[player, LARGE] << 4
    )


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


def unpack_id(id: np.uint16) -> Move:
    size = (id >> ID_SIZE_OFFSET) & 0xf
    src = (id >> ID_SRC_OFFSET) & 0xf
    dest = (id >> ID_DEST_OFFSET) & 0xf

    is_move = (id & ID_MOVE_FLAG) != 0
    src = (src // BOARD_SIZE, src % BOARD_SIZE) if is_move else None
    dest = (dest // BOARD_SIZE, dest % BOARD_SIZE)

    return Move(src, dest, size)


def place_masks(beam: Beam, obstacle: Mask) -> tuple[MaskArray, MaskArray, MaskArray]:
    out = beam[:, US + LARGE].copy()
    out[:] |= beam[:, THEM + LARGE]
    mask_l = ~out
    out[:] |= beam[:, US + MEDIUM]
    out[:] |= beam[:, THEM + MEDIUM]
    mask_m = ~out
    out[:] |= beam[:, US + SMALL]
    out[:] |= beam[:, THEM + SMALL]
    np.invert(out, out)
    return out, mask_m, mask_l


def top_masks(beam: Beam, player: int) -> tuple[MaskArray, MaskArray, MaskArray]:
    opponent = 1 - player
    top_s = beam[:, player, SMALL].copy()
    top_s &= ~beam[:, opponent, MEDIUM]
    top_s &= ~beam[:, opponent, LARGE]
    top_m = beam[:, player, MEDIUM].copy()
    top_m &= ~beam[:, opponent, LARGE]
    top_l = beam[:, player, LARGE].copy()
    return top_s, top_m, top_l


def top_beam(beam: Beam, n: int, player: int) -> Beam:
    top_s, top_m, top_l = top_masks(beam, player)
    merged = top_s | top_m | top_l

    values = SCORE_LUT[top_s] \
        + SCORE_LUT[top_m] * 2 \
        + SCORE_LUT[top_l] * 3 \
        + WIN_LUT[merged] * 1000

    if player == US:
        n = -n

    indices = np.argpartition(values, n)[:n]
    return beam[indices]


def next_beam(beam: Beam, obstacle: Mask, player: int, set_ids: bool) -> Beam:
    place_s, place_m, place_l = place_masks(beam, obstacle)

    reserves = beam[:, player + RESERVES]
    has_s = reserves & 0b000011
    has_m = reserves & 0b001100
    has_l = reserves & 0b110000

    place_s[~has_s] = 0
    place_m[~has_m] = 0
    place_l[~has_l] = 0

    place_beam_s = beam_xor(beam, place_s, player, SMALL, set_ids)
    place_beam_m = beam_xor(beam, place_m, player, MEDIUM, set_ids)
    place_beam_l = beam_xor(beam, place_l, player, LARGE, set_ids)

    if ALLOW_MOVES:
        top_s, top_m, top_l = top_masks(beam, player)

        move_beam_s = beam_xor(beam, top_s, player, SMALL, False, set_ids)
        move_beam_m = beam_xor(beam, top_m, player, MEDIUM, False, set_ids)
        move_beam_l = beam_xor(beam, top_l, player, LARGE, False, set_ids)

        other = 4 - player
        move_beam_s = remove_win_beam(move_beam_s, other)
        move_beam_m = remove_win_beam(move_beam_m, other)
        move_beam_l = remove_win_beam(move_beam_l, other)

        move_beam_s = beam_xor(move_beam_s, place_s, player, SMALL, set_ids)
        move_beam_m = beam_xor(move_beam_m, place_m, player, MEDIUM, set_ids)
        move_beam_l = beam_xor(move_beam_l, place_l, player, LARGE, set_ids)

        return np.concatenate((place_beam_s, place_beam_m, place_beam_l,
                              move_beam_s, move_beam_m, move_beam_l))

    return np.concatenate((place_beam_s, place_beam_m, place_beam_l))


def beam_xor(beam: Beam, mask: MaskArray, player: int,
             size: int, set_ids: bool, is_move=False) -> Beam:
    indices = np.arange(len(beam), dtype=np.uint16)
    moves = DECOMPOSITION_LUT[mask]
    repeats = np.array([len(m) for m in moves])
    moves = np.concatenate(moves)
    moves_indices = np.repeat(indices, repeats)
    next_beam = np.zeros((len(moves), 9), dtype=np.uint16)
    next_beam[:, player + size] = moves
    next_beam[:] ^= beam[moves_indices]

    if is_move:
        next_beam[:, ID] |= ID_MOVE_FLAG
        next_beam[:, ID] |= np.frexp(moves)[1] << ID_SRC_OFFSET
    elif set_ids:
        next_beam[:, ID] |= size << ID_SIZE_OFFSET
        next_beam[:, ID] |= np.frexp(moves)[1] << ID_DEST_OFFSET

    return next_beam


def remove_win_beam(beam: Beam, player: int) -> Beam:
    merged, top_m, top_l = top_masks(beam, player)
    merged |= top_m
    merged |= top_l
    win = WIN_LUT[merged]
    return beam[~win]


def init_luts() -> np.ndarray[MaskArray]:
    global DECOMPOSITION_LUT, SCORE_LUT, WIN_LUT
    DECOMPOSITION_LUT = np.empty(2 ** 16, dtype=object)
    SCORE_LUT = np.empty(2 ** 16, dtype=np.int32)
    WIN_LUT = np.empty(2 ** 16, dtype=bool)

    for i in range(2 ** 16):
        DECOMPOSITION_LUT[i] = decomposition_helper(i)
        SCORE_LUT[i] = score_helper(i)
        WIN_LUT[i] = win_helper(i)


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
    return 1 << (0xf000 & mask).bit_count() \
        + 1 << (0x0f00 & mask).bit_count() \
        + 1 << (0x00f0 & mask).bit_count() \
        + 1 << (0x000f & mask).bit_count() \
        + 1 << (0x8888 & mask).bit_count() \
        + 1 << (0x4444 & mask).bit_count() \
        + 1 << (0x2222 & mask).bit_count() \
        + 1 << (0x1111 & mask).bit_count() \
        + 1 << (0x8421 & mask).bit_count() \
        + 1 << (0x1248 & mask).bit_count()


def win_helper(mask: int) -> bool:
    return 0xf000 & mask == 0xf000 \
        or 0x0f00 & mask == 0x0f00 \
        or 0x00f0 & mask == 0x00f0 \
        or 0x000f & mask == 0x000f \
        or 0x8888 & mask == 0x8888 \
        or 0x4444 & mask == 0x4444 \
        or 0x2222 & mask == 0x2222 \
        or 0x1111 & mask == 0x1111 \
        or 0x8421 & mask == 0x8421 \
        or 0x1248 & mask == 0x1248
