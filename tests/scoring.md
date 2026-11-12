```py
def fast_score(p_top: int, o_top: int, obstacle_i: int) -> float:
    score_lut = SCORE_LUT[obstacle_i]
    return score_lut[p_top] - score_lut[o_top]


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
```
