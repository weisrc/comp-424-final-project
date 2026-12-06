#import "@preview/charged-ieee:0.1.4": ieee

#show: ieee.with(
  title: [NegaScout with Alpha-Beta Pruning, Iterative Deepening, and a Transposition Table],
  authors: (
    (
      name: "Wei Heng Jiang",
      department: [261202887],
      email: "wei.h.jiang@mail.mcgill.ca",
    ),
    (
      name: "Zikun Xiong",
      department: [261220201],
      email: "zikun.xiong@mail.mcgill.ca",
    ),
    (
      name: "Lilly Gao",
      department: [261166126],
      email: "lilly.gao@mail.mcgill.ca",
    ),
  ),
  bibliography: bibliography("./refs.bib"),
)


#show raw: set text(font: "FiraCode Nerd Font", size: 8pt)
#show raw.where(block: true): block.with(
  inset: 10pt,
)

= Executive Summary

Our agent is a depth-limited adversarial search player for Goblet Gobblers on a 4x4 board. It combines four ideas: (1) compressing the board state into an integer; (2) a table lookup, indexed by a base-3 encoding of which player owns the top piece on each cell, so that scoring a move costs $O(1)$; (3) NegaScout @reinefeld1983 with alpha-beta pruning, iterative deepening and a transposition table; and (4) time management by iterative deepening, returning the move from the deepest fully completed iteration.

The agent is built so every design choice favours cheaper nodes, and therefore greater depth, over a broader evaluation because of Python's lack of speed. Wins are scored as $plus.minus W + d$ so that the agent prefers quick wins and slow losses.

Its main strength is the fast move generation and cheap evaluation. Its main weaknesses are a shallow achievable depth, a transposition table discarded every turn, and a large start-up cost for the lookup tables.

= Agent Design

== State Representation

In chess programming, a game state is typically stored as one 64-bit bitboard for each piece type and side, so that bitwise operations act on all squares in parallel. Goblet Gobblers on a 4x4 board has 2 sides and 3 piece sizes, so we need six 16-bit bitboards. Each reserve counter takes 2 bits (values 0 to 3), giving six counters. We concatenate everything into one Python integer; the layout uses 54 bits per side and starts the opponent at bit 64, so the state fits in 118 bits.

#align(center)[
  #show table.cell: set text(size: 8pt)
  #let black = table.cell(fill: luma(0))[]
  #table(
    columns: (auto, auto, auto, auto),
    row-gutter: (auto,) * 6 + (4pt,) + (auto,) * 6,
    align: horizon,
    table.header([Player $p in P$], [Size $sigma in Sigma$], [Data Type], [Bit Range]),
    [us], [small], [Bitboard], [0..15],
    [us], [medium], [Bitboard], [16..31],
    [us], [large], [Bitboard], [32..47],
    [us], [small], [Reserve Counter], [48..49],
    [us], [medium], [Reserve Counter], [50..51],
    [us], [large], [Reserve Counter], [52..53],
    [them], [small], [Bitboard], [64..79],
    [them], [medium], [Bitboard], [80..95],
    [them], [large], [Bitboard], [96..111],
    [them], [small], [Reserve Counter], [112..113],
    [them], [medium], [Reserve Counter], [114..115],
    [them], [large], [Reserve Counter], [116..117],
  )
]

Let the players be $P = {"us" = 0, "them" = 64}$ and the size offsets $Sigma = {"small" = 0, "medium" = 16, "large" = 32}$. For a state $S$ the bitboard of player $p$ and size $sigma$ is
```py
def B(p, size):
    return S >> (p + size) & 0xFFFF
```
Because the opponent's offset is $64 = $ `THEM` and the sides are symmetric, the other player $p'$ of $p$ is simply $p' = 64 - p$. This lets the same code serve both players.

Python integers are immutable, hashable and compared in $O(1)$, so a state is directly usable as a transposition-table key; applying a move is one or two XORs.

== Evaluation Function

#footnote[For clarity, a bitboard is interpreted as the set of cells whose bit is `1`.] The _top pieces_ of player $p$ are the pieces that are not covered:
$
   T_"small" (p) & = B(p, "small") without B(p', "medium") without B(p', "large") \
   &without B(p, "medium") without B(p, "large") \
  T_"medium" (p) & = B(p, "medium") without B(p', "large") without B(p, "large") \
   T_"large" (p) & = B(p, "large")
$
and $T(p) = T_"small" (p) union T_"medium" (p) union T_"large" (p)$.

Only the top pieces matter for lines. Each of the 15 playable cells (the obstacle cell is excluded) is therefore in one of three states: empty (0), ours (1) or theirs (2). A board is encoded as a base-3 number
$ iota = sum_(c in "cells") d_c dot 3^(m(c)) $
where $d_c in {0, 1, 2}$ is the digit of cell $c$ and $m$ maps cells to digit positions. Because $T("us")$ and $T("them")$ are disjoint, the index is computed as $iota = "ours"[T("us")] + "theirs"[T("them")]$ with `theirs = 2 * ours`. Both are precomputed lists of length $2^16$, so `OWNER_CODES` holds one such pair per obstacle position.

The table `SCORE_LUT` stores the heuristic value of every one of the $3^15 = 14 #h(0.1em) 348 #h(0.1em) 907$ possible boards. Let $Pi$ be the winning lines (rows, columns, diagonals) that do not contain the obstacle, and let $n_"us" (pi)$ and $n_"them" (pi)$ be the number of top pieces of each side on line $pi$. With `LINE_WEIGHTS` $w = (0, 2, 8, 26)$,
$
  ell(pi) = cases(
    w[n_"us"] - w[n_"them"] & "if only one side is on" pi,
    (w[n_"us"] - w[n_"them"]) / 2 & "if both sides are on" pi
  )
$
and the table value is
$
  s(iota) = cases(
    +W_"score" & "if" exists pi: n_"us" (pi) = 4,
    -W_"score" & "if" exists pi: n_"them" (pi) = 4,
    sum_(pi in Pi) ell(pi) & "otherwise"
  )
$
with $W_"score" = 30000$. A contested line (some of ours, some of theirs) is worth half as much as an open line, because it is partly dead. A winning line of the opponent also counts as a loss for us. This matters because _lifting_ one of our pieces can uncover an opponent line.

Blocker check for large pieces: A line where we hold three cells and the opponent holds one is not necessarily blocked. If the opponent's piece is small or medium, we can still cover it by dropping a larger piece. If it is large, it cannot be covered. This information is not stored in the top-piece ownership, so the table marks such lines with `BLOCKER_CHECK_OFFSET` (a very negative offset that pushes the score below $-W_"score"$). Only when a child's score falls in that range, `score_large_blockers` runs. It uses `THREE_GAPS[b]`, a table that lists, for each bitboard $b$, the missing cell of every line on which $b$ has exactly three cells. It counts how many of those gaps are covered by a large piece of the other side. The final score is `score + OFFSET + 8 * (their_blocked - our_blocked)`. The slow path is rare, so the common case stays $O(1)$.

Symmetry reduction: The board has the 8 symmetries of the square, and the table depends only on the obstacle position up to symmetry. `ownership_codes` reflects rows and columns so the obstacle lies in the top-left quadrant and transposes if needed, leaving only 3 layouts (obstacle at cell 0, 1 or 5). Only 3 tables of $3^15$ `int16` values (about 28.7 MB each, 86 MB total) are built instead of 16. The remapping is folded into the per-cell weights of `OWNER_CODES`, so it costs nothing at search time.

Search values: A larger $W_"score"$ than any heuristic sum lets the search detect terminal states without a separate win test. To prefer early wins and late losses, the search adds the remaining depth $d$ (larger $d$ means the win was found with more plies left, i.e. sooner):
$
  v(s, d) = cases(
    W_"score" + d & "if" s = W_"score",
    -W_"score" - d & "if" s = -W_"score",
    s & "otherwise"
  )
$

Draw handling: If moves are allowed, the game ends in a draw after `MAX_PLIES`. The agent computes the plies left in the game and, when the search depth reaches it, scores the horizon as a draw (0) rather than as a heuristic value. Without moves, a position where nobody can place any piece is also scored 0, and a player who cannot place passes the turn.

== Move Generation

A piece of size $sigma$ can be dropped on an empty cell or on any smaller piece. Let $F_sigma$ be the set of cells where size $sigma$ can legally land:
$
   F_"large" & = overline(B("us","large") union B("them","large") union "obstacle") \
  F_"medium" & = overline(B("us","medium") union B("them","medium") union overline(F_"large")) \
   F_"small" & = overline(B("us","small") union B("them","small") union overline(F_"medium"))
$
Here $overline(F)$ is the complement of $F$, i.e. the cells that already block this size.
This is computed cumulatively (`covered`): large pieces and the obstacle block everything, then medium pieces are added for $F_"medium"$, then small pieces for $F_"small"$. Each set is a single 16-bit integer.

A set of cells is turned into individual moves with the precomputed `PART_LUT`, for example $"Parts"(1010_2) = {1000_2, 0010_2}$. Move generation is done in two stages:

+ Lift stage: pick a piece, either from the reserve (decrement its counter) or one of our top pieces of that size, from $"Parts"(T_sigma ("us"))$. The lifted state is the state with that bit XORed out. The sets of top pieces are updated for the pieces that become _exposed_ (e.g. lifting a large piece reveals our or their medium or small piece below it): `lifted_ours`, `lifted_theirs`.
+ Drop stage: for each $d in "Parts"(F_sigma without "lifted_theirs")$ (empty cells or our own covered cells) the new top set is `lifted_ours | d`. For each $d in "Parts"(F_sigma inter "lifted_theirs")$ (covering an opponent piece) the opponent index digit is turned into ours with a single subtraction, `scores[index - our_codes[d]]`.

Each child is `lifted_state ^ (d << offset)` with its score obtained by one table read. Moves in the second stage never recompute a full evaluation, so a node costs time proportional to its number of children, with small constants.

== Negamax with Alpha-Beta Pruning

Our implementation leverages Negamax to simplify the Minimax algorithm presented in class @wiki:negamax. Instead of two separate similar functions for the maximizing and minimizing players, Negamax uses one function to handle both players. In zero-sum games, $v_p = -v_q$ where the $p$'s opponent $q = "them" - p$ and $v_x = v(x, "depth counter during evaluation")$.

This perspective shift also holds true for handling the $(alpha, beta)$ values for Alpha-Beta Pruning. $(alpha_p, beta_p) = (-beta_q, -alpha_q)$ where subscripts $p, q$ denote the side being evaluated.

The moves are ordered using $v_p$ in hope of pruning more branches earlier. Although, this evaluation heuristic function is suboptimal. We figured that prioritizing depth by using a simple performant evaluation function is more effective than using a complex alternative.

== Negascout Modification

NegaScout assumes that, with good ordering, the first child is the best and every other child only needs to be shown to be no better. After the first child is searched with the full window $(alpha, beta)$, the remaining children are searched with the null window $(alpha, alpha + 1)$, which is much cheaper to prove. If a null-window search "fails high" ($alpha < v < beta$) the move was better than expected and is searched again with the full window $(-beta, -v)$.

Two implementation details matter in Python. First, null-window searches are disabled (`scout_beta` stays at $beta$) at depth $<= 2$ when moves are enabled, because the subtrees are so small that a re-search costs more than it saves. Second, since all values are integers, $alpha + 1$ is the tightest null window.

== Iterative Deepening for Time Management

There is no reliable way to predict how long a given depth will take, since it depends on the position and on the execution environment. The agent therefore searches depth $1, 2, dots$ up to `MAX_SEARCH_DEPTH = 9` (or the plies left in the game). Each `negascout` call checks `time.perf_counter()` against the `deadline` (the step limit minus a 0.05 s margin) and raises `TimeoutError`. The exception is caught in `negascout_ids`, the unfinished iteration is thrown away, and the move from the last completed depth is returned. The search also stops early once a forced win or loss is found (`|value| >= WIN_SCORE`). If no iteration completes, or no move exists, the agent falls back to the first legal move from the environment.

The price of this robustness is repeated work. Because the number of nodes grows roughly geometrically with depth, iterations $1..k-1$ cost only a fraction of iteration $k$. That cost is partly paid back by the table, which provides the best move for ordering in the next iteration.

== Transposition Table

The table is a Python `dict` keyed by `(state, player)`. Each entry holds `(best_next_state, value, static_score, flag, depth)` with the flag one of lower bound, exact or upper bound, depending on whether the stored value failed high, was inside the window, or failed low.

- Cutoffs are only taken when the stored depth equals the current depth exactly. Win values include the remaining depth, so a value from a different depth is not interchangeable.
- Move hints are used from any entry that has a best move (except upper-bound entries, which have none that is meaningful). The hint is yielded first, and duplicates are skipped when ordering the remaining moves.
- Replacement: an entry is overwritten if the new search is at least as deep. New entries are added only while the table is below `TT_MAX_ENTRIES = 150000`, which bounds memory.
- Lifetime: the table lives for one `step` call and is shared by all iterations of that call. It is also cleared when the horizon is a game-ending draw, because values then depend on the draw rule.

= Quantitative Analysis

== Depth and Variance Across Branches

We measured completed search depth on all 32 positions in `tests/benchmarks.py`, split evenly between an edge obstacle and an interior obstacle. Each position ran three times on Apple silicon with a 1.95 s search budget. We took the median completed depth for each position and plotted it against the number of pieces on the board, including covered pieces (@fig-depth). Across positions, the mean was 6.72 plies and the sample variance was 0.98 plies squared. Twenty-five positions completed seven plies.

In the three positions below six plies, the search stopped after finding a forced win or loss. At 15 pieces, completed depths ranged from three to eight, so piece count alone did little to predict depth.

#figure(
  image("depth-by-pieces.svg", width: 100%),
  caption: [Completed depth by piece count. Labels give the number of positions at shared points.],
) <fig-depth>

== Breadth, Move Ordering, and Pruning

The same positions had 45 to 59 legal moves at the root. At depth 3, the full search generated 932,897 successors. Alpha-beta in generation order reduced that to 217,424. Sorting by the heuristic score brought it down to 62,523, a further 71% reduction. The transposition table made no difference to that count at this depth. The full NegaScout version generated 62,664 successors. All versions returned the same root scores in this test, and the extra 141 successors show that narrow windows can cost more when moves have to be searched again.

== Effects of Obstacle Position, Reserve Composition, and Game Phase

An obstacle on a non-corner edge leaves eight winning lines. A corner or interior obstacle leaves seven. Every configuration starts with 45 legal placements because all three sizes are available on 15 squares. Once a size runs out in reserve, placing that size stops, while visible pieces of that size can still move. Across 398 turns in our 24 local games, the mean legal-move count was 52.6 at plies 0 to 9, 47.3 at plies 10 to 29, and 45.1 from ply 30 onward (120, 151, and 127 turns). Mean placements fell from 31.9 to 5.8 to 0.2 as board moves took over.

== Heuristic and Optimization Benchmarks

Please read the Evaluation Function section for the details of the heuristic. The transposition table also played a major role in improving the performance of our agent by effectively allowing our agent to go deeper into the search tree.

The previous heuristic (state of commit `d979281`) valued a three-against-one line at 12 points for the side with three. The current version gives it 4 if the blocker is large, since that piece cannot be covered. After warmup, we timed nine batches of 3,000 passes per version, alternating which version ran first. Median throughput on the six benchmark positions went from 8.51 to 7.42 million generated and sorted successors per second. In three replayed alpha-beta positions at ply 24 or later, one per seed, it went from 6.95 to 4.14 million per second, with 52 of 115 successor scores changing. The size check costs more on the later sample, where it also changes more evaluations.

The below table shows the results of our changes to our agent against the strongest provided agent, alpha-beta. This shows that our most important optimizations improved our agent's performance.

#block(breakable: false)[
  #set text(size: 8pt)
  #table(
    columns: (1fr, auto, auto),
    stroke: none,
    table.header([Commit Hash], [Name], [Score]),
    table.hline(stroke: 0.5pt),
    [`f7d3f70`], [Negamax], [68.5%],
    [`d979281`], [NegaScout with Previous Heuristic], [74.0%],
    [Last Commit], [NegaScout with Latest Heuristic], [76.5%],
    table.hline(stroke: 0.5pt),
  )
]

Note that the performance of our agent heavily depends on the machine executing it since a faster machine implies a deeper search. We used an Intel Core i5-8500 CPU clocked at 3.00GHz for running these tests.

== Win Rates and Predictions

We won all 100 games against the random and greedy baseline. Beginner players are similar to minimax with a depth of two to three. So we expect our agent to win most of the games against them. As for games against other team's agents, we expect them to be somewhere between our agent and the alpha-beta agent in the best case. We don't know for sure since we haven't tested our agent against another team's agent.

== Match Results, Seat Effects, and Time

We played 50 seat-swapped pairs against each of random, greedy, and MCTS. Our agent won all 100 games in each of these matchups.

#block(breakable: false)[
  #set text(size: 8pt)
  #table(
    columns: (1fr, auto, auto, auto, auto),
    stroke: none,
    table.header([Opponent], [P1 W/D/L], [P2 W/D/L], [Score], [Mean time (s)]),
    table.hline(stroke: 0.5pt),
    [Random], [50/0/0], [50/0/0], [100%], [1.51],
    [Greedy], [50/0/0], [50/0/0], [100%], [1.59],
    [MCTS], [50/0/0], [50/0/0], [100%], [1.57],
    [Alpha-Beta], [31/19/0], [22/28/0], [76.5%], [1.79],
    table.hline(stroke: 0.5pt),
  )
]

Against alpha-beta, NegaScout was winning 62% of its games as P1 and 44% as P2. This difference is expected since the first player to move has a major advantage. As for the maximum time, it is 1.96 seconds. We saw zero timeouts, illegal moves, exceptions, or forfeits.



= Advantages and Disadvantages

*Advantages.*
- Cheap nodes: Move generation uses bitwise operators and a lookup table. Scoring a child is two lookups and one array read.
- Safe time handling: Iterative deepening always returns a move from a completed depth even upon hitting the time limit.
- Faster wins: Scores are adjusted by depth, so the quickest wins are prioritized and inevitable losses are delayed.

*Disadvantages.*
- Limited material evaluation: Only top pieces on lines are considered. The agent does not consider stack depth, hidden pieces and remaining reserves.
- Horizon effect: Fixed-depth cutoffs in the middle of capture sequences can cause the agent to misjudge it as an advantage or disadvantage.
- Table lifespan: The table is rebuilt every turn, and cutoffs require exact depth matches, so reuse is limited.
- Hand-set weights: `LINE_WEIGHTS` were chosen by hand rather than tuned.

= Alternatives

- Plain minimax / negamax with alpha-beta: This simpler implementation was used as the baseline of our agent. The addition of NegaScout saves nodes when ordering is good.
- Monte Carlo tree search: Needs no evaluation function and handles large branching factors, but random playouts are very expensive in Python and it is poor at forced tactics, which are prominent in Goblet Gobblers.
- MTD(f) or aspiration windows: Can reduce re-searches by limiting the search window, but both techniques depend heavily on the table, which we discard and rebuild each turn.
- Retrograde analysis: While the game itself is relatively small, the state space (stacks, reserves, side to move) is large, making the computation and storage requirements impractical.

= Future Improvements

+ Use partial iterations: because the best move from the previous iteration is searched first, a timed-out iteration that finished its first move can still be trusted more than the previous depth.
+ Keep the transposition table between turns with an aging scheme, and use entries with deeper or equal depth for cutoffs rather than requiring an exact match.
+ Richer evaluation: include reserves, stack depth and mobility, but only through additional table lookups so nodes stay cheap.
+ Extend the search when a move creates or blocks a three-in-a-line to reduce the horizon effect.
+ Keep an opening repertoire: the first few plies are the same for each obstacle class (3 classes), and could be precomputed offline.

= GitHub Commit

https://github.com/weisrc/comp-424-final-project/tree/c2abd91fae3405961ba6c5ed41beed494e15a93b