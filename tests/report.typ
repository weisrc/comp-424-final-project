#import "@preview/charged-ieee:0.1.4": ieee

#show: ieee.with(
  title: [Negamax with Alpha-Beta Pruning, Iterative Deepening and Transposition Table],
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

Our agent is a depth-limited adversarial search player for Gobblet Gobblers on a 4×4 board. It combines four ideas: (1) compressing the board state into an integer; (2) a table lookup, indexed by a base-3 encoding of which player owns the top piece on each cell, so that scoring a move costs $O(1)$; (3) NegaScout with alpha-beta pruning, iterative deepening and a transposition table; and (4) time management by iterative deepening, always returning the move from the deepest fully completed iteration.

The agent is built so every design choice favours cheaper nodes, and therefore greater depth, over a broader evaluation because of Python's lack of speed. Wins are scored as $plus.minus W + d$ so that the agent prefers quick wins and slow losses.

Its main strength is the fast move generation and cheap evaluation. Its main weaknesses are a shallow achievable depth, a transposition table discarded every turn, and a large start-up cost for the lookup tables.

= Agent Design

== State Representation

In chess programming, a game state is typically stored as one 64-bit bitboard for each piece type and side, so that bitwise operations act on all squares in parallel. Gobblet Gobblers on a 4×4 board has 2 sides and 3 piece sizes, so we need six 16-bit bitboards. Each reserve counter takes 2 bits (values 0 to 3), giving six counters. We concatenate everything into one Python integer; the layout uses 54 bits per side and starts the opponent at bit 64, so the state fits in 118 bits.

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
Because the opponent's offset is $64 = $ `THEM` and the sides are symmetric, "the other player" of $p$ is simply $64 - p$. This lets the same code serve both players.

Python integers are immutable, hashable and compared in $O(1)$, so a state is directly usable as a transposition-table key; applying a move is one or two XORs.

== Evaluation Function

Leveraging our compact state representation, the top pieces $T(p)$ for a given player $p in P$ can be defined as the following #footnote[For convenience and clarity, we interpret a bitboard as the set of positions where the bits are set to `1` to utilize set operations.].
$
   T_"small" (p) & = B(p, "small") \
                 & without B("them" - p, "medium") \
                 & without B("them" - p, "large") \
  T_"medium" (p) & = B(p, "medium") \
                 & without B("them" - p, "large") \
   T_"large" (p) & = B(p, "large") \
            T(p) & = T_"small" (p) union T_"medium" (p) union T_"large" (p)
$


We define the following winning bitboard masks for rows, columns and diagonals as seen in `PATTERNS`. Then precompute a score lookup table `SCORE_LUT` for all possible 16-bit integer bitboards inside `init_luts`. The score $s(b)$ for a given top-piece bitboard $b$ of a player is defined as the following.
$
  s(b) = cases(
    W_"score" & "if" exists_(pi in Pi) |b inter pi| = 4,
    sum_(pi in Pi) H^(|b inter pi|) & "otherwise"
  )
$

where $H$ is the `HOSTILITY` and $Pi$ is the `PATTERNS` constants.
Then the evaluation value of player $p$ is $hat(v)(p) = s(T(p)) - s(T("them" - p))$.
A larger `HOSTILITY` constant will prioritize connecting its own pieces and blocking the opponent's connections.

Since $W_"score" >> W_"threshold"$, a winning or losing terminal state can be reliably detected by checking if $abs(hat(v)(p)) > W_"threshold"$ by the search algorithm. To prioritize early wins and late losses, we normalize and include the depth counter $d$ in the value during search. The depth counter $d$ is the number of plies left in the search. So a larger $d$ means a shallower depth. Hence, define a depth-aware win-normalized evaluation function $v(p, d)$ as the following.

$
  v(p, d) = cases(
    W + d & "if" hat(v)(p) > W_"threshold",
    -W - d & "if" hat(v)(p) < -W_"threshold",
    hat(v)(p) & "otherwise"
  )
$

== Move Generation

A piece can only be dropped on an empty square or on top of a smaller piece. Let the set of all free squares $F_"size"$ a piece of such a size can be dropped on be defined as the following.

$
   F_"large" & = overline(T_"large" ("us") union T_"large" ("them") union "obstacle") \
  F_"medium" & = overline(T_"medium"("us") union T_"medium" ("them") union F_"large") \
   F_"small" & = overline(T_"small" ("us") union T_"small" ("them") union F_"medium")
$

Then the part decomposition of $F_"size"$ can be used as an XOR mask to generate all possible place/drop moves. For example, $"Parts"(1010) = {1000, 10}$. This part decomposition is precomputed into lookup table `PART_LUT` in `init_luts`.

For moving a piece to another location, we effectively perform an XOR expansion of $"Parts"(T_"size" (p)) times "Parts"(F_"size")$ on the state. In the code, this is done in two stages.

// TODO: add more details here

== Negamax with Alpha-Beta Pruning

Our implementation levarages Negamax to simplify the Minimax algorithm presented in class @wiki:negamax. Instead of two separate similar functions for the maximizing and minimizing players, Negamax uses one function to handle both players. In zero-sum games, $v_p = -v_q$ where the $p$'s opponent $q = "them" - p$ and $v_x = v(x, "depth counter during evaluation")$.

This perpective shift also holds true for handling the $(alpha, beta)$ values for Alpha-Beta Pruning. $(alpha_p, beta_p) = (-beta_q, -alpha_q)$ where subscripts $p, q$ denote the side being evaluated.

The moves are ordered using $v_p$ in hope of pruning more branches earlier. Although, this evaluation heuristic function is suboptimal. We figured that prioritizing depth by using a simple performant evaluation function is more effective than using a complex alternative.

== Negascout Modification

// TODO: maybe use negascout

== Iterative Deepening for Time Management

There is no reliable method to predict the amount of time for the algorithm to reach a certain depth since there are various factors from the game state itself to the execution environment. Hence, we are using iterative deepening to ensure that the agent can always return a move within the time limit.

At the start of every `negamax` call, we check the time against the `deadline`. If time's up, we throw a `TimeoutError` that is caught in `negamax_ids`. However, this method introduces duplicate computation.

== Transposition Table



= Quantitative Analysis

== Depth and Variance Across Branches
== Breadth, Move Ordering, and Pruning
== Effects of obstacle position, reserve composition, and game phase
== Heuristics and Optimizations Benchmarks
== Win Rates against random play, an average human, and classmates' agents, distinguishing measured results from predictions.
== W/D/L, seat effects, computation time, and any strikes or forfeits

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
- Monte Carlo tree search: Needs no evaluation function and handles large branching factors, but random playouts are very expensive in Python and it is poor at forced tactics, which are prominent in Gobblet Gobblers.
- MTD(f) or aspiration windows: Can reduce re-searches by limiting the search window, but both techniques depend heavily on the table, which we discard and rebuild each turn.
- Retrograde analysis: While the game itself is relatively small, the state space (stacks, reserves, side to move) is large, making the computation and storage requirements impractical.

= Future improvements

