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


#show raw: set text(font: "Libertinus Serif", size: 8pt)
#show raw.where(block: true): code => context {
  let inset = 10pt
  let height = measure(code).height + 2 * inset
  block(
    height: height,
    inset: inset,
    text(font: ("FiraCode Nerd Font", "DejaVu Sans Mono"), code),
  )
}

= Executive Summary

Our agent is a depth-limited adversarial search player for Goblet Gobblers on a 4x4 board. It combines four ideas: (1) compressing the board state into an integer; (2) a table lookup, indexed by a base-3 encoding of which player owns the top piece on each cell, so that scoring a move costs $O(1)$; (3) NegaScout @reinefeld1983 with alpha-beta pruning, iterative deepening and a transposition table; and (4) time management by iterative deepening, returning the move from the deepest fully completed iteration.

The agent favours cheap evaluations so it can search more plies within a two-second limit. Terminal scores are $plus.minus (W + d)$, where $W$ is the win score and $d$ is the remaining search depth. The adjustment favours quick wins and slow losses.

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

Because $S$ is immutable and hashable, we use $(S, p)$ as a transposition-table key. A move uses one or two XORs, with a reserve update for a placement.

== Evaluation Function

The bitboards record every piece, including pieces that sit below others in a stack. Since only top pieces count toward a winning line of four, we first find which pieces are visible. For each size $sigma$, let $C_sigma = B(p, sigma) union B(p', sigma)$ be the squares occupied by a piece of that size. We write the visible pieces of player $p$ at that size as $T_sigma (p)$, so
$
  T_"small" (p) & = B(p, "small") without (C_"medium" union C_"large") \
  T_"medium" (p) & = B(p, "medium") without C_"large" \
  T_"large" (p) & = B(p, "large").
$
Together, these three sets give the squares where player $p$ owns the top piece.

An obstacle occupies one square, leaving 15 playable cells that we can encode as base-3 digits. A cell gets a 0 if it is empty, a 1 if its top piece belongs to the player who just moved, and a 2 if it belongs to their opponent. For a cell $c$, let $d_c$ be its digit and $m(c)$ its place in the base-3 number. The sum $iota = sum_c d_c dot 3^(m(c))$ gives an index into a precomputed score table. We store each player's contribution for every possible top-piece bitboard. To find a position's index, we add those contributions without scanning all 15 cells.

From the mover's point of view, a winning position has score $W = 30000$ and a losing position has score $-W$. Because lifting a piece can reveal an opponent's winning line, we give that win precedence even if the mover completes a line with their drop. For positions without a winner, we sum the scores of all lines that avoid the obstacle. On each line, let $n$ and $n'$ be the two players' visible piece counts, starting with the mover. For counts of zero through three, the weights are $w = (0, 2, 8, 26)$. A line scores $w[n] - w[n']$. If both players have pieces on that line, we halve the difference.

With these weights, three of our pieces and one opposing piece score $(26 - 2) / 2 = 12$. A small or medium blocker can still be covered by a larger piece. A large blocker cannot be covered, so it reduces the score to 4. The same adjustment applies with the opposite sign when our own large piece blocks an opposing three. We mark three-against-one lines in the score table so we only check piece size when this adjustment can apply.

Because reflections and rotations preserve winning lines and their scores, we can share a score table across equivalent obstacle positions. This leaves three layouts on a 4x4 board, with the obstacle in a corner, on a non-corner edge, or in the interior. A table contains $3^15$ 16-bit entries, or about 28.7 MB per layout and 86 MB in total.

Adjusting the win and loss scores by depth lets us prefer an earlier win or delay a loss. With $d$ plies of search depth remaining, a win is worth $W+d$ and a loss is worth $-W-d$. With relocation enabled, a game reaches a draw after 100 plies if nobody has won. We score positions at that horizon as draws and count running out of legal moves before it as a loss. With relocation disabled, a player who cannot place a piece passes, and the game is drawn if neither can place one.

== Move Generation

To generate moves, we first find where each piece size can land. A piece can go on an empty square or on top of a smaller piece. For a large piece, a bit mask of blocked squares includes the obstacle and all large pieces. Adding medium pieces to that mask gives the blocked squares for a medium piece, and adding small pieces gives those for a small one. A precomputed lookup table, `PART_LUT`, splits a mask of available squares into individual destination bits.

With those destinations available, we can either take a piece from reserve or move one that is already on the board. A placement decrements the selected reserve count. A relocation removes a top piece and updates our masks of top-piece ownership if a piece underneath becomes visible. Each legal drop produces a successor position. Covering an opposing piece changes its ownership digit from 2 to 1, so we can update the score table index by subtracting that square's base-3 weight. That gives us a score for the successor without rescanning the board.

== Negamax and Alpha-Beta Pruning

Every successor gives the other player a chance to reply, so a move's value depends on what both players do next. Minimax assumes that each player chooses the move that is best for them. In a zero-sum game like ours, a position worth $v$ to one player is worth $-v$ to the other. Negamax uses this sign change to express both turns as maximization. We search each successor from the other player's perspective, negate its returned value, and keep the highest score for $p$.

To avoid searching moves that cannot affect that choice, we use alpha-beta pruning @knuth1975. At each node we keep a search window with a lower bound $alpha$ and an upper bound $beta$. The lower bound tracks the best score the current player can guarantee so far. If a move reaches $beta$, the other player already has an equally good or better option elsewhere. When we switch perspectives, the window becomes $(-beta, -alpha)$. Searching stronger-looking moves first makes it more likely that an early move will raise $alpha$ and allow a cutoff.

== NegaScout

When move ordering puts a strong move first, searching it with a full window often gives a useful bound for the rest. NegaScout uses a narrow window $(alpha, alpha + 1)$ to test later moves. Since scores are integers, that window can tell us whether a move beats $alpha$. If a move does improve on $alpha$ without reaching $beta$, we search it again with a wider window to refine its value. Because re-searches can outweigh a narrow window's savings near a depth cutoff, we keep the full window at depths one and two when relocation is allowed.

== Iterative Deepening and Time Management

Since the cost of searching one more ply varies by position, we use iterative deepening @korf1985. We start at one ply and increase the depth one ply at a time, stopping at nine plies or the number left in the game. A turn has a two-second limit, so we set a search deadline 0.05 s before it expires. If time runs out during an iteration, the agent plays the move from the deepest completed iteration. It can also stop early when it finds a forced win or loss. If it finishes no iteration with a move, it plays the first legal move supplied by the game.

== Transposition Table

Successive iterations revisit some of the same positions, and different move orders can reach those positions too. We use a transposition table to cache results by packed state and player to move @schaeffer1989. An entry stores a move and its static score along with the search value, the depth, and a flag indicating whether the value is exact or a bound. At a matching depth, we can reuse an exact value or cut off if a lower bound reaches $beta$ or an upper bound is at most $alpha$. At a different depth, a cached move can still help by giving us a good candidate to search first.

The table holds at most 150,000 entries and is rebuilt for each turn. When an iteration reaches the 100-ply cap, we clear the table because earlier values were computed without that draw at the horizon.

= Quantitative Analysis

== Depth and Variance Across Branches

We measured completed search depth on all 32 positions in `tests/benchmarks.py`, split evenly between an edge obstacle and an interior obstacle. Each position ran three times on Apple silicon with a 1.95 s search budget. We took the median completed depth for each position and plotted it against the number of pieces on the board, including covered pieces (@fig-depth). Across positions, the mean was 6.72 plies and the sample variance was 0.98 plies squared. Twenty-five positions completed seven plies.

In the three positions below six plies, the search stopped after finding a forced win or loss. At 15 pieces, completed depths ranged from three to eight, so piece count alone did little to predict depth.

#figure(
  image("depth-by-pieces.svg", width: 100%),
  caption: [Completed depth by piece count. Labels give the number of positions at shared points.],
) <fig-depth>

== Breadth, Move Ordering, and Pruning

#block(breakable: false)[The same 32 positions had 33 to 65 legal first moves. The size of the search could also vary between first moves in a single position. In one four-piece position, a full search to depth three generated between 2,376 and 3,717 additional successors below each first move.]

At depth three, a full search across these positions generated 3,640,651 successors. Alpha-beta pruning reduced this to 1,346,975 with moves in generation order. Sorting those moves by their heuristic scores brought the count down a further 77%, to 307,204. A transposition table left that count unchanged at this depth. With the same ordering and table, NegaScout generated 309,093 successors, about 0.6% more than ordered alpha-beta, while returning the same root values as the other variants. In this shallow test, re-searches added a small cost after move ordering had already reduced the search.

== Effects of Obstacle Position, Reserve Composition, and Game Phase

An obstacle on a non-corner edge leaves eight possible winning lines. A corner or interior obstacle leaves seven. In each case there are 15 playable cells and all three sizes are available at the start, so the initial position has 45 legal placements. As reserves run down, relocating pieces accounts for more of the available moves. In 398 turns from 24 local games, the mean number of legal moves fell from 52.6 in plies 0–9 to 47.3 in plies 10–29 and 45.1 from ply 30 onward. Across the same groups, the mean number of placements fell from 31.9 to 5.8 to 0.2.

== Heuristic and Optimization Benchmarks

Our earlier heuristic gave any three-against-one line 12 points for the side with three. Adding a size check reduced that score to 4 when the blocker was large. To measure the cost of the check, we warmed up both versions and timed successor generation, evaluation, and sorting on the same positions. We ran nine batches of 3,000 passes per version, alternating which version went first. Across the 32 benchmark positions, 507 of 1,549 successor scores changed and median throughput fell from 7.25 to 4.61 million successors per second. In three positions from ply 24 or later, the check changed a larger share of scores, 52 of 115, and throughput fell from 6.80 to 4.10 million per second.

== Win Rates and Predictions

We won all 100 games against random play, so we expect a win rate close to 100% in a repeat under the same rules. In our depth benchmark, the agent usually searched seven plies. That lookahead gives us reason to expect a win rate above 50% against an average human who knows the rules and usually considers just one or two plies.

Against a classmate agent of similar strength, we would expect to split decisive games evenly. If roughly half the games end in draws, as they did in our alpha-beta runs, that would give us a win rate of about 25%. The human and classmate estimates depend on these assumptions. Our measured match results come from games against the supplied baselines.

== Match Results, Seat Effects, and Time

We played 50 pairs per matchup, swapping seats in the two games of each pair. We tested both Negamax and NegaScout against alpha-beta in strict mode with a 100-ply cap. The latest NegaScout run used an Intel Core i5-8500 at 3.00 GHz. We report wins, draws, and losses by seat in a matchup table, along with match score and mean time per move.

#block(breakable: false)[
  #set text(size: 8pt)
  #table(
    columns: (1fr, auto, auto, auto, auto),
    align: (left, center, center, right, right),
    inset: (x: 3pt, y: 3.158pt),
    stroke: none,
    table.header([Matchup], [P1 W/D/L], [P2 W/D/L], [Score], [Mean s]),
    table.hline(stroke: 0.5pt),
    [Random], [50/0/0], [50/0/0], [100%], [1.51],
    [Greedy], [50/0/0], [50/0/0], [100%], [1.59],
    [MCTS], [50/0/0], [50/0/0], [100%], [1.57],
    [Negamax vs. alpha-beta], [18/30/2], [21/29/0], [68.5%], [1.96],
    [NegaScout (latest) vs. alpha-beta], [31/19/0], [22/28/0], [76.5%], [1.79],
    table.hline(stroke: 0.5pt),
  )
]

Against alpha-beta, NegaScout won 31 of 50 games as P1 and 22 of 50 as P2, with no losses in either seat. Its score was eight percentage points higher than Negamax's. Because the two runs used different openings and evaluations, that gap reflects how the complete versions performed in their respective batches. In a separate run, NegaScout with the earlier heuristic scored 74.0% against alpha-beta. The two alpha-beta runs in the table peaked at 1.96 s per move, with zero strikes and forfeits.

= Strengths and Limitations

By making each successor cheap to score, bitboards and lookup tables give iterative deepening time to reach more plies. A completed iteration also gives the agent a move to play if it runs out of time at the next depth. Once the search finds a winning line, the depth-adjusted score helps it choose a quicker route to the win.

While scoring visible pieces gives us more time to search, it can miss threats hidden within a stack. Two stacks can look identical until lifting a top piece reveals a threat in one of them. If the search stops before that move, our heuristic can give both stacks the same value. The static score also leaves out reserves. Fast lookups require extra work at startup, and a fresh transposition table each turn means we search some positions again.

= Alternatives

A plain Negamax search with alpha-beta pruning could keep our evaluation and move ordering. It would avoid NegaScout's extra searches when a later move beats the first. We could compare both at greater depths on the same positions to see when the narrow window pays off.

An alternative is Monte Carlo tree search (MCTS), which estimates positions by sampling continuations @browne2012. A rollout policy that prefers immediate wins and blocks could make those samples more informative. That would give us another MCTS variant to compare with the supplied baseline. Within our current search, an aspiration window or MTD(f) could use the previous iteration's score as a starting estimate. We could compare either approach with starting from a full window at the root.

= Future Improvements

+ We could use a move from an unfinished iteration if the deeper search has already shown that it beats the move chosen at the previous depth.
+ Keeping useful entries in the transposition table between turns could reduce repeated searches and leave more time to look ahead.
+ Since the current evaluation focuses on visible pieces, we would also consider pieces in reserve and threats hidden in stacks.

#colbreak(weak: true)

= GitHub Commit

#link("https://github.com/weisrc/comp-424-final-project/tree/c2abd91fae3405961ba6c5ed41beed494e15a93b")[`c2abd91fae3405961ba6c5ed41beed494e15a93b`]
