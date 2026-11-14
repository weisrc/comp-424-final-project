#import "@preview/charged-ieee:0.1.4": ieee

#show: ieee.with(
  title: [Negamax with Alpha-Beta Pruning, Iterative Deepening and Transposition Table],
  authors: (
    (
      name: "Wei Heng Jiang",
      department: [261202887],
      organization: [McGill University],
      email: "wei.h.jiang@mail.mcgill.ca",
    ),
  ),
  //   bibliography: bibliography("refs.bib"),
)

= Executive Summary

An implementation of Negamax with Alpha-Beta pruning, iterative deepening and a transposition table where states are stored as Python integers for memory and computation efficiency.

= Detailed Explanation

== Board Representation and Move Generation



The transposition table, as its name suggests, is a table that caches previously computed states and its best move to avoid recomputation.

= Quantitative Analysis
= Advantages and Disadvantages
= Alternatives
= Future improvements



