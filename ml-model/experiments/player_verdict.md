# Player check: judging anyone from their games

`player_verdict.py` takes a Lichess player or a PGN and says whether the play looks like engine help. It rebuilds the player model (`player_model.md`) on the retrained per-side game models (`side_more_examples.md`). Code: `score_player_sides.py`, `evaluate_player_verdict.py`, `player_verdict.py`.

**The answer is evidence, not proof.** It misses about 7 of 10 marked players, and at realistic rates about half of the players with the strongest answer would be innocent.

## Why a new version
The first player model needed ratings, a second-best-move search and a 50,000-node search, so it only worked on the prepared dataset. The new one needs what every PGN has: the moves, and the clock times if they are there.

## How it is tested
- Same development players as before: 817 marked and 1,653 ok players with 10 or more scored games.
- Every number is out of fold in both stages. A player's games are scored by game models that never saw that player, and weighed by a player model that never saw them either.
- Marked players' games in the original dataset are labelled "human". Those rows were dropped when scoring that player.
- The locked players were used up by the first model and were not touched. These tuning numbers are slightly optimistic. Untouched final tests on new players came later: see [Final tests](#final-tests-30-december-2026).

## Three versions, fixed beforehand

| Version | AUC | Caught, 1% of ok players flagged | 2400+ ok players flagged |
| --- | --- | --- | --- |
| Both game scores | 0.663 | 26.2% | 4.4% (9 of 206) |
| + evenness of thinking time | 0.686 | 29.5% | 3.4% (7) |
| **+ minus the usual score at that rating (kept)** | **0.687 (0.664-0.711)** | **29.6% (26.5-32.9)** | **1.9% (4)** |

- Time adds 0.008 to 0.038 AUC. The rating step changes neither AUC nor catch clearly; it was kept because it halves the flags among strong ok players, which was the rule set in advance.
- The first player model reached 30.5% and AUC 0.696 with inputs that a PGN does not have.

## What the answers mean

| Answer | Rule | Marked players | Ok players |
| --- | --- | --- | --- |
| `strong_signs` | Over the line, also without the best game | 26.1% (23.1-29.2) | 0.2% (0.1-0.6), 4 of 1,653 |
| `one_game_decides` | Over the line only because of one game | 3.5% | 0.7% |
| `no_strong_signs` | Not over the line | 70.4% | 99.0% |
| `not_enough_games` | Fewer than 10 scored games | | |
| `outside_tested_range` | Play worse than 99% of the ok players | | |

If 1% of players cheat, 52% (27-82) of the players with `strong_signs` would be marked ones; if 5% do, 85% (66-96).

## With less to go on
Same models and line. Left number: over the line. Right number: `strong_signs`.

| Input | Marked | Ok |
| --- | --- | --- |
| Everything | 29.6 / 26.1% | 1.0 / 0.2% |
| No clocks | 20.4 / 15.7% | 0.2 / 0.0% |
| No ratings | 25.9 / 21.8% | 0.4 / 0.2% |
| Neither | 14.6 / 10.9% | 0.1 / 0.0% |
| 10 random games | 29.1 / 23.6% | 2.5 / 0.2% |
| 20 random games | 28.9 / 25.6% | 1.7 / 0.2% |

Missing information makes the check miss more, not accuse more. With few games one game decides more often, which is why `one_game_decides` is a separate answer.

## Problems found on the live path
1. **PyTorch crashed next to XGBoost.** A `spawn` child imports the caller's main module again, and with it XGBoost. The NNUE now runs in its own script (`nnue_side_scores.py`).
2. **The same games got another score on every run.** At 5,000 nodes Stockfish is swayed by what earlier games left in its hash table: two runs disagreed on the best move in 15% of moves. The engine now starts every game empty, and repeated runs are identical.
3. **Random moves got "strong signs".** The game models learned "unlike normal play", and absurdly bad play is unlike it too. Ok players under 1700 were not flagged (0 of 98), but hardly any are under 1400. So play worse than 99% of the ok players is not judged. This was added after the comparison; it excludes 17 ok and 6 marked players, none of whom was flagged, so the rates above do not change.

**Live against training path** (24 players, 826 games): player scores differ by +0.02 on average (standard error 0.04, spread 0.20), and all 24 answers are the same. The spread is the engine noise of point 2 in the stored training data.

**Sanity check:** in 12 games between Stockfish at 50,000 nodes and Stockfish limited to 2000, the first gets `strong_signs` (2.05, above all 1,653 ok players) and the second `no_strong_signs` (-0.82).

## Weak spots
- **Winners.** Among players who win 70% or more, 3.8% of ok players are over the line. New or underrated strong players are the likeliest to be flagged wrongly.
- **Quiet helpers.** Of marked players who win under half of their games, 3.7% are caught.
- **Label noise.** Lichess marks players for more than engine use, and some may not have cheated yet in these games (rated, before July 2020).
- **Other sites and over-the-board games** were never tested.
- **Stockfish version.** The score only holds for Stockfish 19. With Debian's 17.1, the scores of 24 players rose by 0.13 on average (standard error 0.04) and 2 answers changed; the same shift would put 1.7% of ok players over the line instead of 1.0%. So the Docker image pins the official Stockfish 19 release by checksum. With it, Linux and the Mac give identical answers and scores for all 24 players. Measure again before changing the version.

## The live scorer as a third input (tried, not kept)

`evaluate_third_scorer.py` adds the rating-free scorer of `side_scorer_no_rating.py` to the kept version, cross-fitted like the other two. One candidate and its rule were fixed before the result: keep it only if AUC or catch at 1% clearly rises and neither clearly falls.

| On the same development players | Current | With the live scorer |
| --- | --- | --- |
| AUC | 0.687 (0.664-0.711) | 0.691 (0.667-0.716) |
| Caught, 1% of ok players flagged | 29.6% (26.2-33.0) | 29.9% (26.6-33.6) |
| Marked with `strong_signs` | 26.1% (213 of 817) | 27.2% (222) |
| Ok with `strong_signs` | 0.2% (4 of 1,653) | 0.4% (7) |
| Caught without clocks | 20.4% | 23.0% |

- **Not kept.** Paired difference: AUC -0.001 to +0.009, catch -1.1 to +2.2 points. Neither is clearly above zero.
- The player model does use it (it takes over the XGBoost score's place), so it mostly repeats what the other scores already say.
- It may help PGNs without clocks. That was not part of the rule and would need its own test on new players.

## Final tests, 30 December 2026

The check was declared final and scored once on each of two sets of new players (`score_final_test.py`, rules fixed beforehand). Model and cutoff unchanged. Brackets are 95% intervals.

| | Stronger set (average rating 2082) | Lower-rated set (average about 1650) |
| --- | --- | --- |
| Judged, marked / ok | 234 / 468 | 220 / 443 |
| Marked caught | 27.8% (22.1-34.0) | 6.8% (3.9-11.0) |
| Ok flagged | 1.7% (0.7-3.3) | 0.9% (0.2-2.3) |
| `strong_signs`, marked / ok | 25.2% / 0.9% | 5.5% / 0.5% |
| AUC | 0.667 (0.623-0.709) | 0.535 (0.484-0.581) |
| Win-rate rule, marked / ok | 15.0% / 1.7% | 1.4% / 0.5% |
| Win-rate rule AUC | 0.634 | 0.537 |

- Stronger set weighted to the tuning set's rating mix: 31.6% caught, 1.1% flagged, AUC 0.685.
- On AUC the check is not clearly better than the win rate on either set.
- **Lower-rated players: close to guessing.** Marked players there win 53% of games against 51% for ok players, so many of these games may hold no help. This test cannot tell that apart from the check missing it.
- Both sets are used up. A changed check needs new players.

## Tried after the check was built, not adopted
- **1,596 more players in the last stage** (`retrain_player_check.py`): AUC 0.664 to 0.666 and catch 25.1% to 25.0% on 4,039 players. No real change. The shipped check caught 17% of these new marked players at its own cutoff.
- **Why they are caught less** (rated 2000-2400, 23% against 32%): fewer of them win unusually often (21% win 70%+, against 40%). At equal win rates the figure would be about 30%.
- **Five more inputs** (`try_player_signals.py`): only thinking time following the position's difficulty passed the preset rule, by 0.004 AUC with no clear gain in catch.
