# More training examples for the per-side models

Question: which extra examples make the single-game White and Black scores better?
Follows `side_game_model.md`. The evaluation sides, cutoffs and tests are the same,
and the refitted "before" models give exactly the same scores as the originals.
Brackets are 95% intervals that resample whole people, bots or (held-out split) games.
Differences are paired. Nothing was downloaded.

## Answer
- **Simulated help is the one addition that works.** Full help is caught 55.3% of the time instead of 36.5%, and a kind of help that was never trained on 7.5% instead of 4.0%.
- **It costs some of the original task:** 2.5 points fewer held-out engine games at 1% of human games flagged (1.3 to 3.7).
- **More people, strong people, weak bots and 19 new bots did not help on the per-side tests.** The gain that new bots seemed to give came from their weight. More people did add 1.1 points of held-out engine games at 1% (+0.3 to +1.9), and nothing else.
- **All evidence about partial help is simulated.** No real, labelled example of a person with occasional help was available.

## 1. What was on disk

Counts are usable sides (10+ own moves) after the leak rules in section 2.

| Source | Sides | Distinct | Label it can carry |
| --- | --- | --- | --- |
| Used already: ok players | 51,055 | 1,702 people | Person, looked up and unmarked |
| Used already: dataset people | 69,432 | | Person, status mostly not looked up |
| Used already: TCEC | 59,738 | 1,411 engine names in training and held-out games | Engine |
| Used already: bots 2400+ | 1,481 | 97 bots, half of them with 5 sides or fewer, 10 bots with 40% of the sides | Engine (BOT title) |
| Used already: their opponents | 2,203 | 753 people | Person, but some look like engines |
| **New `people`:** unused sides of analysed history games | 24,244 | 6,010 people | Person, looked up and unmarked |
| **New `strong`:** `sample.pgn`, a 2400+ player in the game | 8,207 | 5,365 people | Person, status mostly unknown |
| **New `bots`:** histories and `sample.pgn` | 296 + 80 opponents | 19 bots | Engine (BOT title) |
| **New `weak_bots`:** under 2400 | 289, plus 787 already loaded | 27 bots, 24 of them new | Engine, but built to play weaker |
| **New `help`:** simulated | 3,500 + the same 3,500 without help | 3,500 people | Engine moves in a person's game, by construction |

Not used, and why:
- About 85,000 analysed sides of people who were never looked up: the learning curve for people is flat.
- Up to 28,000 more standard TCEC games, not analysed: that curve is flat too.
- Marked and closed players: the label is about a player, not a game.

**A label error in the dataset:** 20 of its "human" games have a BOT account in them, 8 of them held out. The evaluation was left as it is, so that before and after compare. Fixing it is a separate job.

## 2. How leaks are prevented
- An extra game is dropped from a fold when **either** player is tested there (`side_more_examples.extra_rows`), and nobody from a held-out game, and no locked player, is ever in an extra.
- Games that are also in the dataset are found by fingerprint and dropped.
- Extras are for training only.

## 3. Simulated help (`side_help_plan.py`)

| | Who helps | When |
| --- | --- | --- |
| Training | Stockfish on the real position: 1,000 nodes, 20,000 nodes, or its second-best move | One burst of 30-80% of the moves, or from the first position 100 centipawns worse |
| Existing test | Outcomes of real strong bots' moves | Every move at random |
| New held-out test | Stockfish, 20,000 nodes | Only the third of the moves with the largest gap between the best two, gap 50+ |

- Every helped side is trained next to the same side as it was really played (a paired negative), so the position cannot explain the label.
- **A mistake found before any result:** the second-best move lost 99-109 centipawns a move, against 54 for the people themselves, because it is a blunder when only one move is good. The helper now takes it only when it costs under 50.
- Re-judging 775 stored moves agreed on the best move for 86%, with similar loss bands, so the way the moves are judged is not an obvious giveaway.

## 4. Would more of a kind help? (XGBoost, mean over folds)

| Part of the training groups | 25% | 50% | 100% |
| --- | --- | --- | --- |
| Bots: 2400+ bot sides caught | 31.7% | 35.0% | 37.2% |
| Ok people: the same | 37.7% | 37.4% | 37.2% |
| TCEC games: the same | 38.5% | 36.7% | 37.2% |
| Helped people (875, 1,750, 3,500): 100% help caught | 49.2% | 50.0% | 51.2% |
| The same: critical help caught | 6.6% | 7.3% | 7.6% |

- Only *distinct bots* still pay, slowly. People and TCEC games are saturated. Helped people are close to it.
- Two random draws per point for the first three rows, one for the helped people. No intervals, so read the shape only.

## 5. Weights, chosen by nested cross-validation
For tested fold k, models trained without folds k and j were judged on fold j. The criterion was fixed before the first trial: mean share caught (2400+ bots, TCEC, *training* kinds of help) minus mean share flagged (bots' opponents, 400+ favourites, 2400+ people). XGBoost chose, and the NNUE used the same weights.

- Help improved the criterion in all 5 folds. Chosen share: 0.3, 0.3, 0.1, 0.1, 0.1, and 0.3 for the final model.
- Because the criterion contains training kinds of help, it favours that addition. The tests in section 6 do not.

## 6. Results, side consensus

| At 1% of the same 3,993 ok sides flagged | Before | People | Strong | Bots | Weak bots | **Help** | All chosen |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Bot sides caught | 35.3% (26.0-44.7) | 34.6% | 37.0% | 38.4% | 36.1% | **34.7%** (25.7-42.5) | 36.2% |
| Bot sides rated 2400+ caught | 45.5% (35.3-55.9) | 44.7% | 47.5% | 49.2% | 46.0% | **44.7%** (34.9-52.9) | 46.5% |
| Bots' human opponents flagged | 13.3% (10.1-16.7) | 13.2% | 14.1% | 12.5% | 12.9% | **12.6%** (9.3-15.7) | 11.7% |
| Simulated help on 100% caught | 36.5% (30.5-41.2) | 34.9% | 37.1% | 37.8% | 36.3% | **55.3%** (49.8-58.9) | 54.2% |
| Simulated help on 60% caught | 11.9% (9.1-14.6) | 12.0% | 12.9% | 11.2% | 11.4% | **19.5%** (15.7-21.8) | 17.2% |
| Simulated help on 30% caught | 3.4% (2.3-4.8) | 3.5% | 4.0% | 3.4% | 3.5% | **5.5%** (3.9-6.4) | 4.6% |
| Held-out kind: help in critical positions | 4.0% (2.5-5.5) | 4.1% | 4.4% | 4.1% | 4.2% | **7.5%** (5.4-9.1) | 6.6% |
| Ok sides with a 400+ edge flagged | 2.1% (1.3-3.5) | 2.2% | 2.9% | 3.0% | 3.0% | **2.3%** (1.1-3.1) | 2.2% |
| Bot sides with a 400+ edge, cutoff from such ok sides | 25.5% (19.0-32.0) | 25.6% | 23.9% | 24.7% | 26.0% | **27.8%** (21.4-34.4) | 26.0% |
| Bot scores above its own opponent | 79.6% (74.5-84.8) | 79.9% | 79.5% | 81.1% | 80.3% | **81.7%** (76.7-86.5) | 82.4% |
| Ok sides rated 2400-2599 flagged | 2.0% (1.7-2.5) | 2.0% | 2.0% | 1.9% | 2.0% | **2.0%** (1.6-2.4) | 2.0% |
| Ok sides rated 2600+ flagged | 3.1% (1.3-6.3) | 3.7% | 3.5% | 3.5% | 3.5% | **3.5%** (1.6-6.6) | 3.1% |
| Held-out engine games caught at 0.33% | 75.4% (70.9-78.8) | 75.6% | 75.3% | 73.4% | 73.4% | **72.4%** (67.3-77.6) | 71.1% |
| Held-out engine games caught at 1.00% | 87.1% (85.0-88.6) | 88.2% | 86.9% | 85.0% | 85.9% | **84.6%** (82.9-85.9) | 82.6% |

Paired differences from "before", in points:

| | Help | All chosen | Control: bot weight only |
| --- | --- | --- | --- |
| Bot sides caught | -0.6 (-5.6 to +3.3) | +1.0 (-4.4 to +6.2) | +4.0 (+0.5 to +8.4) |
| Bot sides rated 2400+ caught | -0.8 (-6.8 to +4.2) | +0.9 (-5.6 to +7.6) | +4.9 (+0.6 to +10.2) |
| Bots' human opponents flagged | -0.7 (-2.2 to +0.2) | -1.6 (-3.1 to -0.5) | -0.7 (-1.8 to +0.4) |
| Simulated help on 100% caught | +18.8 (+14.3 to +22.2) | +17.6 (+12.7 to +22.5) | -0.3 (-3.4 to +3.3) |
| Simulated help on 60% caught | +7.6 (+4.7 to +9.2) | +5.2 (+2.4 to +7.5) | -0.7 (-2.5 to +0.9) |
| Simulated help on 30% caught | +2.0 (+0.7 to +2.7) | +1.2 (-0.1 to +2.1) | -0.1 (-0.9 to +0.6) |
| Held-out kind: help in critical positions | +3.5 (+1.8 to +4.5) | +2.6 (+1.2 to +4.0) | -0.2 (-1.1 to +0.7) |
| Ok sides with a 400+ edge flagged | +0.1 (-1.2 to +0.6) | +0.0 (-1.1 to +0.8) | +1.2 (+0.3 to +1.9) |
| Bot sides with a 400+ edge, cutoff from such ok sides | +2.3 (-0.8 to +6.0) | +0.5 (-4.4 to +4.6) | -3.4 (-6.7 to +1.9) |
| Bot scores above its own opponent | +2.1 (+0.9 to +3.3) | +2.8 (+1.4 to +4.3) | +1.3 (+0.5 to +2.1) |
| Ok sides rated 2400-2599 flagged | -0.1 (-0.3 to +0.2) | -0.1 (-0.4 to +0.2) | -0.2 (-0.4 to +0.0) |
| Ok sides rated 2600+ flagged | +0.4 (-0.3 to +1.2) | +0.0 (-1.2 to +1.3) | +0.0 (-0.6 to +0.6) |
| Held-out engine games caught at 0.33% | -2.9 (-5.3 to +0.9) | -4.3 (-8.3 to -0.3) | -3.0 (-6.3 to +0.1) |
| Held-out engine games caught at 1.00% | -2.5 (-3.7 to -1.3) | -4.5 (-5.6 to -2.7) | -2.5 (-3.6 to -1.2) |

- **"All chosen"** combines whatever beat the original in each fold's own trials.
- **The control** has no new examples, only double weight for the original bot games. It catches at least as many bots as "bots", so the new bots add nothing visible. It also flags more ordinary favourites, as `side_game_model.md` found.

### What got worse with help
- Held-out engine games: -2.5 points at 1% (-3.7 to -1.3). At 0.33% it is -2.9, but the interval includes zero (-5.3 to +0.9).
- At the saved cutoffs: 78.59% of engine games caught, as before, with 0.50% of human games flagged instead of 0.47%.
- Bot sides caught: no clear change (-5.6 to +3.3).
- Not fixed: bots' opponents are still flagged at 12.6 times the target, 2400+ players at 2.0%, 2600+ at 3.5%, and 30% help is caught only 5.5% of the time.

### Where the gain comes from

| Difference from before | XGBoost alone | NNUE alone |
| --- | --- | --- |
| Bot sides caught | -8.0 (-11.9 to -1.7) | -2.2 (-6.5 to +2.4) |
| Simulated help on 100% caught | +3.5 (-0.2 to +8.9) | +19.2 (+15.6 to +23.6) |
| Simulated help on 60% caught | +0.5 (-1.7 to +3.6) | +8.0 (+6.0 to +10.9) |
| Held-out kind: help in critical positions | +0.2 (-0.9 to +2.4) | +3.1 (+2.1 to +5.1) |
| Held-out engine games caught at 0.33% | -0.7 (-4.4 to +2.1) | -3.3 (-5.0 to -0.6) |
| Held-out engine games caught at 1.00% | -1.4 (-2.6 to -0.2) | -3.0 (-4.3 to -1.6) |

- **The gain is mostly the NNUE's.** XGBoost alone does not clearly gain on any help test and catches clearly fewer bots.
- With the original XGBoost and the retrained NNUE, full help is caught 49.4% and critical help 6.1%. Both retrained is better at that (55.3%, 7.5%), so both were kept.
- This mix was tried after seeing the results. It is a check, not a choice.

## 7. Decision and its limits
- **Kept: `help` alone.** "All chosen" was the planned default, but it loses more engine games (-4.5 at 1%) and is no better at help. This was decided on the reported sides, so the numbers are slightly optimistic. The weights were not.
- **The user confirmed the trade-off** (fewer held-out engine games for better help detection) on 2026-12-22.
- **How independent are the tests?** The critical test has new timing but the same helper as one training kind. The existing test has a different helper and timing. Neither changes the later positions, as real help would. Stockfish also computes the features, so help from a different engine may be harder to see.

- **Against the blend** (`side-blend.md`, another session): its rating-free scorer alone caught 55.4% of full help, about what the consensus reaches now. Whether averaging still adds anything has to be measured again with these models.

## 8. If more data is wanted (nothing here was started, looked up or downloaded)

| | Source | Label | Cost here | Worth it? |
| --- | --- | --- | --- | --- |
| A | Games you or volunteers play, with every helped move written down | Certain, per move | 100-200 games: minutes of engine time, under 1 MB. People's time is the cost | **Yes, first.** The only real test of partial help |
| B | More distinct bots through Lichess's API, with the existing `fetch_bot_games.py` | BOT title, by side | 5,000 games: about 20 minutes with 5 workers, about 30 MB | Maybe. The curve rises slowly, and 19 more bots did not help |
| C | More people or TCEC games | Person / engine | Already on disk | No, both curves are flat |

- A must be played where engine help is allowed: against each other offline or in agreed casual games, never in rated games on a site.
- B: from memory, Lichess publishes its game database under CC0. The terms for the API should be checked before use. How many unseen bots exist is not known.

## Reproduce (from ml-model/)

    ../.venv/bin/python analyse_side_extras.py pgn && ../.venv/bin/python analyse_side_extras.py plan
    ../.venv/bin/python analyse_side_extras.py help
    ../.venv/bin/python side_example_trials.py curves && ../.venv/bin/python side_example_trials.py select
    ../.venv/bin/python side_example_trials.py score xgboost && ../.venv/bin/python side_example_trials.py score nnue
    ../.venv/bin/python side_example_trials.py keep xgboost --variants help
    ../.venv/bin/python side_example_trials.py keep nnue --variants help
    ../.venv/bin/python compare_side_examples.py && ../.venv/bin/python evaluate_side_games.py

`train_side_xgboost.py` and `train_side_nnue.py` now train the kept version themselves
(`side_example_trials.train_kept`), so they no longer bring the original one back.
The two `keep` lines are only needed to switch to another variant; `keep ... --variants base`
restores the original.
