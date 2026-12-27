# Per-side blend experiments

Goal: one score for White and one for Black, from one game and without any
rating, by combining the per-side XGBoost and NNUE with the evidence of
`side_scorer.py`. The tests are those of `side_game_model.md`: each method flags
1% of the same 3,993 ok sides unless stated. Brackets are 95% bootstrap
intervals over whole people or bots. Locked and marked players were not used.

**Result in short:** the learned blend does not beat its best part. The plain
average of the three scores is the best all-round live-ready option, but no
method wins every test. New games confirm this (section 6), but not the cutoff, which was reset in section 7.

## 1. What `side_scorer.py` needs

| Input | Used for | In the live pipeline? |
| --- | --- | --- |
| Rating | How well this person should play | Not always known |
| Time control | The same | Not among the per-side models' columns |
| Gap between best and second-best move | How much the move matters; which positions to search | No |
| Second search's best move | Finer move classes | No |
| 50,000-node search of up to 20 positions | Second stage, for the top 15% of sides | No |
| Position, centipawn loss, best-move match | Everything | Yes |

- **Full, no rating:** only the rating is gone. It **cannot go live** as things are.
- **Live:** uses only the last row, so there is one stage. It **could go live**.
- A missing input is a constant in training and scoring, so no tree can split on it.
- The rating also chose what to search, so 44,561 more positions were searched. 63 of about 9,700 sides that passed had no search and kept their first-stage score.

### What losing each input costs

| | With rating (`side_scorer.py`) | Full, no rating | Live |
| --- | --- | --- | --- |
| Bot sides caught | 25.4% (18.6-31.8) | 36.9% (28.9-47.5) | 33.1% (24.2-41.4) |
| Simulated help, 100% | 62.1% (56.8-65.5) | 61.1% (57.8-67.1) | 55.4% (48.2-58.8) |
| Simulated help, 60% | 23.1% (18.8-26.1) | 20.2% (17.8-25.6) | 19.3% (14.6-21.9) |
| Simulated help, 30% | 6.0% (4.2-7.5) | 5.0% (4.2-7.4) | 4.8% (3.2-6.3) |
| Bot above its own opponent | 71.4% (66.2-77.0) | 82.2% (77.2-87.3) | 82.0% (77.3-86.9) |
| Ok sides rated 2400-2599 flagged | 1.1% (0.8-1.3) | 2.3% (1.8-2.7) | 2.4% (1.9-2.8) |
| Ok sides rated 2600+ flagged (486 sides, 20 people) | 2.1% (1.2-3.2) | 6.6% (4.3-9.0) | 3.9% (2.1-5.6) |

- **Losing ratings costs fairness to strong players, not detection.** False flags double at 2400-2599 (+0.9 to +1.6 points) and triple at 2600+ (+2.7 to +6.3).
- Bots are caught *more* (+8.0 to +17.8 points): a high rating bought them the benefit of the doubt. No clear change on simulated help.
- Losing the deep search, gap and time control costs 2.6 to 11.9 points of 100% help, and 0 to 10 points of bot sides.
- The saved `side_scorer.py` scores also differ slightly in training games (section 2), so the first column is not a pure rating test.

## 2. Keeping the test honest

- **The fold hash is the same, the exclusions are not.** In `side_scorer.py`'s saved scores, two people (7 sides) were scored by a model that had seen them, and 923 history sides that repeat dataset games were in training. The scorers were refitted on the per-side models' folds and exclusions instead of mixing the two.
- **Nested stacking.** Ordinary out-of-fold scores are not clean enough to *fit* a second model on: the model that scored fold B was trained on fold A. `side_nested.py` trains ten extra models per engine, each without two folds.
- **The one setting,** how much bot games count (10, 25 or 50%), was chosen inside the training folds. It varied from fold to fold, so it is not well determined.
- **One small exception, full version only:** which positions to search was decided once, by single-fold models. It affects which evidence is available, not the labels.
- **Dataset people can recur** in several dataset games, as in `side_game_model.md`. This touches blend training and the held-out table, not the bot, ok or simulated tests.

## 3. Blends that could go live

Single methods: XGBoost, NNUE and the live scorer. "Consensus" is today's per-side rule.

| | XGBoost | NNUE | Live scorer | Consensus | Learned blend | **Average** | Minimum |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Bot sides caught | 33.2% | 34.4% | 33.1% | 35.3% | 35.6% (25.8-46.5) | **36.7% (27.8-47.4)** | 34.1% |
| The same with a 400+ edge, against such ok sides | 23.5% | 25.0% | 26.3% | 25.5% | 25.3% (20.5-31.8) | **29.2% (22.7-36.6)** | 30.7% |
| Ok sides with a 400+ edge flagged | 2.2% | 2.2% | 1.9% | 2.1% | 2.2% (1.4-3.7) | **2.1% (1.3-3.3)** | 1.9% |
| Bots' opponents flagged | 12.3% | 13.4% | 11.4% | 13.3% | 13.1% (9.5-16.8) | **12.8% (9.6-16.2)** | 12.0% |
| Bot above its own opponent | 82.4% | 79.5% | 82.0% | 79.6% | 81.4% (76.4-86.2) | **82.4% (77.8-87.1)** | 82.7% |
| Simulated help, 100% | 43.3% | 36.3% | 55.4% | 36.5% | 41.1% (34.6-47.9) | **46.8% (41.4-53.4)** | 42.1% |
| Simulated help, 60% | 14.2% | 12.1% | 19.3% | 11.9% | 12.9% (9.6-16.9) | **14.6% (11.5-19.1)** | 13.1% |
| Simulated help, 30% | 4.3% | 3.5% | 4.8% | 3.4% | 3.7% (2.5-5.5) | **4.2% (3.0-5.6)** | 3.8% |
| Ok sides rated 2400-2599 flagged | 2.2% | 2.0% | 2.4% | 2.0% | 2.2% (1.7-2.6) | **2.2% (1.7-2.6)** | 2.1% |
| Ok sides rated 2600+ flagged | 3.1% | 3.5% | 3.9% | 3.1% | 3.5% (1.6-6.3) | **3.7% (1.9-6.4)** | 3.7% |
| Held-out engine games at 0.33% of human games | 70.3% | 75.5% | 59.9% | 75.2% | 77.0% (63.9-83.0) | **76.6% (67.3-81.9)** | 70.5% |
| The same at 1% | 85.0% | 87.3% | 71.1% | 87.1% | 87.1% (83.8-89.8) | **86.2% (82.8-88.9)** | 80.9% |

- Rating is used only to group results. The game consensus still catches 91.0% of held-out engine games and 47.4% of bots, but flags 47.4% of the bots' opponents too.
- Held-out intervals are wider than in `side_game_model.md`: here whole players and engines are drawn, not single games. Point estimates can differ by 0.2 points, from another way of placing the cutoff.

### Paired differences, in points

| | Learned blend minus best single | Average minus best single | Average minus consensus |
| --- | --- | --- | --- |
| Bot sides caught | NNUE: +1.2 (-3.4 to +5.5) | NNUE: +2.2 (-2.1 to +7.0) | +1.4 (-2.5 to +5.9) |
| Bots with a 400+ edge | scorer: -1.0 (-6.3 to +4.0) | scorer: +2.9 (-2.7 to +7.0) | +3.7 (-0.4 to +7.7) |
| Bots' opponents flagged | scorer: **+1.6 (+0.1 to +3.3), worse** | scorer: **+1.4 (+0.4 to +2.6), worse** | -0.5 (-1.8 to +0.6) |
| Bot above its own opponent | XGBoost: -1.0 (-2.6 to +0.4) | XGBoost: 0.0 (-1.9 to +2.3) | **+2.8 (+1.5 to +4.4)** |
| Simulated help, 100% | scorer: **-14.3 (-19.4 to -8.5), worse** | scorer: **-8.6 (-12.6 to -3.2), worse** | **+10.2 (+7.2 to +14.4)** |
| Simulated help, 60% | scorer: **-6.5 (-9.4 to -2.7), worse** | scorer: **-4.7 (-7.3 to -0.9), worse** | **+2.7 (+0.9 to +5.5)** |
| Simulated help, 30% | scorer: -1.1 (-2.4 to +0.4) | scorer: -0.6 (-1.8 to +0.6) | +0.8 (-0.2 to +1.5) |
| Held out at 0.33% | NNUE: +1.5 (-5.5 to +6.2) | NNUE: +1.2 (-3.6 to +6.5) | +1.4 (-3.7 to +6.3) |
| Held out at 1% | NNUE: -0.3 (-1.7 to +2.0) | NNUE: -1.1 (-2.9 to +1.7) | -0.9 (-2.7 to +1.7) |

"Best single" is the best of three on that row, picked after the fact, so it is a hard opponent.

### What this says
- **The learned blend does not help.** No test shows a gain over the best single method, and three show a loss. It nearly ignores the scorer (weights 2.1, 3.3, -0.1), and matches a blend of XGBoost and NNUE alone.
- **The average helps against today's per-side consensus:** better on three tests and not measurably worse on any. Against the best single method it is a compromise, not a win.
- **The live scorer alone** is best at one-sided help and weakest at the original task: 15 to 17 points fewer held-out engine games than the average.
- **The simulation suits the scorer.** It swaps single moves for bot moves at random, which is close to how the scorer models play. Its lead on real help may be smaller.
- The average was fixed as a comparison before measuring, but *preferring* it comes from these same results. New games would be needed to confirm it.

### Why does the blend ignore the scorer?
- **First guess:** the engine class is mostly TCEC games, where XGBoost and NNUE are strongest. Tested afterwards by fitting without dataset games.
- **Result:** the scorer's weight stays small (0.2 against 2.8 and 1.5), and simulated help changes by -1.7 to +4.8 points. **The guess does not explain it.**
- **What remains:** on bots the three are about equally good, so the labels never show what the scorer adds. That is only visible on simulated help, which was kept as a test. Entry 26 of `player_model.md` found the same.
- Training on a different kind of simulated help was not tried.

## 4. With the deep search (cannot go live)

| | Full scorer | Learned blend | Average |
| --- | --- | --- | --- |
| Bot sides caught | 36.9% (28.9-47.5) | 41.2% (31.0-50.2) | 41.4% (32.7-53.0) |
| Bots with a 400+ edge, against such ok sides | 32.2% (24.7-41.5) | 30.1% (23.4-37.9) | 35.1% (27.3-43.9) |
| Ok sides with a 400+ edge flagged | 1.9% (1.2-3.4) | 2.4% (1.4-3.4) | 1.9% (1.3-3.0) |
| Bots' opponents flagged | 12.6% (9.3-16.3) | 13.8% (10.1-17.3) | 13.6% (10.2-17.5) |
| Bot above its own opponent | 82.2% (77.2-87.3) | 81.6% (76.9-86.1) | 81.8% (77.2-86.5) |
| Simulated help, 100 / 60 / 30% | 61.1 / 20.2 / 5.0% | 51.3 / 16.8 / 4.8% | 54.2 / 16.9 / 4.4% |
| Ok sides rated 2400-2599 / 2600+ flagged | 2.3 / 6.6% | 2.2 / 3.9% | 2.1 / 5.1% |

- The average catches more bots than the full scorer (+0.2 to +9.5 points) but less 100% help (-11.7 to -2.8).
- Against the live average, the full average gains 0.7 to 9.9 points on bots and 3.5 to 11.2 on 100% help. It flags slightly more opponents (+0.2 to +1.8) and 2600+ players (+0.6 to +2.1).
- **Not tested on the held-out engine games:** the dataset has no gap and no deep search.

## 5. Still unsolved
- **Bots' opponents are flagged at 11-14 times the 1% target** by every method. Some may really use an engine.
- **Strong players:** every rating-free method flags 2.0-2.4% at 2400-2599 and 3.1-6.6% at 2600+.
- **30% help is almost invisible in one game:** 3-5% caught.

## 6. Confirmation on new games

`check_side_blend.py`. The rules were fixed before any score was seen; they are at the top of that file.

- **New games, from local files only:** 3,749 sides of 2,645 people and 1,272 sides of 668 engines. None of these people, engines or games was in training or an earlier test. People's opponents may be known. Median rating 2401, nobody under 2200.
- **Nothing was refitted.** "Before" is the average tested above. "After" uses the XGBoost and NNUE retrained on simulated help (`side-more-examples` session), which were kept.
- **Pass rule:** the average catches more 100% help than the side consensus, and is clearly worse on none of the main tests. **It passes with both versions.**

| Cutoffs flag 1% of the new people | Consensus, before | Average, before | Consensus, after | **Average, after** | Live scorer alone |
| --- | --- | --- | --- | --- | --- |
| Help on 100% of moves | 50.0% (39.1-56.1) | 68.9% (61.7-76.3) | 71.4% (64.1-76.3) | **78.0% (73.1-83.4)** | 81.0% (76.8-84.0) |
| Help on 60% | 17.8% (12.4-21.7) | 24.9% (19.1-30.6) | 27.6% (22.1-30.6) | **30.3% (25.3-34.9)** | 35.7% (30.3-39.1) |
| Help on 30% | 5.7% (3.1-7.6) | 6.5% (4.0-8.9) | 6.6% (4.6-8.6) | **7.4% (5.3-9.3)** | 8.5% (6.3-10.8) |
| Engine sides | 86.6% (81.6-89.6) | 85.1% (80.4-88.3) | 82.8% (78.8-85.6) | **82.7% (78.7-85.8)** | 73.6% (69.3-76.7) |
| New bots (271 sides, 169 of one bot) | 66.1% (18.0-86.5) | 70.1% (22.0-89.4) | 65.7% (17.5-85.4) | **70.5% (21.1-88.9)** | 68.6% (22.7-84.6) |
| People rated 2400+ flagged | 1.5% (0.8-2.2) | 1.5% (0.9-2.2) | 1.6% (0.9-2.4) | **1.7% (1.0-2.4)** | 1.7% (1.0-2.4) |

| Average minus, in points | Consensus, before | Consensus, after | Live scorer, after |
| --- | --- | --- | --- |
| Help on 100% | +19.0 (+13.7 to +25.9) | +6.7 (+3.0 to +11.5) | -2.9 (-7.2 to +1.9) |
| Help on 60% | +7.2 (+2.6 to +11.2) | +2.7 (-0.8 to +6.3) | -5.4 (-9.6 to -0.8) |
| Help on 30% | +0.9 (-0.9 to +2.6) | +0.8 (-0.7 to +2.0) | -1.1 (-3.1 to +0.6) |
| Engine sides | -1.6 (-4.5 to +1.2) | -0.1 (-2.3 to +2.2) | +9.1 (+6.2 to +12.6) |

### What did not hold: the cutoff
- **The saved cutoffs flag 2.6% of the new people (2.0-3.1), not 1%.** Every method has this problem (2.1-2.9%).
- **Rating explains about half.** From old players of the same ratings 1.8% was expected. The rest is unexplained: these accounts were never looked up, so some may have used help, or this group may simply differ.
- At those cutoffs 5-6% of the 2500-2599 band is flagged, against 2.6-2.8% before.

### Limits
- Caught shares cannot be compared with section 3: here Stockfish chooses the helped moves, and Stockfish also judges them, which is easier than a bot's moves. The retrained models have also trained on this kind of helper, though not on this timing.
- Help is still simulated. No real, labelled partial help was available.
- The bot row says almost nothing: one bot has 169 of its 271 sides. Only 35 sides of bots' opponents were new, too few to report.
- The learned blend was not refitted for the retrained models.

## 7. A stricter cutoff for the average, with the retrained models

`calibrate_side_blend.py`. Written before the second batch was scored.

- **Rule:** the cutoff that flags 1% of the strong new people in section 6 (first batch, median rating 2401). It moves from 0.953 to **1.128**.
- **Why strict:** without ratings one cutoff cannot be fair to everybody, and the real users' ratings are not known. This protects the people who are most often flagged wrongly.
- **Test:** a second batch of 3,728 sides by 2,764 other new people, used for nothing else.

| Flagged (goal: 1%) | Old cutoff | New cutoff |
| --- | --- | --- |
| **Second batch, all** | 2.33% (1.8-2.9) | **0.91% (0.6-1.2)** |
| The same, weighted to the first batch's ratings | 3.1% | 1.3% |
| Rated 2200-2399 | 1.69% (1.2-2.2) | 0.63% (0.4-0.9) |
| Rated 2400-2599 | 3.87% (2.6-5.4) | 1.42% (0.6-2.3) |
| Rated 2600+ (103 sides) | 8.74% (3.0-16.8) | 4.85% (1.0-10.3) |
| Old ok players, all | 1.00% (0.9-1.1) | 0.27% (0.2-0.3) |

| Caught | Old cutoff | New cutoff |
| --- | --- | --- |
| Stockfish's help on 100 / 60 / 30% of moves, second batch | 91.0 / 44.1 / 13.0% | 79.0 / 28.9 / 7.1% |
| Bots' help on 100 / 60 / 30% of moves, old test | 54.7 / 17.7 / 4.6% | 40.3 / 10.2 / 2.2% |
| New engine sides | 89.0% (87.2-90.7) | 82.7% (80.5-85.0) |
| Bot sides, old test | 31.9% (26.0-38.8) | **16.7% (12.9-20.9)** |
| Bots' opponents flagged, old test | 12.0% (9.1-15.1) | 9.0% (6.7-11.7) |

- **The cutoff holds on other people.** The second batch is weaker (median 2305), which flatters it: at the first batch's ratings it is about 1.3%.
- **The price is real:** about half as many bot sides are caught.
- **2600+ players are still flagged too often.** Only 103 sides, so the size is uncertain.
- Below 2000, none of 7,921 old sides are flagged: the cutoff is stricter than needed for weaker players.
- If the real users' ratings become known, set the cutoff on people like them.
- **File:** `models/after_more_examples/side_blend_live.json`, for the `average` rule only. Its learned weights are zero, because the learned blend was not refitted.

## Running it again
From `ml-model/`, after retraining XGBoost or NNUE:

    ../.venv/bin/python side_nested.py xgboost      # and/or nnue
    ../.venv/bin/python side_blend.py
    ../.venv/bin/python evaluate_side_blend.py

If `side_examples.py` changed, first run `side_scorer_no_rating.py live`, `choose`,
`search` and `full`, and `side_nested.py` for all four engines. Nested scores
are stored under a hash of the engine's score file, so old ones are never reused.
