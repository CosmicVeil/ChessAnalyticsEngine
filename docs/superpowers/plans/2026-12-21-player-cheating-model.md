# Player-Level Cheating Model Plan

**Goal:** given a player's games, output how strongly their history suggests engine help, trained and tested locally on real accounts.

**Out of scope:** website, Kafka, Go, deployment.

**Shape:** games -> per-side evidence (loop 2) -> player history model (loop 3), fed by a real, labelled dataset (loop 1).

## Where we start

| Measure (2026-12-21) | Now |
| --- | --- |
| Marked players with 5+ usable games | 107 |
| Usable games per marked player (median) | 11 |
| One-sided, fully assisted games flagged by the game models (simulated) | under 1% |
| Marked players caught while flagging 1% of unmarked | 7 of 107 |
| AUC, marked against unmarked | 0.59 |

## Rules for every loop

One iteration:

1. **Measure** on the development players and write the number down.
2. **Diagnose** the largest group of errors by reading actual games.
3. **Change one thing**, with a hypothesis written first.
4. **Re-measure** with the same folds. Keep the change only if the paired bootstrap 95% interval of the gain excludes zero; otherwise revert it.
5. **Log** hypothesis, result, and decision in `ml-model/experiments/player_model.md`, including failures.

Stop when the goal is met, when five iterations in a row are rejected, or when a decision needs the user. Stopping short with an honest number is a valid result. Never lower a goal, change a metric, or drop hard players to reach it.

Guardrails:

- **Locked test.** Before feature work, 20% of players go into a locked test set, chosen by a hash of the username. It is opened once, at the end of loop 3. The players already explored stay out of it.
- **No shared games.** A game between a locked and a development player is not used for training.
- **No shortcuts.** Usernames, account status, game counts, and collection date are never features. Marked and unmarked players are matched on rating, speed, period, and number of games.
- **Privacy.** Player labels stay out of git. The user's own account is never looked up or fetched. Output says "evidence", never "cheater".
- **Ask first** before a new outside data source or a download over 5 GB.

---

## Step 1: Build a real dataset

**Hyperambitious goal:** 1,000 marked and 2,000 matched unmarked players, 50 games each (about 150,000 games), all with Stockfish features and move times.

Setup:

- [ ] Look up the remaining usernames in `data/sample.pgn`. It holds 21,490 players. At the 3.5% rate seen so far, that gives roughly 750 marked players; opponents in fetched games supply more.
- [ ] Assign the locked test set.
- [ ] Add a resumable downloader for player histories from the Lichess API, with clock times. The current PGN has almost none, and thinking time is evidence we have never used.
- [ ] Collect human-against-strong-bot games. One side is truly an engine and we know which, so these are real one-sided labels.

Loop: find the thinnest group (rating, speed, or marked players), fetch it, run Stockfish, validate, repeat.

Done when:

- [ ] The size goal is met, or no new marked players are turning up.
- [ ] A model given only rating, speed, period, and game count scores AUC 0.45-0.55. If it does better, matching has failed.
- [ ] 100 random games recomputed from their PGN match the stored non-engine features.

Compute: Stockfish handles about 30,000 games per hour here (from the README), so 150,000 games is about 5 hours. It resumes if interrupted.

## Step 2: Score one side of one game

**Hyperambitious goal:** catch 90% of truly one-sided engine games at 1% of human sides flagged (now under 1% in simulation), and 50% when only 30% of moves are assisted.

Setup:

- [ ] Fit an **expected play** model on unmarked players: the centipawn loss, best-move match, and thinking time that are normal for this rating, speed, and position.
- [ ] Score each move by how far it beats that expectation, then combine moves into one score per side.
- [ ] Train and test on bot games split by bot, so it cannot memorise one engine. Keep the simulator as a second, separate test.

Loop candidates, in order:

1. Position difficulty: the gap between Stockfish's best and second-best moves. Finding an only move is stronger evidence than recapturing a piece.
2. Time against difficulty: humans slow down on hard moves; assisted players often do not.
3. Runs of accurate moves, and jumps in accuracy when losing.
4. Deeper Stockfish on the most informative positions only.
5. A sequence model over moves, only if the simpler versions stall.

Done when:

- [ ] Both goals are met on bots unseen in training, or five iterations in a row are rejected.
- [ ] Unmarked players are flagged at a similar rate in every rating band, titled players included.
- [ ] It beats the current consensus score on the same sides.

## Step 3: Judge a player's history

**Hyperambitious goal:** catch 80% of marked players while flagging 1% of unmarked ones (now about 7%). Stretch: 50% while flagging 0.1%.

Setup:

- [ ] Rebuild `player_features` on the loop 2 scores. Keep logistic regression as the baseline to beat.
- [ ] Turn `evaluate_player_model.py` into the real-label evaluation, with folds grouped by player.
- [ ] Add a "not enough evidence" answer for short histories.

Loop candidates, in order:

1. Score distribution: best games, spread, and share of extreme games.
2. Change over time: a sudden, lasting jump in strength.
3. Context: more accurate in long games, or against stronger opponents.
4. **Multiple-instance learning:** the label belongs to the player, not each game, so let the model learn which games matter.
5. **Label noise:** read the highest-scored unmarked and lowest-scored marked players. Not every mark is for engine use, which may cap the reachable score below 80%.

Done when the goal is met or five iterations in a row are rejected. Then, once:

- [ ] Freeze the model and cutoff, and open the locked test set.
- [ ] Report the caught and flagged rates with 95% intervals, by rating and number of games.
- [ ] Report calibration: of players scored around 70%, how many were marked, and how that changes at realistic cheating rates.
- [ ] Save the model and a report listing the exact games behind each score.

The stretch goal needs about 3,000 unmarked test players with none flagged to support a 0.1% claim. The planned locked set has about 400, so claiming it means collecting more.
