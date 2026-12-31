# Chess Analytics Engine

Chess Analytics Engine turns complete chess games into one feature vector per game, scores it with isolated model workers, and joins their outputs into a live result. A PyTorch baseline always runs next to the engine you choose: XGBoost, NNUE (which also reads the ordered moves), or a consensus of the two. The Flask application is a separate adapter: it accepts PGN batches, publishes their games into the existing Kafka pipeline, and streams durable game-by-game updates back to the browser.

The browser calls these outputs **model scores**. They are bounded to zero through one, but they are not calibrated probabilities and they do not prove cheating.

## Current results

Both kinds of model rarely flag clean players and miss much real cheating. No single "accuracy" figure says this, so the tables give what is caught next to what is wrongly flagged.

| | Caught | Wrongly flagged | What it was measured on |
| --- | --- | --- | --- |
| Per-game consensus (XGBoost and NNUE) | 90.99% of engine games | 0.33% of human games | Engine-against-engine games, so a best case |
| Player check, stronger new players (average rating 2082) | 27.8% of marked players | 1.7% of ordinary players | Final test, latest 50 games |
| Player check, lower-rated new players (average about 1650) | 6.8% of marked players | 0.9% of ordinary players | Final test, latest 50 games |

"Marked" means Lichess flagged the account, not that every game had help. No score here proves that anyone cheated.

## System shape

```text
PGN upload or paste
        |
        v
Flask ----> PostgreSQL <---- browser SSE
  |             ^
  | queued job  | joined result + ordered event
  v             |
web ingestion   | web result worker
  |             |
  v             |
chess-moves -> Go feature extraction -> chess-features
    -> game-level aggregation -> chess-game-features
    -> PyTorch worker + XGBoost worker and/or NNUE worker (chosen per job)
    -> chess-model-predictions -> prediction reporter
    -> chess-predictions
```

Flask, the PGN ingestion worker, and the result worker run as three independent processes. Flask never imports PyTorch or XGBoost and does not start the core pipeline.

## What the web application provides

- Accounts with private, owner-only analyses, a preferred engine, and a history of past jobs.
- A public overview (`/`) and benchmark page (`/evaluation`), and a signed-in workspace (`/analyze`) for choosing an engine and submitting games.
- PGN file upload, pasted PGN, a Lichess Study URL, or a Lichess player (profile URL or username). A player import fetches that player's finished standard games (no variants), newest first, from a chosen window (last 24 hours to last year, or all time), capped at 1–500 games (default 100).
- Streaming PGN parsing with bounded private disk spooling instead of loading a large upload into memory.
- Per-game state with separate scores for the PyTorch baseline and the chosen engine, rendered in original PGN order as results arrive.
- Status, agreement, and minimum-score filters, with more games loading as you scroll (cursor pagination, 50 games at a time).
- Resumable Server-Sent Events backed by PostgreSQL event rows. Job status includes an additive `event_cursor`; the browser loads the initial game snapshot, then opens the stream with `?after=<event_cursor>` so restoring a large active job skips replayed history without missing later events. Reconnecting with `Last-Event-ID` remains supported.
- Light and dark themes, reduced-motion support, keyboard focus states, and responsive layouts.

Every analysis belongs to the account that created it. Its page and API routes answer `404` to any other signed-in account. Passwords are stored as hashes, and forms that change data carry a CSRF token. There is no email verification or password reset yet.

## Why PostgreSQL instead of SQLite

SQLite would work for a single-process prototype. This application has concurrent Flask requests, ingestion workers, result consumers, and potentially several web instances. PostgreSQL is used because the job protocol depends on:

- row-level locks and `FOR UPDATE SKIP LOCKED` so multiple workers can claim different jobs safely;
- concurrent writes from Kafka result workers and browser submissions;
- transactional counter updates and durable SSE events committed together;
- JSONB result payloads, constraints, and server-side migrations;
- one shared database reachable by independently scaled processes.

SQLite serializes writers around a database file and is awkward to share across hosts. PostgreSQL avoids making the persistence layer a later architectural rewrite.

## Feature preparation and model transformations

### Game-level aggregation and splitting

Training data begins as move rows. `prepare_game_training_data` groups them by `GameID` and builds one row per complete game using `mean`, `standard deviation`, `minimum`, `maximum`, and `last` for every numeric move feature, plus `move_count`.

The grouped rows are then split by game. No move from a held-out game can appear in training. The split and the numerical transformation solve different problems:

- the grouped split prevents train/test leakage between games;
- the transformation puts live values in the same numerical space the model saw during training.

You already had transformations in the training scripts. The live workers did not have a reliable copy of the XGBoost training statistics, and the PyTorch worker did not apply the same per-game normalization before inference. That training/inference mismatch is why the live path needed an explicit preprocessing contract.

### XGBoost min-max transformation

After the game split is chosen, only raw training rows are used to calculate each feature's minimum and observed range:

```text
range = training_max - training_min
transformed_value = (value - training_min) / safe_range
```

A zero range is replaced with `1.0`, preventing division by zero. Held-out rows never influence these statistics. Values seen later are not clipped, so a live value outside the training range may legitimately transform below zero or above one.

Training writes `ml-model/models/xgboost_preprocessing.json` with the ordered feature names, schema fingerprint, minimums, and safe ranges. Live XGBoost inference validates that sidecar and reuses it exactly. It never fits min/max values from an uploaded batch; otherwise the same game could receive a different score depending on the other games in that upload.

The small min/max training bug was fixed by persisting the actual observed range (`max - min`) and deriving it from training rows only. Retrain XGBoost once before running live inference so the model and sidecar are produced together.

### PyTorch L2 normalization and sigmoid

PyTorch training normalizes each complete game independently:

```text
normalized_game = game_features / L2_norm(game_features)
```

There are no dataset-wide values to persist for L2 normalization. The live worker aligns the feature schema and repeats the same operation for each game. The checkpoint records `preprocessing: l2`, its input size, and the schema fingerprint so an incompatible artifact fails clearly.

The network trains with `BCEWithLogitsLoss`, so its final value is a logit. Live inference applies `sigmoid` once to produce the displayed zero-to-one score. XGBoost uses the positive-class value from `predict_proba`.

### Stockfish engine features

Each move carries five engine features: `centipawn_loss` (how much the move worsened the mover's evaluation), `evaluation` (the position after the move, in centipawns from White's side), `win_chance` (White's expected score on Lichess's curve), `mate` (moves to a forced mate from White's side, 0 when none), and `best_move_match` (1 when the played move is Stockfish's best move from its search of the position before the move). That search already runs to score the position, so the match flag costs no extra engine time. They come from a local Stockfish searching 5,000 nodes per position. Scores are clamped to +/-1000, a forced mate counts as the clamp value, and checkmate or stalemate positions are scored directly because they have no search score. `ml-model/engine_features.py` and `go-backend/engine.go` implement the same rules, so training and live features match.

- **Training data:** `ml-model/add_engine_features.py` analyses every game in `data/sample.pgn` and `data/AI_sample.pgn`, matched to the dataset by game ID and move count. It caches one line per game, so an interrupted run resumes, then fills the five columns. Cached games that predate a column are analysed again. The untouched dataset is kept as `chess_dataset_without_engine.csv`. On 11 workers it takes about 2 hours per 60,000 games.
- **More games:** `ml-model/add_games.py` appends games from the same PGNs without running Kafka or Go. It computes the non-engine features in Python, and first recomputes every row already in the dataset, writing nothing if any value differs from what the Go extractor produced. It skips games the live pipeline could not score (Chess960 and custom start positions, games with no moves) and games with the same moves as another. The dataset holds 36,964 human and 30,000 AI games.
- **Live:** the Go feature extractor runs Stockfish from `STOCKFISH_PATH`, or from `PATH`, for the positions before and after each move. Without Stockfish it logs a warning and sends zeros, which models trained on engine features will misread. The Docker image installs Debian's `stockfish` package. That package can be an older Stockfish version than the one used for training, which shifts the features slightly; for an exact match, use the same Stockfish version in both places.

These features lift both models from about 88% to about 97% accuracy. Cheating games average about 15 centipawns lost per move, against about 40 for clean games.

`best_move_match` was added because centipawn loss alone cannot separate the hardest games: many moves lose almost nothing whether or not they are the engine's choice. On the 500 training games XGBoost got most wrong, the match rate alone still separated humans from engines with AUC 0.79. A 5,000-node search is not deterministic run to run (only 23% of re-analysed centipawn-loss values were identical), so these features carry measurement noise of their own.

### NNUE engine (switchable alternative to XGBoost)

`ml-model/nnue_model.py` is an NNUE-style classifier. It borrows the structure of a chess-engine NNUE (sparse inputs, a linear accumulator, a small clipped-ReLU head) and applies it to the move stream instead of board positions:

- **Sparse per-move features.** Each move switches on a few one-hot features: a quantile bucket for each move statistic, a *game phase x bucket* cross (the analogue of HalfKP's king x piece cross), and a *previous bucket x current bucket* transition with the same player's last move (lag 2).
- **Efficiently updatable accumulator.** The first layer is linear, so a game's accumulator is the running sum of its moves' active weight columns. `NNUEAccumulator.push_move` adds one move at a time, and the live worker scores games this way. Training uses the equivalent per-game feature histogram because it batches faster.
- **Head.** accumulator + dense game features -> ClippedReLU -> 32 -> 32 -> 1, averaged over an 8-seed ensemble trained with dropout 0.5 and weight decay 0.05. The heavier regularisation was chosen on out-of-fold scores: it raised recall at a 0.1% false positive rate from 49% to 62%, while a larger network fell to 33%.

Unlike XGBoost, which only sees each game's mean/std/min/max/last summaries, the NNUE reads every move. The collector therefore adds an ordered `moves` matrix (plus `move_columns`) to each `chess-game-features` message. The other workers ignore that field.

`train_nnue.py` uses the same grouped train/test split as `train_xgboost.py`. Inside the training games, 5-fold cross-fitting picks the epoch count and logs the out-of-fold accuracy/FPR curve. The model is then refit on every training game. Its cutoff is folded into the output logit, so the shared `score >= 0.5` rule applies it. The trainer writes 0.55; `calibrate_consensus.py` then replaces it with the consensus cutoff (see below).

The comparison below predates `best_move_match` and the current model settings. Measured against XGBoost (same features, same data, with Stockfish engine features), using the NNUE's fixed 0.55 cutoff:

| Evaluation | XGBoost accuracy / FPR | NNUE accuracy / FPR |
| --- | --- | --- |
| Shared held-out test split (8,090 games) | 97.17% / 2.48% | 97.58% / 1.70% |

Ten fresh random 70/30 grouped splits (seeds 201-210, never used for any modelling or cutoff decision; both engines retrained on each) give paired NNUE-minus-XGBoost differences:

| Metric | Mean difference (standard error) | NNUE better on |
| --- | --- | --- |
| Accuracy | 0.47 points higher (0.06) | 10 of 10 splits |
| False positive rate | 0.61 points lower (0.12) | 9 of 10 splits |

Both gaps are many standard errors wide, so the NNUE is reliably better on both metrics. It reads every move's engine evaluation, so it sees patterns such as a run of near-perfect moves from one player, which XGBoost's per-game mean/std/min/max/last summaries blur together.

Before the engine features existed, the same comparison on fresh splits (seeds 101-110) showed the NNUE with a lower FPR (0.80 points, SE 0.19) but statistically tied accuracy (0.13 points lower, SE 0.10). The engine features are what opened the accuracy gap.

For a standalone NNUE, the trainer's cutoff is `fixed_threshold` in `train_nnue.py`; set it to `None` to pick one from out-of-fold scores. `calibrate_consensus.py` overwrites it.

### Consensus engine (XGBoost AND NNUE)

`CHESS_ENGINE=consensus` runs both the XGBoost and NNUE workers and flags a game as AI only when **both** do. Its score is `min(xgboost, nnue)`, which crosses the shared 0.5 cutoff exactly when both scores do. The individual scores are kept in the result's `engine_scores` field.

**Calibrated for few false accusations.** `calibrate_consensus.py` picks the two cutoffs (XGBoost probability >= `tx` and NNUE probability >= `tn`) that catch the most AI games while flagging at most a target share of human games. It searches exactly over the out-of-fold scores both trainers save for every training game, so test games never influence it. Each cutoff is folded into its model (`decision_threshold` in `xgboost_preprocessing.json`, `decision_offset` in `nnue_model.pt`), so live workers keep the `score >= 0.5` rule. Neither cutoff goes below 0.5, so an engine running alone is never looser than before.

The default target is 0.3% even though the goal is under 0.5%. A cutoff chosen on one sample drifts on another. On five fresh splits, a 0.5% calibration landed at 0.37-0.59% on test games, while 0.3% landed at 0.24-0.39%, under 0.5% every time.

| Engine (held-out split, 20,090 games; calibrated at 0.3%) | Accuracy | Human games flagged AI (FPR) | AI games caught (TPR) |
| --- | --- | --- | --- |
| XGBoost alone | 97.41% | 154 / 11,063 (1.39%) | 8,660 / 9,027 (95.93%) |
| NNUE alone | 95.93% | 41 / 11,063 (0.37%) | 8,251 / 9,027 (91.40%) |
| **Consensus** | **95.77%** | **37 / 11,063 (0.33%)** | **8,214 / 9,027 (90.99%)** |

Calibration moved XGBoost's cutoff from 0.83 to 0.71 and leans harder on the NNUE (0.965). Consensus keeps its low FPR, but XGBoost running alone now flags more humans than it did before (see the next table).

#### Before and after: 27k to 67k games

Adding 20,000 human and 20,000 AI games multiplied the training games by 2.5 (18,801 to 46,874). The saved models from before and after, each calibrated at 0.3%, on the 14,391 held-out games (7,474 human, 6,917 AI) that neither trained on:

| Engine | FPR before | FPR after | AI games caught before | AI games caught after | Accuracy before | Accuracy after |
| --- | --- | --- | --- | --- | --- | --- |
| XGBoost alone | 0.87% | 1.34% | 91.33% | 95.95% | 95.38% | 97.36% |
| NNUE alone | 0.41% | 0.40% | 88.56% | 91.54% | 94.29% | 95.73% |
| **Consensus** | **0.39%** | **0.37%** | **87.18%** | **91.11%** | **93.63%** | **95.53%** |

Recall at a fixed FPR is compared out of fold on all 46,874 training games. The folds and settings are identical; "before" fits only on the original games in each fold:

| Recall | XGBoost | NNUE | Consensus |
| --- | --- | --- | --- |
| At 0.1% FPR, all games | 75.5% to 79.0% | 78.2% to 80.8% | 78.6% to 83.2% |
| At 0.3% FPR, all games | 84.2% to 88.0% | 86.9% to 91.1% | 87.7% to 91.1% |
| At 0.1% FPR, original games only | 71.6% to 74.7% | 61.7% to 75.6% | 76.7% to 76.6% |
| At 0.3% FPR, original games only | 82.6% to 85.1% | 85.8% to 85.9% | 87.4% to 88.1% |
| At 0.1% FPR, added games only | 79.1% to 83.4% | 83.2% to 87.9% | 83.2% to 88.6% |
| At 0.3% FPR, added games only | 85.2% to 89.5% | 88.5% to 92.1% | 89.1% to 92.4% |

The consensus gain is real overall (95% bootstrap intervals: +1.3 to +6.4 points at 0.1%, +2.5 to +4.5 at 0.3%; these cover which games were sampled, not retraining noise). But it comes almost entirely from the added games, which cover other TCEC seasons and engines. On the original games consensus barely moved. So the new data mostly taught the models kinds of games they had not seen, rather than sharpening the ones they had. The 0.1% rows for the original games rest on 11 human games, so treat them as rough.

#### Old pipeline against the recalibrated one

The rest of this section was measured on the original 27k games.

Five fresh 70/30 grouped splits (seeds 301-305) retrain the old pipeline (old data and settings) and the new one on identical games. Paired new-minus-old differences on the test games:

| Metric | Old | New | Difference (standard error) | New better on |
| --- | --- | --- | --- | --- |
| Consensus AUC | 0.9961 | 0.9969 | +0.0009 (0.0001) | 5 of 5 |
| Accuracy at the old cutoffs (0.5 / 0.55) | 97.11% | 97.61% | +0.50 points (0.11) | 5 of 5 |
| FPR at the old cutoffs | 1.35% | 1.10% | -0.25 points (0.04) | 5 of 5 |
| Recall, both calibrated at 0.5% FPR | 89.1% | 91.2% | +2.1 points (0.5) | 5 of 5 |
| Accuracy, both calibrated at 0.5% FPR | 95.6% | 96.4% | +0.8 points (0.15) | 5 of 5 |

### Per-side game models (experiment, not live)

The engines above give one score per game, so they cannot say *who* was engine-like. `train_side_xgboost.py` and `train_side_nnue.py` give each player their own score. They are local only: the live pipeline, database and website still use the per-game models.

- **Examples.** One per side. Real bot-against-human games put both labels in the *same* game, so the kind of game cannot separate them.
- **Inputs.** Each move counts as "what was played minus what people usually play in such a position" (`side_features.py`). Rating gap, game length, clocks and the final evaluation are not inputs.
- **Splits.** The held-out games stay held out, both sides of a game stay together, and a tested bot or person never trains the model that scores them (`side_examples.py`).

Each method at its own cutoff, flagging 1% of ordinary players' sides, with 95% intervals:

| | Per-game consensus | Per-side consensus |
| --- | --- | --- |
| Bots' human opponents flagged (lower is better) | 47.4% (43.0-53.5) | **13.3% (10.1-16.6)** |
| Simulated help for one player, 100% of moves | 3.0% (2.5-4.1) | **36.5% (30.8-41.1)** |
| The same, 60% / 30% of moves | 1.9% / 1.3% | **11.9% / 3.4%** |
| Ordinary players who outrate their opponent by 400+, flagged | 10.1% (9.0-11.2) | **2.1% (1.6-2.6)** |
| Bot sides caught | **47.4% (40.9-55.8)** | 35.3% (26.6-44.6) |
| Bot sides caught, compared with equally large favourites | 25.6% (20.2-33.1) | 25.5% (19.0-32.0) |
| Engine games caught, held-out split, 0.33% of human games flagged | **91.0% (87.8-92.7)** | 75.4% (70.8-78.3) |

The score now follows the player, but it is weaker at the old question "is this an engine game?". It also flags 13 times too many of the bots' opponents (some may use engines themselves) and 2-3% of ordinary players rated 2400+. `side_scorer.py` below stays: it is better at simulated help, but needs ratings and deeper searches. Experiments: `ml-model/experiments/side_game_model.md`.

```bash
cd ml-model
../.venv/bin/python train_side_xgboost.py
../.venv/bin/python train_side_nnue.py
../.venv/bin/python score_side_references.py consensus
../.venv/bin/python score_side_references.py scorer
../.venv/bin/python evaluate_side_games.py
```

### Player-level model (experiment)

A game score covers both players, so it cannot say who was engine-like. This model judges one player's history instead. It is local only, not part of the live pipeline, and its answer is evidence, never a verdict. The data are Lichess players who were or were not marked for breaking the rules, matched on rating, speed, period and number of games.

1. `ml-model/side_scorer.py` scores one side of one game: how surprising the moves are for this rating in these positions.
2. `ml-model/thinking_time.py` measures how even the thinking times are compared with what people need in those positions.
3. `ml-model/player_model.py` combines a player's games. Only players are labelled, not games, so it learns how much the strongest games count (multiple-instance learning). Under 10 scored games the answer is "not enough evidence".

On development players it has not seen, it catches 30.5% of marked players while flagging 1% of the others (95% interval 27.4-34.0%; AUC 0.70). Averaging the game scores catches 24.8% and win rate alone 15.7%. The goal was 80%. Most marked players show no trace in this evidence, and part of the score reflects underrated new accounts. If 1% of players cheated, only about a quarter of the flagged ones would be marked.

The locked test, opened once on 586 players never used before, agrees: 28.4% caught (22.1-35.2%) at 0.8% flagged (3 of 392), AUC 0.70. A stricter rule, fixed beforehand, also requires the score to stay above the cutoff without the player's best game: 25.8% caught, 1 of 392 flagged. The locked set is now used up, so a changed model needs new players for its final test.

From `ml-model/`: `evaluate_players.py develop` prints these numbers and `player_report.py PLAYER` lists the games behind a score. Every experiment, failures included, is in `ml-model/experiments/player_model.md`. The older `player_history.py` and `evaluate_player_model.py` hold the first experiment, on simulated cheaters.

### Player check (live)

Signed-in users enter a Lichess player, or a PGN and a name, on `/players` and get an answer about that player. It uses the per-side game models retrained on simulated help, and the evenness of the thinking times, over the latest 50 games (no bullet, no variants, at least 10 scored games).

| Answer | Marked players who get it | Ordinary players who get it |
| --- | --- | --- |
| Strong signs of engine help | 26.1% (23.1-29.2) | 0.2% (0.1-0.6), 4 of 1,653 |
| Some signs, but one game decides it | 3.5% | 0.7% |

The rates above are out of fold on the players used to build the check, so they are slightly optimistic. The check was then frozen and scored once on each of two sets of new players (30 December 2026):

| Final test | Stronger set (average rating 2082) | Lower-rated set (average about 1650) |
| --- | --- | --- |
| Players judged, marked / ordinary | 234 / 468 | 220 / 443 |
| Marked players over the line | 27.8% (22.1-34.0) | 6.8% (3.9-11.0) |
| Ordinary players over the line | 1.7% (0.7-3.3) | 0.9% (0.2-2.3) |
| "Strong signs", marked / ordinary | 25.2% / 0.9% | 5.5% / 0.5% |
| AUC (0.5 is guessing) | 0.667 (0.623-0.709) | 0.535 (0.484-0.581) |
| AUC of win rate alone | 0.634 | 0.537 |

By rating, the check is most useful from about 2000 up, weak from 1800 to 2000 and close to guessing for the lower-rated set. On neither set is its AUC clearly better than the win rate's. Both sets are now used up, so a changed check needs new players.

"No strong signs" clears nobody. "Strong signs" accuses nobody either: at these final-test rates, if 1% of players cheat, about 8 to 9 in 10 of those given that answer would not be cheaters. This estimate is rough, because it rests on only 4 and 2 ordinary players with that answer.

**Known engine help.** The check was also run, unchanged, on [ChessFraud](https://huggingface.co/datasets/artemlepin/chess-fraud) (CC BY 4.0): 505 five-minute games by 49 people, with each helped move labelled. `ml-model/evaluate_chess_fraud.py` reproduces this; it needs the dataset's `full.csv` in `ml-model/player_data/chess_fraud/`, Stockfish and the frozen player-check models.

- **One game, players up to 1800:** AUC 0.89 when at least half of a side's moves were helped, 0.53 when fewer were.
- **Whole players** (10 or more games): flagged 10 of 18 helped players up to 1800, 3 of 10 from 1800 to 2000 and 5 of 17 above 2000. None of the 25 was flagged on their clean games alone.
- **Caution:** 30-game histories put together from different people's clean games went over the line 25-30% of the time below 2000. The groups are small, so the false-flag rate for this kind of play is not well known.

Play far below the tested range gets no score. The rates only hold for Stockfish 19, which the Docker image pins by checksum; use the same version for a local worker. Details: `ml-model/experiments/player_verdict.md`.

```mermaid
flowchart LR
    A[Profile or PGN] --> B[Flask: spool + player_checks row]
    B --> C[player_worker claims the row]
    C --> D[Stockfish, 5,000 nodes per position]
    D --> E[Per-side XGBoost and NNUE]
    E --> F[Player model]
    F --> G[Verdict in PostgreSQL]
```

The worker takes jobs from the PostgreSQL table, not from Kafka, because a verdict needs all games of a player together. It needs the frozen models in `ml-model/models/player_verdict/` (git-ignored) and refuses to start without them. To rebuild them, or to check someone without the website:

```bash
cd ml-model
../.venv/bin/python score_player_sides.py xgboost
../.venv/bin/python score_player_sides.py nnue
../.venv/bin/python evaluate_player_verdict.py --freeze "pair + time, by rating" --side-models models/after_more_examples
../.venv/bin/python player_verdict.py --pgn games.pgn --player NAME
../.venv/bin/python player_verdict.py --lichess NAME_OR_PROFILE_URL
```

### Limits: why not 0.1% false positives at 99% accuracy

Nothing tried here gets close to both together. This is strong evidence, not a mathematical proof: a new kind of feature could still change it. The evidence, from training games and fresh splits (points marked \* were measured on the original 27k games):

- **The trade-off curve.** Out-of-fold, consensus at 0.1% FPR catches 83% of AI games (92.4% accuracy); at 0% FPR it catches 53%. 99% accuracy with at most 0.1% FPR would need about 97.9% recall at that FPR. Calibrated at 0.1%, fresh splits averaged 0.17% FPR and 92.1% accuracy.\*
- **The remaining false positives look like real overlap.** \* At the 0.1% point (audited on an earlier training run), 7 of the 11 human games flagged out of fold involve an IM or GM, all in 3-minute blitz. Most lost fewer centipawns per move than 70-97% of the engine games (one IM-vs-IM game: 215 plies at 5.6 cp/move), and two unrelated model families score them as engine-like. A cutoff strict enough to clear them also clears many engine games.
- **Hyperparameters are exhausted.** \* XGBoost depths 4 to 12 scored within 0.0002 cross-validated AUC of each other.
- **More data helps, but slowly and unevenly.** XGBoost's recall at 0.1% FPR went 57%, 61%, 65%, 72% as training games doubled from 1.9k to 15k\*, about 4 points per doubling. Growing the training games 2.5 times (1.3 doublings) then added 3.5 points for XGBoost and 4.6 for consensus, or about 2.7 and 3.5 per doubling, with almost none of the consensus gain on the original kinds of games. More of the same data is unlikely to reach 97.9%.
- **The test set is now large enough to certify 0.1%, but the shipped models are not set for it.** With 11,063 human test games, at most 5 false positives would bound the true rate below 0.1% at 95% confidence. The shipped 0.3% calibration flags 37, and a 0.1% calibration was not tested on these games.

How far to trust the old-pipeline-against-recalibrated numbers (27k games): most of the drop in false positives comes from stricter cutoffs, not better models. With the best cutoffs chosen in hindsight on the single held-out split, old and new models are about tied at 5-70 false positives. The fresh splits do favour the new pipeline, but they reuse games that were also used to choose its features and settings, so their gains may be slightly optimistic.

**Clock times are ignored on purpose.** `time_delta` is zero in every human training game and non-zero in only 41 AI games, so no model learned what normal clocks look like. It also subtracts the mover's clock from the opponent's, so it is not thinking time. Uploaded PGNs often carry clocks, and the models used to misread them. `move_feature_frame` in `ml-model/training_data.py` now zeroes the column for training and live scoring alike. On the 20,090 held-out games with simulated clocks (3+0, 3+2, 10+0 and 90+30), scored by the same saved models:

| Human games flagged AI | No clocks | With clocks, before the fix | With clocks, after the fix |
| --- | --- | --- | --- |
| XGBoost alone | 1.39% | 1.39% | 1.39% |
| NNUE alone | 0.37% | 90.4-99.9% | 0.37% |
| **Consensus** | **0.33%** | **1.38-1.39%** | **0.33%** |
| PyTorch | 6.27% | 6.7-66.4% | 6.27% |

Before the fix the NNUE flagged nearly everything, so consensus was only as strict as XGBoost. To use clocks as a real signal, fix the calculation in the Go extractor, add human and AI games with clocks from similar time controls, retrain, and then remove the column from `IGNORED_COLUMNS`.

Also note what these numbers measure: the AI class is TCEC engine-vs-engine games and the human class is elite Lichess blitz. Real cheating, where a human consults an engine for some moves, is harder to detect than this, so treat these rates as a best case.

On the 505 ChessFraud games, where the help is known, the shipped consensus has AUC 0.606 (0.511 when under half of a side's moves were helped). Retraining on those games, split by player, gave 0.700 without move times and 0.720 with them. Times alone gave 0.513, and in three repeat splits they moved AUC by -0.008 to +0.017. The retrained models are not in use: they were trained and tested on the same tournaments, and at 5% of clean games flagged they caught only 14-17% of helped games in the main split. These games can no longer serve as a fresh test. `ml-model/train_timed_game_model.py` reproduces the main split (it needs the same `full.csv`, Stockfish and the trained per-game models). The repeat splits were run with a temporary script that was not saved.

Authenticated web submissions persist an engine choice of `xgboost`, `nnue`, or `consensus` on each analysis job. The supervisor runs both optional engine workers; each worker scores only jobs that require it, and the reporter joins the required outputs per game. The joined result keeps the existing `xgboost_*` compatibility fields while its `engine` metadata records which engine produced them. `CHESS_ENGINE` remains available for focused standalone/debug reporter runs.

## Core architecture changes

The topic topology and process isolation remain intact. Changes to the existing core are limited and additive:

1. Go's `ChessMoveEvent` accepts an optional `game_complete` flag. The extractor emits its completion feature when the board is terminal **or** this flag is set, covering resignations, agreed draws, and time forfeits.
2. Go and Python core processes read `KAFKA_BOOTSTRAP_SERVERS`, with `localhost:19092` retained as the development default.
3. XGBoost training now fits min/max metadata on training rows and writes a validated preprocessing sidecar. Its live worker loads that sidecar before scoring.
4. PyTorch live inference now repeats training-time L2 normalization, validates checkpoint metadata, and converts the logit with sigmoid.
5. The new Flask process and its two web workers sit outside the core. They use existing `chess-moves` and `chess-predictions` topics; no core topic was renamed and the two model libraries remain in separate processes.
6. `live_pipeline.py` is an additive supervisor for the five Python core workers (game collector, XGBoost, NNUE, PyTorch, and prediction reporter). It imports no model or Flask code, and it stops the remaining workers if one exits so a partially running pipeline is visible immediately.

The web layer also adds PostgreSQL, Alembic migrations, private PGN spooling, durable job events, and idempotent result storage. These additions adapt the pipeline for browser workloads without moving feature extraction or inference into Flask. The frontend presentation work changes neither feature extraction nor model inference.

The job-status response now carries top-level `event_cursor` resume metadata alongside `job`. This is an additive web-adapter/API contract: it reads the existing durable event IDs and changes no database schema, Kafka contract, feature pipeline, or inference process.

## Quick start (Docker)

You need Docker and the trained models. The models and the training data are **not in this repository** (both are git-ignored), so a fresh clone must get or train them first (see [Local setup](#local-setup)). `ml-model/models/` must contain `feature_schema.json`, `pytorch_model.pt`, `xgboost_model.json`, `xgboost_preprocessing.json`, and `nnue_model.pt`; all three model workers always start, and each exits if its files are missing.

Then start the whole stack from the repository root:

```bash
docker compose up --build
```

This launches PostgreSQL, Redpanda, the Redpanda console, a one-shot step that creates the Kafka topics, a one-shot Alembic migration, the Go feature extractor, the core Python pipeline, Flask, both web workers, and the player-check worker. Open `http://localhost:5000` (set `WEB_PORT` to change the port and `SECRET_KEY` for anything beyond local use). Stop it with `docker compose down`; add `-v` to also delete the database, Kafka data, and spooled PGNs.

The model artifacts are copied into the image at build time, so rebuild after retraining. The root `compose.yaml` includes `infra/docker-compose.yaml` and shares its project name, so it reuses the same PostgreSQL and Redpanda data as the manual setup below.

## Production deployment (single VM)

The whole stack fits on one Linux VM with Docker (4 vCPU / 8 GB minimum: Stockfish is CPU-bound and the three model workers each load torch). `compose.prod.yaml` layers production settings on top of `compose.yaml`:

- **Caddy** (`infra/Caddyfile`) is the only service with public ports (80/443). It obtains a Let's Encrypt certificate for `DOMAIN`, redirects HTTP to HTTPS, and proxies to Flask without buffering so SSE updates arrive immediately.
- **gunicorn** (`gthread`, 2 workers x 16 threads) replaces the Flask dev server. Each open live-results stream holds one thread, so threads bound concurrent viewers.
- PostgreSQL, Redpanda, and Flask publish **no host ports**. The Redpanda console starts only with `--profile debug`, bound to `127.0.0.1:8080`; reach it with `ssh -L 8080:localhost:8080 <server>`.
- PGN file uploads are capped at **20 MiB** (`MAX_PGN_UPLOAD_BYTES`), so one visitor can't fill the disk or monopolise Stockfish. Caddy rejects request bodies over 21 MiB as a backstop; anything between is answered by Flask with a JSON `413 source_too_large` error that the upload form shows, and the form checks the file size before sending.
- `SECRET_KEY` and `POSTGRES_PASSWORD` have **no fallbacks**: compose refuses to start without them. Session cookies are marked `Secure`.
- **Rate limits** protect the expensive paths: sign-in and account creation per client IP, analysis creation per account (per hour and concurrently running). Counters live in PostgreSQL so both gunicorn workers share them; `TRUST_PROXY_HEADERS=true` lets Flask read the client IP from the `X-Forwarded-For` hop Caddy appends. Over the limit, the API answers `429` with `{"error": {"code": "rate_limited", "message": ..., "retry_after": N}}` and a `Retry-After` header; the sign-in and create-account pages show the message inline.
- **Nightly backups**: the `postgres-backup` service runs `pg_dump` at `BACKUP_HOUR_UTC` (default 03:00 UTC) into `./backups/chess_analytics-<timestamp>.sql.gz` on the host and keeps `BACKUP_RETENTION_DAYS` (default 7) days.

On the server, point the domain's DNS A record at it, open ports 80 and 443, copy trained artifacts into `ml-model/models/`, then create `.env` (git-ignored) next to `compose.yaml`:

```bash
DOMAIN=chess.example.com
SECRET_KEY=<output of: python3 -c "import secrets; print(secrets.token_urlsafe(64))">
POSTGRES_PASSWORD=<a second, different random value>
```

```bash
docker compose -f compose.yaml -f compose.prod.yaml up -d --build
```

`POSTGRES_PASSWORD` is applied only when Postgres initialises an empty volume, so set it before the first start (or change it later with `ALTER USER chess PASSWORD ...`). Inspect the database with `docker compose exec postgres psql -U chess chess_analytics`.

### Backups and restore

Backups land in `./backups` (git-ignored, files readable only by root). They sit on the same disk as the database, so copy them off the VM too (for example a nightly `rsync` or `rclone` to object storage); a single VM whose only backups are local is still this setup's main risk. Take one on demand with:

```bash
docker compose -f compose.yaml -f compose.prod.yaml run --rm postgres-backup --once
```

To restore a dump (this replaces the current database):

```bash
# 1. Stop everything that writes to the database.
docker compose -f compose.yaml -f compose.prod.yaml stop caddy web ingestion-worker result-worker player-worker pipeline postgres-backup
# 2. Recreate an empty database.
docker compose -f compose.yaml -f compose.prod.yaml exec postgres psql -U chess -d postgres -c "DROP DATABASE chess_analytics WITH (FORCE)" -c "CREATE DATABASE chess_analytics OWNER chess"
# 3. Load the dump (pick the file you want from ./backups).
gunzip -c backups/chess_analytics-YYYYMMDDTHHMMSSZ.sql.gz | docker compose -f compose.yaml -f compose.prod.yaml exec -T postgres psql -v ON_ERROR_STOP=1 -U chess -d chess_analytics
# 4. Start the stack again (migrate runs first and is a no-op if the dump is current).
docker compose -f compose.yaml -f compose.prod.yaml up -d
```

The dump includes `alembic_version`, so migrations resume from the backed-up revision. Spooled PGN files are not in the dump; jobs that were still queued when the backup was taken can fail with a missing source and need resubmitting.

## Local setup

You need Python 3.14+, [uv](https://docs.astral.sh/uv/), Go, Docker, and Stockfish. Install the Python environment and start the local infrastructure:

```bash
uv sync
docker compose -f infra/docker-compose.yaml up -d postgres redpanda-0 console kafka-topics
```

Set the connection variables (every terminal below needs them), then apply the schema:

```bash
export DATABASE_URL=postgresql+psycopg://chess:chess@localhost:15432/chess_analytics
export KAFKA_BOOTSTRAP_SERVERS=localhost:19092
.venv/bin/alembic upgrade head
```

Run the Go processor in its own terminal:

```bash
cd go-backend
go run .
```

Start all five Python core workers together from the repository root:

```bash
.venv/bin/python python-pipeline/live_pipeline.py
```

For debugging, stop the supervisor and start the same workers individually, each in its own terminal:

```bash
.venv/bin/python python-pipeline/live_game_collector.py
.venv/bin/python python-pipeline/xgboost_inference.py
.venv/bin/python python-pipeline/nnue_inference.py
.venv/bin/python python-pipeline/torch_inference.py
.venv/bin/python python-pipeline/prediction_reporter.py
```

Keep Flask and the web workers separate from the core launcher, with each command in its own terminal:

```bash
.venv/bin/flask --app webapp run --port 5000
.venv/bin/python -m webapp.ingestion_worker
.venv/bin/python -m webapp.result_worker
.venv/bin/python -m webapp.player_worker   # player checks; needs Stockfish
```

Open `http://127.0.0.1:5000`. The health endpoint is `GET /api/health`.

To add more games to the dataset (then fill their Stockfish columns and retrain every engine, as below):

```bash
cd ml-model
../.venv/bin/python add_games.py --verify-only
../.venv/bin/python add_games.py --human 20000 --ai 20000
```

To fill the dataset's Stockfish columns (requires `brew install stockfish`; resumable):

```bash
cd ml-model
../.venv/bin/python add_engine_features.py
```

To retrain XGBoost and create its required preprocessing sidecar:

```bash
cd ml-model
../.venv/bin/python train_xgboost.py
```

To train the NNUE engine (writes `ml-model/models/nnue_model.pt`), set the consensus cutoffs from both engines' out-of-fold scores (always rerun after retraining either engine), compare the engines on the shared test split, or compare them with 5-fold grouped cross-validation (slower, retrains both per fold):

```bash
cd ml-model
../.venv/bin/python train_nnue.py
../.venv/bin/python calibrate_consensus.py --target-fpr 0.003
../.venv/bin/python compare_engines.py
../.venv/bin/python compare_engines.py --cv 5
```

The feature schema is shared by all three engines, so after adding a feature retrain PyTorch too (`train_torch.py`), or its worker refuses to start.

Restart the pipeline afterwards so the workers load the new models. There is no engine switch to set: the supervisor always runs XGBoost and NNUE, and each analysis uses the engine chosen in the form.

## Clear unfinished analysis state

Use this local recovery command only when no application process is running. Stop Flask, the web ingestion and result workers, the Go feature extractor, and the core Python workers first; leave PostgreSQL and Redpanda running. The command also refuses to continue while the `chess-state-managers` Kafka group has active members.

> **Warning:** This permanently discards Kafka move lag and every selected unfinished analysis, including its games, results, events, unmatched pipeline results, and matching private PGN spool file. It preserves terminal jobs (`completed`, `partial`, and `failed`), but the deleted analyses cannot be recovered.

From the repository root, preview and clear all unfinished jobs (`queued`, `parsing`, and `live`):

```bash
docker_help/clear_analysis_state.sh
```

The command prints each target, the current Kafka group and lag, and the number of exact spool-file identities it froze. The `CLEAR` prompt follows this destructive preview. Use `--yes` after you have reviewed the impact and need non-interactive execution:

```bash
docker_help/clear_analysis_state.sh --yes
```

To target only unfinished jobs with an expired lease that have been unchanged for at least 30 minutes:

```bash
docker_help/clear_analysis_state.sh --stale-minutes 30
```

After cleanup, restart the stopped services and upload the PGN again to begin a new analysis. If a previewed job becomes `completed`, `partial`, or `failed` before the maintenance transaction locks it, the command reports the race and preserves both that job and its spool file. A successful run also prints the remaining terminal-job count for each status and in total.

## Configuration

| Variable | Purpose | Development default |
| --- | --- | --- |
| `DATABASE_URL` | PostgreSQL connection string | required |
| `KAFKA_BOOTSTRAP_SERVERS` | Kafka/Redpanda brokers | `localhost:19092` |
| `KAFKA_WEB_RESULT_GROUP` | Web result consumer group | `chess-web-results-v1` |
| `PGN_SPOOL_DIRECTORY` | Private temporary PGN storage | `.runtime/pgn-spool` |
| `MAX_PGN_UPLOAD_BYTES` | File upload limit (also used for Lichess Study and player downloads) | 20 MiB |
| `MAX_PASTED_PGN_BYTES` | Pasted-text limit | 10 MiB |
| `SECRET_KEY` | Flask secret | development value only |
| `LICHESS_API_TOKEN` | Optional Lichess token for Study and player imports. The compose files do not pass it to the containers | none |
| `SESSION_COOKIE_SECURE` | Send the session cookie over HTTPS only (`true`/`false`); `compose.prod.yaml` sets `true` | `false` |
| `TRUST_PROXY_HEADERS` | Take the client IP from the last `X-Forwarded-For` hop (Werkzeug `ProxyFix`). Only safe behind a proxy that sets that header; `compose.prod.yaml` sets `true` | `false` |
| `RATE_LIMITS_ENABLED` | Master switch for all rate limits | `true` |
| `SIGN_IN_ATTEMPTS_PER_15_MIN` | Sign-in form submissions per client IP per 15-minute window | `20` |
| `ACCOUNT_CREATIONS_PER_HOUR` | Create-account form submissions per client IP per hour | `10` |
| `ANALYSES_PER_HOUR` | Analyses one account may start in any rolling hour (player checks: the same limit, counted separately) | `20` |
| `MAX_ACTIVE_ANALYSES` | Unfinished (queued/parsing/live) analyses one account may have at once | `3` |
| `BACKUP_HOUR_UTC` / `BACKUP_RETENTION_DAYS` | `postgres-backup` schedule and retention (`compose.prod.yaml` only) | `3` / `7` |
| `WEB_PORT` | Host port for Flask in the Docker quick start (`compose.yaml` only) | `5000` |
| `CHESS_ENGINE` | Fallback engine for focused standalone/debug reporter runs; web jobs carry their own persisted choice | `xgboost` |
| `STOCKFISH_PATH` | Stockfish binary for the Go feature extractor and the player checks | `stockfish` on `PATH` |

## HTTP surface

| Method and path | Purpose |
| --- | --- |
| `GET /` | Public product overview and repository benchmark highlights |
| `GET/POST /create-account` | Create a persisted local account and authenticated session (POST rate-limited per IP) |
| `GET/POST /sign-in` | Sign in to an existing account (POST rate-limited per IP) |
| `POST /sign-out` | End the session |
| `GET /evaluation` | Repository-backed model benchmark and interpretation guidance. It shows the 20,090-game table above |
| `GET /analyze` | Authenticated engine selection and workspace for a PGN upload, pasted PGN, Lichess Study, or Lichess player |
| `GET /analyses/<job_id>` | Authenticated, owner-only restorable live job |
| `GET/POST /profile` | Persisted preferences, usage totals, privacy information, and owned history |
| `GET /system` | Information page (legacy route) |
| `POST /api/analyses` | Authenticated creation of an owned analysis job from exactly one source: file, paste, Lichess Study, or Lichess player (rate-limited per account; `429` + `Retry-After`) |
| `GET /api/analyses/<job_id>` | Owner-only job snapshot, counters, engine, and SSE resume cursor |
| `GET /api/analyses/<job_id>/games` | Owner-only filtered, paginated game results |
| `GET /api/analyses/<job_id>/events` | Owner-only durable SSE updates |
| `GET /players` | Authenticated form for a player check, and recent checks |
| `GET /players/<check_id>` | Owner-only progress and verdict |
| `POST /api/player-checks` | Start a check from `lichess_player`, or `player_name` with `pgn_file` or `pgn_text` (rate-limited per account) |
| `GET /api/player-checks/<check_id>` | Owner-only status, progress and verdict |
| `GET /api/health` | Web, PostgreSQL, and Kafka health |

## Verification

Unit tests do not require live services. Two artifact tests need the trained models in `ml-model/models/` and fail without them:

```bash
.venv/bin/python tests/run_all.py
node --test tests/frontend/*.test.mjs
(cd go-backend && go test -count=1 ./...)
```

`tests/run_all.py` gives each test module its own process and exits non-zero if any of them fails or crashes. Do not use `python -m unittest discover -s tests`: it loads XGBoost and PyTorch into one process, which can crash on macOS. To run one module, name it: `.venv/bin/python -m unittest tests.test_nnue -v`. `tests.test_inference_artifacts` needs the trained files in `ml-model/models/`, which are not committed.

The PostgreSQL tests are opt-in:

```bash
export TEST_DATABASE_URL=postgresql+psycopg://chess:chess@localhost:15432/chess_analytics
.venv/bin/python -m unittest tests.web_app.test_migrations_postgres tests.web_app.test_repository_postgres tests.web_app.test_adapter_integration_postgres tests.web_app.test_rate_limits tests.web_app.test_player_checks -v
```

The integration test exercises submission, PGN streaming, an immediate per-game result race, idempotent replay, source-ordered API results, and resumable SSE against real PostgreSQL transactions.

## Design history

`docs/` holds dated plans and specs, written before each change was built. They are kept as a record and are not updated, so some describe pages or limits that have since changed. This README describes the current system.
