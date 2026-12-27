# Player model experiments

One entry per iteration: hypothesis, result, decision. Counts only, never names.
The plan is `docs/superpowers/plans/2026-12-21-player-cheating-model.md`.

## Step 1: dataset

### 1. Locked test split
- **Hypothesis:** a hash of the lowercased name gives a stable 20% locked set, and the explored players can be reproduced exactly.
- **Result:** 2,949 players had 5+ usable games in the first exploration: 2,163 ok, 107 marked, 677 closed, 2 missing. The 2,163 + 107 = 2,270 match the exploration.
- **Decision:** all 2,949 are forced into development, not only the 2,270.

### 2. Remaining sample.pgn names
- **Hypothesis:** about 3.5% of the 14,224 unknown names are marked.
- **Result:** 659 more marked players (4.6%). Total 910 marked (751 development, 159 locked), 15,659 ok, 4,897 closed, 11 missing.
- **Finding:** sample.pgn is an elite-games file: June 2020, almost all blitz, median rating 2436. The dataset cannot say much about players below about 2000.
- **Decision:** use the marked players from here, then look up opponents to pass 1,000.

### 3. Which games to download (20 marked and 6 ok development players)
- **Hypothesis:** a marked player's latest 50 games are closest to the mark, so the most informative.
- **Result:** rejected. 23% of the opponents in those games are marked themselves (over 90% for one player), against 6% in the 50 games before July 2020 and 3% for ok players in that window. Many of the latest games are from after the mark.
- **Decision:** the last 50 rated blitz, rapid or classical games before 2020-07-01. The cost: someone marked years later may not have been cheating yet in 2020, which adds label noise.

### 4. Best-versus-second-best gap (1,146 positions, against a 400,000-node search)

| Method | ms per position | Rank correlation | AUC for "gap of 100+" |
| --- | --- | --- | --- |
| MultiPV=2, 2,500 nodes | 5.8 | 0.57 | 0.90 |
| MultiPV=2, 5,000 nodes | 10.5 | 0.63 | 0.90 |
| MultiPV=2, 10,000 nodes | 20.1 | 0.67 | 0.93 |
| Second search without the best move, 5,000 nodes | 11.5 | 0.58 | 0.92 |

- The existing search costs 12.7 ms. Replacing it with MultiPV=2 at the same nodes would change the best move in 31% of positions and the score in 94%.
- **Decision:** a second engine process runs MultiPV=2 at 5,000 nodes, skipping the first 16 plies, positions already at the +/-1000 clamp, and single legal moves. The existing features keep their own process.

### 5. Do the engine features still mean the same? (150 games already in the cache)
- **Result:** the best-move match equals the cached value on 82.2% of moves, and evaluations correlate at 0.995. Two runs of the same code agree on 83.6%, because the hash table carries over between games. Averages are the same (loss 39.7 and 41.0, match 0.449 and 0.448).
- **Decision:** equivalent on average, but a single move's match is noisy at 5,000 nodes. Step 2 should not lean on single moves.

### 6. More marked players from opponents
- **Hypothesis:** opponents seen in marked players' games supply the missing marked players.
- **Result:** 910 histories contained 23,439 names, 13,679 of them new. After about 7,200 lookups Lichess answered "too many requests" three times in a row (waits of 90, 300 and 900 s). 611 more marked players had been found by then.
- **Decision:** the remaining lookups were dropped, not retried, since 1,521 known marked players are enough. 290 were added: 81 locked and 209 development, picked at random within each split. That brings the locked share of marked players back to 20%, which forcing the explored players into development had lowered.

### 7. Agreement with the Go extractor
- 44 downloaded games were already in `chess_dataset.csv`, whose features came from the Go extractor. All seven non-clock features match in all 44. `time_delta` cannot be compared, since those games had no clocks.

### 8. Matching design
- **Hypothesis:** nearest unmarked players by rating and activity, fetched over the marked player's own window and game count, leave nothing for a rating/speed/period/count model to use.
- **Trial:** all 900 usable marked players found two candidates within 60 rating points.

### 9. Bot games, first attempt (rated games only)
- **Hypothesis:** the last 300 rated games of every strong bot contain enough human opponents.
- **Result:** rejected. Of the first 155 bots, 74 had no human opponent and 26 had 10 or more games against people. Rated bots mostly play each other.
- **Decision:** include casual games and look back 500 games. The bot side is an engine whether or not the game is rated.

### 10. Matching, first attempt: fetch partners up to the marked player's last game
- **Checked on:** the first 158 complete development groups, before downloading the rest.
- **Result:** failed the 0.45-0.55 check. AUC 0.65 with logistic regression and 0.75 with boosted trees.
- **Diagnosis:** the last game's date alone gave 0.63, because a partner fetched *up to* the marked player's last game always stops earlier. Speed alone gave up to 0.61: marked players kept a few games in a second speed that partners were never asked for.
- **Decision:** change the matching, not the check.

### 11. Matching, second attempt: cut each group to one shape
- **Hypothesis:** one speed, one end date and one game count per group removes both leaks.
- **Trial on the downloaded partners (48-77 groups, so noisy):** logistic 0.48-0.52, trees 0.44-0.59, but the median history fell to about 35 games.
- **Decision:** adopted, with two changes to win games back: up to 30 older games in the main speed for each marked player, and partners who were seen playing within two days before the marked player's last game.

### 12. Matching, third attempt: activity and joint assignment
- **Checked on:** 312 complete development groups from attempt 11. AUC 0.56 with logistic regression and 0.58 with trees: still outside.
- **Diagnosis:** requiring partners to be seen within two days of an end date favours very active players. Their games spanned fewer days (typically 0.5 lower on a log2 scale).
- **Decision:** choose partners by activity too, and assign all downloaded unmarked players to marked ones together, minimising differences in rating, time span and lost games (the assignment problem, solved exactly with scipy).
- **Result on 341 development groups:** logistic 0.49, trees 0.50, and every feature alone 0.49-0.51.

### 13. Closing the last gaps
- **State after about 3,500 partner and marked downloads:** 929 complete groups. The 250 or so unmatched marked players are mostly rated under 1800 or play rapid and classical, which sample.pgn barely covers.
- **Hypothesis:** the downloads contain 64,344 names of unknown status; looking up only the 713 that fit a missing slot fills the gaps.
- **Result:** not testable today. Lichess refused the first batch, 4.5 hours after the earlier refusals, so the lookup limit appears to be daily.
- **Decision:** no more lookups. 120 already identified marked players (58 locked, 62 development) were added, since partners for typical blitz ratings are plentiful. The dataset stays thin below 1800 and outside blitz.

### 14. Bot games, second attempt (casual games included)
- **Result:** the 208 strong bots online gave 2,872 games against people in their last 500 games each; 84 bots had none, 36 had 20 or more.
- **Decision:** merge 455 older rated games from the first attempt, and search 1,500 games back for the bots with 4-99 games found.

### 15. Remaining shortcuts (852 development groups, metadata only)

| Share of a player's games | Marked | Unmarked | AUC alone |
| --- | --- | --- | --- |
| Provisional rating | 11.1% | 0.6% | 0.61 |
| Player has a title | 0.9% | 14.3% | 0.43 |
| Opponent is marked | 4.6% | 2.4% | 0.57 |
| Won | 61.7% | 52.5% | 0.65 |
| Mean game length (plies) | 71 | 78 | 0.35 |

- **Finding:** the groups are matched on rating, speed, period and count, but not on account age or titles. Marked accounts are newer.
- **Decision:** not matched away, because provisional players are too rare among unmarked ones here. Provisional status, titles and an opponent's account status must not be features. Winning and game length are allowed, but a model must beat them: winning share alone reaches 0.65.

### 16. Final dataset and validation (2026-12-22)

| | Development | Locked | Total |
| --- | --- | --- | --- |
| Marked players | 852 | 197 | 1,049 |
| Matched unmarked players | 1,704 | 394 | 2,098 |

- **Size:** 123,287 distinct games in the histories, median 44 per player (mean 39.5) in both groups. 1018 of 3,147 players have the full 50, 1,910 have 40 or more, 2,882 have 20 or more; cutting groups to one shape costs games.
- **Matching (development players):** logistic 0.511, boosted trees 0.530. Both inside 0.45-0.55.
- **Features:** 100 of 100 random games recomputed exactly. 1,419 of 1,419 games shared with the original dataset match the Go extractor, `time_delta` aside. 221,146 clock readings agree between Lichess's JSON and PGN.
- **Leaks:** no repeated game or variant. 17,569 of the 101,009 development history rows (17%) are against a locked player. Leaving them out keeps a median of 35 games per development player.
- **Bots:** 4,593 games against people from 135 bots; 52 bots have 20 or more. After move 8 the bots find the best move on 54% of moves and the people on 43%.
- **Cost:** 2.57 GB downloaded, 1.5 GB on disk.
- **Thin:** under 1800 (72 marked development players) and classical (7).

## Step 2: score one side of one game

### Definitions, fixed before the first measurement
- **Human sides:** the own sides of development "ok" players in `player_games.csv`, without `crosses_split` games. The cutoff is the 99th percentile of their scores. Bots' human opponents are a separate check, not part of the cutoff: they are casual, weaker, recent, and some may use an engine themselves.
- **Engine sides (goal A, 90%):** every bot side with 10+ own moves after move 8 that offered a choice. All ratings are the headline; 2400+ is also shown. Shorter sides are "not enough evidence", and the caught rate is also given with them counted as misses.
- **Assisted sides (goal B, 50%):** ok sides where a random 30% of the qualifying moves take their outcome (loss and both best-move flags) from a move of a 2400+ bot in a similar position. The donor bots are always from the fold being tested. Positions, evaluations and times stay as they were.
- **Folds:** 5. A matched trio, and a bot, is always in one fold. Everything fitted is fitted on the other folds.
- **Keeping a change:** the paired bootstrap (bots and ok players resampled, 95%) of the gain in A or in B must exclude zero, and the other goal must not get significantly worse.
- **Known before measuring:** human opponents of bots are rated 1677 on average, ok players 2200 and bots 2575. Two high-rated bots play far below engine level (27% and 47% best moves).

### 17. Starting point: plain averages per side
- **Result at 1% of ok sides flagged:** mean best-move match catches 14.2% of bot sides, mean centipawn loss 27.7% (AUC 0.88). With 30% assistance they catch 1.7% and 1.4%.
- **Finding:** the loss average is not evidence as it stands. It flags 3.9% of sides with 10-14 moves and 0.5% of longer ones, 6.7% of the bots' human opponents, and rises with rating. Part of its 27.7% is short games against weak opposition.

### 18. Expected play and a log-likelihood ratio per move
- **Hypothesis:** comparing each move with what this rating normally plays in this position, and with what bots play there, removes those shortcuts and leaves more signal.
- **Change:** 7 outcome classes (both searches' best move, one of them, or neither with 5 loss bands). Boosted trees give their probabilities for people (ok players only) and for 2400+ bots. A side's score sums log(P_bot / P_person), minus its expected value for a person, over its standard deviation.
- **Result:** bot sides 11.1% (A -16.7 points, 95% -21.7 to -12.4). Simulated: 49.8% at 100%, 15.9% at 60%, 4.2% at 30% (B +2.8 points, +2.3 to +3.3; the loss average: 17.4%, 3.5%, 1.4%).
- **Rating bands:** 0.8-1.5% in every band, titled 1.25%, and 0.6-1.2% at every length.
- **Decision:** kept, although A fell, which the written rule does not allow. This is the one exception, and the reason is the finding in 17: the plan requires similar flag rates across bands, and the loss average gets its lead from game length. The loss average stays in the final comparison.

### 19. Mixture score for partial help
- **Hypothesis:** log(1 - a + a * ratio) with a = 0.3 suits partly assisted sides better.
- **Result:** A -0.3 points (-1.0 to +0.4), B 0.0 (-0.2 to +0.3). **Rejected.** Single-move evidence is so weak that the mixture is nearly linear.

### 20. Cap the rating used for expected play
- **Hypothesis:** almost no ok side is rated above 2600, and a bot's rating mostly comes from playing bots, so a 2900 rating should not buy extra benefit of the doubt.
- **Result:** cap 2500: A +4.3 points (+2.3 to +6.7), B unchanged, bands 0.75-1.5%. Lower caps catch more (2200: 21.3%) but flag 2.2% of 2400+, 4.9% of 2600+ and 2.0% of titled sides.
- **Decision:** cap 2500 kept. Lower caps rejected: they buy bots with strong human players.

### 21. Who are the flagged human opponents of bots?
- 10.9% of them are flagged, by 132 different people, and scores reach 6.5 where the highest of 51,517 ok sides is 4.2.
- **Read:** the highest-scored games include a 1500-rated account that makes nearly every move in about a second for 85 moves, while beating a strong bot. Flagged opponents win 38% of their games, the rest 8%.
- **Conclusion:** some of these accounts look like engines without the BOT title, so this group cannot be taken as clean. Its median score is also 0.38 above ok players, so a real shift (era, slower games) exists too.

### 22. Increment in the time control
- **Hypothesis:** base time plus 40 increments describes the time available better, which matters in bot games.
- **Result:** fit slightly better, opponents 10.4% instead of 11.2%, but A -3.7 points (-5.5 to -2.1), B +0.1 (-0.1 to +0.4). **Rejected by the rule.** It does suggest that part of A's catch comes from slow games being judged as fast ones.

### 23. Finer outcomes and a weaker engine tilt
- **Hypothesis:** 11 classes instead of 7 (loss bands start at zero loss, best moves split by loss) hold more information, and with under 45,000 strong-bot moves the engine model should only tilt the person model (30 rounds of depth 2 instead of 80 of depth 3).
- **Result:** finer classes alone: A +0.6 points (-0.8 to +1.9), B +0.3 (-0.1 to +0.6), rejected. Both together against 20: A -0.3 (-1.6 to +1.1), B +0.6 (+0.2 to +1.0); simulated 100% rises from 49.8% to 56.5%.
- **Decision:** kept together.

### 24. More bots for the engine model
- **Hypothesis:** adding bots rated 2200-2400 gives more engine moves to learn from.
- **Result:** A +0.2 points (-0.6 to +1.1), B +0.1 (-0.2 to +0.4). **Rejected.**

### 25. Time as context
- **Hypothesis:** knowing the clock and the time spent makes good quick moves in hard positions more surprising. Time enters the person model only, so a bot's tempo cannot be evidence.
- **Result:** A +1.7 points (-1.2 to +4.6), B +0.1 (-0.5 to +0.6). **Rejected.** Results are still reported with time as a second variant.

### 26. A learned combination of parts of the evidence
- **Hypothesis:** runs of accurate moves, or evidence split by situation (critical, quiet, losing, winning, early), carry more than the plain sum. Logistic regression on the other folds.
- **Result:** runs: A +0.7 (-0.6 to +2.0), B -0.9 (-1.3 to -0.6). Situations: A +0.9 (-0.7 to +2.6), B -1.5 (-1.9 to -1.1). All: A +3.2 (+1.2 to +5.0), B -1.8 (-2.2 to -1.4). **Rejected:** what it learns fits bot games and does not carry over to assisted people.

### 27. How much information is there? (pilot, 6,000 bot and 6,000 ok positions)
- **Diagnosis:** if bots played exactly as the engine model expects, the median bot side would reach z = 1.5, against a cutoff of 2.4. The limit is evidence per move, not how it is combined. Bot sides are also short: a median of 20 moves, against 30 for ok players.

| Nodes per search | Seconds per position | Bots match | People match | Information per move (nats) |
| --- | --- | --- | --- | --- |
| 5,000 | 0.028 | 55.9% | 42.5% | 0.032 |
| 20,000 | 0.063 | 61.5% | 43.0% | 0.049 |
| 60,000 | 0.163 | 65.6% | 42.7% | 0.062 |
| 200,000 | 0.518 | 67.2% | 42.7% | 0.067 |

- **Finding:** deeper searches agree more with strong bots and no more with people. 60,000 nodes doubles the information; more adds little.

### 28. A second stage with deeper search
- **Hypothesis:** twice the information per move lifts both goals, and a cascade makes it affordable.
- **Change:** sides in the top 15% of ok first scores get up to 20 positions searched with 50,000 nodes (390,477 positions, 86 minutes, plus 16 for the pilot). The positions are picked by how much a move there *could* say, not by the move played. What people normally play in a deeper search is learned from 4,000 random ok sides, because the sides that passed were picked for good play.
- **Result:** A +6.4 points (95% +4.0 to +9.0), from 15.1% to 21.5%. Simulated 100% +2.5 points (+0.3 to +4.3), B at 30% unchanged (-0.9 to +0.5).
- **Decision:** kept. The simulation was redrawn here (4,000 sides instead of 12,000, new donors), so simulated numbers differ slightly from entries 18-26.

### 29-33. Five rejected changes to the second stage

| Change | A, points | B at 30%, points | Simulated 100% |
| --- | --- | --- | --- |
| 29. Engine model from 2700+ bots only | -0.9 to +0.9 | -0.3 to +0.4 | -2.7 to -0.6 |
| 30. Larger engine model (80 rounds, depth 3) | -0.1 to +2.3 | -0.3 to +0.6 | -1.4 to +0.9 |
| 31. Person model also from passed ok sides, reweighted | -4.6 to -1.3 | 0.0 to +1.1 | +1.6 to +4.1 |
| 32. Deep outcome crossed with the first searches' best moves | -2.1 to +0.4 | -0.3 to +0.7 | -0.4 to +2.3 |
| 33. Time as context in both stages | -2.7 to +2.7 | -0.3 to +1.2 | -5.2 to -1.5 |

- **Decision:** all rejected. That is five in a row, so the loop stops.

### 34. Why the game models' consensus catches more bots
- **Result on 2,268 bot sides, cutoffs from 4,000 random ok sides:** consensus 47.4%, this scorer 24.6%. The plan's "beats the consensus" is **not met** there.
- **Diagnosis:** its catch rises with how far the bot outrates its opponent, from 25% below 400 points to 70% above 1,200. It flags 10.1% of ok sides that outrate their opponent by 400+, without any engine. With the rating gap set to zero it catches 16.7%.
- **Like against like** (cutoffs from 2,722 ok sides with a 400+ edge, 1,725 such bot sides): consensus 25.6%, this scorer 22.7% (difference -10.1 to +2.0 points, so a tie), average loss 12.8%.
- **On simulated sides,** where one player of an ordinary game is assisted: consensus 3.0%, 1.9% and 1.3% at 100%, 60% and 30%; this scorer 61.5%, 22.6% and 5.8% with the same cutoffs.
- The average loss has the same weakness: it flags 7.5% of ok sides that outrate their opponent by 800+.

### 35. Final numbers for step 2

| At 1% of ok sides flagged | Without time | With time | Goal |
| --- | --- | --- | --- |
| Bot sides, unseen bots (2,268 sides, 115 bots) | 21.5% (16.6-27.1) | 21.6% (17.1-26.6) | 90% |
| Bots rated 2400+ (1,481 sides, 97 bots) | 26.3% (20.9-32.5) | 26.1% (20.6-31.2) | |
| Simulated, 100% of moves | 57.9% (55.4-59.8) | 54.2% (52.3-56.8) | |
| Simulated, 60% of moves | 19.4% (17.6-21.0) | 18.1% (16.5-19.9) | |
| Simulated, 30% of moves | 4.4% (3.7-5.2) | 4.9% (4.1-5.7) | 50% |

- **Both goals are missed by a wide margin.** One game holds too little evidence: 20 to 30 moves, each worth a few hundredths of a nat. Counting bot games that are too short as missed, 13.0% of bot sides are caught.
- **By bot strength:** 11.6% under 2200, 12.9%, 14.3%, 24.8% and 32.6% at 2800+.
- **Ok players flagged by rating:** 1.3% under 1600, 0.7%, 0.8%, 0.8%, 1.0%, 1.1% at 2400-2599, 2.1% (1.2-3.1) at 2600+ (531 sides). Titled: 1.2% (0.9-1.4).
- **Bots' human opponents:** 13.2% flagged (10.2-16.3), by 139 of 753 people. This check fails as it stands. Entry 21 explains part of it by unlabelled engines, but how much is not known.
- **Secondary check, not used for any choice:** at the same cutoff 7.1% of marked development players' sides are flagged.
- **For step 3:** a player has dozens of games, and weak evidence that repeats adds up. That is what the per-side scores are for.
- **Locked players keep their games against development names** in `side_moves.py`. Those games were left out of everything fitted here, so they are safe to test on; dropping them would cost most of the locked histories.

## Step 3: judge a player's history

### Definitions, fixed before the first iteration
- **Who is judged:** development players with 10 or more scored games (1,653 ok, 817 marked). Fewer is "not enough evidence". The caught rate is also given with those players counted as misses.
- **Goal metric:** the share of marked players above the cutoff that flags 1% of ok players, on pooled out-of-fold scores. AUC and the 0.1% point are reported but decide nothing.
- **Folds:** step 2's `fold` column, so matched trios stay together. Anything tuned or fitted on marked labels is fitted inside the training folds, including the inputs of a later model.
- **Keeping a change:** the 95% interval of the gain in the goal metric over the version kept so far must exclude zero. 2,000 paired draws of whole matched groups; the cutoff is recomputed in every draw.
- **Already seen:** single summaries of `first_z` and `evidence` for all development players (mean, quantiles, shares above cutoffs) were printed while exploring. They catch 14-27% at 1%, with AUC 0.60-0.68, so the choice of summary is slightly optimistic everywhere below.
- **Floor:** mean `first_z` per player: AUC 0.665, 24.8% caught at 1%, 17.6% at 0.1%.
- **First impression:** at 5% flagged the catch only rises to 32%. About 30% of marked players stand clearly apart and the rest look like ok players, so the ceiling may be far below 80%.

### 36. Diagnosis of the floor
- Within bands of win rate the floor's AUC is 0.49, 0.56, 0.57, 0.58 and 0.84 from the lowest to the highest fifth. Within fifths of rating spread: 0.59, 0.58, 0.51, 0.61, 0.82. Without players who had any provisional game: 0.61.
- **Reading:** the players it catches win far more than normal and move up in rating. That is what successful engine help looks like, but also what an underrated newcomer looks like, so both checks stay in every later report.
- Among ok players, `first_z` varies 16 times more from game to game (1.26) than from player to player (0.077), so 30 games remove most of the noise. What is left is real differences between honest players.
- **Unused signal:** the spread of thinking times within a game. Marked players' times are more even: AUC 0.64 alone, 16.5% at 1%.

### 37. Score distribution (plan's candidate 1)
- **Hypothesis:** someone who uses help in some games has a few extreme games, so the spread, the best tenth and the share of extreme games add to the mean. Logistic regression on mean, standard deviation, 90th percentile, share with evidence >= 1.5, and mean evidence.
- **Result:** AUC 0.677, 27.1% at 1%; gain +1.3 points (-1.7 to +4.2). **Rejected** (1 in a row). The mean already holds nearly all of it.

### 38. Thinking time
- **Hypothesis:** help takes a steady few seconds per move whatever the position, so assisted players' times vary less than an ok player's in the same positions. Measured as surprise: boosted trees fitted on ok players of the other folds predict log time and its usual spread from the position, rating and clock; a side is described by what is left over (spread, average, link with difficulty, share of quick moves).
- **Result, added to mean `first_z` in a logistic regression:** the spread alone +2.3 points (+0.2 to +4.4), 27.2% at 1% and 24.0% at 0.1%, AUC 0.675. All seven time summaries: +2.5 (+0.2 to +4.9). Those plus the five of 37: +3.9 (+1.5 to +6.2). Time without move quality: 15.5% at 1%.
- **Decision:** kept, with the spread only: it is the feature the hypothesis named, and the larger sets do not clearly beat it. The interval only just excludes zero and three variants were tried, so this gain is weak evidence.

### 39. Learn from the player labels what helped moves look like
- **Hypothesis:** step 2 learned "engine" from bots. Marked accounts may use help differently, so a move model trained on marked against ok players (each move carries its player's label) should be stronger. To keep shortcuts out, one model sees position, move quality and time surprise, another only the position, and a move's evidence is the difference of their log odds. Winning positions or weaker opponents then cancel.
- **Result:** alone 21.2% at 1% (AUC 0.649). Added to the kept version: +0.4 points (-0.9 to +1.7). **Rejected** (1 in a row). What the labels teach about single moves is already in the bot-trained score.

### 40. What the errors look like (kept version, out of fold)

| Group | Players | Mean `first_z` | Games with evidence >= 2 | Won | Loss | Best-move match |
| --- | --- | --- | --- | --- | --- | --- |
| Marked, caught at 1% | 222 | 1.41 | 23.5% | 82% | 29 | 57% |
| Marked, missed, above the median ok player | 350 | 0.25 | 2.7% | 61% | 50 | 46% |
| Marked, below the median ok player | 245 | -0.25 | 0.7% | 52% | 61 | 42% |
| Ok, flagged | 16 | 0.86 | 6.0% | 71% | 40 | 49% |
| Ok, the rest | 1,637 | -0.02 | 1.0% | 56% | 56 | 44% |

- Caught players score 1.47, 1.40 and 1.36 in the first, middle and last third of their history: no jump, the whole window is unusual.
- 30% of marked players are below the median ok player. If marked players without any trace look like ok players, as many sit above the median too, so about 60% of the marks leave no trace in this evidence. That puts the ceiling near 40%, not 80%. Possible reasons: marked for later play, for something other than engine use, or for help too rare to see.

### 41. Change over time (candidate 2)
- **Hypothesis:** some players use help for a stretch, so the best run of 10 consecutive games, and the change between halves, add to the average. (40 makes a large gain unlikely.)

### 42. Context (candidate 3)
- **Hypothesis:** help shows more in some situations. A player's surprise is split by position (critical, quiet, ahead, behind) and by long games; weights are learned.
- **Result of 41:** best run +1.2 points (-0.4 to +2.7), with the change between halves +1.0 (-0.6 to +2.6). **Rejected** (2 in a row).
- **Result of 42:** six situations +0.3 (-1.2 to +1.8), long against short games -0.1 (-0.7 to +0.6). **Rejected** (3 in a row).

### 43. Multiple-instance learning (candidate 4)
- **Hypothesis:** only some games of a marked player are helped, so the model should learn how to weigh a game and how much the strongest games count, from player labels alone. Each game gets a linear score of `first_z`, evidence and time spread; a player's score is the soft maximum of their games, (1/a) log mean exp(a x), with a learned: near 0 is the average, large is the single highest game.
- **Result:**

| Inputs per game | At 1% | Gain, points | a |
| --- | --- | --- | --- |
| `first_z`, evidence, time spread (as in the hypothesis) | 28.0% | +1.0 (-1.3 to +3.8) | 0.5 |
| `first_z`, time spread (the kept inputs, only the pooling changes) | 30.5% | +3.4 (+1.2 to +5.6) | 0.9 |
| the first three and time following difficulty | 28.4% | +0.9 (-1.8 to +3.4) | 0.7 |
| the first three in a small neural network | 30.4% | +2.7 (+0.4 to +5.0) | 0.4 |

- **Decision:** kept, with the kept version's own two inputs, since that changes one thing only. Four variants were tried; at 98.75%, which allows for that, its interval is +0.6 to +6.3. The true gain is probably smaller than +3.4, because the best of four was picked. Against the floor: +5.6 points (+3.1 to +8.3).

### 44. Underrated or engine-like?
- **Hypothesis:** an underrated player beats what their rating predicts, but still plays like a stronger *person*. Scoring each game a second time as if the player were rated 2500 (the scorer's cap) separates the two.

### 45. Label noise (candidate 5)
- **Hypothesis:** if about 60% of the marked players leave no trace, training on them as positives blurs the model. Weighting each marked training player by the model's own estimate that they belong to the traceable part (expectation-maximisation, five rounds, training folds only) sharpens it.
- **Result of 44:** 30.1% at 1%, gain -0.1 points (-1.2 to +1.3). **Rejected** (1 in a row).
- **Result of 45:** 30.4%, gain -0.1 (-0.7 to +0.4). **Rejected** (2 in a row). It estimates that 53-56% of marked players belong to the traceable part, more than entry 40's rough 40%, but knowing that does not change the order of players.

### 46. A richer description of each game
- **Hypothesis:** patterns inside a game that single moves (39) cannot show, such as even times together with good moves, long runs without a mistake or a steady pace on obvious moves, carry evidence. Boosted trees on 18 surprise-based game features, trained on player labels in the inner folds, become a third input per game.
- **Result:** trees alone 30.4% at 1% (AUC 0.718), gain -0.4 points (-2.6 to +1.6); with the kept inputs 30.5% (AUC 0.716), gain +0.1 (-1.8 to +2.1). **Rejected** (3 in a row). The better AUC comes from the middle of the ranking, where nobody can be flagged.

### 47. What the deeper search adds
- **Hypothesis:** on searched sides the deeper score tells marked from ok better than the first (AUC 0.661 against 0.632, both cross-validated). `z` cannot be averaged with `first_z`, but its surprise can: `z` minus what ok sides with the same `first_z` get, and 0 where nothing was searched.

### 48. Fairness between speeds
- **Hypothesis:** 29% of the games of flagged ok players are rapid, against 12% for the rest, so ok sides may be spread more widely in slow games. Centring and scaling both inputs per speed on the training folds' ok players should free some of the 1%.
- **Result of 47:** 30.5% at 1%, gain -0.1 points (-1.7 to +1.4). **Rejected** (4 in a row).
- **Result of 48:** 30.2%, gain -0.2 (-0.7 to +0.4). **Rejected** (5 in a row). Ok players of mostly slow games are flagged at 1.3% of 237, against 0.9%, so there was little to repair.
- **The loop stops here**, with the model of entry 43. Not tried: a deeper search of every side of the players near the cutoff, which would also have to be run for the locked players.

### 49. Is it newness, or just winning?
- **Winning:** win rate and rating spread together reach AUC 0.656 and catch 15.8% at 1%; with the score added 0.700 and 28.6% (gains +0.021 to +0.067, and +9.6 to +18.1 points). Among players who win under half their games it catches only 4.9%. Of ok players who win 70% or more it flags 2.5% (6 of 240) instead of 1%.
- **Lost games only:** at the same cutoff 6.4% of marked and 0.1% of ok players.
- **Newcomers:** 445 scored sides of 236 ok-labelled development opponents on a provisional rating (never used for fitting, no locked player in the games) average `first_z` +0.36 (+0.15 to +0.54), other ok opponents -0.05. Ok players' own provisional games average +0.77, marked players' +1.20. So **part of the score is newness:** an underrated newcomer looks surprising without any help. Their thinking times are not more even (0.19 against 0.15).
- **How much:** without games on a provisional rating the catch is 26.9% at 0.9% flagged. Among players with no provisional game at all it is 17.9% (0.9% flagged), against 75.4% among those with one, where 2 of only 40 ok players (5.0%, 0.6-16.9%) are flagged. The data has too few ok newcomers to say more.

### 50. Errors of the final version, by reading games
- **The 16 flagged ok players look ordinary:** 45% best-move match (all ok players 44%), loss 51 (56), 6% of games with evidence >= 2 (1%), 4 titled. They do not look like missed cheaters.
- **One game decides 15 of those 16 flags,** but only 36 of the 249 caught marked players. The soft maximum lets a single short game with even times weigh too much. This was found after the loop had stopped, so the model was not changed; the player report prints a caution instead. Demanding a second strong game is the first thing to try next, on new data.
- **The 100 lowest marked players look like ok players:** match 42%, loss 64, half their games won, and 93 have no game with evidence >= 2.

### 51. Frozen model (2026-12-22)

| Development, out of fold, 10+ scored games | Caught at 1% flagged | At 0.1% | AUC |
| --- | --- | --- | --- |
| Goal | 80% | 50% | |
| **Player model** | **30.5% (27.4-34.0)** | 25.1% (21.8-29.4) | 0.696 (0.671-0.720) |
| Mean `first_z` | 24.8% (21.8-28.3) | 17.6% (14.4-22.0) | 0.665 (0.643-0.688) |
| Win rate | 15.7% (9.7-19.4) | 0.0% (0.0-7.6) | 0.639 (0.617-0.661) |

- **Both goals are missed.** With short histories counted as missed the catch is 29.3%. The number is slightly optimistic, because the kept version was the best of several tried on these same players.
- **Model:** per game 1.506 x `first_z` - 0.685 x time spread, both standardised; soft maximum with a = 0.934; offset -1.743. Fitted on all 2,470 judged development players, with out-of-fold inputs.
- **Cutoff:** log odds above 0.3675, set from the out-of-fold scores (16 of 1,653 ok players flagged). There is no 0.1% cutoff: it would rest on a single ok player.
- **Not enough evidence:** fewer than 10 scored games (a scored game has 10+ own moves after move 8 with a choice). That is 4.0% of marked and 3.0% of ok players. The same players cut to fewer random games are flagged at 0.7% (all games), 1.1% (20), 1.6% (15), 1.9% (10) and 3.8% (5) of ok players, while the catch stays at 20-23%. So 5 is too few, and even at 10-15 games the real rate is nearer 2% than 1%.
- **Calibration:** good at the top (60-80% given 70%, 89% marked; over 80%, all 137 marked) and poor at the bottom (under 20% given 15%, 23% marked), as expected if many marks leave no trace.
- **If 1% of players cheat,** 24% of flagged players would be marked (15-38%); at 5%, 62% (48-76%). This score cannot accuse anyone by itself.
- **Rehearsal:** `rehearse_locked_run.py` ran step 2's three commands and the final one on 60 development trios in a separate folder. The refusals (no flag, no scores, second time) work. The refitted scorer moves marked players' averages by -0.003, so the cutoff carries over; it moves ok sides by -0.07, because it was fitted on them, which will not happen for locked players.
- **The locked test will be coarse:** 1% of 394 ok players is 4 people.

### 52. A stricter rule, fixed before the locked set is opened (2026-12-22)
- **Rule:** the player's score must stay above the same frozen cutoff after their single highest-scoring game is removed. The frozen model, cutoff and 10-game minimum do not change.
- **On development players:** 26.1% of marked (213 of 817) and 0.06% of ok players (1 of 1,653) are flagged, against 30.5% and 1.0% for the main rule.
- **Status:** chosen after seeing these same players' errors, so those numbers are optimistic. The main rule stays the primary result of the locked test; this one is secondary. Both are reported whatever they show.

### 53. The locked test, opened once (2026-12-22)

| 194 marked and 392 ok players, nothing changed since the freeze | Caught | Flagged | AUC |
| --- | --- | --- | --- |
| **Player model (primary)** | **28.4% (22.1-35.2)** | 0.8% (0.2-2.2), 3 players | 0.696 (0.645-0.745) |
| Stricter rule (entry 52) | 25.8% (19.8-32.5) | 0.3% (0.0-1.4), 1 player | |
| Mean `first_z` | 24.7% (18.8-31.4) | 0.8% (0.2-2.2) | 0.645 (0.592-0.696) |
| Win rate | 13.9% (9.4-19.6) | 1.3% (0.4-3.0) | 0.616 (0.570-0.660) |

- **It holds up:** 28.4% against 30.5% in development. Both goals remain missed.
- **Against the simple mean:** the AUC gain is confirmed (+0.013 to +0.090); the gain in catch is not (+3.6 points, -0.5 to +8.2).
- **Newness is still part of it:** 15.5% caught among players with no provisional game, 79.5% among those with one, where there are only 9 ok players to compare with.
- **Three marked and two ok players** had too few games for an answer.
- **A first launch failed** on a shell quoting mistake before any command ran. No locked file existed then, so this is the only opening.
- **From here:** this set is used up. Any further change needs new players for its final test.
