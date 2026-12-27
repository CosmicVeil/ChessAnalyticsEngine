# Per-side game model experiments

Goal: a game gives two scores, one for White and one for Black, instead of one
for the whole game. All numbers are out of fold, or on the held-out split that
no per-side model trained on. Each method flags 1% of the same 3,993 ok sides
unless stated. Brackets are 95% bootstrap intervals over whole people or bots.
Locked and marked players were not used.

## Design, fixed before the first measurement
- **Examples:** TCEC sides and 2400+ bots against Lichess sides, ok development players and the bots' human opponents. The opponents share their games with the bots, so the game itself cannot tell the two labels apart.
- **Inputs:** played quality minus what people usually play in that kind of position (a residual). Not inputs: rating, rating gap, clock, game length, minimum, maximum, last evaluation. The position after the player's last move is never read.
- **Splits:** the game models' held-out games stay held out. The rest is out of fold by player trio or bot. A person in the tested fold trains nothing (213 people met several bots). 923 history sides whose game is also in the dataset are left out, and so are the dataset games of locked players (177, of which 48 held out).
- **One gap, found later:** 192 history games were played between two ordinary players in different folds, so one side trains while the other is tested. Both are labelled human and nobody is scored by a model trained on their own moves. Leaving their 54 sides out of the 3,993 that set the cutoff moves the bot, opponent and simulated-help results of the current version by 0.2 points at most; the models were not retrained without them.
- **Never trained on simulated help,** so that test cannot be passed by learning how the simulation is made.

## 1. How much should the few bot games count? (XGBoost only)

| Bots' share of the engine class | 0% | 10% | 25% | 50% |
| --- | --- | --- | --- | --- |
| Bot sides caught | 15.3% | 28.6% | 33.3% | 35.0% |
| Bots' opponents flagged | 11.7% | 11.2% | 10.2% | 8.2% |
| Ok sides with a 400+ edge flagged | 0.6% | 1.8% | 2.2% | 3.1% |
| Bots with a 400+ edge, against such ok sides | 18.3% | 23.5% | 19.0% | 19.3% |
| TCEC sides at 1% of dataset human sides | 82.6% | 81.1% | 76.0% | 67.1% |
| Simulated, 100 / 60 / 30% | 37.2 / 12.8 / 3.7 | 39.0 / 12.0 / 3.5 | 39.0 / 11.2 / 3.2 | 36.5 / 9.0 / 2.7 |

- Cutoffs here come from all 51,055 ok sides, so the numbers differ a little from those below.
- **50% was the first guess and was wrong.** Its extra bots come from learning how favourites play: the flagged share of ok favourites rises with it. On the held-out split it caught only 47.8% of engine games at 0.33%.
- **Decision:** 10%. It was picked on the same out-of-fold sides that are reported below, so those numbers are slightly optimistic. The held-out split played no part in the choice, although the 50% version had been measured on it.

## 2. Before and after

| At 1% of ok sides flagged | Game consensus (before) | **Side consensus (after)** | `side_scorer.py` |
| --- | --- | --- | --- |
| Bot scores above its own opponent, 2,189 games | 50.0% by design | **79.6% (74.3-84.4)** | 71.4% (65.7-76.7) |
| Bots' human opponents flagged | 47.4% (43.0-53.5) | **13.3% (10.1-16.6)** | 14.4% (11.4-17.3) |
| Ok sides with a 400+ edge flagged | 10.1% (9.0-11.2) | **2.1% (1.6-2.6)** | 1.6% (1.1-2.1) |
| Simulated help, 100% of moves | 3.0% (2.5-4.1) | **36.5% (30.8-41.1)** | 62.1% (57.0-65.1) |
| Simulated help, 60% | 1.9% (1.4-2.5) | **11.9% (9.3-14.6)** | 23.1% (18.8-26.0) |
| Simulated help, 30% | 1.3% (1.0-1.9) | **3.4% (2.3-4.8)** | 6.0% (4.2-7.4) |
| Bot sides (2,268, 115 bots) | 47.4% (40.9-55.8) | **35.3% (26.6-44.6)** | 25.4% (18.6-31.9) |
| Bot sides with a 400+ edge, cutoff from such ok sides | 25.6% (20.2-33.1) | **25.5% (19.0-32.0)** | 22.7% (17.0-28.6) |

| Held-out split, 11,015 human and 9,027 engine games | Game consensus | **Side consensus** |
| --- | --- | --- |
| Engine games caught at 0.33% of human games flagged | 90.99% (87.8-92.7) | **75.35% (70.8-78.3)** |
| The same at 1% | 96.24% (95.2-96.7) | **87.12% (85.0-88.5)** |
| At the saved cutoffs: engine games caught, human games flagged | 90.99%, 0.33% | **78.59%, 0.47%** |

- A game counts as flagged when either side is. At the saved cutoffs both sides are caught in 60.8% of engine games.

### What got worse
- **The original task:** 12.3 to 19.6 points fewer engine games caught at 0.33%. Averaging both sides' scores gives 83.5%, so about half of the loss is judging each player on half of the evidence, and the rest is mostly the removed game-type clues.
- **Bot sides:** 4.8 to 21.6 points fewer. Against people with the same rating edge the difference disappears (-8.3 to +5.7), so the old lead came from the rating gap.
- **Strong people:** 2.0% of ok sides rated 2400-2599 and 3.1% of those at 2600+ (486 sides) are flagged, against 0.1-0.5% below 2200. The models do not know the rating, so strong play looks a little like an engine's.

### What is not solved
- **Bots' opponents are still flagged at 13 times the 1% target.** `side_scorer.py` agrees (14.4%), and some of these accounts look like engines themselves (`player_model.md`, entry 21). How much is real help and how much is error is not known.
- **30% help is almost invisible in one game,** as for every method here.

## 3. What each part is worth (XGBoost)

| | Naive split | Naive, with bots | Residuals, dataset only | Kept |
| --- | --- | --- | --- | --- |
| Bot sides caught | 19.3% | 36.4% | 17.0% | 33.2% |
| Bot above its own opponent | 57.8% | 82.4% | 74.8% | 82.4% |
| Simulated help, 100% | 8.2% | 7.0% | 39.9% | 43.3% |
| Engine games at 0.33%, held out | 81.2% | 80.0% | 75.5% | 70.5% |

- **Splitting a game in two is not enough:** the naive version ranks a bot above its opponent little more often than a coin.
- **The bot games teach which side is the engine; the residuals carry over** to ordinary games where one player gets help. Either alone fails one of the tests.
- **XGBoost alone does better on 100% simulated help** than the consensus (2.2 to 11.6 points). Consensus is kept because it is the product's rule for few false accusations, but its gain here is small.

## 4. Why `side_scorer.py` stays
- It is clearly better at simulated help, and fairer to strong players, because it knows the rating and searches deeper. It needs the second-best move and a 50,000-node search, which the live pipeline does not have.
- The new models use only columns the live pipeline already sends, and catch more bots (3.3 to 17.1 points). They complement each other; combining them has not been tried.
