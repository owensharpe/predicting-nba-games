# Predicting NBA Games

## Group 9: Shreeya Adhikari, Claire Hendershot & Owen Sharpe

## Course: DS 4420, Fall 2026

We predict whether the home team wins an NBA game from each team's recent games and pre-game context, using three methods: an LSTM, a Bayesian rating model and an MLP.

### Data Origination & Preprocessing

Our data comes from the free and open-source [Kaggle dataset](https://www.kaggle.com/datasets/eoinamoore/historical-nba-data-and-player-box-scores/data) by Eoin A. Moore. All credit goes to him for developing and simplifying the data. The dataset has nine files, and we use four of them:

| File                           | Contents                                                              | Used |
| ------------------------------ | --------------------------------------------------------------------- | ---- |
| `Games.csv`                    | Every game: home and away teams, scores, arena and attendance         | Yes  |
| `TeamStatisticsExtended.csv`   | Team box scores with advanced stats, from 1996-97 on                  | Yes  |
| `TeamHistories.csv`            | Franchise names, relocations and expansions                           | Yes  |
| `LeagueSchedule26_27.csv`      | The 2026-27 schedule                                                  | Yes  |
| `TeamStatistics.csv`           | Basic team box scores for every game in NBA history                   | No   |
| `PlayerStatistics.csv`         | Player box scores for every game in NBA history                       | No   |
| `PlayerStatisticsExtended.csv` | Player box scores with advanced stats, from 1996-97 on                | No   |
| `PlayByPlay.parquet`           | Play-by-play for almost every game since 1996-97                      | No   |
| `Players.csv`                  | Player height, weight and position                                    | No   |

### Reproducing the data

```bash
pip install kagglehub numpy pandas pyarrow
python data/data_pulling.py    # downloads version 520 into data/raw_data/v520/
python data/data_cleaning.py   # builds the tables in data/cleaned_data/
```

Raw data is not committed, since `data/raw_data/` is in `.gitignore`. The cleaned tables are committed, so you only need to run these scripts to change the cleaning. To use a newer version of the dataset, set `DATA_VERSION` in `data_pulling.py` and `RAW_VERSION` in `data_cleaning.py` to the same number.

### Cleaning decisions

We use 2004-05 through 2025-26. 2004-05 is the first season with 30 teams. Seasons are labeled by start year, so `season = 2024` means 2024-25.

We keep regular season, play-in, playoff and NBA Cup final games. Preseason and All-Star games are dropped. Both the game type and the season are read from the game ID. The first digit is the type (2 regular season, 4 playoffs, 5 play-in, 6 Cup final), and the next two digits are the season. We use the ID instead of the dataset's `gameType` labels because the labels are inconsistent (e.g., the Cup is spelled three different ways, and one Cup final is labeled "Regular Season"). We use the ID instead of the date because the 2020 bubble playoffs ran into October.

A game is neutral if it was played away from the home team's usual arenas. An arena counts as a team's home if it hosted at least 5 of that team's home games in some season. This rule handles arena renames, which give the same building a new ID partway through a season. International games, the Las Vegas Cup games and the Spurs' games in Austin all get flagged. Most seasons have between 0 and 8 neutral games.

Every game from the 2019-20 restart in Orlando, July 30, 2020 onward, is flagged both `bubble` and `neutral`.

Rest days and back-to-backs are computed from each team's schedule within a season. They're known before tip-off, so they're safe to use as features.

Each franchise keeps one team ID through relocations and renames. `teams.parquet` maps those IDs to indices 0 to 29 for the models.

### Splits

| Split   | Seasons            |
| ------- | ------------------ |
| `train` | 2004-05 to 2021-22 |
| `val`   | 2022-23 to 2023-24 |
| `test`  | 2024-25 to 2025-26 |
| `live`  | 2026-27 onward     |

The split is stored as a column in `games` and `team_games`. To change it, edit `SPLITS` in `data_cleaning.py` and rerun.

### Known data issues

Seven 2024-25 games are missing. The season has 1,223 of its 1,230 regular season games. Two are 0-0 placeholders in every source file: Jazz vs. Wizards on March 19, 2025, and Spurs vs. Magic on April 1, 2025. The other five game IDs don't appear in the source at all. Eleven teams show 80 or 81 games as a result, and their rest days run long around the gaps. The missing IDs are 22400524, 22400532, 22400537, 22400538, 22400617, 22400627 and 22400988.

The 2023-24 and 2024-25 Cup finals have no team stats. The final doesn't count in official statistics. Both games keep their scores, and their stat columns are empty.

Offensive rebound percentage is recomputed, since the source is missing it for about 15% of rows from 2004-05 through 2016-17, and it appears to count team rebounds after that. We compute `orb_pct` for every season with the standard four-factors definition: offensive rebounds / (offensive rebounds + opponent defensive rebounds). On the 51,709 rows where both exist, ours has a 0.926 correlation with the source and averages 0.249 against the source's 0.289.

Arena names and cities are blank before 2025-26. Arena IDs exist for every season, and those are what the neutral flag uses.

The 2012-13 Celtics vs. Pacers game was canceled after the Boston Marathon bombing and never made up. This is not a data error.

### LSTM model

```bash
pip install torch pandas pyarrow scikit-learn matplotlib
python models/lstm.py        # trains, early-stops on val log loss, saves models/output/lstm.pt
```

Each game's input is the home team's and the away team's last K games (default 10) from `team_games`, plus pre-game context: rest days, back-to-backs, neutral site and playoffs. One shared LSTM encodes both teams, and a dense head outputs the home win probability. Each timestep also carries the opponent's average net rating over its previous K games, so wins over good teams count for more. Features are standardized with train-split statistics only. Sequences run across seasons, so only each team's first K games of 2004-05 are dropped.

We have `evaluate.py` compare the LSTM with two baselines. Those two baselines are always picking the home team, and logistic regression on each team's averages over the same K games. It reports accuracy, log loss, Brier score and AUC.

Hyperparameters are command-line flags on `lstm.py`, for example `python models/lstm.py --k 15 --hidden 128`. Tune them on val and leave test for the final comparison.

| Flag             | Default | Meaning                                              |
| ---------------- | ------- | ---------------------------------------------------- |
| `--k`            | 10      | Past games per team                                  |
| `--hidden`       | 64      | LSTM hidden size                                     |
| `--dropout`      | 0.3     | Dropout in the dense head                            |
| `--lr`           | 1e-3    | Adam learning rate                                   |
| `--weight_decay` | 1e-4    | Adam weight decay                                    |
| `--epochs`       | 100     | Maximum epochs                                       |
| `--patience`     | 5       | Epochs without a better val log loss before stopping |

### Bayesian model

```bash
pip install numpy pandas pyarrow
python models/bayes.py       # predicts every game day by day, saves models/output/bayes_predictions.csv
```

Each game's margin (home points minus away points) is modeled as:

```math
\text{margin} = h \cdot \text{home} + \text{rating}_{\text{home}} - \text{rating}_{\text{away}} + c_1 \cdot \text{b2b} + c_2 \cdot \text{rest} + \varepsilon, \qquad \varepsilon \sim N(0, \sigma^2)
```

`home` is 1 (0 at neutral sites), `b2b` is the home team's back-to-back flag minus the away team's (-1, 0 or 1), and `rest` is the home team's rest days minus the away team's (each capped at 7), divided by 7.

The coefficients get Gaussian priors, `h ~ N(3, 2²)`, each team rating `~ N(0, 5²)` and `c1, c2 ~ N(0, 2²)`, and the Gaussian posterior is updated after each game day. Each game day adds `drift` variance to the ratings so they can move during a season, and each offseason shrinks them toward 0 by `rho` and adds `tau`² variance. Every game is predicted from only the games played before it, and the home win probability is `P(margin > 0)`.

`evaluate.py` scores the Bayesian model on the same val and test games as the LSTM and the two baselines. Hyperparameters are command-line flags on `bayes.py`, for example `python models/bayes.py --rho 0.8`. The defaults are set from prior beliefs rather than tuned.

| Flag      | Default | Meaning                                                  |
| --------- | ------- | -------------------------------------------------------- |
| `--sigma` | 12      | σ, the standard deviation of a game's margin in points   |
| `--rho`   | 0.7     | Share of each team's rating carried into the next season |
| `--tau`   | 2       | Standard deviation added to each rating every offseason  |
| `--drift` | 0.06    | Variance added to each rating every game day             |

### MLP model

```bash
pip install torch pandas pyarrow scikit-learn
python models/mlp.py         # trains, early-stops on val log loss, saves models/output/mlp.pt and mlp_predictions.csv
```
Our MLP is a feed-forward network with two hidden layers (64 and 32 units, ReLU, dropout) that outputs the home win probability. Its inputs are the logistic baseline's (each team's averages over its last K games, default 10) plus the LSTM's pre-game context. Inputs are standardized with train-split statistics only, and it uses the same games, splits, seed and early stopping as the LSTM.

The MLP sits between the two other models. Comparing it with logistic regression shows whether a non-linear model helps, and comparing the LSTM with it shows whether the order of a team's recent games matters beyond their averages.

Hyperparameters are constants at the top of `mlp.py`. These are `K = 10`, `HIDDEN = [64, 32]`, `DROPOUT = 0.3`, `LR = 1e-3`, `WEIGHT_DECAY = 1e-4`, `BATCH_SIZE = 256`, `MAX_EPOCHS = 100` and `PATIENCE = 5`. A few settings were tried on val and all landed within 0.001 log loss of each other, so we kept the defaults.

### Running all the models

`evaluate.py` needs the outputs of all three models, so run them first:

```bash
python models/lstm.py
python models/bayes.py
python models/mlp.py
python models/evaluate.py    # writes metrics.csv, test_predictions.csv and calibration.png with every model
```

### App

```bash
pip install streamlit
python -m streamlit run app.py
```

The app shows the models' predictions on the test seasons. It reads `models/output/`, so run `models/evaluate.py` first. Its tabs compare the models' metrics, list every test game with each model's prediction and the result, and show which teams were hardest to predict.

## Tables

All tables are saved as Parquet in `data/cleaned_data/`.

### `games.parquet`

One row per game and 28,375 rows.

| Column                             | Description                                                                                    |
| ---------------------------------- | ---------------------------------------------------------------------------------------------- |
| `game_id`                          | NBA game ID                                                                                    |
| `game_date`                        | Date of the game, Eastern time                                                                 |
| `season`                           | Season start year                                                                              |
| `split`                            | `train`, `val`, `test` or `live`                                                               |
| `game_type`                        | `regular`, `playin`, `playoffs` or `cup_final`                                                 |
| `home_id`, `away_id`               | Team IDs                                                                                       |
| `home_idx`, `away_idx`             | Model indices 0 to 29, from `teams.parquet`                                                    |
| `home_score`, `away_score`         | Final scores                                                                                   |
| `margin`                           | `home_score` minus `away_score`                                                                |
| `home_win`                         | 1 if the home team won                                                                         |
| `home_rest_days`, `away_rest_days` | Days off before this game. 0 means a back-to-back. Empty for a team's first game of the season |
| `neutral`                          | Played away from the home team's usual arenas                                                  |
| `bubble`                           | Played in the 2020 Orlando bubble                                                              |
| `overtime`                         | Went to overtime                                                                               |
| `attendance`                       | Reported attendance                                                                            |
| `arena_id`                         | Arena ID from the source                                                                       |

### `team_games.parquet`

Two rows per game, one from each team's side, and 56,750 rows. It shares `game_id`, `game_date`, `season`, `split`, `game_type`, `neutral` and `bubble` with `games`.

Everything from `win` onward is a result of the game. Only use it through features built from earlier games. The columns before `win` are known before tip-off.

| Column                                                 | Description                                                       |
| ------------------------------------------------------ | ----------------------------------------------------------------- |
| `team_id`, `opp_id`                                    | This team and its opponent                                        |
| `home`                                                 | 1 if this team was the listed home team                           |
| `game_num`                                             | This team's nth game of the season, counting all kept game types  |
| `rest_days`, `back_to_back`                            | Days off before this game, and whether that's 0                   |
| `win`, `pts`, `opp_pts`, `margin`                      | The result from this team's side                                  |
| `poss`, `pace`                                         | Possessions, and possessions per 48 minutes                       |
| `off_rtg`, `def_rtg`, `net_rtg`                        | Points scored and allowed per 100 possessions, and the difference |
| `efg`, `tov_pct`, `orb_pct`, `ft_rate`                 | This team's four factors, as decimals                             |
| `opp_efg`, `opp_tov_pct`, `opp_orb_pct`, `opp_ft_rate` | The opponent's four factors, as decimals                          |
| `three_pa_rate`                                        | Share of field goal attempts that were threes                     |
| `ts_pct`                                               | True shooting percentage                                          |
| `minutes`                                              | Team minutes: 240 in regulation, plus 25 per overtime             |

### `teams.parquet`

One row per franchise and 30 rows.

| Column                   | Description                         |
| ------------------------ | ----------------------------------- |
| `team_idx`               | Model index, 0 to 29                |
| `team_id`                | NBA team ID                         |
| `city`, `name`, `abbrev` | Current city, name and abbreviation |

### `schedule.parquet`

Upcoming 2026-27 games in the same format as `games.parquet`, without results, at 1,207 rows. Cup knockout games are listed before the teams are known, so their team columns are empty. The NBA adds the remaining Cup-dependent games in December, so the schedule needs a fresh pull before live predictions.
