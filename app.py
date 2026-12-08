"""
Name: app.py
Author: Shreeya Adhikari
Description: Streamlit app for browsing our models' predictions on the test seasons (2024-25 and 2025-26).
It reads the files models/evaluate.py saves to models/output/, so no model runs here.

Usage: python -m streamlit run app.py   (run models/evaluate.py first)
"""

# import libraries
from pathlib import Path

import pandas as pd
import streamlit as st

# global variables
ROOT = Path(__file__).parent
OUT_DIR = ROOT / "models" / "output"
TEAMS = ROOT / "data" / "cleaned_data" / "teams.parquet"

# the three methods, and the column in test_predictions.csv with each one's home win probability
MODELS = {"Bayesian": "p_bayes", "LSTM": "p_lstm", "MLP": "p_mlp"}

MODEL_NAMES = {
    "Home team": "Always pick the home team (baseline)",
    "Logistic": "Logistic regression (baseline)",
}
SPLIT_NAMES = {"test": "Test (2024-25 and 2025-26)", "val": "Validation (2022-23 and 2023-24)"}


@st.cache_data
def load_teams():
    teams = pd.read_parquet(TEAMS)
    teams["abbrev"] = teams.abbrev.str.strip()
    teams["full_name"] = teams.city + " " + teams.name
    return teams.set_index("team_id")


@st.cache_data
def load_games():
    """Test games with team names, season and whether each model picked the winner."""
    games = pd.read_csv(OUT_DIR / "test_predictions.csv", parse_dates=["game_date"])
    teams = load_teams()
    games["home"] = games.home_id.map(teams.abbrev)
    games["away"] = games.away_id.map(teams.abbrev)
    games["winner"] = games.home.where(games.home_win == 1, games.away)

    # the season is digits 2-3 of the game ID (see data_cleaning.py)
    season = games.game_id.astype(str).str[1:3].astype(int) + 2000
    games["season"] = season.astype(str) + "-" + (season + 1).astype(str).str[2:]

    for name, col in MODELS.items():
        games[f"{name}_correct"] = (games[col] > 0.5) == (games.home_win == 1)
    return games


@st.cache_data
def load_metrics():
    metrics = pd.read_csv(OUT_DIR / "metrics.csv")
    metrics["model"] = metrics.model.replace(MODEL_NAMES)
    metrics["accuracy"] *= 100
    return metrics


def pct(label, help=None):
    return st.column_config.NumberColumn(label, format="%.1f%%", help=help)


def model_comparison():
    st.write("Every model was trained on 2004-05 through 2021-22 and tuned on 2022-23 and 2023-24. "
             "The test seasons were never used in training.")
    split = st.radio("Seasons", list(SPLIT_NAMES), format_func=SPLIT_NAMES.get, horizontal=True)

    table = load_metrics()
    table = table[table.split == split].sort_values("log_loss")
    st.dataframe(
        table[["model", "games", "accuracy", "log_loss", "brier", "auc"]],
        hide_index=True,
        column_config={
            "model": "Model",
            "games": "Games",
            "accuracy": pct("Accuracy", "How often the model's favorite won"),
            "log_loss": st.column_config.NumberColumn("Log loss", format="%.4f",
                                                      help="Quality of the probabilities. Lower is better"),
            "brier": st.column_config.NumberColumn("Brier score", format="%.4f",
                                                   help="Average squared error of the probabilities. Lower is better"),
            "auc": st.column_config.NumberColumn("AUC", format="%.3f",
                                                 help="How well the model ranks games. 0.5 is a coin flip"),
        },
    )

    st.subheader("Calibration")
    st.write("When a model says the home team has a 70% chance, the home team should win about 70% of those games. "
             "Points close to the dashed line mean the probabilities can be taken at face value.")
    st.image(str(OUT_DIR / "calibration.png"), width=520)


def game_explorer():
    games = load_games()
    teams = load_teams()

    col_season, col_team, col_date = st.columns(3)
    season = col_season.selectbox("Season", ["All seasons"] + sorted(games.season.unique()))
    team = col_team.selectbox("Team", ["All teams"] + sorted(teams.full_name))
    day = col_date.date_input("Date", value=None, min_value=games.game_date.min(), max_value=games.game_date.max())

    view = games
    if season != "All seasons":
        view = view[view.season == season]
    if team != "All teams":
        team_id = teams.index[teams.full_name == team][0]
        view = view[(view.home_id == team_id) | (view.away_id == team_id)]
    if day is not None:
        view = view[view.game_date.dt.date == day]

    if view.empty:
        st.info("No games match these filters.")
        return

    st.write(f"**{len(view)} games.** How often each model picked the winner:")
    for col, name in zip(st.columns(len(MODELS)), MODELS):
        col.metric(name, f"{view[f'{name}_correct'].mean():.1%}")

    table = view.sort_values("game_date").assign(
        date=view.game_date.dt.date,
        right=view[[f"{name}_correct" for name in MODELS]].sum(axis=1).astype(str) + f" of {len(MODELS)}",
        **{name: view[col] * 100 for name, col in MODELS.items()},
    )
    st.dataframe(
        table[["date", "away", "home", "winner", *MODELS, "right"]],
        hide_index=True,
        column_config={
            "date": "Date",
            "away": "Away",
            "home": "Home",
            "winner": "Winner",
            **{name: pct(name, f"{name} model's chance that the home team wins") for name in MODELS},
            "right": "Models right",
        },
    )
    st.caption("Model columns are each model's chance that the home team wins. Above 50% means it picked the home team.")


def team_view():
    games = load_games()
    teams = load_teams()

    rows = []
    for team_id, team in teams.iterrows():
        mine = games[(games.home_id == team_id) | (games.away_id == team_id)]
        rows.append({
            "team": team.full_name,
            "games": len(mine),
            "wins": int(((mine.home_id == team_id) == (mine.home_win == 1)).sum()),
            **{name: mine[f"{name}_correct"].mean() * 100 for name in MODELS},
        })
    table = pd.DataFrame(rows)
    table["average"] = table[list(MODELS)].mean(axis=1)

    st.write("How often each model picked the winner in each team's games, across both test seasons. "
             "Teams at the top were the hardest to predict.")
    st.dataframe(
        table.sort_values("average"),
        hide_index=True,
        column_config={
            "team": "Team",
            "games": "Games",
            "wins": "Wins",
            **{name: pct(name) for name in MODELS},
            "average": pct("Average"),
        },
    )


def main():
    st.set_page_config(page_title="NBA Game Predictions", layout="wide")
    st.title("Predicting NBA Games")
    st.write("Three models predict the chance that the home team wins: a Bayesian rating model, an LSTM and an MLP. "
             "Everything here is from the 2024-25 and 2025-26 seasons, which the models never saw during training.")

    tab_models, tab_games, tab_teams = st.tabs(["Model comparison", "Game explorer", "Team view"])
    with tab_models:
        model_comparison()
    with tab_games:
        game_explorer()
    with tab_teams:
        team_view()


if __name__ == "__main__":
    main()
