import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from collections import Counter


st.set_page_config(
    page_title="FIFA World Cup Predictor",
    page_icon="⚽",
    layout="wide"
)

# Load assets

model = joblib.load(
    "models/fifa_predictor.pkl"
)

label_encoder = joblib.load(
    "models/label_encoder.pkl"
)

team_stats = joblib.load(
    "models/team_stats.pkl"
)

teams = sorted(
    team_stats.keys()
)
def predict_match(home_team, away_team, verbose=True):

    home = team_stats[home_team]
    away = team_stats[away_team]

    match_features = pd.DataFrame([{
        'home_form': home['form'],
        'away_form': away['form'],

        'home_avg_goals_scored':
            home['avg_goals_scored'],

        'away_avg_goals_scored':
            away['avg_goals_scored'],

        'home_avg_goals_conceded':
            home['avg_goals_conceded'],

        'away_avg_goals_conceded':
            away['avg_goals_conceded'],

        'home_win_pct':
            home['win_pct'],

        'away_win_pct':
            away['win_pct'],

        'home_elo':
            home['elo'],

        'away_elo':
            away['elo'],

        'elo_difference':
            home['elo'] - away['elo'],

        'neutral': 1,

        'tournament_encoded': 0,

        'abs_elo_difference':
            abs(home['elo'] - away['elo']),

        'form_difference':
            abs(home['form'] - away['form']),
    }])

    probs = model.predict_proba(
        match_features
    )[0]

    classes = label_encoder.inverse_transform(
        [0, 1, 2]
    )

    result = dict(
        zip(classes, probs)
    )

    if verbose:
        print(f"{home_team} Win : {result['Home Win']*100:.1f}%")
        print(f"Draw         : {result['Draw']*100:.1f}%")
        print(f"{away_team} Win : {result['Away Win']*100:.1f}%")

        winner = max(result, key=result.get)

        print("\nPredicted Result:")
        print(winner)

    return result
def simulate_match(home_team, away_team):

    probs = predict_match(
        home_team,
        away_team,
        verbose=False
    )

    probabilities = np.array([
        probs["Home Win"],
        probs["Draw"],
        probs["Away Win"]
    ])

    probabilities = (
        probabilities /
        probabilities.sum()
    )

    outcomes = [
        "Home Win",
        "Draw",
        "Away Win"
    ]

    result = np.random.choice(
        outcomes,
        p=probabilities
    )

    return str(result)
def simulate_group(group):

    standings = {
        team: {
            "Pts": 0,
            "W": 0,
            "D": 0,
            "L": 0
        }
        for team in group
    }

    matches = []

    for i in range(len(group)):
        for j in range(i + 1, len(group)):

            home = group[i]
            away = group[j]

            result = simulate_match(
                home,
                away
            )

            matches.append(
                (home, away, result)
            )

            if result == "Home Win":

                standings[home]["Pts"] += 3
                standings[home]["W"] += 1

                standings[away]["L"] += 1

            elif result == "Away Win":

                standings[away]["Pts"] += 3
                standings[away]["W"] += 1

                standings[home]["L"] += 1

            else:

                standings[home]["Pts"] += 1
                standings[away]["Pts"] += 1

                standings[home]["D"] += 1
                standings[away]["D"] += 1

    standings_df = pd.DataFrame.from_dict(
        standings,
        orient="index"
    )

    standings_df.reset_index(
        inplace=True
    )

    standings_df.rename(
        columns={
            "index": "Team"
        },
        inplace=True
    )

    standings_df = standings_df.sort_values(
        "Pts",
        ascending=False
    )

    standings_df.reset_index(
        drop=True,
        inplace=True
    )

    return standings_df, matches
def simulate_knockout_match(
    team1,
    team2
):

    while True:

        result = simulate_match(
            team1,
            team2
        )

        if result == "Home Win":
            return team1

        elif result == "Away Win":
            return team2
def simulate_round(matches,verbose=False):

    winners = []

    for team1, team2 in matches:

        winner = simulate_knockout_match(
            team1,
            team2
        )

        winners.append(winner)
        if verbose:
            print(
                f"{team1} vs {team2} -> {winner}"
            )

    return winners
def simulate_world_cup(verbose=False):

    groups = {

        "A": [
            "Argentina",
            "Netherlands",
            "Japan",
            "Canada"
        ],

        "B": [
            "Brazil",
            "Portugal",
            "Morocco",
            "Mexico"
        ],

        "C": [
            "France",
            "England",
            "Croatia",
            "Switzerland"
        ],

        "D": [
            "Spain",
            "Germany",
            "Belgium",
            "Denmark"
        ],

        "E": [
            "Italy",
            "Uruguay",
            "Ecuador",
            "Iran"
        ],

        "F": [
            "Colombia",
            "United States",
            "Poland",
            "Australia"
        ],

        "G": [
            "South Korea",
            "Serbia",
            "Turkey",
            "Nigeria"
        ],

        "H": [
            "Senegal",
            "Ukraine",
            "Austria",
            "Scotland"
        ]
    }

    group_tables = {}

    group_winners = {}
    group_runners_up = {}

    # GROUP STAGE

    for group_name, teams in groups.items():

        table, _ = simulate_group(
            teams
        )

        group_tables[group_name] = table

        group_winners[group_name] = (
            table.iloc[0]["Team"]
        )

        group_runners_up[group_name] = (
            table.iloc[1]["Team"]
        )

        if verbose:

            print(f"\n=== GROUP {group_name} ===")
            print(table)

    # ROUND OF 16

    round_of_16 = [

        (
            group_winners["A"],
            group_runners_up["B"]
        ),

        (
            group_winners["B"],
            group_runners_up["A"]
        ),

        (
            group_winners["C"],
            group_runners_up["D"]
        ),

        (
            group_winners["D"],
            group_runners_up["C"]
        ),

        (
            group_winners["E"],
            group_runners_up["F"]
        ),

        (
            group_winners["F"],
            group_runners_up["E"]
        ),

        (
            group_winners["G"],
            group_runners_up["H"]
        ),

        (
            group_winners["H"],
            group_runners_up["G"]
        )
    ]

    quarter_finalists = simulate_round(
        round_of_16,
        verbose=False
    )

    # QUARTER FINALS

    quarter_finals = [

        (
            quarter_finalists[0],
            quarter_finalists[1]
        ),

        (
            quarter_finalists[2],
            quarter_finalists[3]
        ),

        (
            quarter_finalists[4],
            quarter_finalists[5]
        ),

        (
            quarter_finalists[6],
            quarter_finalists[7]
        )
    ]

    semi_finalists = simulate_round(
        quarter_finals,
        verbose=False
    )

    # SEMI FINALS

    semi_finals = [

        (
            semi_finalists[0],
            semi_finalists[1]
        ),

        (
            semi_finalists[2],
            semi_finalists[3]
        )
    ]

    finalists = simulate_round(
        semi_finals,
        verbose=False
    )

    champion = simulate_knockout_match(
        finalists[0],
        finalists[1]
    )

    if verbose:

        print("\n🏆 FINAL")
        print(
            f"{finalists[0]} vs {finalists[1]}"
        )

        print(
            f"\n🏆 CHAMPION: {champion}"
        )

    return {

        "champion": champion,

        "group_tables": group_tables,

        "round_of_16": round_of_16,

        "quarter_finals": quarter_finals,

        "semi_finals": semi_finals,

        "finalists": finalists

    }

def monte_carlo_world_cup(
    simulations=100
):

    champions = []

    progress_bar = st.progress(0)
    status_text = st.empty()

    for i in range(simulations):

        tournament = simulate_world_cup(
            verbose=False
        )

        champions.append(
            tournament["champion"]
        )

        progress = (i + 1) / simulations

        progress_bar.progress(progress)

        status_text.text(
            f"Simulation {i+1}/{simulations}"
        )

    results = Counter(
        champions
    )

    df = pd.DataFrame(
        results.items(),
        columns=[
            "Team",
            "Wins"
        ]
    )

    df["Probability"] = (
        df["Wins"]
        / simulations
    ) * 100

    df["Probability"] = (
        df["Probability"]
        .round(2)
    )

    df = df.sort_values(
        "Probability",
        ascending=False
    )

    progress_bar.empty()
    status_text.empty()

    return df.reset_index(
        drop=True
    )
# ==========================================
# STREAMLIT UI
# ==========================================

st.set_page_config(
    page_title="FIFA World Cup Predictor",
    page_icon="⚽",
    layout="wide"
)

teams = sorted(team_stats.keys())

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("⚽ FIFA Predictor")

    st.markdown("""
    ### Features

    ✅ Match Prediction

    ✅ XGBoost Classifier

    ✅ Elo Ratings

    ✅ World Cup Simulation

    ✅ Monte Carlo Analysis
    """)

    st.divider()

    st.markdown("""
    ### Tech Stack

    - Python
    - XGBoost
    - Pandas
    - Streamlit
    """)

# ==========================================
# HEADER
# ==========================================

st.title("⚽ FIFA World Cup Predictor")

st.markdown("""
### Predict football matches using Machine Learning, Elo Ratings and Monte Carlo Simulation
""")

st.divider()

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "🌍 Teams",
        len(team_stats)
    )

with col2:
    st.metric(
        "🤖 Model",
        "XGBoost"
    )

with col3:
    st.metric(
        "🏆 Max Sims",
        "500"
    )

st.divider()

# ==========================================
# TABS
# ==========================================

tab1, tab2, tab3 = st.tabs(
    [
        "⚽ Match Predictor",
        "🏆 World Cup Simulator",
        "📊 Monte Carlo Analysis"
    ]
)

# ==========================================
# MATCH PREDICTOR
# ==========================================
with tab1:

    st.subheader(
        "Match Prediction"
    )

    col1, col2 = st.columns(2)

    with col1:

        home_team = st.selectbox(
            "🏠 Home Team",
            teams
        )

    with col2:

        away_team = st.selectbox(
            "✈️ Away Team",
            teams,
            index=1
        )

    # ==================================
    # TEAM COMPARISON
    # ==================================

    if home_team != away_team:

        home_stats = team_stats[home_team]
        away_stats = team_stats[away_team]

        st.subheader(
            "Team Comparison"
        )

        c1, c2 = st.columns(2)

        with c1:

            st.markdown(
                f"### {home_team}"
            )

            st.metric(
                "Elo Rating",
                f"{home_stats['elo']:.0f}"
            )

            st.metric(
                "Form",
                f"{home_stats['form']*100:.1f}%"
            )

            st.metric(
                "Avg Goals Scored",
                f"{home_stats['avg_goals_scored']:.2f}"
            )

            st.metric(
                "Win %",
                f"{home_stats['win_pct']*100:.1f}%"
            )

        with c2:

            st.markdown(
                f"### {away_team}"
            )

            st.metric(
                "Elo Rating",
                f"{away_stats['elo']:.0f}"
            )

            st.metric(
                "Form",
                f"{away_stats['form']*100:.1f}%"
            )

            st.metric(
                "Avg Goals Scored",
                f"{away_stats['avg_goals_scored']:.2f}"
            )

            st.metric(
                "Win %",
                f"{away_stats['win_pct']*100:.1f}%"
            )

    # ==================================
    # PREDICTION
    # ==================================

    if home_team == away_team:

        st.warning(
            "Please select two different teams."
        )

    else:

        if st.button(
            "⚽ Predict Match",
            use_container_width=True,
            type="primary"
        ):

            probs = predict_match(
                home_team,
                away_team,
                verbose=False
            )

            winner = max(
                probs,
                key=probs.get
            )

            if winner == "Home Win":

                st.success(
                    f"🏆 Predicted Winner: {home_team}"
                )

            elif winner == "Away Win":

                st.success(
                    f"🏆 Predicted Winner: {away_team}"
                )

            else:

                st.info(
                    "🤝 Predicted Result: Draw"
                )

            st.markdown(
                f"## {home_team} 🆚 {away_team}"
            )

            c1, c2, c3 = st.columns(3)

            with c1:

                st.metric(
                    f"{home_team} Win",
                    f"{probs['Home Win']*100:.1f}%"
                )

            with c2:

                st.metric(
                    "Draw",
                    f"{probs['Draw']*100:.1f}%"
                )

            with c3:

                st.metric(
                    f"{away_team} Win",
                    f"{probs['Away Win']*100:.1f}%"
                )

            chart_df = pd.DataFrame({

                "Outcome": [
                    home_team,
                    "Draw",
                    away_team
                ],

                "Probability": [
                    probs["Home Win"] * 100,
                    probs["Draw"] * 100,
                    probs["Away Win"] * 100
                ]

            })

            st.bar_chart(
                chart_df.set_index(
                    "Outcome"
                )
            )

# ==========================================
# SINGLE WORLD CUP
# ==========================================

with tab2:

    st.subheader(
        "Single World Cup Simulation"
    )

    if st.button(
        "🏆 Simulate World Cup",
        use_container_width=True,
        type="primary"
    ):

        tournament = simulate_world_cup()

        st.success(
            f"🏆 CHAMPION: {tournament['champion']}"
        )

        st.divider()

        st.header(
            "Group Stage"
        )

        groups = list(
            tournament["group_tables"].items()
        )

        for i in range(0, len(groups), 2):

            col1, col2 = st.columns(2)

            with col1:

                group_name, table = groups[i]

                st.markdown(
                    f"### Group {group_name}"
                )

                st.dataframe(
                    table,
                    use_container_width=True,
                    hide_index=True
                )

            if i + 1 < len(groups):

                with col2:

                    group_name, table = groups[i + 1]

                    st.markdown(
                        f"### Group {group_name}"
                    )

                    st.dataframe(
                        table,
                        use_container_width=True,
                        hide_index=True
                    )

        st.divider()

        st.header(
            "Knockout Stage"
        )

        st.subheader(
            "Round of 16"
        )

        for match in tournament[
            "round_of_16"
        ]:

            st.info(
                f"{match[0]} ⚔️ {match[1]}"
            )

        st.subheader(
            "Quarter Finals"
        )

        for match in tournament[
            "quarter_finals"
        ]:

            st.info(
                f"{match[0]} ⚔️ {match[1]}"
            )

        st.subheader(
            "Semi Finals"
        )

        for match in tournament[
            "semi_finals"
        ]:

            st.info(
                f"{match[0]} ⚔️ {match[1]}"
            )

        st.subheader(
            "Final"
        )

        st.success(
            f"{tournament['finalists'][0]} 🆚 {tournament['finalists'][1]}"
        )

# ==========================================
# MONTE CARLO
# ==========================================

with tab3:

    st.subheader(
        "Monte Carlo World Cup Analysis"
    )

    st.info(
        "Higher simulations improve stability but take longer to run."
    )

    simulations = st.slider(
        "Number of Simulations",
        min_value=10,
        max_value=500,
        value=100,
        step=10
    )

    if st.button(
        "📊 Run Analysis",
        use_container_width=True,
        type="primary"
    ):

        results = monte_carlo_world_cup(
            simulations
        )

        st.success(
            "Simulation Complete!"
        )

        st.dataframe(
            results,
            use_container_width=True,
            hide_index=True
        )

        st.subheader(
            "Top Championship Probabilities"
        )

        fig, ax = plt.subplots(
            figsize=(10, 5)
        )

        top10 = results.head(10)

        ax.bar(
            top10["Team"],
            top10["Probability"]
        )

        ax.set_ylabel(
            "Win Probability (%)"
        )

        ax.set_xlabel(
            "Team"
        )

        plt.xticks(
            rotation=45
        )

        plt.tight_layout()

        st.pyplot(fig)

print(team_stats["Argentina"])
print(team_stats["France"])
print(team_stats["Austria"])