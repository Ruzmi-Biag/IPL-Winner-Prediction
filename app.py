
import streamlit as st
import pandas as pd
import os

from train_model import model

# Page configuration
st.set_page_config(
    page_title="IPL Winner Prediction",
    page_icon="🏏",
    layout="centered"
)

# Main heading
st.title("🏏 IPL WINNING TEAM PREDICTION")

st.subheader("Machine Learning Based Prediction System")

st.write(
    "Predict the possible winner of an IPL match "
    "using historical match data."
)

st.divider()

# Load team and venue CSV files
teams = pd.read_csv("dataset/teams.csv")["team"].tolist()

venues = pd.read_csv("dataset/venues.csv")["venue"].tolist()

# Team selection
st.header("Match Details")

team1 = st.selectbox(
    "Select First Team",
    teams
)

available_teams = [
    team for team in teams if team != team1
]

team2 = st.selectbox(
    "Select Second Team",
    available_teams
)

# Venue selection
venue = st.selectbox(
    "Select Match Venue",
    venues
)

# Toss information
toss_winner = st.selectbox(
    "Select Toss Winner",
    [team1, team2]
)

toss_decision = st.selectbox(
    "Select Toss Decision",
    ["bat", "field"]
)

st.divider()

# Prediction button
if st.button("🏆 PREDICT WINNER", use_container_width=True):

    # Prepare input data
    input_data = pd.DataFrame([{
        "team1": team1,
        "team2": team2,
        "venue": venue,
        "toss_winner": toss_winner,
        "toss_decision": toss_decision
    }])

    # Calculate probabilities
    probabilities = model.predict_proba(input_data)[0]

    classes = model.classes_

    team1_probability = 0
    team2_probability = 0

    for i, team in enumerate(classes):

        if team == team1:
            team1_probability = probabilities[i]

        elif team == team2:
            team2_probability = probabilities[i]

    # Normalize probabilities for selected teams
    total = team1_probability + team2_probability

    if total == 0:
        st.error("Unable to calculate prediction.")
    else:

        team1_probability /= total
        team2_probability /= total

        # Find predicted winner
        if team1_probability > team2_probability:
            winner = team1
        elif team2_probability > team1_probability:
            winner = team2
        else:
            winner = "No clear winner"

        st.divider()

        st.header("🏆 Prediction Result")

        if winner != "No clear winner":
            st.success("Predicted Winner: " + winner)
        else:
            st.info("Both teams have equal probabilities.")

        # Display probabilities
        st.subheader("Winning Probability")

        st.write(
            f"{team1}: {team1_probability * 100:.2f}%"
        )

        st.progress(float(team1_probability))

        st.write(
            f"{team2}: {team2_probability * 100:.2f}%"
        )

        st.progress(float(team2_probability))

        # Save prediction in CSV
        os.makedirs("dataset", exist_ok=True)

        result = pd.DataFrame([{
            "team1": team1,
            "team2": team2,
            "venue": venue,
            "toss_winner": toss_winner,
            "toss_decision": toss_decision,
            "predicted_winner": winner,
            "team1_probability": round(
                team1_probability * 100, 2
            ),
            "team2_probability": round(
                team2_probability * 100, 2
            )
        }])

        history_file = "dataset/prediction_history.csv"

        result.to_csv(
            history_file,
            mode="a",
            header=not os.path.exists(history_file)
            or os.path.getsize(history_file) == 0,
            index=False
        )

        st.success("Prediction saved in prediction_history.csv!")

        st.caption(
            "This is a machine learning estimate, "
            "not a guaranteed match result."
        )

# Show previous predictions
st.divider()

st.subheader("📊 Prediction History")

history_file = "dataset/prediction_history.csv"

if os.path.exists(history_file):
    history = pd.read_csv(history_file)

    if not history.empty:
        st.dataframe(history, use_container_width=True)
    else:
        st.info("No predictions available yet.")
else:
    st.info("Prediction history will appear here.")
