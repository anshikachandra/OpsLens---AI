
import streamlit as st
import pandas as pd
import joblib
import os

from database import (
    initialize_database,
    save_incident,
    get_incident_history
)

# -------------------------------
# PAGE SETTINGS
# -------------------------------

st.set_page_config(
    page_title="OpsLens AI",
    page_icon="🛠️",
    layout="wide"
)

# -------------------------------
# DATABASE
# -------------------------------

initialize_database()

# -------------------------------
# LOGIN
# -------------------------------

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:

    st.title("🛠️ OpsLens AI")
    st.subheader("Technical Incident Classification System")

    st.write("Please log in to continue.")

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):

        if username == "admin" and password == "opslens123":

            st.session_state.logged_in = True
            st.rerun()

        else:
            st.error("Incorrect username or password.")

    st.info(
        "Demo login: username admin | password opslens123"
    )

    st.stop()

# -------------------------------
# LOAD TRAINED MODELS
# -------------------------------

category_model_path = (
    "models/category_linear_svm.joblib"
)

priority_model_path = (
    "models/priority_linear_svm.joblib"
)

if not os.path.exists(category_model_path):
    st.error("Category model not found. Train the models first.")
    st.stop()

if not os.path.exists(priority_model_path):
    st.error("Priority model not found. Train the models first.")
    st.stop()

category_model = joblib.load(category_model_path)
priority_model = joblib.load(priority_model_path)

# -------------------------------
# SIDEBAR NAVIGATION
# -------------------------------

st.sidebar.title("OpsLens AI")
st.sidebar.write("Incident Management System")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Submit Incident",
        "Incident History",
        "Model Evaluation"
    ]
)

if st.sidebar.button("Logout"):
    st.session_state.logged_in = False
    st.rerun()

# -------------------------------
# DASHBOARD
# -------------------------------

if page == "Dashboard":

    history = get_incident_history()

    total = len(history)

    p1_count = sum(
        1 for row in history if row[3] == "P1"
    )

    st.title("📊 OpsLens AI Dashboard")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Incidents", total)
    col2.metric("High Priority P1", p1_count)
    col3.metric("Prediction Models", 2)

    st.subheader("System Overview")

    st.write(
        "OpsLens AI automatically predicts the category "
        "and priority of technical incidents."
    )

    st.success("The incident prediction system is ready.")

    if history:
        st.subheader("Recent Incidents")

        recent_df = pd.DataFrame(
            history,
            columns=[
                "ID",
                "Description",
                "Category",
                "Priority",
                "Date"
            ]
        )

        st.dataframe(
            recent_df.head(5),
            use_container_width=True
        )

# -------------------------------
# SUBMIT INCIDENT
# -------------------------------

elif page == "Submit Incident":

    st.title("📝 Submit a Technical Incident")

    with st.form("incident_form"):

        description = st.text_area(
            "Describe the technical problem",
            placeholder="Example: The office network is not connecting..."
        )

        submitted = st.form_submit_button(
            "Predict Incident"
        )

    if submitted:

        if not description.strip():

            st.error("Please enter an incident description.")

        else:

            category = category_model.predict(
                [description]
            )[0]

            priority = priority_model.predict(
                [description]
            )[0]

            save_incident(
                description,
                category,
                priority
            )

            st.success("Prediction completed!")

            col1, col2 = st.columns(2)

            col1.metric(
                "Predicted Category",
                category
            )

            col2.metric(
                "Predicted Priority",
                priority
            )

            st.info(
                "These are model predictions, not a confirmed "
                "diagnosis or root cause of the incident."
            )

# -------------------------------
# INCIDENT HISTORY
# -------------------------------

elif page == "Incident History":

    st.title("📚 Incident History")

    history = get_incident_history()

    if history:

        history_df = pd.DataFrame(
            history,
            columns=[
                "ID",
                "Description",
                "Category",
                "Priority",
                "Date"
            ]
        )

        st.dataframe(
            history_df,
            use_container_width=True
        )

    else:

        st.info("No incidents have been submitted yet.")

# -------------------------------
# MODEL EVALUATION
# -------------------------------

elif page == "Model Evaluation":

    st.title("📈 Model Evaluation")

    result_path = "evaluation/model_comparison.csv"

    if os.path.exists(result_path):

        results = pd.read_csv(result_path)

        st.subheader("Model Comparison")

        st.dataframe(
            results,
            use_container_width=True
        )

        st.subheader("Accuracy Comparison")

        chart_data = results.pivot(
            index="Model",
            columns="Task",
            values="Accuracy"
        )

        st.bar_chart(chart_data)

        st.subheader("Confusion Matrices")

        task = st.selectbox(
            "Choose prediction task",
            ["category", "priority"]
        )

        model = st.selectbox(
            "Choose model",
            [
                "logistic_regression",
                "random_forest",
                "linear_svm"
            ]
        )

        image_path = (
            f"evaluation/{task}_{model}_cm.png"
        )

        if os.path.exists(image_path):
            st.image(
                image_path,
                caption=f"{task.title()} - {model}"
            )

    else:

        st.warning("Evaluation results are not available.")
