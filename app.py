
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import VotingClassifier, BaggingClassifier
from sklearn.metrics import accuracy_score

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Rain Prediction System",
    page_icon="🌧️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.stApp {
    background-color: #f3f7fc;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #102747, #183d68);
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.main-title {
    background: linear-gradient(120deg, #123d70, #2385c5);
    padding: 30px;
    border-radius: 16px;
    color: white;
    margin-bottom: 22px;
}

.main-title h1 {
    color: white;
    font-size: 35px;
}

.main-title p {
    color: #e5f3ff;
    font-size: 17px;
}

.metric-card {
    background: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #dce8f5;
    box-shadow: 0 3px 12px rgba(20,50,90,0.06);
    margin-bottom: 12px;
}

.metric-card h3 {
    color: #29496e;
    font-size: 17px;
}

.metric-card h1 {
    color: #0874ca;
    font-size: 34px;
}

.result-card {
    background: #e5f7ed;
    border: 1px solid #9cdbb5;
    padding: 22px;
    border-radius: 13px;
    text-align: center;
}

.result-card h2 {
    color: #167747;
}

.section-title {
    color: #173b65;
    font-size: 23px;
    font-weight: 700;
    margin-top: 15px;
}

div.stButton > button {
    background: linear-gradient(90deg, #0874ca, #269ce9);
    color: white;
    border: none;
    border-radius: 9px;
    height: 48px;
    font-size: 17px;
    font-weight: bold;
    width: 100%;
}

div.stButton > button:hover {
    background: #075ca4;
    color: white;
}
</style>
""", unsafe_allow_html=True)


# ---------------- MODEL TRAINING ----------------

@st.cache_resource
def load_models():

    file_path = Path(__file__).parent / "weather_forecast_data.csv"

    df = pd.read_csv(file_path)

    features = [
        'Temperature',
        'Humidity',
        'Wind_Speed',
        'Cloud_Cover',
        'Pressure'
    ]

    X = df[features]
    y = df['Rain']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    lr = LogisticRegression(max_iter=1000)

    dt = DecisionTreeClassifier(random_state=42)

    svm = SVC(
        kernel='rbf',
        C=1.0,
        gamma=100
    )

    voting_model = VotingClassifier(
        estimators=[
            ('LR', lr),
            ('DT', dt),
            ('SVM', svm)
        ],
        voting='hard'
    )

    voting_model.fit(X_train_scaled, y_train)

    voting_predictions = voting_model.predict(X_test_scaled)

    voting_accuracy = accuracy_score(
        y_test, voting_predictions
    )

    base_model = DecisionTreeClassifier(random_state=42)

    bagging_model = BaggingClassifier(
        estimator=base_model,
        n_estimators=5,
        bootstrap=True,
        random_state=42,
        n_jobs=-1
    )

    bagging_model.fit(X_train_scaled, y_train)

    bagging_predictions = bagging_model.predict(X_test_scaled)

    bagging_accuracy = accuracy_score(
        y_test, bagging_predictions
    )

    return (
        df,
        scaler,
        voting_model,
        bagging_model,
        voting_accuracy,
        bagging_accuracy,
        features
    )


# ---------------- LOAD DATA ----------------

st.sidebar.markdown("# 🌧️ Rain System")
st.sidebar.markdown("### Weather Prediction Dashboard")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Home",
        "📊 Model Performance",
        "📁 Dataset Information",
        "ℹ️ About Project"
    ]
)

try:
    (
        df,
        scaler,
        voting_model,
        bagging_model,
        voting_accuracy,
        bagging_accuracy,
        features
    ) = load_models()

except FileNotFoundError:
    st.error(
        "Dataset not found! Please keep "
        "weather_forecast_data.csv in the project folder."
    )
    st.stop()

except Exception as e:
    st.error(f"Error loading project: {e}")
    st.stop()


# ---------------- SIDEBAR INFO ----------------

st.sidebar.divider()
st.sidebar.success("Models Loaded Successfully")
st.sidebar.caption("Voting + Bagging Classifiers")


# ---------------- HOME PAGE ----------------

if page == "🏠 Home":

    st.markdown("""
    <div class="main-title">
        <h1>🌧️ Rain Prediction System</h1>
        <p>Machine Learning based Weather Prediction
        using Voting and Bagging Classifiers.</p>
    </div>
    """, unsafe_allow_html=True)

    # Accuracy Cards

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <h3>☑️ Voting Classifier Accuracy</h3>
            <h1>{voting_accuracy*100:.2f}%</h1>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <h3>🏆 Bagging Classifier Accuracy</h3>
            <h1>{bagging_accuracy*100:.2f}%</h1>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<p class="section-title">🌤️ Enter Weather Information</p>',
        unsafe_allow_html=True
    )

    # Input Form

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:
            temperature = st.number_input(
                "🌡️ Temperature (°C)",
                value=float(df['Temperature'].median())
            )

            wind_speed = st.number_input(
                "💨 Wind Speed",
                value=float(df['Wind_Speed'].median()),
                min_value=0.0
            )

            pressure = st.number_input(
                "🌡️ Pressure",
                value=float(df['Pressure'].median()),
                min_value=0.0
            )

        with col2:
            humidity = st.number_input(
                "💧 Humidity (%)",
                value=float(df['Humidity'].median()),
                min_value=0.0,
                max_value=100.0
            )

            cloud_cover = st.number_input(
                "☁️ Cloud Cover (%)",
                value=float(df['Cloud_Cover'].median()),
                min_value=0.0,
                max_value=100.0
            )

        submitted = st.form_submit_button(
            "⚡ Predict Rain",
            use_container_width=True
        )

    # Predictions

    if submitted:

        input_data = pd.DataFrame(
            [[
                temperature,
                humidity,
                wind_speed,
                cloud_cover,
                pressure
            ]],
            columns=features
        )

        input_scaled = scaler.transform(input_data)

        voting_result = voting_model.predict(input_scaled)[0]

        bagging_result = bagging_model.predict(input_scaled)[0]

        st.divider()

        st.markdown(
            '<p class="section-title">🔍 Prediction Results</p>',
            unsafe_allow_html=True
        )

        result1, result2 = st.columns(2)

        with result1:
            st.subheader("☑️ Voting Classifier")

            if str(voting_result).strip().lower() == "yes":
                st.success(f"🌧️ Prediction: {voting_result}")
            elif str(voting_result).strip().lower() == "no":
                st.info(f"☀️ Prediction: {voting_result}")
            else:
                st.success(f"Prediction: {voting_result}")

        with result2:
            st.subheader("🏆 Bagging Classifier")

            if str(bagging_result).strip().lower() == "yes":
                st.success(f"🌧️ Prediction: {bagging_result}")
            elif str(bagging_result).strip().lower() == "no":
                st.info(f"☀️ Prediction: {bagging_result}")
            else:
                st.success(f"Prediction: {bagging_result}")

        if voting_result == bagging_result:
            st.success("Both models agree on the prediction!")
        else:
            st.warning("The two models produced different predictions.")


# ---------------- MODEL PERFORMANCE ----------------

elif page == "📊 Model Performance":

    st.title("📊 Model Performance Analysis")

    performance = pd.DataFrame({
        "Classifier": [
            "Voting Classifier",
            "Bagging Classifier"
        ],
        "Accuracy (%)": [
            voting_accuracy * 100,
            bagging_accuracy * 100
        ]
    })

    st.dataframe(
        performance,
        use_container_width=True,
        hide_index=True
    )

    fig, ax = plt.subplots(figsize=(8, 4))

    bars = ax.bar(
        performance["Classifier"],
        performance["Accuracy (%)"],
        width=0.5
    )

    ax.set_title("Voting vs Bagging Classifier Accuracy")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100)

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=4
    )

    st.pyplot(fig)
    plt.close(fig)


# ---------------- DATASET INFORMATION ----------------

elif page == "📁 Dataset Information":

    st.title("📁 Dataset Information")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Records", f"{len(df):,}")
    col2.metric("Total Features", len(features))
    col3.metric("Missing Values", int(df.isnull().sum().sum()))

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    st.subheader("Column Information")

    info = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Non-Null Values": df.notnull().sum().values,
        "Missing Values": df.isnull().sum().values
    })

    st.dataframe(info, use_container_width=True)

    st.subheader("Statistical Summary")

    st.dataframe(
        df.describe(),
        use_container_width=True
    )


# ---------------- ABOUT PROJECT ----------------

elif page == "ℹ️ About Project":

    st.title("ℹ️ About Rain Prediction System")

    st.write("""
    This project uses Machine Learning classification
    algorithms to predict rainfall based on weather conditions.

    **Input Features:**
    - Temperature
    - Humidity
    - Wind Speed
    - Cloud Cover
    - Pressure

    **Machine Learning Algorithms:**
    - Logistic Regression
    - Decision Tree
    - Support Vector Machine (SVM)
    - Voting Classifier
    - Bagging Classifier

    **Ensemble Learning Techniques:**

    Voting combines predictions from multiple classifiers
    using hard voting.

    Bagging trains multiple Decision Trees on bootstrap
    samples and combines their predictions.
    """)

    st.subheader("Project Results")

    st.write(
        f"Voting Classifier: {voting_accuracy*100:.2f}%"
    )

    st.write(
        f"Bagging Classifier: {bagging_accuracy*100:.2f}%"
    )

    st.info(
        "The application uses the same dataset, "
        "features and model settings as the original Python project."
    )

# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "Rain Prediction System | Machine Learning Project | "
    "Voting & Bagging Classifiers"
)
