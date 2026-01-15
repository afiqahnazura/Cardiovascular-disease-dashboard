import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# ---------------------------------
# PAGE TITLE & INTRODUCTION
# ---------------------------------
st.title("❤️ Cardiovascular Disease Analytics Dashboard")
st.write("""
This Streamlit web application is developed for the
**Business Analytics Programming (SQITK3073) Group 7**.

The system demonstrates:
- Data retrieval
- Exploratory data analysis
- Machine learning prediction
using an interactive web dashboard.
""")


# ---------------------------------
# SIDEBAR NAVIGATION (WHAT YOU LEARNED)
# ---------------------------------
st.sidebar.header("Navigation")

page = st.sidebar.selectbox(
    "Select Page",
    ["Dataset", "Exploratory Data Analysis", "Model Prediction", "About Project"]
)

# ---------------------------------
# LOAD DATASET
# ---------------------------------
df = pd.read_csv("Cardiovascular_Disease_Dataset.csv")

# ---------------------------------
# DATASET PAGE
# ---------------------------------
if page == "Dataset":
    st.subheader("📊 Cardiovascular Disease Dataset")

    st.write("Scrollable dataset view:")
    st.dataframe(df, height=300)

    st.write("Dataset shape:", df.shape)
    st.write("Missing values:")
    st.write(df.isnull().sum())

# ---------------------------------
# EDA PAGE
# ---------------------------------
elif page == "Exploratory Data Analysis":
    st.subheader("📈 Exploratory Data Analysis")

    col1, col2 = st.columns(2)

    with col1:
        st.write("Target Variable Distribution")
        fig, ax = plt.subplots()
        sns.countplot(x="target", data=df, ax=ax)
        st.pyplot(fig)

    with col2:
        st.write("Age Distribution")
        fig, ax = plt.subplots()
        sns.histplot(df["age"], bins=20, kde=True, ax=ax)
        st.pyplot(fig)

# ---------------------------------
# MODEL PAGE
# ---------------------------------
elif page == "Model Prediction":
    st.subheader("🤖 Machine Learning Model")

    st.write("Click the button below to train the model.")

    if st.button("Train Model"):
        # Separate features and target
        X = df.drop(columns=["patientid", "target"])
        y = df["target"]

        # One-hot encoding
        X = pd.get_dummies(X, drop_first=True)

        # Scaling
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42
        )

        # Train model
        model = RandomForestClassifier(random_state=42)
        model.fit(X_train, y_train)

        # Prediction
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)

        st.success(f"Model Accuracy: {acc:.2f}")

        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        st.pyplot(fig)

# ---------------------------------
# ABOUT / CONCLUSION PAGE
# ---------------------------------
else:
    st.subheader("📌 About This Project")

    st.write("""
    This project applies data analytics and machine learning
    techniques to predict cardiovascular disease risk.

    Streamlit is used to transform the analysis into a
    web-based analytic system that allows users to explore
    data, visualize insights, and evaluate predictive models
    interactively.
    """)

st.subheader("👥 Group Members")

st.write("""
1. **MUHAMMAD LUQMAN BIN SHARIMAN** (299869)  
2. **AHMAD HAIKAL BIN HAMDAN** (298947)  
3. **AMIR KHUZAIRI BIN HASBULLAH** (300800)  
4. **MUHAMMAD ZAIN BIN ABDULLAH** (298136)  
5. **AFIQAH NAZURA BINTI ANDRI GROMICO** (307077)  
6. **NUR FARHANI BINTI AZIZAN** (306903)
""")

st.write("---")

st.markdown(
        "[🔗 Dataset Source](https://www.kaggle.com)"
    )