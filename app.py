import streamlit as st
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf

st.set_page_config(
    page_title="Iris Species Predictor",
    page_icon="🌿",
    layout="wide"
)

model = tf.keras.models.load_model("iris_model.keras")
scaler = joblib.load("iris_scaler.pkl")
columns = joblib.load("iris_columns.pkl")

species_names = ["Setosa", "Versicolor", "Virginica"]

st.markdown("""
<style>
.stApp {
    background: #f4f7f5;
}

.block-container {
    padding-top: 2.2rem;
    padding-bottom: 2rem;
    max-width: 1150px;
}

.header-box {
    background: #ffffff;
    padding: 28px 32px;
    border-radius: 18px;
    border: 1px solid #e3e8e5;
    box-shadow: 0 8px 24px rgba(30, 60, 45, 0.06);
    margin-bottom: 24px;
}

.header-title {
    font-size: 36px;
    font-weight: 750;
    color: #193b2d;
    margin-bottom: 6px;
}

.header-subtitle {
    font-size: 16px;
    color: #5f6f67;
    line-height: 1.6;
}

.small-note {
    background: #f2faf5;
    border-left: 4px solid #3f8f68;
    padding: 14px 16px;
    border-radius: 10px;
    color: #315443;
    font-size: 14px;
    line-height: 1.6;
    margin-top: 18px;
}

.result-box {
    background: #f2faf5;
    border: 1px solid #d8eadf;
    border-radius: 16px;
    padding: 24px;
    margin-top: 20px;
    text-align: center;
}

.result-label {
    color: #63746a;
    font-size: 15px;
    margin-bottom: 4px;
}

.result-name {
    color: #193b2d;
    font-size: 34px;
    font-weight: 760;
}

.confidence {
    color: #2f7d57;
    font-size: 18px;
    font-weight: 650;
    margin-top: 6px;
}

.footer {
    text-align: center;
    color: #7b877f;
    font-size: 13px;
    margin-top: 26px;
}

.stButton > button {
    border-radius: 12px;
    border: none;
    background: #2f7d57;
    color: white;
    font-weight: 650;
    padding: 0.75rem 1rem;
}

.stButton > button:hover {
    background: #256949;
    color: white;
}

[data-testid="stSlider"] label {
    font-weight: 600;
    color: #23352c;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="header-box">
    <div class="header-title">Iris Species Predictor</div>
    <div class="header-subtitle">
        Enter the flower measurements and run the trained neural network model to classify the Iris species.
    </div>
</div>
""", unsafe_allow_html=True)

left, right = st.columns([1, 1.15], gap="large")

with left:
    st.subheader("Flower Measurements")
    st.write("Adjust the values below.")

    sepal_length = st.slider("Sepal Length", 0.0, 10.0, 5.1, 0.1)
    sepal_width = st.slider("Sepal Width", 0.0, 10.0, 3.5, 0.1)
    petal_length = st.slider("Petal Length", 0.0, 10.0, 1.4, 0.1)
    petal_width = st.slider("Petal Width", 0.0, 10.0, 0.2, 0.1)

    predict_btn = st.button("Predict Species", use_container_width=True)

    st.markdown("""
    <div class="small-note">
        Setosa usually has smaller petal measurements, while Versicolor and Virginica are closer and may need probability scores for better comparison.
    </div>
    """, unsafe_allow_html=True)

with right:
    st.subheader("Prediction Panel")

    input_data = pd.DataFrame(
        [[sepal_length, sepal_width, petal_length, petal_width]],
        columns=columns
    )

    st.write("Current input:")
    st.dataframe(input_data, use_container_width=True)

    if predict_btn:
        input_scaled = scaler.transform(input_data)
        prediction = model.predict(input_scaled, verbose=0)

        predicted_class = int(np.argmax(prediction, axis=1)[0])
        confidence = float(np.max(prediction) * 100)

        st.markdown(f"""
        <div class="result-box">
            <div class="result-label">Predicted Species</div>
            <div class="result-name">{species_names[predicted_class]}</div>
            <div class="confidence">{confidence:.2f}% confidence</div>
        </div>
        """, unsafe_allow_html=True)

        prob_df = pd.DataFrame({
            "Species": species_names,
            "Probability": prediction[0]
        })

        st.write("Class probabilities:")
        st.bar_chart(prob_df.set_index("Species"))

    else:
        st.info("Click Predict Species to see the model output.")

st.markdown("""
<div class="footer">
    Iris classification using a trained Artificial Neural Network
</div>
""", unsafe_allow_html=True)