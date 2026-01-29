import streamlit as st
import numpy as np
from gensim.models import Word2Vec
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -----------------------------
# Load models
# -----------------------------
@st.cache_resource
def load_models():
    lstm_model = load_model("lstm_model.keras")
    w2v_model = Word2Vec.load("word2vec.model")
    return lstm_model, w2v_model

model, w2v_model = load_models()

# SAME as training
MAX_LEN = 100
VECTOR_SIZE = 100

# -----------------------------
# Text → Vector function
# -----------------------------
def text_to_vector(text):
    tokens = text.lower().split()

    vectors = []
    for word in tokens:
        if word in w2v_model.wv:
            vectors.append(w2v_model.wv[word])
        else:
            vectors.append(np.zeros(VECTOR_SIZE))

    padded = pad_sequences(
        [vectors],
        maxlen=MAX_LEN,
        dtype="float32",
        padding="post",
        truncating="post"
    )

    return padded

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Mental Health Detector")

st.title("🧠 Mental Health Text Classifier")
st.write("Enter text to detect mental health risk.")

user_input = st.text_area("Enter text:")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter text")
    else:
        vec = text_to_vector(user_input)

        prob = model.predict(vec)[0][0]

        label = "HIGH RISK" if prob >= 0.5 else "LOW RISK"

        st.subheader("Result")
        st.write(f"Risk Level: **{label}**")
        st.write(f"Confidence: **{prob:.3f}**")















