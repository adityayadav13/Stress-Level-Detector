import streamlit as st
from transformers import pipeline
import numpy as np
import librosa
import soundfile as sf
import io

# =========================
# TEXT MODEL LOADING
# =========================
@st.cache_resource
def load_emotion_model():
    return pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
        top_k=None
    )

emotion_model = load_emotion_model()

EMOTION_WEIGHTS = {
    "anger": 0.9,
    "fear": 0.85,
    "sadness": 0.8,
    "disgust": 0.7,
    "surprise": 0.4,
    "neutral": 0.3,
    "joy": 0.1,
    "love": 0.1
}


def calculate_stress_score_from_emotions(emotion_scores):
    weighted_sum = 0.0
    total_weight = 0.0

    for e in emotion_scores:
        label = e["label"].lower()
        score = float(e["score"])
        weight = EMOTION_WEIGHTS.get(label, 0.3)
        weighted_sum += weight * score
        total_weight += score

    if total_weight == 0:
        return 0.0

    normalized = weighted_sum / total_weight
    return float(np.clip(round(normalized * 100, 2), 0, 100))


def classify_stress_level(score: float) -> str:
    if score < 30:
        return "Low"
    elif score < 70:
        return "Moderate"
    else:
        return "High"


def analyze_text_stress(text: str):
    outputs = emotion_model(text)[0]

    emotions = [
        {"label": o["label"], "score": float(o["score"])}
        for o in outputs
    ]

    stress_score = calculate_stress_score_from_emotions(emotions)
    stress_level = classify_stress_level(stress_score)

    top_emotions = sorted(emotions, key=lambda x: x["score"], reverse=True)[:3]

    return stress_score, stress_level, top_emotions


# =========================
# AUDIO STRESS ANALYSIS
# =========================

def extract_audio_features(y, sr):
    # Short-time energy (RMS)
    rms = np.mean(librosa.feature.rms(y=y))
    # Zero crossing rate
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))
    # Spectral centroid (brightness)
    centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))

    return rms, zcr, centroid


def normalize_feature(value, min_val, max_val):
    return float(np.clip((value - min_val) / (max_val - min_val + 1e-8), 0.0, 1.0))


def analyze_audio_stress(file_bytes: bytes):
    # Load audio from bytes
    data, samplerate = sf.read(io.BytesIO(file_bytes))
    # If stereo, convert to mono
    if len(data.shape) > 1:
        data = np.mean(data, axis=1)

    # Resample to 16k
    y = librosa.resample(data.astype(np.float32), orig_sr=samplerate, target_sr=16000)
    sr = 16000

    rms, zcr, centroid = extract_audio_features(y, sr)

    # Heuristic normalization ranges (approximate)
    rms_norm = normalize_feature(rms, 0.01, 0.2)
    zcr_norm = normalize_feature(zcr, 0.02, 0.2)
    centroid_norm = normalize_feature(centroid, 1000, 6000)

    # Weighted combination to form stress score
    stress_score = (0.5 * rms_norm + 0.3 * zcr_norm + 0.2 * centroid_norm) * 100.0
    stress_score = float(np.clip(round(stress_score, 2), 0, 100))
    stress_level = classify_stress_level(stress_score)

    return stress_score, stress_level, {
        "rms": rms,
        "zcr": zcr,
        "centroid": centroid,
        "rms_norm": rms_norm,
        "zcr_norm": zcr_norm,
        "centroid_norm": centroid_norm
    }


# =========================
# STREAMLIT UI
# =========================

st.set_page_config(
    page_title="Stress Level Detector",
    page_icon="🧠",
    layout="centered"
)

st.title("🧠 Stress Level Detector")
st.write("Detect stress level from *text* and *voice* using AI & signal processing.")

tab_text, tab_audio = st.tabs(["📝 Text-based Stress", "🎙 Voice-based Stress"])

# -------- TEXT TAB --------
with tab_text:
    st.subheader("📝 Text-based Stress Detection")
    text_input = st.text_area(
        "Describe how you're feeling or paste a message:",
        placeholder="Example: I have so much work and I'm feeling completely overwhelmed...",
        height=150
    )

    if st.button("Analyze Text Stress"):
        if text_input.strip() == "":
            st.warning("Please enter some text.")
        else:
            with st.spinner("Analyzing text emotions and stress..."):
                score, level, top_emotions = analyze_text_stress(text_input)

            st.markdown("### 📊 Results (Text)")
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Stress Score", f"{score}/100")
            with col2:
                st.metric("Stress Level", level)

            st.progress(int(score))

            st.markdown("### 🎭 Top Emotions Detected")
            for emo in top_emotions:
                st.write(f"- *{emo['label']}*: {round(emo['score'] * 100, 2)}%")

# -------- AUDIO TAB --------
with tab_audio:
    st.subheader("🎙 Voice-based Stress Detection")
    st.write("Upload a short voice recording (e.g., 5–30 seconds) describing how you feel.")

    audio_file = st.file_uploader(
        "Upload audio file",
        type=["wav", "mp3", "ogg", "flac"]
    )

    if audio_file is not None:
        st.audio(audio_file, format="audio/wav")

        if st.button("Analyze Voice Stress"):
            with st.spinner("Analyzing audio features and stress level..."):
                file_bytes = audio_file.read()
                score_a, level_a, features = analyze_audio_stress(file_bytes)

            st.markdown("### 📊 Results (Audio)")
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Stress Score", f"{score_a}/100")
            with col2:
                st.metric("Stress Level", level_a)

            st.progress(int(score_a))

            with st.expander("View extracted audio features (advanced)"):
                st.write(f"RMS Energy: {features['rms']:.6f}")
                st.write(f"Zero Crossing Rate: {features['zcr']:.6f}")
                st.write(f"Spectral Centroid: {features['centroid']:.2f} Hz")
                st.write("---")
                st.write(f"Normalized RMS: {features['rms_norm']:.3f}")
                st.write(f"Normalized ZCR: {features['zcr_norm']:.3f}")
                st.write(f"Normalized Centroid: {features['centroid_norm']:.3f}")

st.markdown("---")
st.caption("Built with Streamlit, HuggingFace Transformers, and Librosa 🎧")
