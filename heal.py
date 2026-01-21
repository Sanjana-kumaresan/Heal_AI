import io
import base64
import datetime
from typing import Dict, Any, List

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

import streamlit as st

# -----------------------------
# UI CONFIG
# -----------------------------
st.set_page_config(
    page_title="HEAL AI - Preliminary Triage",
    page_icon="🩺",
    layout="wide"
)

# -----------------------------
# HEADER
# -----------------------------
st.title("HEAL AI")
st.caption("Preliminary AI-assisted triage for resource-constrained settings. Not a medical diagnosis.")

with st.sidebar:
    st.markdown("### Session info")
    st.write(f"Date: {datetime.date.today().isoformat()}")
    st.write("Mode: Offline-friendly")
    st.markdown("---")
    st.markdown("### Guidance")
    st.markdown(
        "- Use clear images where possible.\n"
        "- Enter concise symptoms and brief history.\n"
        "- Treat outputs as preliminary; consult qualified clinicians."
    )

# -----------------------------
# HELPERS (frontend-safe)
# -----------------------------
def normalize_image(img: Image.Image, target_size=(224, 224)) -> np.ndarray:
    """Basic, consistent preprocessing for UI visualization and model-ready array."""
    img = ImageOps.exif_transpose(img)  # handles camera rotation metadata
    img = img.convert("RGB")
    img = ImageOps.fit(img, target_size, Image.Resampling.LANCZOS)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    # Example normalization parameters for many CNNs; adjust for your model
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    return arr  # shape (224, 224, 3)

def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / e.sum()

def make_downloadable_csv(df: pd.DataFrame, filename: str = "heal_ai_output.csv") -> None:
    csv = df.to_csv(index=False).encode("utf-8")
    b64 = base64.b64encode(csv).decode()
    href = f'<a download="{filename}" href="data:file/csv;base64,{b64}">Download CSV</a>'
    st.markdown(href, unsafe_allow_html=True)

# -----------------------------
# BACKEND STUBS (replace with real models)
# -----------------------------
# 1) Image model stub
IMAGE_CLASSES = ["Normal", "Suspicious finding", "Requires urgent review"]
def run_image_model(image_arr: np.ndarray) -> Dict[str, Any]:
    # Replace with your model call: e.g., torch_model(image_tensor)
    # Here we return deterministic dummy logits for demo.
    rng = np.random.default_rng(42)
    logits = rng.normal(loc=[0.8, 0.2, -0.3], scale=0.6, size=(3,))
    probs = softmax(logits)
    return {
        "classes": IMAGE_CLASSES,
        "probs": probs.tolist(),
        "top_class": IMAGE_CLASSES[int(np.argmax(probs))],
        "explanation": "Model flags potential anomaly based on texture and contrast patterns (demo)."
    }

# 2) Symptom/history encoder stub
def encode_text_inputs(symptoms: str, history: str) -> Dict[str, Any]:
    # Replace with e.g., a transformer or rules engine; keep lightweight for offline.
    # Return simple keyword features for demo.
    keywords = []
    for token in (symptoms + " " + history).lower().split():
        if token in {"fever", "cough", "pain", "bleeding", "rash", "weight", "loss", "chest"}:
            keywords.append(token)
    return {
        "tokens": keywords,
        "risk_flags": {
            "infection": any(k in {"fever", "cough", "bleeding"} for k in keywords),
            "respiratory": any(k in {"cough", "chest"} for k in keywords),
            "dermatology": "rash" in keywords
        }
    }

# 3) Fusion/triage logic stub
def fuse_findings(image_out: Dict[str, Any], text_out: Dict[str, Any]) -> Dict[str, Any]:
    img_top = image_out["top_class"]
    img_probs = image_out["probs"]
    risk = text_out["risk_flags"]

    # Simple heuristic fusion (replace with calibrated ensemble)
    urgency_score = 0.0
    if img_top == "Requires urgent review":
        urgency_score += 0.6
    elif img_top == "Suspicious finding":
        urgency_score += 0.35

    if risk["respiratory"]:
        urgency_score += 0.2
    if risk["infection"]:
        urgency_score += 0.15
    if risk["dermatology"]:
        urgency_score += 0.1

    urgency_level = (
        "High" if urgency_score >= 0.6 else
        "Moderate" if urgency_score >= 0.35 else
        "Low"
    )

    return {
        "urgency_level": urgency_level,
        "urgency_score": round(urgency_score, 2),
        "confidence_image": round(max(img_probs), 2),
        "rationale": (
            "Preliminary triage based on image signal and symptom keywords. "
            "Use clinical judgment and refer when in doubt."
        )
    }

# -----------------------------
# MAIN LAYOUT
# -----------------------------
col_left, col_right = st.columns([1, 1])

with col_left:
    st.subheader("Patient inputs")
    # Image upload
    img_file = st.file_uploader("Upload medical image (X-ray, skin lesion, etc.)", type=["png", "jpg", "jpeg"])
    # Text inputs
    symptoms = st.text_area("Symptoms (brief, comma-separated)", placeholder="Fever, cough, chest pain...")
    history = st.text_area("Patient history (brief)", placeholder="Duration of symptoms, known conditions, medications...")
    demographics = st.text_input("Age / sex (optional)", placeholder="e.g., 45, F")

    # contextual constraints
    st.checkbox("Limited network/telemedicine unavailable", value=True, help="Optimizes for offline use.")
    st.checkbox("Low-power device mode", value=True, help="Reduce image size and model footprint.")

    st.markdown("---")
    submit = st.button("Run preliminary analysis")

with col_right:
    st.subheader("AI output")
    if submit:
        if not img_file and not symptoms and not history:
            st.warning("Please provide at least an image or text inputs.")
        else:
            # Handle image (optional)
            image_out = None
            img_preview = None
            if img_file:
                try:
                    pil_img = Image.open(io.BytesIO(img_file.read()))
                    img_preview = pil_img.copy()
                    img_arr = normalize_image(pil_img, target_size=(224, 224))
                    image_out = run_image_model(img_arr)
                except Exception as e:
                    st.error(f"Image processing failed: {e}")

            # Handle text
            text_out = encode_text_inputs(symptoms or "", history or "")

            # Fusion
            if image_out is None:
                # If no image, still produce text-only triage
                image_out = {
                    "classes": IMAGE_CLASSES,
                    "probs": [0.33, 0.33, 0.34],
                    "top_class": "Suspicious finding",
                    "explanation": "Text-only triage; image not provided."
                }

            triage = fuse_findings(image_out, text_out)

            # Display results
            if img_preview is not None:
                st.image(img_preview, caption="Uploaded image", use_column_width=True)

            st.markdown("#### Triage summary")
            st.metric(label="Urgency level", value=triage["urgency_level"])
            st.progress(min(1.0, triage["urgency_score"]))

            st.markdown("#### Confidence and rationale")
            c1, c2 = st.columns(2)
            with c1:
                st.write(f"Confidence (image model): {triage['confidence_image']}")
                st.write(f"Keywords: {', '.join(text_out['tokens']) or 'None detected'}")
            with c2:
                st.write(f"Explanation: {image_out['explanation']}")
                st.write(triage["rationale"])

            # Class probabilities table
            prob_df = pd.DataFrame({
                "Class": image_out["classes"],
                "Probability": [round(p, 3) for p in image_out["probs"]]
            })
            st.markdown("#### Image model probabilities")
            st.dataframe(prob_df, use_container_width=True)

            # Risk flags
            st.markdown("#### Risk flags")
            st.write(pd.DataFrame([text_out["risk_flags"]]))

            # Export
            st.markdown("#### Export results")
            export_df = pd.DataFrame([{
                "date": datetime.date.today().isoformat(),
                "urgency_level": triage["urgency_level"],
                "urgency_score": triage["urgency_score"],
                "confidence_image": triage["confidence_image"],
                "tokens": ", ".join(text_out["tokens"]),
                "demographics": demographics
            }])
            make_downloadable_csv(export_df)

# -----------------------------
# DISCLAIMER
# -----------------------------
st.markdown("---")
st.info(
    "HEAL AI provides preliminary, AI-assisted outputs to support triage. "
    "It is not a medical diagnosis. Always consult qualified healthcare professionals."
)