import streamlit as st
import torch
import json
from PIL import Image
from pathlib import Path
from model import PlantVillageCNN, val_test_transform

st.set_page_config(
    page_title="PlantCare AI",
    page_icon="🌱"
)

BASE_DIR = Path(__file__).resolve().parent

# Load trained model
@st.cache_resource
def load_model():
    with open(BASE_DIR / "class_names.json", "r") as f:
        class_names = json.load(f)

    model = PlantVillageCNN(len(class_names))

    model.load_state_dict(
        torch.load(
            BASE_DIR / "plantvillage_cnn_final.pth",
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    return model, class_names


model, class_names = load_model()

# User interface
st.title("🌱 PlantCare AI")
st.subheader("Plant Disease Detection")

st.write("Upload a leaf image to identify its health condition.")

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded image", width=300)

    if st.button("Predict"):

        input_tensor = val_test_transform(image).unsqueeze(0)

        with torch.inference_mode():
            outputs = model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            scores, indices = torch.topk(probabilities[0], 3)

        prediction = class_names[indices[0].item()]
        confidence = scores[0].item() * 100

        st.success(f"Prediction: {prediction.replace('_', ' ')}")
        st.metric("Model confidence", f"{confidence:.2f}%")

        st.subheader("Top 3 predictions")

        for score, index in zip(scores, indices):
            label = class_names[index.item()].replace("_", " ")
            st.write(f"{label}: {score.item()*100:.2f}%")
            st.progress(score.item())

st.caption(
    "Academic project trained on the PlantVillage dataset. "
    "Predictions may not generalize to real-world conditions."
)