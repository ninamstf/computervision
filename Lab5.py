import streamlit as st
import torch
import torchvision
from torchvision.models import resnet18, ResNet18_Weights
from PIL import Image
import pandas as pd

st.set_page_config(
    page_title="Computer Vision - Image Classification",
    page_icon="🖼️",
    layout="centered"
)

st.title("Computer Vision: Image Classification")
st.write(
    "Upload a JPG or PNG image. A pre-trained ResNet18 model "
    "will predict the five most likely ImageNet classes."
)

DEVICE = torch.device("cpu")
torch.set_num_threads(2)

@st.cache_resource
def load_model():
    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)
    model.eval()
    model.to(DEVICE)
    preprocess = weights.transforms()
    categories = weights.meta["categories"]
    return model, preprocess, categories

try:
    model, preprocess, categories = load_model()
except Exception as error:
    st.error(
        "The ResNet18 model could not be loaded. "
        "Check your internet connection on the first run and try again."
    )
    st.exception(error)
    st.stop()

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded image", use_container_width=True)

        input_tensor = preprocess(image).unsqueeze(0).to(DEVICE)

        with torch.inference_mode():
            logits = model(input_tensor)
            probabilities = torch.softmax(logits, dim=1)

        top_probabilities, top_indices = torch.topk(
            probabilities, k=5, dim=1
        )

        top_probabilities = top_probabilities[0].cpu().tolist()
        top_indices = top_indices[0].cpu().tolist()

        results = pd.DataFrame({
            "Predicted class": [categories[index] for index in top_indices],
            "Probability": top_probabilities
        })

        results["Probability (%)"] = (
            results["Probability"] * 100
        ).round(2)

        st.subheader("Top-5 predictions")
        st.dataframe(
            results[["Predicted class", "Probability (%)"]],
            hide_index=True,
            use_container_width=True
        )

        chart_data = results.set_index("Predicted class")[["Probability"]]
        st.subheader("Prediction probability chart")
        st.bar_chart(chart_data)

        best_class = results.iloc[0]["Predicted class"]
        best_probability = results.iloc[0]["Probability (%)"]
        st.success(
            f"Most likely prediction: {best_class} "
            f"({best_probability:.2f}%)"
        )

        st.caption(
            "The probabilities are model confidence scores across "
            "the 1,000 ImageNet classes, not a guarantee that the "
            "prediction is correct."
        )

    except Exception as error:
        st.error("The uploaded image could not be processed.")
        st.exception(error)
else:
    st.info("Upload an image to start classification.")
