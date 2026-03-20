import streamlit as st
import torch
import torch.nn as nn
import pickle

# Recreate the model class
class ToxicClassifier(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 512)
        self.relu =nn.ReLU()
        self.fc2 = nn.Linear(512, 128)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(128, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x=self.fc1(x)
        x=self.relu(x)
        x=self.fc2(x)
        x=self.relu2(x)
        x=self.fc3(x)
        x=self.sigmoid(x)
        return x
with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)
input_dim = len(vectorizer.get_feature_names_out())
model = ToxicClassifier(input_dim)
model.load_state_dict(torch.load("toxic_model.pth", map_location=torch.device("cpu")))
model.eval()
def predict_toxicity(text):
    text_vector = vectorizer.transform([text]).toarray()
    text_tensor = torch.tensor(text_vector, dtype=torch.float32)

    with torch.no_grad():
        output = model(text_tensor)
        probability = output.item()

    label = "Toxic" if probability >= 0.5 else "Non-Toxic"
    confidence = probability if probability >= 0.5 else 1 - probability

    return label, probability, confidence


st.set_page_config(page_title="Toxicity Detector", page_icon="🛡️", layout="centered")

st.title("🛡️ Real-Time Toxicity Detector")
st.write("Enter text below and the model will predict whether it is toxic or non-toxic.")

user_text = st.text_area("Enter text", height=150, placeholder="Type your text here...")

if st.button("Predict"):
    if user_text.strip() == "":
        st.warning("Please enter some text.")
    else:
        label, probability, confidence = predict_toxicity(user_text)

        st.subheader("Prediction Result")
        st.write(f"**Label:** {label}")
        st.write(f"**Raw Toxic Probability:** {probability:.4f}")
        st.write(f"**Confidence:** {confidence:.4f}")

        if label == "Toxic":
            st.error("⚠️ This text is predicted as Toxic.")
        else:
            st.success("✅ This text is predicted as Non-Toxic.")