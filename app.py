import os
import torch
import torch.nn as nn
from flask import Flask, request, jsonify
from PIL import Image
import torchvision.transforms as transforms

app = Flask(__name__)
MODEL_PATH = "mnist_cnn_pytorch_final(2).pth"
DEVICE = torch.device("cpu")

class MNISTCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((5, 5)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 5 * 5, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

model = MNISTCNN()
state = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
model.load_state_dict(state)
model.to(DEVICE)
model.eval()

transform = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

@app.route("/")
def home():
    return "<h1>MNIST CNN Digit Classifier</h1><p>Upload a handwritten digit image to /predict.</p>"

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "Upload an image using the 'file' field."}), 400
    try:
        image = Image.open(request.files["file"]).convert("L")
        tensor = transform(image).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            output = model(tensor)
            probabilities = torch.softmax(output, dim=1)
            prediction = int(torch.argmax(probabilities, dim=1).item())
            confidence = float(probabilities[0, prediction].item())
        return jsonify({"prediction": prediction, "confidence": round(confidence, 4)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
