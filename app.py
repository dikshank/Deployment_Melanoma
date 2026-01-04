from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import cv2
import io
import base64

# ---------------- Flask App ----------------
app = Flask(__name__)
CORS(app)

# ---------------- Device (CPU SAFE) ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------- Model Definition ----------------
class MelanomaModel(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.model = models.convnext_tiny(weights=None)
        self.model.classifier[2] = nn.Linear(
            self.model.classifier[2].in_features,
            num_classes
        )

    def forward(self, x):
        return self.model(x)

# ---------------- Load Model ----------------
MODEL_PATH = "student_distilled_best.pth"

model = MelanomaModel(num_classes=2)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

# ---------------- Image Transform ----------------
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ---------------- Grad-CAM Utilities ----------------
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.gradients = None
        self.activations = None

        target_layer.register_forward_hook(self._forward_hook)
        target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, inp, out):
        self.activations = out.detach()

    def _backward_hook(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def generate(self, class_idx):
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1)
        cam = torch.relu(cam)

        cam -= cam.min()
        cam /= cam.max() + 1e-8

        return cam[0].cpu().numpy()

# ConvNeXt last convolutional block
target_layer = model.model.features[-1]
gradcam = GradCAM(model, target_layer)

# ---------------- Routes ----------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        if "image" not in request.files:
            return jsonify({"error": "No image provided"}), 400

        file = request.files["image"]
        img_bytes = file.read()

        image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        img_tensor = transform(image).unsqueeze(0).to(device)
        img_tensor.requires_grad_(True)

        # Forward
        logits = model(img_tensor)
        probs = torch.softmax(logits, dim=1)

        malignant_prob = probs[0, 1]
        pred_class = 1 if malignant_prob > 0.5 else 0

        # Backward for Grad-CAM
        model.zero_grad(set_to_none=True)
        malignant_prob.backward()

        cam = gradcam.generate(class_idx=pred_class)
        cam = cv2.resize(cam, image.size)

        # Create heatmap
        heatmap = cv2.applyColorMap(
            np.uint8(255 * cam),
            cv2.COLORMAP_JET
        )
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

        original = np.array(image)
        overlay = cv2.addWeighted(original, 0.6, heatmap, 0.4, 0)

        # Encode overlay
        _, buffer = cv2.imencode(".png", overlay)
        heatmap_b64 = base64.b64encode(buffer).decode("utf-8")

        prediction = "Malignant" if pred_class == 1 else "Benign"
        confidence = malignant_prob.item() if pred_class == 1 else 1 - malignant_prob.item()

        return jsonify({
            "prediction": prediction,
            "confidence": round(confidence * 100, 2),
            "probability": round(malignant_prob.item(), 4),
            "gradcam": f"data:image/png;base64,{heatmap_b64}"
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy",
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "model_loaded": True
    })

# ---------------- Run ----------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
