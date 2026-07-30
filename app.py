import os 
import torch 
import torch.nn as nn 
from torchvision import models, transforms
from PIL import Image 
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

UPLOAD_FOLDER = os.path.join("static","uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok = True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

DEVICE = torch.device(
    "cuda" 
    if 
        torch.cuda.is_available() 
    else 
        "cpu"
    )

CLASS_NAMES = ["Cat","Dog"]

def load_model(weights_path = "torch_VGG16.pth"):
    model = models.vgg16(weights=None)
    model.classifier[6] = nn.Linear(model.classifier[6].in_features, 2)
    model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model

model = load_model()

transforms = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


def predict_image(image_path):
    image = Image.open(image_path).convert("RGB")
    tensor = transforms(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]
        predicted_idx = torch.argmax(probabilities).item()

    return CLASS_NAMES[predicted_idx], probabilities[predicted_idx].item()

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/predict", methods = ["POST"])
def api_predict():
    file = request.files.get("image")
    if not file or not file.filename:
        return jsonify({"error": "No image found"}), 400

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(filepath)
    
    try:
        prediction, confidence = predict_image(filepath)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    return jsonify({
        "prediction" : prediction,
        "confidence" : round(confidence * 100, 2),
        "image_url" : "/" + filepath.replace(os.sep,"/"),
    })

if (__name__) == "__main__":
    app.run(debug = True, host = "0.0.0.0", port = 5000)