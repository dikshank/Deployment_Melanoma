# Melanoma Detection System

A simple web application for melanoma detection using deep learning.

## Setup

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

2. **Add your model:**
   - Replace the `MelanomaModel` class in `app.py` with your actual model architecture
   - Place your trained `.pth` model file in the project directory
   - Update `MODEL_PATH` in `app.py` to point to your model file

3. **Configure image preprocessing:**
   - Adjust the image size in the `transform` pipeline to match your model's input size
   - Modify normalization values if your model uses different preprocessing

## Your Model Integration

In `app.py`, replace this placeholder:

```python
class MelanomaModel(nn.Module):
    def __init__(self):
        super(MelanomaModel, self).__init__()
        # Add your model architecture here
        pass
    
    def forward(self, x):
        # Add your forward pass here
        pass
```

With your actual model code, for example:

```python
class MelanomaModel(nn.Module):
    def __init__(self):
        super(MelanomaModel, self).__init__()
        self.conv1 = nn.Conv2d(3, 64, 3)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 111 * 111, 128)
        self.fc2 = nn.Linear(128, 1)
    
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = x.view(-1, 64 * 111 * 111)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x
```

## Run the Application

```bash
python app.py
```

The app will start on `http://localhost:5000`

## API Endpoints

### `GET /`
- Returns the web interface

### `POST /api/predict`
- Upload an image for melanoma detection
- **Body:** multipart/form-data with `image` file
- **Response:**
```json
{
  "prediction": "Benign" or "Malignant",
  "confidence": 85.5,
  "probability": 0.855
}
```

### `GET /api/health`
- Check server health
- **Response:**
```json
{
  "status": "healthy",
  "model_loaded": true
}
```

## Project Structure

```
.
├── app.py                 # Flask backend
├── templates/
│   └── index.html        # Frontend UI
├── melanoma_model.pth    # Your trained model (add this)
└── requirements.txt      # Dependencies
```

## Notes

- The app expects binary classification (benign vs malignant)
- Adjust the prediction logic if your model outputs multiple classes
- Default threshold is 0.5 for classification
- Images are automatically resized to 224x224 (adjust if needed)

## Disclaimer

This is for educational purposes only. Not for medical diagnosis.
