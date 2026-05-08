import json
import joblib
import numpy as np
import os
 
 
def init():
    global model
 
    model_dir = os.getenv("AZUREML_MODEL_DIR")
    print("Model dir:", model_dir)
 
    # List all contents recursively
    for root, dirs, files in os.walk(model_dir):
        for f in files:
            print("Found file:", os.path.join(root, f))
 
    # Find .pkl file
    model_path = None
    for root, dirs, files in os.walk(model_dir):
        for file in files:
            if file.endswith(".pkl"):
                model_path = os.path.join(root, file)
                break
        if model_path:
            break
 
    print("Loading model from:", model_path)
    model = joblib.load(model_path)
    print("Model loaded successfully!")
 
 
def run(data):
    try:
        data = json.loads(data)
        input_data = np.array(data["data"])
 
        result = model.predict(input_data)
        return result.tolist()
 
    except Exception as e:
        return {"error": str(e)}
 