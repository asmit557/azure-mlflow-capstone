import json
import joblib
import numpy as np
import os


def init():
    global model

    model_dir = os.getenv("AZUREML_MODEL_DIR")
    print("Model dir:", model_dir)

    # Walk through subdirectory where Azure ML places the model
    model_path = os.path.join(model_dir, "loan-default-model", "1", "loan-default-best-model.pkl")

    # Safer alternative - auto-find the .pkl file
    # for root, dirs, files in os.walk(model_dir):
    #     for file in files:
    #         if file.endswith(".pkl"):
    #             model_path = os.path.join(root, file)
    #             break

    print("Model path:", model_path)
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