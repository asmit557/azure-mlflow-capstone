from azure.ai.ml import MLClient
from azure.identity import DefaultAzureCredential
import requests
import json

ml_client = MLClient.from_config(DefaultAzureCredential())

endpoint = ml_client.online_endpoints.get("loan-default-endpoint")

print("REST endpoint:", endpoint)
print("Scoring URI:", endpoint.scoring_uri)

keys = ml_client.online_endpoints.get_keys("loan-default-endpoint")
print("Primary Key:", keys.primary_key)

# Call API (Prediction using REST API)
url = endpoint.scoring_uri
key = keys.primary_key

headers = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {key}"
}

# Test Case 1: Good borrower
data = {
    "data": [[ 2019, 0, 2, 1, 0, 0, 0, 0, 1, 116500,
               4.5, 0.2, 595.0, 360, 1, 1, 1, 508000,
               1, 1, 0, 0, 9480, 3, 758, 0, 1, 1,
               80.0, 3, 1, 45.0 ]]
}

response = requests.post(url, headers=headers, json=data)
print("\nTest 1 - Good Borrower:")
print("Predictions:", response.json())

# Test Case 2: Risky borrower
data2 = {
    "data": [[ 2019, 1, 0, 0, 1, 2, 1, 1, 0, 500000,
               8.5, 2.5, 2000.0, 180, 0, 0, 0, 300000,
               0, 2, 1, 2, 3000, 0, 450, 1, 4, 0,
               120.0, 0, 0, 65.0 ]]
}

response = requests.post(url, headers=headers, json=data2)
print("\nTest 2 - Risky Borrower:")
print("Predictions:", response.json())

# Test Case 3: Batch prediction
data_batch = {
    "data": [
        [ 2019, 0, 2, 1, 0, 0, 0, 0, 1, 116500,
          4.5, 0.2, 595.0, 360, 1, 1, 1, 508000,
          1, 1, 0, 0, 9480, 3, 758, 0, 1, 1,
          80.0, 3, 1, 45.0 ],
        [ 2019, 1, 0, 0, 1, 2, 1, 1, 0, 500000,
          8.5, 2.5, 2000.0, 180, 0, 0, 0, 300000,
          0, 2, 1, 2, 3000, 0, 450, 1, 4, 0,
          120.0, 0, 0, 65.0 ]
    ]
}

response = requests.post(url, headers=headers, json=data_batch)
print("\nTest 3 - Batch Predictions:")
print("Predictions:", response.json())