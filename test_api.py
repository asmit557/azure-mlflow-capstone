# ============================================================
# Test Script for Loan Default Prediction API
# Tests correct responses and edge case handling
# ============================================================

import requests
import json

BASE_URL = "http://localhost:8000"

# ============================================================
# TEST CASE 1: Good Borrower (Expected: Non-Default)
# ============================================================
test_good_borrower = {
    "year": 2019, "loan_limit": 0, "Gender": 2, "approv_in_adv": 1,
    "loan_type": 0, "loan_purpose": 0, "Credit_Worthiness": 0,
    "open_credit": 0, "business_or_commercial": 1, "loan_amount": 116500,
    "rate_of_interest": 4.5, "Interest_rate_spread": 0.2,
    "Upfront_charges": 595.0, "term": 360, "Neg_ammortization": 1,
    "interest_only": 1, "lump_sum_payment": 1, "property_value": 508000,
    "construction_type": 1, "occupancy_type": 1, "Secured_by": 0,
    "total_units": 0, "income": 9480, "credit_type": 3,
    "Credit_Score": 758, "co-applicant_credit_type": 0, "age": 1,
    "submission_of_application": 1, "LTV": 80.0, "Region": 3,
    "Security_Type": 1, "dtir1": 45.0
}

# ============================================================
# TEST CASE 2: Risky Borrower (Expected: Default)
# ============================================================
test_risky_borrower = {
    "year": 2019, "loan_limit": 1, "Gender": 0, "approv_in_adv": 0,
    "loan_type": 1, "loan_purpose": 2, "Credit_Worthiness": 1,
    "open_credit": 1, "business_or_commercial": 0, "loan_amount": 500000,
    "rate_of_interest": 8.5, "Interest_rate_spread": 2.5,
    "Upfront_charges": 2000.0, "term": 180, "Neg_ammortization": 0,
    "interest_only": 0, "lump_sum_payment": 0, "property_value": 300000,
    "construction_type": 0, "occupancy_type": 2, "Secured_by": 1,
    "total_units": 2, "income": 3000, "credit_type": 0,
    "Credit_Score": 450, "co-applicant_credit_type": 1, "age": 4,
    "submission_of_application": 0, "LTV": 120.0, "Region": 0,
    "Security_Type": 0, "dtir1": 65.0
}

# ============================================================
# TEST CASE 3: Edge Case - Boundary/Zero values
# ============================================================
test_edge_case = {
    "year": 2019, "loan_limit": 0, "Gender": 1, "approv_in_adv": 0,
    "loan_type": 0, "loan_purpose": 0, "Credit_Worthiness": 0,
    "open_credit": 0, "business_or_commercial": 0, "loan_amount": 0,
    "rate_of_interest": 0, "Interest_rate_spread": 0,
    "Upfront_charges": 0, "term": 0, "Neg_ammortization": 0,
    "interest_only": 0, "lump_sum_payment": 0, "property_value": 0,
    "construction_type": 0, "occupancy_type": 0, "Secured_by": 0,
    "total_units": 0, "income": 0, "credit_type": 0,
    "Credit_Score": 0, "co-applicant_credit_type": 0, "age": 0,
    "submission_of_application": 0, "LTV": 0, "Region": 0,
    "Security_Type": 0, "dtir1": 0
}

headers = {"Content-Type": "application/json"}

# ============================================================
# RUN TESTS
# ============================================================

print("=" * 60)
print("  LOAN DEFAULT PREDICTION API - TEST SUITE")
print("=" * 60)

# Test Root Endpoint
print("\n📌 TEST: Root Endpoint (GET /)")
print("-" * 40)
try:
    response = requests.get(f"{BASE_URL}/")
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
except Exception as e:
    print(f"❌ Error: {e}")

# Test Health Endpoint
print("\n📌 TEST: Health Check (GET /health)")
print("-" * 40)
try:
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
except Exception as e:
    print(f"❌ Error: {e}")

# Test Case 1: Good Borrower
print("\n📌 TEST CASE 1: Good Borrower (POST /predict)")
print("-" * 40)
try:
    response = requests.post(f"{BASE_URL}/predict", json=test_good_borrower, headers=headers)
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
except Exception as e:
    print(f"❌ Error: {e}")

# Test Case 2: Risky Borrower
print("\n📌 TEST CASE 2: Risky Borrower (POST /predict)")
print("-" * 40)
try:
    response = requests.post(f"{BASE_URL}/predict", json=test_risky_borrower, headers=headers)
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
except Exception as e:
    print(f"❌ Error: {e}")

# Test Case 3: Edge Case
print("\n📌 TEST CASE 3: Edge Case - Zero Values (POST /predict)")
print("-" * 40)
try:
    response = requests.post(f"{BASE_URL}/predict", json=test_edge_case, headers=headers)
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
except Exception as e:
    print(f"❌ Error: {e}")

# Test Case 4: Batch Prediction
print("\n📌 TEST CASE 4: Batch Prediction (POST /predict/batch)")
print("-" * 40)
try:
    batch_data = [test_good_borrower, test_risky_borrower]
    response = requests.post(f"{BASE_URL}/predict/batch", json=batch_data, headers=headers)
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
except Exception as e:
    print(f"❌ Error: {e}")

# Test Case 5: Invalid Input (missing fields)
print("\n📌 TEST CASE 5: Edge Case - Missing Fields (POST /predict)")
print("-" * 40)
try:
    bad_data = {"year": 2019, "loan_amount": 100000}  # Missing most fields
    response = requests.post(f"{BASE_URL}/predict", json=bad_data, headers=headers)
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
except Exception as e:
    print(f"❌ Error: {e}")

# Test Case 6: Invalid Input (wrong data type)
print("\n📌 TEST CASE 6: Edge Case - Wrong Data Type (POST /predict)")
print("-" * 40)
try:
    bad_type_data = test_good_borrower.copy()
    bad_type_data["loan_amount"] = "not_a_number"
    response = requests.post(f"{BASE_URL}/predict", json=bad_type_data, headers=headers)
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
except Exception as e:
    print(f"❌ Error: {e}")

print("\n" + "=" * 60)
print("  ✅ ALL TESTS COMPLETE")
print("=" * 60)