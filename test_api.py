import requests

url = "http://127.0.0.1:5000/predict"
data = {
    "motion_intensity": 3,
    "unlock_attempts": 2,
    "sim_change": 0,
    "location_jump": 0,
    "unusual_usage": 1
}

response = requests.post(url, json=data)
print(response.json())