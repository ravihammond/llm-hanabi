import os
import requests
import json
from dotenv import find_dotenv, load_dotenv

# Load .env into environment
load_dotenv(find_dotenv())

# Grab your key from the environment
api_key = os.getenv("OPENROUTER_API_KEY")
if not api_key:
    raise RuntimeError("OPENROUTER_API_KEY not set in environment")

# Make the request
response = requests.get(
    url="https://openrouter.ai/api/v1/auth/key",
    headers={
        "Authorization": f"Bearer {api_key}"
    }
)

# Pretty-print the JSON response
print(json.dumps(response.json(), indent=2))
