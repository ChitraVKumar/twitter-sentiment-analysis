import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Twitter API Credentials
API_KEY = os.getenv('API_KEY')
API_SECRET = os.getenv('API_SECRET')
BEARER_TOKEN = os.getenv('BEARER_TOKEN')
ACCESS_TOKEN = os.getenv('ACCESS_TOKEN')
ACCESS_SECRET = os.getenv('ACCESS_SECRET')

# Validate credentials are loaded
if not all([API_KEY, API_SECRET, BEARER_TOKEN, ACCESS_TOKEN, ACCESS_SECRET]):
    raise ValueError(
        "Missing API credentials!\n"
        "Check your .env file has all 5 keys"
    )

print("Configuration loaded successfully")