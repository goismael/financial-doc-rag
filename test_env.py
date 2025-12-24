from dotenv import load_dotenv
import os
from pathlib import Path

# Get the directory where this script is located
current_dir = Path(__file__).parent

# Load .env from the same directory as this script
env_path = current_dir / '.env'
print(f"Looking for .env at: {env_path}")
print(f".env exists: {env_path.exists()}")

load_dotenv(dotenv_path=env_path)

api_key = os.getenv("GOOGLE_API_KEY")

if api_key:
    print(f"✅ API Key loaded: {api_key[:10]}...")
else:
    print("❌ No API key found. Check your .env file.")
    print("Let's check what's in the .env file:")
    if env_path.exists():
        with open(env_path, 'r') as f:
            content = f.read()
            print(f"Content: '{content}'")