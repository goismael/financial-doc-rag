from dotenv import load_dotenv
import os
from pathlib import Path
from google import genai
from google.genai import types

# Load environment
current_dir = Path(__file__).parent
load_dotenv(dotenv_path=current_dir / '.env')

api_key = os.getenv("GOOGLE_API_KEY")
print(f"API Key: {api_key[:10]}...")

# Configure client
client = genai.Client(api_key=api_key)

# Test simple generation
try:
    response = client.models.generate_content(
        model='gemini-2.0-flash-exp',  # Updated model name
        contents='Say hello in one sentence'
    )
    print(f"✅ Success: {response.text}")
except Exception as e:
    print(f"❌ Error: {e}")