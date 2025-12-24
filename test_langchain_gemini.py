from dotenv import load_dotenv
import os
from pathlib import Path
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment
current_dir = Path(__file__).parent
load_dotenv(dotenv_path=current_dir / '.env')

print("Testing Gemini with LangChain...")

try:
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash-exp",
        temperature=0
    )
    
    response = llm.invoke("Say hello in one sentence")
    print(f"✅ Success: {response.content}")
except Exception as e:
    print(f"❌ Error: {e}")