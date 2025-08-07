import fitz  # PyMuPDF
import os
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables
load_dotenv()

# Set Groq API key and endpoint
groq_api_key = os.getenv("GROQ_API_KEY")
os.environ["OPENAI_API_KEY"] = groq_api_key  # Required by OpenAI client
os.environ["OPENAI_BASE_URL"] = "https://api.groq.com/openai/v1"

# Initialize OpenAI-compatible client for Groq
client = OpenAI(api_key=groq_api_key, base_url="https://api.groq.com/openai/v1")


def extract_text_from_pdf(uploaded_file):
    """
    Extracts text from a PDF file using PyMuPDF.
    
    Args:
        uploaded_file: A file-like object (e.g., uploaded via Streamlit).
    
    Returns:
        str: The extracted plain text.
    """
    doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text()
    return text


def ask_openai(prompt, max_tokens=500, model="llama3-70b-8192"):
    """
    Sends a prompt to the Groq API using OpenAI-compatible client.
    
    Args:
        prompt (str): The question or instruction.
        max_tokens (int): Max response length.
        model (str): Groq-supported model (e.g., llama3-70b-8192).
    
    Returns:
        str: Response from the model.
    """
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.5,
        max_tokens=max_tokens
    )
    return response.choices[0].message.content.strip()
