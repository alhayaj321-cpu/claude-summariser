import os
from dotenv import load_dotenv
from openai import OpenAI, APIStatusError, APIConnectionError

# 1. Configurable variables at the top of the file
MODEL = "gpt-4o-mini"
MAX_TOKENS = 50
TEMPERATURE = 0.5

# Load environment variables from .env file
load_dotenv()

# Retrieve API key
api_key = os.getenv("GITHUB_TOKEN")

def summarize_document():
    # Verify the key is loaded
    if not api_key:
        print("Error: GITHUB_TOKEN not found in environment.")
        return

    # Read the text document
    try:
        with open("document.txt", "r", encoding="utf-8") as file:
            document_content = file.read()
    except FileNotFoundError:
        print("Error: document.txt not found. Please create it first.")
        return
    except Exception as e:
        print(f"Error reading document.txt: {e}")
        return

    # 1. Verify the document is not empty
    if not document_content.strip():
        print("Error: The document.txt file is empty. Please add some text.")
        return

    # Initialize the client pointing to GitHub Models
    client = OpenAI(
        base_url="https://models.inference.ai.azure.com",
        api_key=api_key
    )

    try:
        # Call the API directly using GitHub Models (OpenAI Chat Completions format)
        response = client.chat.completions.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            temperature=TEMPERATURE,
            messages=[
                {
                    "role": "system",
                    "content": "You are a precise summariser. Answer in 3 bullet points."
                },
                {
                    "role": "user",
                    "content": f"Please summarise the following document:\n\n{document_content}"
                }
            ]
        )
        
        # Print the response text and the stop reason (for your notes)
        print("--- Summary ---")
        print(response.choices[0].message.content)
        print("----------------")
        print(f"Stop Reason: {response.choices[0].finish_reason}")

    except APIStatusError as e:
        # Handle API status errors (e.g., 400 Bad Request, 401 Unauthorized, 429 Rate Limit)
        if e.status_code == 400:
            print("API Error (400 - Bad Request): Please check if the model name is correct, the document is not too large, or if your account has billing issues.")
        elif e.status_code == 401:
            print(f"Check your API key. Details: {e.message}")
        elif e.status_code == 429:
            print("Rate limit reached. Please wait before retrying.")
        else:
            print(f"API Error ({e.status_code}): {e.message}")
            
    except APIConnectionError as e:
        # Handle API connection / network transit issues
        print("Network error connecting to GitHub Models API. Please check your connection.")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

if __name__ == "__main__":
    summarize_document()
