import os
from dotenv import load_dotenv
from huggingface_hub import HfApi, InferenceClient
from huggingface_hub.errors import HfHubHTTPError

load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")

if not HF_TOKEN:
    raise ValueError("HF_TOKEN not found in environment or .env file.")

# 1. Test if the token itself is valid (does NOT use inference credits)
print("--- 1. Checking Token Authentication ---")
try:
    user_info = HfApi().whoami(token=HF_TOKEN)
    print("Token is VALID!")
    print(f"Account: {user_info.get('name')} | Type: {user_info.get('type')}")
except Exception as e:
    print(f"Token is INVALID or expired: {e}")
    raise SystemExit(1)

# 2. Test if Inference Provider credits are available for LLM calls
print("\n--- 2. Checking Inference API Credits ---")
try:
    client = InferenceClient(api_key=HF_TOKEN)
    res = client.chat_completion(
        model="meta-llama/Llama-3.2-3B-Instruct",
        messages=[{"role": "user", "content": "Say hello in 3 words."}],
        max_tokens=20,
    )
    print("Inference API works! Reply:", res.choices[0].message.content)
except HfHubHTTPError as e:
    if e.response is not None and e.response.status_code == 402:
        print("Token is valid, but your account has 0 Inference Provider credits (402 Payment Required).")
    else:
        print(f"Inference API error: {e}")