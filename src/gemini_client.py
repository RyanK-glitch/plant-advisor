"""Asks Gemini to write text, working down a list of models when one isn't available.
Both app.py and the evaluation scripts go through this."""
from google import genai
from google.genai import errors, types

# Free-tier Gemini models in the order we try them. Whichever answers first gets the job.
GEMINI_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.5-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3-flash-preview",
]

# These mean the model is busy, rate limited, retired or timed out, so it's worth trying the next one
FALLBACK_CODES = {404, 408, 429, 500, 502, 503, 504}


def generate_with_fallback(api_key, prompt, models=None):
    # 60 seconds per model, so one that hangs doesn't hold up the rest of the list
    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=60_000))
    failures = []

    for model_name in models or GEMINI_MODELS:
        try:
            response = client.models.generate_content(model=model_name, contents=prompt)
            if response.text:
                return response.text, model_name, failures
            failures.append(f"{model_name}: empty response")
        except errors.APIError as error:
            # Anything else (a bad key, a malformed request) will fail on every model, so give up now
            if error.code not in FALLBACK_CODES:
                raise
            failures.append(f"{model_name}: {error.code} {error.status}")
        except Exception as error:
            # Timeouts, dropped connections and other network trouble
            failures.append(f"{model_name}: {type(error).__name__}")

    raise RuntimeError("All Gemini models are currently unavailable. " + "; ".join(failures))
