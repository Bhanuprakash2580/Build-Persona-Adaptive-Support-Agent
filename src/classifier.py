import os
from typing import Dict

try:
    from google import genai
    from google.genai import types
    from dotenv import load_dotenv
    from .config import GEMINI_MODEL
    load_dotenv()
    _HAS_GEMINI = True
except Exception:
    _HAS_GEMINI = False
    GEMINI_MODEL = "gemini-2.5-flash-preview-09-2025"


def classify_customer_persona(user_message: str) -> Dict:
    """Classify a user message into a persona. Uses Gemini when available, else rule-based fallback."""
    if _HAS_GEMINI and os.environ.get("GEMINI_API_KEY"):
        client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
        system_instruction = (
            "You are a classification engine... Return JSON with persona, confidence, reasoning."
        )
        # Simplified: call model for structured output if desired (omitted detailed schema for brevity)
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=user_message,
                config=types.GenerateContentConfig(system_instruction=system_instruction, temperature=0.1)
            )
            # If Gemini returns JSON text, try parsing
            import json
            return json.loads(response.text)
        except Exception as e:
            print(f"Gemini classification failed: {e}. Using fallback heuristic.")
            pass

    # Fallback heuristic classifier
    text = user_message.lower()
    score = 0.6
    if any(k in text for k in ["api", "header", "token", "config", "stacktrace", "error"]):
        return {"persona": "Technical Expert", "confidence": 0.9, "reasoning": "Technical keywords detected."}
    if any(k in text for k in ["refund", "charge", "billing", "duplicate", "invoice"]):
        return {"persona": "Frustrated User", "confidence": 0.92, "reasoning": "Billing-related vocabulary detected."}
    if any(k in text for k in ["uptime", "impact", "timeline", "roi", "operations"]):
        return {"persona": "Business Executive", "confidence": 0.88, "reasoning": "Business-impact phrasing detected."}

    # Default to Frustrated User if punctuation/tones indicate urgency
    if "!" in text or "not working" in text:
        return {"persona": "Frustrated User", "confidence": 0.75, "reasoning": "Emotional/urgent tone detected."}

    return {"persona": "Technical Expert", "confidence": 0.5, "reasoning": "Defaulting to technical."}


if __name__ == "__main__":
    print(classify_customer_persona("Our production API key stopped working with 401 Unauthorized."))
