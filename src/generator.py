import os
from typing import List, Dict

from .config import CONFIDENCE_THRESHOLD, GEMINI_MODEL

try:
    from google import genai
    from google.genai import types
    _HAS_GEMINI = True
except Exception:
    _HAS_GEMINI = False


def generate_handoff_summary(user_query: str, persona: str, context_chunks: List[Dict]) -> str:
    handoff = {
        "persona": persona,
        "issue": user_query[:200],
        "documents_used": [c.get('source') for c in context_chunks],
        "confidence_score": max([c.get('score', 0.0) for c in context_chunks]) if context_chunks else 0.0,
        "recommended_action": "Review logs and escalate to engineering if necessary."
    }
    import json
    return json.dumps(handoff, indent=2)


def generate_adaptive_response(user_query: str, persona: str, context_chunks: List[Dict]) -> Dict:
    best_score = max([c.get('score', 0.0) for c in context_chunks]) if context_chunks else 0.0
    if best_score < CONFIDENCE_THRESHOLD or not context_chunks:
        return {"escalated": True, "response": "Unable to find confident answer; escalating to human.", "handoff_summary": generate_handoff_summary(user_query, persona, context_chunks)}

    # Compose system prompt depending on persona
    if persona == "Technical Expert":
        persona_instructions = "Provide detailed technical steps, code and root-cause analysis."
    elif persona == "Frustrated User":
        persona_instructions = "Be empathetic, concise, and provide step-by-step simple actions."
    else:
        persona_instructions = "Be concise, focus on business impact and timelines."

    context_text = "\n\n".join([f"Source [{c['source']}]: {c['text']}" for c in context_chunks])

    system_prompt = f"{persona_instructions}\n\nCRITICAL: Use ONLY the context below. Do not hallucinate.\n\n{context_text}"

    if _HAS_GEMINI and os.environ.get('GEMINI_API_KEY'):
        client = genai.Client(api_key=os.environ.get('GEMINI_API_KEY'))
        try:
            response = client.models.generate_content(model=GEMINI_MODEL, contents=user_query, config=types.GenerateContentConfig(system_instruction=system_prompt, temperature=0.2))
            return {"escalated": False, "response": response.text, "handoff_summary": None}
        except Exception as e:
            print(f"Gemini generation failed: {e}. Using fallback response.")
            pass

    # Fallback: assemble a simple grounded response from context
    answer = f"Based on the following sources:\n"
    for c in context_chunks:
        answer += f"- {c.get('source')}: {c.get('text')[:300].strip()}\n"
    if persona == "Frustrated User":
        answer = "I understand this is frustrating. " + answer
    return {"escalated": False, "response": answer, "handoff_summary": None}


if __name__ == '__main__':
    print(generate_adaptive_response('How to reset password', 'Frustrated User', [{'source':'password_reset_guide.pdf','text':'Step 1: Click reset...','score':0.9}]))
