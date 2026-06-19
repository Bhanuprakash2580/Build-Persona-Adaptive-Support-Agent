from typing import List, Dict
from .config import CONFIDENCE_THRESHOLD


def should_escalate(context_chunks: List[Dict], sensitive_keywords: List[str]=None) -> bool:
    if not context_chunks:
        return True
    best = max([c.get('score', 0.0) for c in context_chunks])
    if best < CONFIDENCE_THRESHOLD:
        return True
    if sensitive_keywords:
        for c in context_chunks:
            txt = c.get('text','').lower()
            for kw in sensitive_keywords:
                if kw.lower() in txt:
                    return True
    return False


def generate_handoff_summary(user_query: str, persona: str, context_chunks: List[Dict]) -> Dict:
    sources = [c.get('source') for c in context_chunks]
    return {
        "persona": persona,
        "issue": user_query,
        "documents_used": sources,
        "attempted_steps": [],
        "recommendation": "Please review logs, investigate billing/account status, and contact customer."
    }
