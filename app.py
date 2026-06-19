import os
import argparse
from dotenv import load_dotenv

load_dotenv()

from src.classifier import classify_customer_persona
from src.rag_pipeline import LocalRAGPipeline
from src.generator import generate_adaptive_response


def cli_loop():
    print("Persona-Adaptive Support Agent (type 'exit' to quit)")
    rag = LocalRAGPipeline()
    rag.ingest_directory('data')
    while True:
        q = input("\nUser: ")
        if not q or q.strip().lower() in ('exit','quit'):
            break
        cls = classify_customer_persona(q)
        persona = cls.get('persona')
        print(f"Detected persona: {persona} (confidence {cls.get('confidence')})")
        ctx = rag.retrieve_context(q, top_k=3)
        print("Retrieved sources:")
        for c in ctx:
            print(f" - {c.get('source')} (score={c.get('score'):.2f})")
        resp = generate_adaptive_response(q, persona, ctx)
        print('\nAgent response:')
        print(resp.get('response'))
        if resp.get('escalated'):
            print('\n-- Escalation triggered --')
            print(resp.get('handoff_summary'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cli', action='store_true', help='Run CLI loop')
    args = parser.parse_args()
    if args.cli:
        cli_loop()
    else:
        print("Run with --cli to start interactive CLI.")
