
import json
import time
import ollama

from tests.test_structured_answer_timing import (
    run_question
)

QUESTIONS = [
    "DDoS attacks",
    "How do backups and disaster recovery protect cloud systems?",
    "What causes data breaches in cloud environments?"
]

client = ollama.Client(timeout=90.0)

print("=" * 65, flush=True)
print("MALFORMED JSON DIAGNOSTIC", flush=True)

for index, question in enumerate(QUESTIONS, start=1):

    print(f"\nQUESTION {index}: {question}", flush=True)

    result = run_question(question, client)

    print("STATUS:", result["status"], flush=True)
    print("GENERATION TIME:", result["generation_seconds"], flush=True)
    print("RESPONSE LENGTH:", result["response_characters"], flush=True)
    print("ERROR:", result["error"], flush=True)

print("\nDIAGNOSTIC FINISHED", flush=True)
