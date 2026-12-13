
import time
import ollama

MODEL_NAME = "qwen2.5:1.5b"

QUESTIONS = [
    "What is IAM?",
    "What is MFA?",
    "What does AWS CloudTrail do?",
    "What are DDoS attacks?",
    "How does encryption protect data?",
    "How should organizations manage cryptographic keys?",
    "What is the purpose of AWS Security Groups?",
]

print("=" * 65, flush=True)
print("OLLAMA REPEATED REQUEST TIMING TEST", flush=True)
print("=" * 65, flush=True)

total_start = time.perf_counter()

for index, question in enumerate(QUESTIONS, start=1):

    print(f"\nQUESTION {index}: {question}", flush=True)

    start = time.perf_counter()

    try:
        response = ollama.chat(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Answer in no more than two short sentences. "
                        + question
                    )
                }
            ],
            options={"temperature": 0}
        )

        elapsed = time.perf_counter() - start

        print("STATUS: SUCCESS", flush=True)
        print(f"TIME: {elapsed:.2f} seconds", flush=True)
        print(
            "ANSWER:",
            response["message"]["content"].strip(),
            flush=True
        )

    except Exception as error:
        elapsed = time.perf_counter() - start

        print("STATUS: ERROR", flush=True)
        print(f"TIME: {elapsed:.2f} seconds", flush=True)
        print(f"ERROR: {error}", flush=True)

total_elapsed = time.perf_counter() - total_start

print("\n" + "=" * 65, flush=True)
print(f"TOTAL TIME: {total_elapsed:.2f} seconds", flush=True)
