
import time
import faulthandler

from tests.test_structured_answer_citation_recovery import (
    generate_structured_answer
)


QUESTIONS = [
    "What are the responsibilities of AWS customers?",
    "What is the purpose of IAM permissions?",
    "How does MFA improve cloud security?",
    "How does CloudTrail help monitor AWS activity?",
    "What are DDoS attacks?",
    "How does AWS encryption protect sensitive data?",
    "How should organizations manage cryptographic keys?",
]


print("=" * 70, flush=True)
print("SEQUENTIAL STRUCTURED ANSWER DIAGNOSTIC", flush=True)
print("Testing questions 1 through 7 in sequence", flush=True)
print("=" * 70, flush=True)

faulthandler.dump_traceback_later(45, repeat=True)

total_start = time.perf_counter()

try:
    for index, question in enumerate(QUESTIONS, start=1):

        print("\n" + "-" * 70, flush=True)
        print(f"QUESTION {index}: {question}", flush=True)
        print("Generating answer...", flush=True)

        start = time.perf_counter()

        try:
            result = generate_structured_answer(question)

            elapsed = time.perf_counter() - start

            print("\nSTATUS:", result["status"], flush=True)
            print(f"TIME: {elapsed:.2f} seconds", flush=True)
            print("ANSWER:", flush=True)
            print(result["answer"], flush=True)

        except Exception as error:
            elapsed = time.perf_counter() - start

            print(
                f"ERROR: {type(error).__name__}: {error}",
                flush=True
            )
            print(f"TIME: {elapsed:.2f} seconds", flush=True)

            break

    total_elapsed = time.perf_counter() - total_start

    print("\n" + "=" * 70, flush=True)
    print("SEQUENTIAL TEST FINISHED", flush=True)
    print(f"TOTAL TIME: {total_elapsed:.2f} seconds", flush=True)

finally:
    faulthandler.cancel_dump_traceback_later()
