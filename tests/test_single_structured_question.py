
import time
import faulthandler

from rag.answer_generator import generate_answer


question = "How should organizations manage cryptographic keys?"

print("=" * 65, flush=True)
print("PRODUCTION ANSWER GENERATOR DIAGNOSTIC", flush=True)
print(f"Question: {question}", flush=True)
print("Starting answer generation...", flush=True)

faulthandler.dump_traceback_later(
    45,
    repeat=True
)

start = time.perf_counter()

try:
    result = generate_answer(question)

    elapsed = time.perf_counter() - start

    print("\nANSWER:", flush=True)
    print(result["answer"], flush=True)

    print("\nSTATUS: SUCCESS", flush=True)
    print(f"Time taken: {elapsed:.2f} seconds", flush=True)

    print("\nSOURCES:", flush=True)

    for source in result["sources"]:
        print(
            f"Page {source['page']} - {source['source']}",
            flush=True
        )

except Exception as error:
    print(
        f"\nERROR: {type(error).__name__}: {error}",
        flush=True
    )

finally:
    faulthandler.cancel_dump_traceback_later()
