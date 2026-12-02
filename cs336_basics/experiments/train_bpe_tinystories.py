from tests.adapters import run_train_bpe
import pickle
import resource
from pathlib import Path
import time
input_path = "/Users/khalil/Desktop/College/CS336/CS336-assignment1/data/TinyStoriesV2-GPT4-train.txt"
output_dir = Path("out/tinystories_bpe")
if __name__ == "__main__":
    start_time = time.perf_counter()
    vocab, merges = run_train_bpe(
        input_path=input_path,
        vocab_size=10000,
        special_tokens=["<|endoftext|>"],
    )
    print(len(vocab), len(merges))
    elapsed = time.perf_counter() - start_time

    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "vocab.pkl", "wb") as f:
        pickle.dump(vocab, f)
    with open(output_dir / "merges.pkl", "wb") as f:
        pickle.dump(merges, f)

    longest_token = max(vocab.values(), key=len)
    print(f"Vocab size: {len(vocab)}, Merges: {len(merges)}")
    print(f"Time: {elapsed:.2f} s ({elapsed / 60:.2f} min)")
    print(f"Longest token ({len(longest_token)} bytes): {longest_token!r}")
    print(f"Decoded: {longest_token.decode('utf-8', errors='replace')!r}")
