import json
import time
from ..tokenizer import BPETokenizer


owt_input_path = "/Users/khalil/Desktop/College/CS336/CS336-assignment1/data/owt_train.txt"
tinystories_input_path = "/Users/khalil/Desktop/College/CS336/CS336-assignment1/data/TinyStoriesV2-GPT4-train.txt"
def read_first_ten_docs(file_path: str, n: int = 10, delimiter: str = "<|endoftext|>") -> list[str]:
    docs = []
    buf = ""
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        while len(docs) < n:
            chunk = f.read(65536)
            if not chunk:
                if buf:
                    docs.append(buf)
                break
            buf += chunk
            parts = buf.split(delimiter)
            docs.extend(parts[:-1])
            buf = parts[-1]
    return docs[:n]


            





if __name__ == "__main__":
    docs = read_first_ten_docs(file_path=owt_input_path)
    owt_tokenizer = BPETokenizer.from_files(
        "out/owt_bpe/vocab.pkl",
        "out/owt_bpe/merges.pkl",
        ["<|endoftext|>"]
    )
    sample_text = "<|endoftext|>".join(docs)
    num_bytes = len(sample_text.encode("utf-8"))
    t0 = time.perf_counter()
    token_ids = owt_tokenizer.encode(sample_text)
    elapsed = time.perf_counter() - t0

    print(f"OWT Compression ratio: {num_bytes / len(token_ids):.3f} bytes/token")
    print(f"OWT Throughput: {num_bytes / elapsed:,.0f} bytes/sec")

    docs = read_first_ten_docs(file_path=tinystories_input_path)
    tinystories_tokenizer = BPETokenizer.from_files(
            "out/tinystories_bpe/vocab.pkl",
            "out/tinystories_bpe/merges.pkl",
            ["<|endoftext|>"]
        )
    
    sample_text = "<|endoftext|>".join(docs)
    num_bytes = len(sample_text.encode("utf-8"))
    t0 = time.perf_counter()
    token_ids = tinystories_tokenizer.encode(sample_text)
    elapsed = time.perf_counter() - t0

    print(f"tinyStories Compression ratio: {num_bytes / len(token_ids):.3f} bytes/token")
    print(f"tinyStories Throughput: {num_bytes / elapsed:,.0f} bytes/sec")

    docs = read_first_ten_docs(file_path=owt_input_path)
    sample_text = "<|endoftext|>".join(docs)
    num_bytes = len(sample_text.encode("utf-8"))
    t0 = time.perf_counter()
    token_ids = tinystories_tokenizer.encode(sample_text)
    elapsed = time.perf_counter() - t0
    print(f"owt sample with tinystories tokenizer Compression ratio: {num_bytes / len(token_ids):.3f} bytes/token")
    print(f"owt sample with tinystories tokenizer  Throughput: {num_bytes / elapsed:,.0f} bytes/sec")
