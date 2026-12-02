import os
import time
import numpy as np
from collections import deque
from ..tokenizer import BPETokenizer
from ..pretokenization_example import find_chunk_boundaries
from concurrent.futures import ProcessPoolExecutor
_CHUNK_SIZE = 16 * 1024 * 1024
_WORKER_TOKENIZER: BPETokenizer | None = None
def _init_worker(vocab_path: str, merges_path: str, special_tokens: list[str]):
    global _WORKER_TOKENIZER
    _WORKER_TOKENIZER = BPETokenizer.from_files(vocab_path, merges_path, special_tokens)
def _encode_chunk(args: tuple[str, int, int]) -> np.ndarray:
    file_path, start, end = args
    with open(file_path, "rb") as f:
        f.seek(start)
        raw = f.read(end - start)
    chunk = raw.decode("utf-8", errors="replace")  
    assert _WORKER_TOKENIZER is not None
    ids = _WORKER_TOKENIZER.encode(chunk)
    return np.asarray(ids, dtype=np.uint16)


def encode_dataset(
    input_path: str,
    output_path: str,
    vocab_path: str,
    merges_path: str,
    special_tokens: list[str] = ["<|endoftext|>"],
    max_workers: int = 14
    ):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(input_path, "rb") as f:
        f.seek(0, os.SEEK_END)
        file_size = f.tell()
        f.seek(0)
        num_chunks = max(1, file_size // _CHUNK_SIZE)
        boundaries = find_chunk_boundaries(f, num_chunks, special_tokens[0].encode("utf-8"))
    tasks = [(input_path, start, end) for start, end in zip(boundaries[:-1], boundaries[1:])]
    task_iter = iter(tasks)
    in_flight = deque()
    with ProcessPoolExecutor(max_workers=min(max_workers, len(tasks)), initializer=_init_worker, initargs=(vocab_path, merges_path, special_tokens)) as executor, open(output_path, "wb") as out_f:
        for _ in range(max_workers * 2):
            task = next(task_iter, None)
            if task is None:
                break
            in_flight.append(executor.submit(_encode_chunk, task))
        done = 0
        while in_flight:
            arr = in_flight.popleft().result()
            arr.tofile(out_f)
            done += 1
            if done % 100 == 0 or done == len(tasks):
                print(f"[{output_path}] {done}/{len(tasks)} chunks", flush=True)
            task = next(task_iter, None)
            if task is not None:
                in_flight.append(executor.submit(_encode_chunk, task))
    
        
if __name__ == "__main__":
    data_dir = "/Users/khalil/Desktop/College/CS336/CS336-assignment1"
    jobs = [
        (
            f"{data_dir}/data/TinyStoriesV2-GPT4-valid.txt",
            "out/tokens/tinystories_valid.bin",
            "out/tinystories_bpe/vocab.pkl",
            "out/tinystories_bpe/merges.pkl",
        ),
        (
            f"{data_dir}/data/TinyStoriesV2-GPT4-train.txt",
            "out/tokens/tinystories_train.bin",
            "out/tinystories_bpe/vocab.pkl",
            "out/tinystories_bpe/merges.pkl",
        ),
        (
            f"{data_dir}/data/owt_valid.txt",
            "out/tokens/owt_valid.bin",
            "out/owt_bpe/vocab.pkl",
            "out/owt_bpe/merges.pkl",
        ),
        (
            f"{data_dir}/data/owt_train.txt",
            "out/tokens/owt_train.bin",
            "out/owt_bpe/vocab.pkl",
            "out/owt_bpe/merges.pkl",
        )
    ]
    for inp, out, v_path, m_path in jobs:
        encode_dataset(inp, out, v_path, m_path)
