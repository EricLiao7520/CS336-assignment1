import os
from abc import ABC
import regex as re
import pickle
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from .pretokenization_example import find_chunk_boundaries
from concurrent.futures import ProcessPoolExecutor, as_completed
SPLIT_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
_MATCH_PATTERN = re.compile(SPLIT_PATTERN)
_BYTE_TOKEN = [bytes([i]) for i in range(256)]
NUM_PROCESSES = 16
class Tokenizer(ABC):
    """Abstract interface for a tokenizer."""
    def encode(self, text: str) -> list[int]:
        raise NotImplementedError
    def decode(self, ids: list[int]) -> str:
        raise NotImplementedError

class BPETokenizer(Tokenizer):
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None):
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens if special_tokens else []
        self.bytes_to_id = {token_bytes: token_id for token_id, token_bytes in self.vocab.items()}
        for token in self.special_tokens:
            token_bytes = token.encode("utf-8")
            if token_bytes not in self.bytes_to_id:
                new_id = len(self.vocab)
                self.vocab[new_id] = token_bytes
                self.bytes_to_id[token_bytes] = new_id
        self.merge_orders = {order: token for token, order in enumerate(self.merges)}
        if self.special_tokens:
            sorted_special_tokens = sorted(special_tokens, key=lambda x : len(x), reverse=True)
            self._speical_set = set(sorted_special_tokens)
            self._special_patterns = re.compile("(" + "|".join(re.escape(token) for token in sorted_special_tokens) + ")")
        else:
            self._speical_set = set()
            self._special_patterns = None
        
            
    @classmethod
    def from_files(cls, vocab_filepath: str, merges_filepath:str, special_tokens:list[str] | None = None):
        with open(vocab_filepath, "rb") as vf:
            vocab = pickle.load(vf)
        with open(merges_filepath, "rb") as mf:
            merges = pickle.load(mf)
        return cls(vocab, merges, special_tokens)
        
    def eariest_encode_pair(self, encode_bytes: bytes) -> list[int]:
        tokens = [_BYTE_TOKEN[b] for b in encode_bytes]
        while len(tokens) >= 2:
            best_pair = None
            best_rank = None
            for pair in zip(tokens, tokens[1:]):
                rank = self.merge_orders.get(pair)
                if rank is not None and (best_rank is None or  best_rank > rank):
                    best_pair = pair
                    best_rank = rank
            if best_pair is None:
                break
            token_a, token_b = best_pair
            merged_pair = token_a + token_b
            new_tokens = []
            i  = 0
            while i < len(tokens):
                if i < len(tokens) - 1 and token_a == tokens[i] and token_b == tokens[i + 1]:
                    new_tokens.append(merged_pair)
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            tokens = new_tokens
        return [self.bytes_to_id[t] for t in tokens]

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        chunks = self._special_patterns.split(text) if self._special_patterns else [text]
        ids  = []
        for chunk in chunks:
            if not chunk:
                continue
            if chunk in self._speical_set:
                ids.append(self.bytes_to_id[chunk.encode("utf-8")])
            else:
                for match in _MATCH_PATTERN.finditer(chunk):
                    ids.extend(self.eariest_encode_pair(match.group(0).encode("utf-8")))
        return ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for text in iterable:
            yield from self.encode(text)

    def decode(self, ids: list[int]) -> str:
        raw_bytes = b"".join(self.vocab[id] for id in ids)
        return raw_bytes.decode("utf-8", errors="replace")


def _process_chunk(
    args: tuple[os.PathLike, int, int, list[str]]
    ) -> Counter[bytes]:
    file_path, start, end, special_tokens = args
    with open(file_path, "rb") as f:
        f.seek(start)
        raw = f.read(end - start)
    text = raw.decode("utf-8", errors="ignore")
    del raw
    if special_tokens:
        skipped = [
            re.escape(special_token) for special_token in sorted(special_tokens, key=lambda x : len(x), reverse=True)
        ]

        chunks = re.split("|".join(skipped),text) # "|" means regex OR
        del text
    else:
        chunks = [text]
        del text

    #Pre_tokenization
    partial_count = Counter()
    for chunk in chunks:
        if not chunk:
            continue
        for match in _MATCH_PATTERN.finditer(chunk):
            partial_count[match.group(0).encode("utf-8")] += 1
    return partial_count

def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str]
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    vocab: dict[int, bytes] = {i: _BYTE_TOKEN[i] for i in range(256)}
    existed_tokens: set[bytes] = set(vocab.values())
    for special_token in special_tokens:
        token_bytes = special_token.encode("utf-8")
        if token_bytes not in existed_tokens:
            existed_tokens.add(token_bytes)
            vocab[len(vocab)] = token_bytes
    freq_count = Counter()
    with open(input_path, "rb") as f:
        if special_tokens:
            boundaries = find_chunk_boundaries(f, NUM_PROCESSES, special_tokens[0].encode("utf-8"))
        else:
            f.seek(0, os.SEEK_END)
            boundaries = [0, f.tell()]
    tasks = [(input_path, start, end, special_tokens) for start, end in zip(boundaries[:-1], boundaries[1:])]
    if tasks:
        with ProcessPoolExecutor(max_workers=min(NUM_PROCESSES, len(tasks))) as executor:
            futures = [
                executor.submit(_process_chunk, task)
                for task in tasks
            ]
            for future in as_completed(futures):
                freq_count.update(future.result())
        
    word_freq:  dict[tuple[bytes, ...], int] = {tuple(_BYTE_TOKEN[b] for b in word_bytes):count for word_bytes, count in freq_count.items()}
    del freq_count
    pair_freq:  dict[tuple[bytes, ...], int] = defaultdict(int)
    for word, freq in word_freq.items():
        for pair in zip(word, word[1:]):
            pair_freq[pair] += freq
            
    merges: list[tuple[bytes, bytes]] = []

    #Merge
    while len(vocab) < vocab_size:
        if not pair_freq:
            break

        best_max_pair = max(pair_freq, key=lambda p: (pair_freq[p],p))

        token_a, token_b = best_max_pair
        new_token = token_a + token_b
        vocab[len(vocab)] = new_token
        size = len(vocab)
        if size % 1_000 == 0:
            print(f"Vocabulary size: {size:,}", flush=True)
        existed_tokens.add(new_token)
        merges.append(best_max_pair)
        
        changed_words: list[tuple[tuple[bytes, ...], tuple[bytes, ...], int]] = []
        for word, freq in word_freq.items():
            if token_a not in word or token_b not in word:
                continue

            new_word = []
            i = 0 
            changed = False
            while i < len(word):
                if i < len(word) - 1 and token_a == word[i] and token_b == word[i + 1]:
                    new_word.append(new_token)
                    i += 2
                    changed = True
                else:
                    new_word.append(word[i])
                    i +=1 

            if changed:
                for pair in zip(word, word[1:]):
                    pair_freq[pair] -= freq
                    if pair_freq[pair] <= 0:
                        del pair_freq[pair]
                new_word_tuple = tuple(new_word)
                for new_pair in zip(new_word, new_word[1:]):
                    pair_freq[new_pair] += freq
                changed_words.append((word, new_word_tuple, freq))

        for old_word, new_word_tuple, freq in changed_words:
            del word_freq[old_word]
            word_freq[new_word_tuple] = word_freq.get(new_word_tuple, 0) + freq

    return vocab, merges

            
                    
                    




        