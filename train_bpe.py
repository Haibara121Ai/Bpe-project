from collections import Counter
import regex as re

PAT = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

def _split_on_special_tokens(text: str, special_tokens: list[str]) -> list[str]:
    if not special_tokens:
        return [text]

    pattern = "|".join(re.escape(token) for token in sorted(special_tokens, key=len, reverse=True))
    return [part for part in re.split(pattern, text) if part]


def _pretokenize(text: str, special_tokens: list[str]) -> Counter[tuple[bytes, ...]]:
    word_counts: Counter[tuple[bytes, ...]] = Counter()
    _add_pretokens(word_counts, text, special_tokens)
    return word_counts


def _add_pretokens(
    word_counts: Counter[tuple[bytes, ...]],
    text: str,
    special_tokens: list[str],
) -> None:
    for chunk in _split_on_special_tokens(text, special_tokens):
        for match in PAT.finditer(chunk):
            token_bytes = match.group(0).encode("utf-8")
            word_counts[tuple(bytes([byte]) for byte in token_bytes)] += 1


def _pretokenize_file(input_path: str, special_tokens: list[str]) -> Counter[tuple[bytes, ...]]:
    word_counts: Counter[tuple[bytes, ...]] = Counter()
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            _add_pretokens(word_counts, line, special_tokens)
    return word_counts


def _count_pairs(word_counts: Counter[tuple[bytes, ...]]) -> Counter[tuple[bytes, bytes]]:
    pair_counts: Counter[tuple[bytes, bytes]] = Counter()
    for word, count in word_counts.items():
        for i in range(len(word) - 1):
            pair_counts[(word[i], word[i + 1])] += count
    return pair_counts


def _merge_word(word: tuple[bytes, ...], pair: tuple[bytes, bytes]) -> tuple[bytes, ...]:
    merged: list[bytes] = []
    i = 0
    while i < len(word):
        if i < len(word) - 1 and word[i] == pair[0] and word[i + 1] == pair[1]:
            merged.append(pair[0] + pair[1])
            i += 2
        else:
            merged.append(word[i])
            i += 1
    return tuple(merged)


def train_bpe(
    input_path: str,
    vocab_size: int,
    special_tokens: list[str] | None = None,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    special_tokens = special_tokens or []
    if vocab_size < 256 + len(special_tokens):
        raise ValueError("vocab_size must be at least 256 + len(special_tokens)")

    vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    
    for token in special_tokens:
        vocab[len(vocab)] = token.encode("utf-8")

    merges: list[tuple[bytes, bytes]] = []
    word_counts = _pretokenize_file(input_path, special_tokens)

    while len(vocab) < vocab_size:
        pair_counts = _count_pairs(word_counts)
        if not pair_counts:
            break

        best_pair = max(pair_counts, key=lambda pair: (pair_counts[pair], pair))
        merged_token = best_pair[0] + best_pair[1]
        merges.append(best_pair)
        vocab[len(vocab)] = merged_token

        new_word_counts: Counter[tuple[bytes, ...]] = Counter()
        for word, count in word_counts.items():
            new_word_counts[_merge_word(word, best_pair)] += count
        word_counts = new_word_counts

    return vocab, merges
