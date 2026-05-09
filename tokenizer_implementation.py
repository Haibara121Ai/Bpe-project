from __future__ import annotations

import json
from collections.abc import Iterable

import regex as re

from train_bpe import PAT


class BPETokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ) -> None:
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens or []
        self.inverse_vocab = {token: token_id for token_id, token in vocab.items()}
        self.merge_ranks = {pair: rank for rank, pair in enumerate(merges)}

        missing = [
            token for token in self.special_tokens if token.encode("utf-8") not in self.inverse_vocab
        ]
        if missing:
            raise ValueError(f"special tokens missing from vocab: {missing}")

    @classmethod
    def from_files(
        cls,
        vocab_path: str,
        merges_path: str,
        special_tokens: list[str] | None = None,
    ) -> BPETokenizer:
        with open(vocab_path, encoding="utf-8") as f:
            raw_vocab = json.load(f)
        with open(merges_path, encoding="utf-8") as f:
            raw_merges = json.load(f)

        vocab = {int(token_id): bytes(token) for token_id, token in raw_vocab.items()}
        merges = [(bytes(left), bytes(right)) for left, right in raw_merges]
        return cls(vocab, merges, special_tokens)

    def save(self, vocab_path: str, merges_path: str) -> None:
        with open(vocab_path, "w", encoding="utf-8") as f:
            json.dump(
                {str(token_id): list(token) for token_id, token in self.vocab.items()},
                f,
                ensure_ascii=False,
                indent=2,
            )
        with open(merges_path, "w", encoding="utf-8") as f:
            json.dump(
                [[list(left), list(right)] for left, right in self.merges],
                f,
                ensure_ascii=False,
                indent=2,
            )

    def encode(self, text: str) -> list[int]:
        token_ids: list[int] = []
        for piece in self._split_text(text):
            if piece in self.special_tokens:
                token_ids.append(self.inverse_vocab[piece.encode("utf-8")])
                continue

            for match in PAT.finditer(piece):
                token_ids.extend(self._encode_pretoken(match.group(0).encode("utf-8")))
        return token_ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterable[int]:
        for text in iterable:
            yield from self.encode(text)

    def decode(self, ids: list[int]) -> str:
        token_bytes = b"".join(self.vocab[token_id] for token_id in ids)
        return token_bytes.decode("utf-8", errors="replace")

    def _split_text(self, text: str) -> list[str]:
        if not self.special_tokens:
            return [text]

        special_tokens = sorted(self.special_tokens, key=len, reverse=True)
        pattern = "(" + "|".join(re.escape(token) for token in special_tokens) + ")"
        return [piece for piece in re.split(pattern, text) if piece]

    def _encode_pretoken(self, token: bytes) -> list[int]:
        parts = [bytes([byte]) for byte in token]

        while len(parts) >= 2:
            best_index = -1
            best_rank = len(self.merge_ranks)

            for i in range(len(parts) - 1):
                rank = self.merge_ranks.get((parts[i], parts[i + 1]))
                if rank is not None and rank < best_rank:
                    best_index = i
                    best_rank = rank

            if best_index == -1:
                break

            parts = (
                parts[:best_index]
                + [parts[best_index] + parts[best_index + 1]]
                + parts[best_index + 2 :]
            )

        return [self.inverse_vocab[part] for part in parts]
