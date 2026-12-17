import re
import json
from collections import Counter
import heapq


class Tokenizer:
    def __init__(self, vocab_size, special_tokens=None):
        self.vocab_size = vocab_size
        self.vocab = []
        self.base_vocab = {}
        self.merges = {}

        self.special_tokens = special_tokens or []
        self.trained = False

        # Escape special tokens and prioritize longer tokens.
        special_pattern = "|".join(
            re.escape(token)
            for token in sorted(
                self.special_tokens,
                key=len,
                reverse=True
            )
        )

        self.str_pattern = (
            (special_pattern + "|") if special_pattern else ""
        ) + (
            r"[\u1200-\u135A\u135D-\u135F]+"
            r"|[\u1360-\u1368]"
            r"|[\u1369-\u137F]+"
            r"|[0-9]+"
            r"|[^\S\n]+"
            r"|\n+"
            r"|."
        )

        self.pattern = re.compile(self.str_pattern, re.UNICODE)


    def _get_stats(self, sequences):
        stats = Counter()
        for tokens, frequency in sequences.items():
            for pair in zip(tokens, tokens[1:]):
                stats[pair] += frequency

        return stats

    def _merge_weighted(self, sequences, pair, new_idx):
        merged_sequences = Counter()

        for tokens, frequency in sequences.items():
            new_tokens = []
            i = 0

            while i < len(tokens):
                if (
                    i < len(tokens) - 1
                    and tokens[i] == pair[0]
                    and tokens[i + 1] == pair[1]
                ):
                    new_tokens.append(new_idx)
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1

            merged_sequences[tuple(new_tokens)] += frequency

        return merged_sequences



    def _raw_tokenize(self, text):
        tokens = []

        for piece in self.pattern.finditer(text):
            value = piece.group()

            if value in self.special_tokens:
                tokens.append(self.base_vocab[value])
            else:
                for char in value:
                    if not char in self.base_vocab:
                        tokens.append(self.base_vocab["<unk>"])
                    else:
                        tokens.append(self.base_vocab[char])
        return tokens

    
    def train(self, input_dataset):

        if self.trained:
            raise ValueError("Tokenizer already trained.")

        if self.vocab_size <= len(self.special_tokens):
            raise ValueError("Vocabulary size is too small.")

        self.base_vocab = {}
        self.vocab = {}
        self.merges = {}
        self.inverse_vocab = {}

        # 1. Initialize base vocabulary
        self.base_vocab = {
            special: i
            for i, special in enumerate(self.special_tokens)
        }

        for char in sorted(set(input_dataset)):
            if char not in self.base_vocab:
                self.base_vocab[char] = len(self.base_vocab)

        self.vocab = {
            idx: token
            for token, idx in self.base_vocab.items()
        }

        # 2. Build weighted pre-tokenized sequences
        sequences = Counter()

        for match in self.pattern.finditer(input_dataset):
            tokens = tuple(self._raw_tokenize(match.group()))
            sequences[tokens] += 1

        # 3. Learn merges
        total_merges = self.vocab_size - len(self.vocab)

        for i in range(total_merges):

            stats = self._get_stats(sequences)

            if not stats:
                break

            max_pair = max(stats, key=stats.get)

            new_idx = len(self.vocab)

            sequences = self._merge_weighted(
                sequences,
                max_pair,
                new_idx
            )

            first, second = max_pair

            self.vocab[new_idx] = (
                self.vocab[first] + self.vocab[second]
            )

            self.merges[max_pair] = new_idx

            if i % 100 == 0:
                print(
                    f"Merge {i}: {max_pair} -> {new_idx}, "
                    f"frequency={stats[max_pair]}"
                )
        assert len(self.vocab) == self.vocab_size

        #checking bugs of tokenization!

        assert len(self.merges) == (
            len(self.vocab) - len(self.base_vocab)
        )

        assert len(set(self.merges.values())) == len(self.merges)

        self.trained = True

            

    def save(self, path):
        data = {
            "version": 1,
            "algorithm": "UNICODE-BPE",
            "vocab_size": self.vocab_size,
            "special_tokens": self.special_tokens,
            "pattern" : self.str_pattern,

            # Token ID -> token string
            "vocab": [
                self.vocab[idx]
                for idx in range(len(self.vocab))
            ],

            # Character -> token ID
            "base_vocab": self.base_vocab,

            # Preserve insertion order!
            "merges": [
                {
                    "pair": list(pair),
                    "new_id": new_id
                }
                for pair, new_id in self.merges.items()
            ]
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=4)


    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if data["version"] != 1:
            raise ValueError("Unsupported tokenizer version")

        if data["algorithm"] != "UNICODE-BPE":
            raise ValueError("Unsupported tokenizer algorithm")

        tokenizer = cls(
            vocab_size=data["vocab_size"],
            special_tokens=data["special_tokens"]
        )

        #restore regex splitting pattern
        tokenizer.pattern = re.compile(data["pattern"], re.UNICODE)
    
        # Restore vocabularies
        tokenizer.vocab = {
            idx: token
            for idx, token in enumerate(data["vocab"])
        }

        tokenizer.base_vocab = {
            char: int(idx)
            for char, idx in data["base_vocab"].items()
        }

        tokenizer.inverse_vocab = {
            token: idx
            for idx, token in tokenizer.vocab.items()
        }

        # Restore merges in their original order
        tokenizer.merges = {
            tuple(item["pair"]): item["new_id"]
            for item in data["merges"]
        }

        tokenizer.trained = True

        return tokenizer
    
    def encode(self, text):
        fast_encoder = FastBPEEncoder(self.merges)
        return fast_encoder.encode(text, self.pattern, self._raw_tokenize)
    
    
    def decode(self, token_ids):
        text = "".join([self.vocab[token] for token in token_ids])
        return text


class FastBPEEncoder:
    def __init__(self, merges):
        """
        merges:
            Dictionary mapping (left_id, right_id) -> new_token_id.

        Assumption:
            New token IDs increase in the order merges were learned.
            Therefore, smaller new IDs have higher priority.
        """
        self.merges = merges

    def encode_piece(self, tokens):
        """
        Encode one pre-tokenized sequence using:
        - Indexed doubly linked list
        - Min-heap
        """

        n = len(tokens)

        if n <= 1:
            return list(tokens)

        # -------------------------------------------------
        # 1. Initialize indexed doubly linked list
        # -------------------------------------------------

        values = list(tokens)

        prev = [i - 1 for i in range(n)]
        next_ = [i + 1 for i in range(n)]

        prev[0] = -1
        next_[-1] = -1

        alive = [True] * n
        head = 0

        # -------------------------------------------------
        # 2. Initialize min-heap
        # -------------------------------------------------

        heap = []

        for i in range(n - 1):
            pair = (values[i], values[next_[i]])
            rank = self.merges.get(pair)
            if rank is not None:
                heapq.heappush(heap, (rank, i))

        # -------------------------------------------------
        # 3. Process merges
        # -------------------------------------------------

        while heap:
            rank, left = heapq.heappop(heap)

            # Check whether left node is still alive
            if not alive[left]:
                continue

            right = next_[left]

            # No right neighbor
            if right == -1:
                continue

            # Check whether right node is alive
            if not alive[right]:
                continue

            # Validate candidate
            pair = (values[left], values[right])

            if self.merges.get(pair) != rank:
                continue

            # ---------------------------------------------
            # 4. Merge right into left
            # ---------------------------------------------

            values[left] = rank
            after = next_[right]
            next_[left] = after

            if after != -1:
                prev[after] = left

            alive[right] = False
            # ---------------------------------------------
            # 5. Check newly created left pair
            # ---------------------------------------------
            before = prev[left]

            if before != -1:

                new_pair = (values[before], values[left])

                new_rank = self.merges.get(new_pair)

                if new_rank is not None:
                    heapq.heappush(
                        heap,
                        (new_rank, before)
                    )

            # ---------------------------------------------
            # 6. Check newly created right pair
            # ---------------------------------------------

            after = next_[left]

            if after != -1:

                new_pair = (values[left], values[after])

                new_rank = self.merges.get(new_pair)

                if new_rank is not None:
                    heapq.heappush(
                        heap,
                        (new_rank, left)
                    )

        # -------------------------------------------------
        # 7. Reconstruct final token sequence
        # -------------------------------------------------

        result = []

        current = head
        
        while current != -1:
            result.append(values[current])
            current = next_[current]

        return result

    def encode(self, text, pattern, raw_tokenize):
        """
        Encode complete text.

        pattern:
            Your pre-tokenization regex.

        raw_tokenize:
            Your existing _raw_tokenize method.
        """
        result = []

        for match in pattern.finditer(text):

            piece = match.group()

            tokens = raw_tokenize(piece)

            result.extend(self.encode_piece(tokens))

        return result
