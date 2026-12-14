import re
import json

class Tokenizer:
    def __init__(self, vocab_size, special_tokens=None):
        self.vocab_size = vocab_size
        self.vocab = []
        self.merges = {}

        self.special_tokens = special_tokens or {}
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

    def _merge(self, merge_candidates , pair, new_idx):
        merged_tokens  = []

        for tokens in merge_candidates:
            if len(tokens) == 1:
                merged_tokens.append(tokens)
                continue

            local_merge = []
            i = 0
            while i < len(tokens) - 1:
                if tokens[i] == pair[0] and tokens[i + 1] == pair[1]:
                    local_merge.append(new_idx)
                    i += 2
                else:
                    local_merge.append(tokens[i])
                    i += 1

            #the fallback for the last token
            if i == len(tokens) - 1:
                local_merge.append(tokens[i])

            merged_tokens.append(local_merge)

        return merged_tokens

    
    def _get_stats(self, merge_candidates):
        stats = {}
        for tokens in merge_candidates:
                for f, s in zip(tokens, tokens[1:]):
                    stats[(f, s)] = stats.get((f, s), 0) + 1
        return stats

    def _raw_tokenize(self, text):
        return [self.base_vocab[char] for char in text]

    
    def train(self, input_dataset):
        self.trained = True
         #set the baseline vocab for our unicode level BPE
        self.base_vocab = {char : pos for pos, char in  enumerate(sorted(list(set(list(input_dataset)))))}
        self.vocab = {pos : char for char,  pos in self.base_vocab.items()}
        
        #raw tokens before any merging
        tokens = [self._raw_tokenize(data.group()) for data in self.pattern.finditer(input_dataset)]
        total_merges = self.vocab_size - len(self.base_vocab)

        for i in range(total_merges):
            
            stats = self._get_stats(tokens)
            max_pair = max(stats, key=stats.get)

            new_idx = len(self.base_vocab) + i
            print(new_idx)
            tokens = self._merge(tokens, max_pair, new_idx)
            first, second = max_pair
            #vocabulary registry
            self.vocab[new_idx] = self.vocab[first] + self.vocab[second]
            self.merges[max_pair] = new_idx
            print(f"{i}: ({first}, {second}) -> {new_idx} ")
        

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

        return tokenizer
    
    def encode(self, text):
        #check any charachter that is not in the base vocabulary and raise ValueError
        for char in text:
            if char not in self.base_vocab:
                raise ValueError("can't take characters beside the base vocabulary as an input for the tokenizer")
            
        tokens = [self._raw_tokenize(data.group()) for data in self.pattern.finditer(text)]
        stats = self._get_stats(tokens)
        stats_sorted =  sorted(stats, key=lambda pair : self.merges.get(pair, float("inf")))

        for pair in stats_sorted:
            if pair in self.merges:
                tokens = self._merge(tokens, pair, self.merges[pair])
        #flattening the tokens
        tokens = [token for candidates in tokens for token in candidates]
        return tokens

    def decode(self, token_ids):
        text = "".join([self.vocab[token] for token in token_ids])
        return text


    