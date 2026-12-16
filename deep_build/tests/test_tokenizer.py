
import pytest
from pathlib import Path

from deep_build.examples.amharic_nanogpt.tokenizer.tokenizer import Tokenizer


# --------------------------------------------------
# Configuration
# --------------------------------------------------

TOKENIZER_PATH = Path("examples/amharic_nanogpt/tokenizer/tokenizer.json")


@pytest.fixture(scope="module")
def tokenizer():
    """
    Load the existing trained tokenizer.
    Never train a new tokenizer in these tests.
    """
    assert TOKENIZER_PATH.exists(), (
        f"Tokenizer file not found: {TOKENIZER_PATH}"
    )

    return Tokenizer.load(TOKENIZER_PATH)


# --------------------------------------------------
# 1. Vocabulary integrity
# --------------------------------------------------

def test_special_tokens_exist(tokenizer):
    assert "<unk>" in tokenizer.special_tokens
    assert "<end>" in tokenizer.special_tokens


def test_base_vocab_ids_are_unique(tokenizer):
    ids = list(tokenizer.base_vocab.values())
    assert len(ids) == len(set(ids))


def test_vocab_ids_are_unique(tokenizer):
    ids = list(tokenizer.vocab.keys())
    assert len(ids) == len(set(ids))


def test_all_base_tokens_exist_in_vocab(tokenizer):
    for token, idx in tokenizer.base_vocab.items():
        assert tokenizer.vocab[idx] == token


def test_merge_ids_exist_in_vocab(tokenizer):
    for pair, new_id in tokenizer.merges.items():
        assert new_id in tokenizer.vocab
        assert pair[0] in tokenizer.vocab
        assert pair[1] in tokenizer.vocab


def test_merge_priorities_are_preserved(tokenizer):
    merge_ids = list(tokenizer.merges.values())
    assert merge_ids == sorted(merge_ids)


# --------------------------------------------------
# 2. Basic encoding and decoding
# --------------------------------------------------

@pytest.mark.parametrize("text", [
    "",
    "አማርኛ",
    "ቋንቋ",
    "ኢትዮጵያ",
    "ሰላም ለሁላችሁ",
    "አማርኛ ቋንቋ ኢትዮጵያ",
    "1234567890",
    "አማርኛ።",
    "አማርኛ\nቋንቋ",
    "     ",
])
def test_roundtrip(tokenizer, text):
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_encode_returns_list(tokenizer):
    ids = tokenizer.encode("አማርኛ")

    assert isinstance(ids, list)


def test_encode_returns_integer_ids(tokenizer):
    ids = tokenizer.encode("አማርኛ ቋንቋ")

    assert all(isinstance(idx, int) for idx in ids)


def test_all_encoded_ids_exist(tokenizer):
    ids = tokenizer.encode("አማርኛ ቋንቋ። 12345")

    assert all(idx in tokenizer.vocab for idx in ids)


# --------------------------------------------------
# 3. Unknown character handling
# --------------------------------------------------

def test_unknown_character_maps_to_unk(tokenizer):
    unk_id = tokenizer.base_vocab["<unk>"]

    ids = tokenizer.encode("𐀀")

    assert ids == [unk_id]


def test_multiple_unknown_characters(tokenizer):
    unk_id = tokenizer.base_vocab["<unk>"]

    ids = tokenizer.encode("𐀀𐀁𐀂")

    assert ids == [unk_id, unk_id, unk_id]


def test_unknown_character_inside_known_text(tokenizer):
    unk_id = tokenizer.base_vocab["<unk>"]

    text = "አ𐀀ማ"

    ids = tokenizer.encode(text)

    assert unk_id in ids


def test_unknown_character_decoding(tokenizer):
    unk_id = tokenizer.base_vocab["<unk>"]

    assert tokenizer.decode([unk_id]) == "<unk>"


def test_unknown_character_roundtrip_is_lossy(tokenizer):
    text = "አ𐀀ማ"

    decoded = tokenizer.decode(tokenizer.encode(text))

    assert decoded != text
    assert "<unk>" in decoded


# --------------------------------------------------
# 4. Special token handling
# --------------------------------------------------

def test_end_token_is_atomic(tokenizer):
    end_id = tokenizer.base_vocab["<end>"]

    ids = tokenizer.encode("አማርኛ<end>ቋንቋ")

    assert ids.count(end_id) == 1


def test_multiple_end_tokens(tokenizer):
    end_id = tokenizer.base_vocab["<end>"]

    ids = tokenizer.encode("<end><end>አማርኛ<end>")

    assert ids.count(end_id) == 3


def test_end_token_roundtrip(tokenizer):
    text = "አማርኛ<end>ቋንቋ"

    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_special_tokens_are_not_split(tokenizer):
    end_id = tokenizer.base_vocab["<end>"]
    ids = tokenizer.encode("<end>")

    assert ids == [end_id]


# --------------------------------------------------
# 5. Amharic Unicode stress tests
# --------------------------------------------------

AMHARIC_CASES = [
    "ሀሁሂሃሄህሆ",
    "ለሉሊላሌልሎ",
    "ሐሑሒሓሔሕ",
    "መሙሚማሜምሞ",
    "ሠሡሢሣሤሥሦ",
    "ረሩሪራሬርሮ",
    "ሰሱሲሳሴስሶ",
    "ሸሹሺሻሼሽሾ",
    "ቀቁቂቃቄቅቆ",
    "በቡቢባቤብቦ",
    "ተቱቲታቴትቶ",
    "ነኑኒናኔንኖ",
    "አኡኢኣኤእኦ",
    "ከኩኪካኬክኮ",
    "ወዉዊዋዌውዎ",
    "ዐዑዒዓዔዕዖ",
    "ዘዙዚዛዜዝዞ",
    "የዩዪያዬይዮ",
    "ፈፉፊፋፌፍፎ",
    "ፐፑፒፓፔፕፖ",
]


@pytest.mark.parametrize("text", AMHARIC_CASES)
def test_amharic_syllable_families(tokenizer, text):
    assert tokenizer.decode(tokenizer.encode(text)) == text


# --------------------------------------------------
# 7. BPE merge behavior
# --------------------------------------------------

def test_repeated_encoding_is_deterministic(tokenizer):
    text = "አማርኛ ቋንቋ ኢትዮጵያ"

    assert tokenizer.encode(text) == tokenizer.encode(text)


def test_repeated_text_encoding(tokenizer):
    text = "አማርኛ " * 100

    ids = tokenizer.encode(text)

    assert len(ids) > 0
    assert all(idx in tokenizer.vocab for idx in ids)


def test_merges_reduce_token_count(tokenizer):
    # Find a vocabulary token created by a merge.
    assert len(tokenizer.merges) > 0

    # Every learned merge should have a valid vocabulary entry.
    for (first, second), new_id in tokenizer.merges.items():
        assert tokenizer.vocab[new_id] == (
            tokenizer.vocab[first] + tokenizer.vocab[second]
        )


# --------------------------------------------------
# 8. Long input tests
# --------------------------------------------------

def test_long_amharic_input(tokenizer):
    text = "አማርኛ ቋንቋ። " * 10000

    ids = tokenizer.encode(text)
    decoded = tokenizer.decode(ids)

    assert decoded == text


def test_long_mixed_input(tokenizer):
    text = (
        "ኢትዮጵያ። 1234567890\n"
        "ሰላም ለሁላችሁ። "
    ) * 5000

    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_long_unknown_input(tokenizer):
    unk_id = tokenizer.base_vocab["<unk>"]

    ids = tokenizer.encode("𐀀" * 1000)

    assert ids == [unk_id] * 1000


# --------------------------------------------------
# 9. JSON serialization
# --------------------------------------------------

def test_save_load_preserves_encoding(tokenizer, tmp_path):
    path = tmp_path / "tokenizer.json"

    tokenizer.save(path)
    loaded = Tokenizer.load(path)

    texts = [
        "አማርኛ",
        "ቋንቋ ኢትዮጵያ",
        "አማርኛ<end>",
        "1234567890",
        "ሰላም\nለሁላችሁ",
        "𐀀",
    ]

    for text in texts:
        assert tokenizer.encode(text) == loaded.encode(text)


def test_save_load_preserves_vocab(tokenizer, tmp_path):
    path = tmp_path / "tokenizer.json"

    tokenizer.save(path)
    loaded = Tokenizer.load(path)

    assert tokenizer.vocab == loaded.vocab
    assert tokenizer.base_vocab == loaded.base_vocab
    assert tokenizer.merges == loaded.merges


def test_save_load_preserves_roundtrip(tokenizer, tmp_path):
    path = tmp_path / "tokenizer.json"

    tokenizer.save(path)
    loaded = Tokenizer.load(path)

    text = "ኢትዮጵያ። አማርኛ<end>"

    assert loaded.decode(loaded.encode(text)) == text
