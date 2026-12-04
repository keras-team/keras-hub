"""Create the small vocabulary and merges used by the BytePairTokenizer tests.

The fixture is a subset of the RoBERTa vocabulary and merges. It holds every
byte-level character, so any input can be tokenized, and the merges needed to
reproduce the RoBERTa tokenization of the test strings below.

Byte-pair encoding applies the lowest ranked merge found in a word at each
step. A subset of the merges that keeps their relative order, and contains
every merge applied to an input, gives the same tokens as the full list. We
find those merges by decomposing each output token through all merges that
produce it, so the subset is a superset of the merges actually applied.

Usage (from the repository root, with TensorFlow installed so that both
tokenization workflows are covered; downloads the RoBERTa files once):

```
python -m tools.bpe_testing.create_byte_pair_test_vocab
```

Rerun this script after adding a test string that the fixture cannot
tokenize like RoBERTa, then update the expected ids in
`keras_hub/src/tokenizers/byte_pair_tokenizer_test.py`.
"""

import json
import pathlib

import keras

from keras_hub.src.tokenizers.byte_pair_tokenizer import BytePairTokenizer
from keras_hub.src.tokenizers.byte_pair_tokenizer import bytes_to_unicode
from keras_hub.src.utils.tensor_utils import tf

VOCAB_URL = (
    "https://storage.googleapis.com/keras-nlp/models/roberta_base/vocab.json"
)
MERGES_URL = (
    "https://storage.googleapis.com/keras-nlp/models/roberta_base/merges.txt"
)
TEST_DATA_DIR = (
    pathlib.Path(__file__).parent.parent.parent
    / "keras_hub"
    / "src"
    / "tests"
    / "test_data"
)
VOCAB_FILENAME = "byte_pair_test_vocab.json"
MERGES_FILENAME = "byte_pair_test_merges.txt"

SPECIAL_TOKENS = ["<s>", "<pad>", "</s>", "<unk>", "<mask>"]

# Every string tokenized by `byte_pair_tokenizer_test.py` with the fixture.
TEST_STRINGS = [
    "I am just a test string",
    "I am also a test string",
    "brown.",
    "black.",
    "quick brown fox.",
    "slow black bear.",
    "slow bear",
    "\n\n\n  s",
    "  \n\n\ns",
    "Hello\n\nHello",
    "Hello\n\n\n\nHello",
    "Hello\n\n",
    "Hello\n\n\n\n",
    "\xa0 \xa0 \x3000 s",
    "素晴らしい！芭比Q啦～",
]
# Strings also tokenized with `add_prefix_space=True`.
PREFIX_SPACE_TEST_STRINGS = ["brown.", "black."]


def tokenize_to_strings(vocabulary, merges, inputs, add_prefix_space):
    """Return the string tokens of `inputs` for both workflows."""
    outputs = []
    for allow_python_workflow in (True, False):
        tokenizer = BytePairTokenizer(
            vocabulary=vocabulary,
            merges=merges,
            dtype="string",
            add_prefix_space=add_prefix_space,
            _allow_python_workflow=allow_python_workflow,
        )
        for tokens in tokenizer(inputs):
            if hasattr(tokens, "numpy"):
                tokens = [t.decode("utf-8") for t in tokens.numpy().tolist()]
            outputs.append(list(tokens))
    return outputs


def main():
    if tf is None:
        raise ImportError(
            "This script requires TensorFlow, so that the fixture covers the "
            "TensorFlow tokenization workflow."
        )
    vocab_path = keras.utils.get_file("roberta_base_vocab.json", VOCAB_URL)
    merges_path = keras.utils.get_file("roberta_base_merges.txt", MERGES_URL)
    with open(vocab_path, encoding="utf-8") as f:
        full_vocab = json.load(f)
    with open(merges_path, encoding="utf-8") as f:
        full_merges = [line.rstrip("\n") for line in f]
    header = [m for m in full_merges if m.startswith("#version:")]
    full_merges = [m for m in full_merges if not m.startswith("#version:")]

    merges_by_token = {}
    for merge in full_merges:
        a, b = merge.split(" ")
        merges_by_token.setdefault(a + b, []).append(merge)

    outputs = tokenize_to_strings(vocab_path, merges_path, TEST_STRINGS, False)
    outputs += tokenize_to_strings(
        vocab_path, merges_path, PREFIX_SPACE_TEST_STRINGS, True
    )

    # Decompose every output token through all merges that produce it.
    _, byte_level_chars = bytes_to_unicode()
    tokens = set(byte_level_chars)
    merges = set()
    visited = set()
    pending = [token for output in outputs for token in output]
    while pending:
        token = pending.pop()
        if token in visited:
            continue
        visited.add(token)
        tokens.add(token)
        for merge in merges_by_token.get(token, []):
            merges.add(merge)
            pending.extend(merge.split(" "))

    # Keep the RoBERTa order for both merges and token ids.
    merges = [m for m in full_merges if m in merges]
    tokens = sorted(tokens - set(SPECIAL_TOKENS), key=full_vocab.__getitem__)
    tokens = SPECIAL_TOKENS[:-1] + tokens + SPECIAL_TOKENS[-1:]
    vocab = {token: i for i, token in enumerate(tokens)}

    # Check that the fixture reproduces the RoBERTa tokenization before
    # writing it.
    fixture_merges = header + merges
    fixture_outputs = tokenize_to_strings(
        vocab, fixture_merges, TEST_STRINGS, False
    )
    fixture_outputs += tokenize_to_strings(
        vocab, fixture_merges, PREFIX_SPACE_TEST_STRINGS, True
    )
    if fixture_outputs != outputs:
        raise ValueError("The fixture does not match the RoBERTa tokenization.")

    with open(TEST_DATA_DIR / VOCAB_FILENAME, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=0)
        f.write("\n")
    with open(TEST_DATA_DIR / MERGES_FILENAME, "w", encoding="utf-8") as f:
        for merge in fixture_merges:
            f.write(f"{merge}\n")
    print(f"Wrote {len(vocab)} tokens and {len(merges)} merges.")


if __name__ == "__main__":
    main()
