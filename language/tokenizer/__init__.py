"""BPE tokenizer. Importing it does not load PyTorch."""

from language.tokenizer.bpe import TOKENIZER_VERSION, Tokenizer, load_tokenizer, train_bpe

__all__ = ["TOKENIZER_VERSION", "Tokenizer", "load_tokenizer", "train_bpe"]
