from __future__ import annotations

import numpy as np

SJV = [
    '\x00', ' ', '!', '"', '#', "'", '(', ')', ',', '-', '.',
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', ':', ';',
    '?', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K',
    'L', 'M', 'N', 'O', 'P', 'R', 'S', 'T', 'U', 'V', 'W', 'Y',
    'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l',
    'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x',
    'y', 'z',
]

# Extension for German & everyday use; only learned through fine-tuning.
EXTRA = list("QXZÄÖÜäöüß€%&+/=*@§<>[]_„")


class Alphabet:
    def __init__(self, chars: list[str]):
        self.chars = chars
        self.index = {c: i for i, c in enumerate(chars)}

    @classmethod
    def sjvasquez(cls):
        return cls(list(SJV))

    @classmethod
    def extended(cls):
        return cls(list(SJV) + [c for c in EXTRA if c not in SJV])

    def __len__(self):
        return len(self.chars)

    def supports(self, text: str) -> set[str]:
        """Characters that are NOT supported."""
        return {c for c in text if c not in self.index}

    def encode(self, text: str) -> np.ndarray:
        return np.array([self.index[c] for c in text] + [0])
