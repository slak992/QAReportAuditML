import random
import hashlib
from pathlib import Path

import numpy as np


def set_seed(seed: int = 42):

    random.seed(seed)
    np.random.seed(seed)

#This function is important to know whether any data has been updated or not.
def calculate_file_hash(file_path: str) -> str:
    sha256 = hashlib.sha256()
    with Path(file_path).open("rb") as file:

        for chunk in iter(
            lambda: file.read(65536), b""
        ):
            sha256.update(chunk)

    return sha256.hexdigest()