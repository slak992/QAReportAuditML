import hashlib
import json
import re

import pandas as pd

from src.utils.logger import get_logger


logger = get_logger(__name__)


def normalize_text(value):

    if pd.isna(value):
        return ""

    text = str(value).lower().strip()

    return re.sub(r"\s+", " ", text)