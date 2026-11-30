
import re
import unicodedata

import pandas as pd


def normalize_text(value):

    if pd.isna(value):
        return ""

    text = str(value)

    text = unicodedata.normalize(
        "NFC",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


def preprocess_text_columns(df, columns):

    result = df.copy()

    for column in columns:

        if column not in result.columns:

            raise ValueError(
                f"Missing text column: {column}"
            )

        result[column] = (
            result[column].map(normalize_text)
        )

    return result

def remove_generation_boilerplate(value):

    text = normalize_text(value)

    patterns = [

        r"\bAction:\s*synthetic outcome captured\s*(?:\|\s*)?",

        r"\bAction:\s*Begin synthetic execution of\s+\S+\s*(?:\|\s*)?"
    ]

    for pattern in patterns:

        text = re.sub(
            pattern,
            "",
            text,
            flags=re.IGNORECASE
        )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text
