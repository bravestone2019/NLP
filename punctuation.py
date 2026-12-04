import re
from transformers import pipeline

class PunctuationRestorer:

    def __init__(self):

        print("Loading punctuation model...")

        self.model = pipeline(
            "token-classification",
            model="Horizon-Labs/punctuation-restoration-base",
            aggregation_strategy="simple"
        )

        print("Punctuation model loaded!")

    def restore_punctuation(self, text):

        if not text or not text.strip():
            return ""

        predictions = self.model(text)

        # Support both the model's literal-symbol labels and named labels used
        # by other punctuation restoration models.
        punctuation_map = {
            "COMMA": ",",
            "PERIOD": ".",
            "QUESTION": "?",
            "EXCLAMATION": "!",
            "COLON": ":",
            "SEMICOLON": ";",
            "DASH": "—",
            "HYPHEN": "-",
            "ELLIPSIS": "…",
            "DQUOTE": '"',
            "SQUOTE": "'",
            "PARENTHESIS": ")",
            "OPEN_PARENTHESIS": "(",
            "CLOSE_PARENTHESIS": ")",
            "DANDA": "।",
            "FULL_STOP": ".",
            ".": ".",
            ",": ",",
            "?": "?",
            "!": "!",
            ":": ":",
            ";": ";",
            "—": "—",
            "-": "-",
            "…": "…",
            '"': '"',
            "'": "'",
            "(": "(",
            ")": ")",
            "।": "।",
        }

        insertions = []

        for prediction in predictions:

            label = prediction.get(
                "entity_group",
                prediction.get("entity", "")
            ).upper()

            punctuation = punctuation_map.get(label)

            if punctuation:

                end = prediction.get("end")

                if end is not None:
                    insertions.append((end, punctuation))

    # Insert punctuation from right to left
        for position, punctuation in sorted(
            insertions,
            reverse=True
        ):

            if 0 <= position <= len(text):

            # Avoid inserting the same punctuation twice
                if position > 0 and text[position - 1] in punctuation:
                    continue

                text = (
                    text[:position]
                    + punctuation
                    + text[position:]
                )

    # Remove spaces before punctuation
        text = re.sub(r"\s+([,.:;?!।…—)])", r"\1", text)
        text = re.sub(r"([(])\s+", r"\1", text)

    # Normalize multiple spaces
        text = re.sub(r"\s+", " ", text).strip()

    # Capitalize English sentence beginnings
        text = re.sub(
            r"(^|[.!?।]\s+)([a-z])",
            lambda match: (
                match.group(1) + match.group(2).upper()
            ),
            text
        )

        return text


if __name__ == "__main__":

    restorer = PunctuationRestorer()

    sample = "hello everyone how are you today"

    result = restorer.restore_punctuation(sample)

    print("\nOriginal:", sample)
    print("Cleaned:", result)

