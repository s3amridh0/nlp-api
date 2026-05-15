class TokenHighlighter:
    def highlight(
        self,
        text,
        bias,
        verdict,
    ):

        tokens = []

        indicators = bias.get(
            "indicators",
            [],
        )

        for indicator in indicators:
            word = indicator["text"]

            confidence = indicator["score"]

            start = text.lower().find(word.lower())

            if start == -1:
                continue

            end = start + len(word)

            token_type = "neutral"

            if "Right" in bias["label"]:
                token_type = "bias_right"

            elif "Left" in bias["label"]:
                token_type = "bias_left"

            severity = "low"

            if confidence > 0.80:
                severity = "high"

            elif confidence > 0.55:
                severity = "medium"

            tokens.append(
                {
                    "text": text[start:end],
                    "start": start,
                    "end": end,
                    "type": token_type,
                    "label": bias["label"],
                    "confidence": round(
                        confidence,
                        4,
                    ),
                    "severity": severity,
                }
            )

        return tokens
