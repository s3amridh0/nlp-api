from transformers import pipeline

MODEL_NAME = "valurank/distilroberta-clickbait"


class ClickbaitDetector:
    def __init__(self):

        print("[Clickbait Model] Loading...")

        self.pipe = pipeline(
            "text-classification",
            model=MODEL_NAME,
            truncation=True,
            max_length=512,
        )

        print("[Clickbait Model] Ready.")

    def predict(self, text):

        result = self.pipe(text[:1000])[0]

        label = result["label"].lower()

        confidence = result["score"]

        # Some models use:
        # clickbait / non-clickbait

        is_clickbait = "clickbait" in label

        if is_clickbait:
            score = confidence
        else:
            score = 1 - confidence

        return round(score, 4)
