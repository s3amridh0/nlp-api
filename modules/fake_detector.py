from transformers import pipeline

MODEL_NAME = "mrm8488/bert-tiny-finetuned-fake-news-detection"


class FakeDetector:
    def __init__(self):
        print("[Fake News Detection Model] loading model...")
        self.pipe = pipeline(
            "text-classification",
            model=MODEL_NAME,
            truncation=True,
            max_length=512,  # BERT support max 512 tokens
        )
        print("[Fake News Detection Model] model ready")

    # method to predict
    def predict(self, text):
        # cap input length to 1000
        # calls huggingface pipeline object
        # tokenize text
        # send those tokens into BERT
        # applies softmax
        result = self.pipe(text[:1000])[0]

        raw_label = result["label"]  # "LABEL_0" = real or "LABEL_1" = fake
        score = result["score"]  # confidence in that label

        is_fake = raw_label == "LABEL_1"  # if raw_label is LABEL_1 then true else false
        fake_prob = score if is_fake else (1 - score)
        real_prob = 1 - fake_prob

        verdict_label = self._get_verdict_label(fake_prob)

        return {
            "label": verdict_label,
            "fake_probability": round(fake_prob, 4),
            "real_probability": round(real_prob, 4),
        }

    def _get_verdict_label(self, fake_prob):
        if fake_prob >= 0.80:
            return "Fake"
        elif fake_prob >= 0.60:
            return "Likely Fake"
        elif fake_prob >= 0.40:
            return "Uncertain"
        elif fake_prob >= 0.20:
            return "Likely Real"
        else:
            return "Real"
