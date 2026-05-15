import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

MODEL_NAME = "bucketresearch/politicalBiasBERT"


class BiasDetector:
    def __init__(self):

        print("[Political Bias Model] Loading...")

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

        self.model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME,
            attn_implementation="eager",
        )

        self.model.eval()

        print("[Political Bias Model] Ready.")

    def predict(self, text):

        # Tokenize text
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )

        # Run inference
        with torch.no_grad():
            outputs = self.model(
                **inputs,
                output_attentions=True,
            )

            logits = outputs.logits

            probs = torch.softmax(
                logits,
                dim=-1,
            )[0]

            predicted_idx = torch.argmax(probs).item()

            confidence = probs[predicted_idx].item()

        # Model class labels
        labels = [
            "left",
            "center",
            "right",
        ]

        raw = labels[predicted_idx]

        label = raw.capitalize()

        # Political spectrum score
        if raw == "left":
            score = -confidence

        elif raw == "right":
            score = confidence

        else:
            score = 0.0

        # Refine label
        label = self._refine_label(
            label,
            confidence,
        )

        # Extract influential words
        indicators = self._extract_attention_tokens(
            inputs,
            outputs.attentions,
        )

        return {
            "label": label,
            "score": round(
                score,
                4,
            ),
            "confidence": round(
                confidence,
                4,
            ),
            "indicators": indicators,
        }

    def _refine_label(
        self,
        base_label,
        confidence,
    ):

        if base_label == "Left" and confidence < 0.75:
            return "Left-Leaning"

        if base_label == "Right" and confidence < 0.75:
            return "Right-Leaning"

        if base_label == "Left" and confidence >= 0.90:
            return "Far-Left"

        if base_label == "Right" and confidence >= 0.90:
            return "Far-Right"

        return base_label

    def _extract_attention_tokens(
        self,
        inputs,
        attentions,
    ):

        if attentions is None:
            return []

        # Last transformer layer
        last_attention = attentions[-1]

        # Average attention heads
        attention_scores = last_attention.mean(dim=1).squeeze(0)

        # Average token influence
        token_scores = attention_scores.mean(dim=0)

        input_ids = inputs["input_ids"][0]

        tokens = self.tokenizer.convert_ids_to_tokens(input_ids)

        scored_tokens = []

        for token, score in zip(
            tokens,
            token_scores,
        ):
            token = token.replace(
                "##",
                "",
            )

            # Skip special tokens
            if token.startswith("[") or len(token.strip()) < 3:
                continue

            scored_tokens.append(
                (
                    token,
                    score.item(),
                )
            )

        # Highest influence first
        scored_tokens.sort(
            key=lambda x: x[1],
            reverse=True,
        )

        top_tokens = scored_tokens[:5]

        return [
            {
                "text": token,
                "score": round(score, 4),
            }
            for token, score in top_tokens
        ]
