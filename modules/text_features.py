import re

import nltk
from textblob import TextBlob

from modules.clickbait_detector import (
    ClickbaitDetector,
)

HEDGE_WORDS = [
    "allegedly",
    "reportedly",
    "claims",
    "sources say",
    "according to",
    "rumored",
    "said to",
    "believed to",
    "apparently",
    "possibly",
    "might",
    "could be",
]


class TextFeatureExtractor:
    def __init__(self):

        self.clickbait_detector = ClickbaitDetector()

        print("[TextFeatures] Ready.")

    def extract(self, text):

        blob = TextBlob(text)

        sentiment = blob.sentiment

        words = text.split()

        sentences = nltk.sent_tokenize(text)

        sentences = [s for s in sentences if s.strip()]

        clickbait_score = self.clickbait_detector.predict(text)

        return {
            # ML model output
            "clickbait_score": clickbait_score,
            "subjectivity": round(
                sentiment.subjectivity,
                4,
            ),
            "caps_ratio": round(
                self._caps_ratio(text),
                4,
            ),
            "exclamation_ratio": round(
                self._exclamation_ratio(sentences),
                4,
            ),
            "polarity": round(
                sentiment.polarity,
                4,
            ),
            "readability_score": round(
                self._flesch(
                    text,
                    words,
                    sentences,
                ),
                2,
            ),
            "avg_sentence_length": round(
                self._avg_sent_len(sentences),
                2,
            ),
            "word_count": len(words),
            "hedge_word_count": self._count_hedge(text),
            "named_entity_ratio": round(
                self._ner_ratio(
                    blob,
                    words,
                ),
                4,
            ),
        }

    # ───────────────────────────────

    def _caps_ratio(
        self,
        text,
    ):

        letters = [c for c in text if c.isalpha()]

        if not letters:
            return 0.0

        return sum(1 for c in letters if c.isupper()) / len(letters)

    def _exclamation_ratio(
        self,
        sentences,
    ):

        if not sentences:
            return 0.0

        exclaim = sum(1 for s in sentences if s.strip().endswith("!"))

        return exclaim / len(sentences)

    def _flesch(
        self,
        text,
        words,
        sentences,
    ):

        if not sentences or not words:
            return 50.0

        syllables = sum(self._count_syllables(w) for w in words)

        asl = len(words) / len(sentences)

        asw = syllables / len(words)

        score = 206.835 - (1.015 * asl) - (84.6 * asw)

        return max(
            0.0,
            min(100.0, score),
        )

    def _count_syllables(
        self,
        word,
    ):

        word = word.lower().strip(".,!?")

        if len(word) <= 3:
            return 1

        vowels = re.findall(
            r"[aeiouy]+",
            word,
        )

        return max(
            1,
            len(vowels),
        )

    def _avg_sent_len(
        self,
        sentences,
    ):

        if not sentences:
            return 0.0

        total_words = sum(len(s.split()) for s in sentences)

        return total_words / len(sentences)

    def _count_hedge(
        self,
        text,
    ):

        text_lower = text.lower()

        return sum(1 for hw in HEDGE_WORDS if hw in text_lower)

    def _ner_ratio(
        self,
        blob,
        words,
    ):

        if not words:
            return 0.0

        np_words = sum(len(np.split()) for np in blob.noun_phrases)

        return min(
            np_words / len(words),
            1.0,
        )
