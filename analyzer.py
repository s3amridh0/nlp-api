import time

from modules.fake_detector import FakeDetector
from modules.political_bias_detector import BiasDetector
from modules.text_features import TextFeatureExtractor
from modules.token_highlighter import TokenHighlighter


class NewsAnalyzer:
    def __init__(self):
        print("[News Analyzer] Loading modules...")
        self.fake_detector = FakeDetector()
        self.bias_detector = BiasDetector()
        self.features = TextFeatureExtractor()
        self.highlighter = TokenHighlighter()
        print("[NewsAnalyzer] Ready.")

    def analyze(self, text):
        start_time = time.time()
        # ── Fake news prediction ──
        verdict = self.fake_detector.predict(text)
        # ── Political bias prediction ──
        bias = self.bias_detector.predict(text)
        # ── NLP feature extraction ──
        features = self.features.extract(text)
        # ── Generate highlighted tokens ──
        tokens = self.highlighter.highlight(
            text=text,
            bias=bias,
            verdict=verdict,
        )
        elapsed_ms = int((time.time() - start_time) * 1000)
        return {
            "verdict": verdict,
            "bias": bias,
            "original_text": text,
            "tokens": tokens,
            "features": features,
            "meta": {
                "inference_ms": elapsed_ms,
                "word_count": len(text.split()),
            },
        }
