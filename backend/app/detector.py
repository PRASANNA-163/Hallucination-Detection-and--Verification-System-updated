import logging, threading
MODEL = "KRLabsOrg/lettucedect-base-modernbert-en-v1"
log = logging.getLogger("detector")

class Detector:
    def __init__(self):
        self._m, self.error, self._lock = None, None, threading.Lock()
    def load(self):
        with self._lock:
            if self._m: return
            try:
                from lettucedetect.models.inference import HallucinationDetector
                self._m = HallucinationDetector(method="transformer", model_path=MODEL)
                self.error = None
            except Exception as e:
                self.error = str(e); log.exception("model load failed"); raise
    def status(self):
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"
        return {"model": MODEL, "loaded": self._m is not None, "error": self.error, "device": device}
    def predict(self, context, question, answer):
        self.load()
        return self._m.predict(context=context, question=question, answer=answer, output_format="spans")

    def detect(self, context, question, answer, max_calls=8):
        """Run the detector on each sentence separately (grouped if there are many) and put the spans back in place."""
        from .retrieval import sentence_spans
        spans = sentence_spans(answer) or [(0, len(answer))]
        step = -(-len(spans) // max_calls)
        out = []
        for i in range(0, len(spans), step):
            group = spans[i:i + step]
            off = group[0][0]
            for s in self.predict(context, question, answer[off:group[-1][1]]):
                out.append({**s, "start": s["start"] + off, "end": s["end"] + off})
        return out
detector = Detector()
