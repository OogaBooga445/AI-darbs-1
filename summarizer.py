from transformers import pipeline

class Summarizer:
    def __init__(self, model_name="facebook/bart-large-cnn"):
        self.model = pipeline("summarization", model=model_name)

    def summarize(self, text):
        result = self.model(text, max_length=150, min_length=50, do_sample=False)
        return result[0]['summary_text']
