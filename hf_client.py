from transformers import pipeline

class HFClient:
    def __init__(self):
        model_name = "google/flan-t5-base"  # free local model
        self.summarizer = pipeline("summarization", model=model_name, tokenizer=model_name)
        self.text_generator = pipeline("text2text-generation", model=model_name, tokenizer=model_name)

    def summarize_text(self, text, max_length=150, min_length=30):
        result = self.summarizer(text, max_length=max_length, min_length=min_length, do_sample=False)
        return result[0]["summary_text"]

    def generate_text(self, prompt):
        result = self.text_generator(prompt, max_length=200, do_sample=True, temperature=0.7)
        return result[0]["generated_text"]
