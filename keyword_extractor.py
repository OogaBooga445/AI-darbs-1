from transformers import pipeline

class KeywordExtractor:
    def __init__(self, model_name="google/flan-t5-base"):
        self.model = pipeline("text2text-generation", model=model_name)

    def extract_keywords(self, text, num_keywords=3):
        prompt = (
            f"Extract {num_keywords} keywords from the following text:\n\n{text}\n\n"
            "Return them as a comma-separated list."
        )
        response = self.model(prompt, max_new_tokens=60, do_sample=False)
        keywords_text = response[0]['generated_text']
        keywords = [k.strip() for k in keywords_text.replace('\n', ',').split(',') if k.strip()]
        # Ensure we only return exactly num_keywords
        return keywords[:num_keywords]
