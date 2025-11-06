from transformers import pipeline
import random

class MCQGenerator:
    def __init__(self, model_name="google/flan-t5-large"):
        self.model = pipeline(
            "text2text-generation",
            model=model_name,
            device=-1
        )

    def generate_mcqs(self, summarized_text, num_mcqs=3):
        """
        Generate multiple-choice questions (MCQs) one at a time.
        Each question will have options A-D and a correct answer.
        """
        mcqs = []

        for i in range(num_mcqs):
            prompt = (
                f"Create a multiple-choice question (MCQ) based on the following text:\n\n"
                f"{summarized_text}\n\n"
                "The MCQ should have:\n"
                "- One question\n"
                "- Four options labeled A, B, C, D\n"
                "- The correct answer clearly indicated in the format: 'Answer: <letter>'\n\n"
                "Example format:\n"
                "Question: ...?\n"
                "A) Option 1\nB) Option 2\nC) Option 3\nD) Option 4\n"
                "Answer: B\n\n"
                "Write only one question per request."
            )

            response = self.model(
                prompt,
                max_new_tokens=200,
                do_sample=True,
                temperature=0.7 + random.random() * 0.2
            )

            # Take the first generated text and strip extra spaces/newlines
            mcq_text = response[0]['generated_text'].strip()
            mcqs.append(mcq_text)

        return mcqs
