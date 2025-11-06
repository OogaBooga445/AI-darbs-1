from summarizer import Summarizer
from keyword_extractor import KeywordExtractor
from mcq_generator import MCQGenerator

def read_text_file(file_path="text.txt"):
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        print("Error: text.txt not found! Please place your input file in the same directory.")
        exit()
    except Exception as e:
        print(f"Unexpected error reading {file_path}: {e}")
        exit()

def get_valid_input(prompt, min_val=1, max_val=5):
    """
    Prompt the user for input and enforce a number within [min_val, max_val].
    Keeps asking until valid input is entered.
    """
    while True:
        try:
            value = int(input(prompt))
            if min_val <= value <= max_val:
                return value
            else:
                print(f"Please enter a number between {min_val} and {max_val}.")
        except ValueError:
            print("Invalid input. Please enter a valid integer.")

def main():
    # --- Read input text ---
    text = read_text_file()

    # --- Summarization ---
    try:
        summarizer = Summarizer()
        summary = summarizer.summarize(text)
    except Exception as e:
        print(f"Error during summarization: {e}")
        exit()

    print("\n--- Summarization ---")
    print(summary)

    # --- Keyword extraction ---
    num_keywords = get_valid_input("\nEnter number of keywords (1–5): ")
    try:
        extractor = KeywordExtractor()
        keywords = extractor.extract_keywords(summary, num_keywords=num_keywords)
        keywords = keywords[:num_keywords]  # Ensure exact number
    except Exception as e:
        print(f"Error during keyword extraction: {e}")
        keywords = []

    print("\nKeywords:", keywords)

    # --- MCQ generation ---
    num_mcqs = get_valid_input("\nEnter number of MCQs (1–5): ")
    try:
        generator = MCQGenerator()
        mcqs = generator.generate_mcqs(summary, num_mcqs=num_mcqs)
    except Exception as e:
        print(f"Error during MCQ generation: {e}")
        mcqs = []

    print("\n--- Generated MCQs ---\n")
    if mcqs:
        for idx, mcq in enumerate(mcqs, 1):
            print(f"{idx}. {mcq}\n")
    else:
        print("No MCQs were generated due to an error.")

if __name__ == "__main__":
    main()
