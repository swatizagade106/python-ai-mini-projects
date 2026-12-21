"""
Project: AI Sentiment Analyzer
Difficulty: Beginner
Technology: Python, Hugging Face Transformers, NLP

Problem Statement:
Build a Python application that analyzes text entered by a user
and identifies whether the sentiment is positive or negative.

The application uses a pretrained machine learning model
to understand the sentiment expressed in the text.
"""

from transformers import pipeline


def analyze_sentiment(text, analyzer):
    """
    Analyze the sentiment of the given text.

    Args:
        text (str): Text entered by the user.
        analyzer: Pretrained sentiment analysis pipeline.

    Returns:
        dict: Predicted sentiment and confidence score.
    """

    result = analyzer(text)[0]

    sentiment = result["label"]
    confidence = result["score"] * 100

    return {
        "sentiment": sentiment,
        "confidence": round(confidence, 2)
    }


def main():
    """
    Run the sentiment analyzer application.
    """

    print("Loading AI Sentiment Analyzer...")

    analyzer = pipeline(
        "sentiment-analysis",
        model="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
    )

    print("AI Sentiment Analyzer Ready!")
    print("Type 'exit' to quit.\n")

    while True:

        text = input("Enter your text: ").strip()

        if text.lower() == "exit":
            print("Thank you for using AI Sentiment Analyzer!")
            break

        if not text:
            print("Please enter valid text.\n")
            continue

        result = analyze_sentiment(text, analyzer)

        print(f"Sentiment: {result['sentiment']}")
        print(f"Confidence: {result['confidence']}%")
        print("-" * 40)


if __name__ == "__main__":
    main()