from flask import Flask, render_template, request
from transformers import pipeline
from fuzzywuzzy import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# Transformer Model
summarizer = pipeline(
    "summarization",
    model="sshleifer/distilbart-cnn-12-6",
    framework="pt"
)


def summarize_document(text):
    """
    Summarize every paragraph in the document.
    """

    paragraphs = text.split("\n")

    summarized_paragraphs = []

    for paragraph in paragraphs:

        paragraph = paragraph.strip()

        if not paragraph:
            continue

        # Small paragraphs remain unchanged
        if len(paragraph.split()) < 40:
            summarized_paragraphs.append(paragraph)
            continue

        try:

            result = summarizer(
                paragraph,
                max_length=min(150, len(paragraph.split())),
                min_length=30,
                do_sample=False
            )

            summarized_paragraphs.append(
                result[0]["summary_text"]
            )

        except Exception:
            summarized_paragraphs.append(paragraph)

    return "\n\n".join(summarized_paragraphs)


@app.route("/", methods=["GET", "POST"])
def home():

    original_text = ""
    summary = ""
    fuzzy_accuracy = 0
    cosine_accuracy = 0

    if request.method == "POST":

        original_text = request.form.get("text", "").strip()

        if original_text:

            # Summarize complete document
            summary = summarize_document(
                original_text
            )

            # Fuzzy Accuracy
            fuzzy_accuracy = fuzz.token_set_ratio(
                original_text,
                summary
            )

            # Cosine Similarity
            vectorizer = TfidfVectorizer()

            vectors = vectorizer.fit_transform(
                [original_text, summary]
            )

            cosine_accuracy = round(
                cosine_similarity(
                    vectors[0:1],
                    vectors[1:2]
                )[0][0] * 100,
                2
            )

    return render_template(
        "index.html",
        original_text=original_text,
        summary=summary,
        fuzzy_accuracy=fuzzy_accuracy,
        cosine_accuracy=cosine_accuracy
    )


if __name__ == "__main__":
    app.run(debug=True)