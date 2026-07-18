"""
CodeAlpha - Task 2: Chatbot for FAQs
Preprocess with NLTK (tokenize, lowercase, remove stopwords, lemmatize),
match user query to closest FAQ using TF-IDF + cosine similarity.
Run in CLI mode by default; pass --gui for a simple Tkinter chat window.
"""

import json
import re
import sys
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# One-time NLTK downloads (safe to call every run, cached after first)
for pkg in ["punkt", "punkt_tab", "stopwords", "wordnet"]:
    try:
        nltk.data.find(pkg)
    except LookupError:
        nltk.download(pkg, quiet=True)

STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()

SIMILARITY_THRESHOLD = 0.2  # below this, we admit we don't know the answer


def preprocess(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    tokens = nltk.word_tokenize(text)
    tokens = [LEMMATIZER.lemmatize(t) for t in tokens if t not in STOP_WORDS]
    return " ".join(tokens)


class FAQChatbot:
    def __init__(self, faq_path="faqs.json"):
        with open(faq_path, "r", encoding="utf-8") as f:
            self.faqs = json.load(f)

        self.questions = [item["question"] for item in self.faqs]
        self.answers = [item["answer"] for item in self.faqs]
        self.processed_questions = [preprocess(q) for q in self.questions]

        self.vectorizer = TfidfVectorizer()
        self.tfidf_matrix = self.vectorizer.fit_transform(self.processed_questions)

    def get_response(self, user_query: str) -> str:
        processed_query = preprocess(user_query)
        query_vec = self.vectorizer.transform([processed_query])
        similarities = cosine_similarity(query_vec, self.tfidf_matrix).flatten()

        best_idx = similarities.argmax()
        best_score = similarities[best_idx]

        if best_score < SIMILARITY_THRESHOLD:
            return "Sorry, I don't have an answer for that. Try rephrasing, or contact services@codealpha.tech."
        return self.answers[best_idx]


def run_cli():
    bot = FAQChatbot("faqs.json")
    print("CodeAlpha FAQ Chatbot (type 'quit' or 'exit' to stop)\n")
    while True:
        query = input("You: ").strip()
        if query.lower() in ("quit", "exit"):
            print("Bot: Goodbye!")
            break
        if not query:
            continue
        print(f"Bot: {bot.get_response(query)}\n")


def run_gui():
    import tkinter as tk

    bot = FAQChatbot("faqs.json")
    root = tk.Tk()
    root.title("CodeAlpha FAQ Chatbot")
    root.geometry("480x560")

    chat_area = tk.Text(root, state="disabled", wrap="word", bg="#f7f7f7")
    chat_area.pack(fill="both", expand=True, padx=8, pady=8)

    entry = tk.Entry(root, font=("Arial", 12))
    entry.pack(fill="x", padx=8, pady=(0, 8), side="left", expand=True)

    def append(sender, msg):
        chat_area.config(state="normal")
        chat_area.insert(tk.END, f"{sender}: {msg}\n\n")
        chat_area.config(state="disabled")
        chat_area.see(tk.END)

    def send(event=None):
        query = entry.get().strip()
        if not query:
            return
        entry.delete(0, tk.END)
        append("You", query)
        append("Bot", bot.get_response(query))

    entry.bind("<Return>", send)
    tk.Button(root, text="Send", command=send).pack(side="right", padx=8, pady=(0, 8))

    append("Bot", "Hi! Ask me anything about the CodeAlpha internship.")
    root.mainloop()


if __name__ == "__main__":
    if "--gui" in sys.argv:
        run_gui()
    else:
        run_cli()
