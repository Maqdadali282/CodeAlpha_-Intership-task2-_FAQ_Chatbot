# CodeAlpha Task 2 — Chatbot for FAQs

NLTK preprocessing (tokenize, lowercase, remove stopwords, lemmatize) + TF-IDF vectorization +
cosine similarity to find the closest matching FAQ. CLI by default; `--gui` flag opens a simple Tkinter chat window.

## Run
```bash
pip install -r requirements.txt
python chatbot.py            # CLI mode
python chatbot.py --gui      # Tkinter chat UI
```
First run auto-downloads required NLTK data (`punkt`, `stopwords`, `wordnet`) — needs internet once.

## Files
- `faqs.json` — swap in your own domain's questions/answers here (keep the same `{"question":..., "answer":...}` structure).
- `chatbot.py` — preprocessing, TF-IDF matching, CLI + GUI entry points.

## How matching works
1. Every FAQ question and the user's query get cleaned the same way (lowercase, strip punctuation, remove stopwords, lemmatize).
2. TF-IDF turns all FAQ questions into vectors at startup.
3. The user's query is vectorized the same way, then compared to every FAQ vector with cosine similarity.
4. The FAQ with the highest similarity score wins; if the best score is below `SIMILARITY_THRESHOLD` (0.2), the bot admits it doesn't know instead of guessing.

## Tuning
- Add more FAQ entries to `faqs.json` for better coverage — more data = better matches.
- Raise `SIMILARITY_THRESHOLD` in `chatbot.py` if the bot answers confidently but incorrectly on unrelated questions; lower it if it's too often saying "I don't know."

## For submission
- Rename repo to `CodeAlpha_FAQ_Chatbot`.
- Record a demo showing a few Q&A exchanges (including one "I don't know" case) for the LinkedIn video.
