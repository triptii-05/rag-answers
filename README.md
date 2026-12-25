# Retrieval-augmented answers

Answers questions from the text files in `docs/` and cites the source.

## Run
    pip install -r requirements.txt
    export GEMINI_API_KEY="your-key"      # PowerShell: $env:GEMINI_API_KEY="your-key"
    python main.py

Try: "What is the late fee?" and "Who is the club president?" (not in the documents).

## How it works
1. Each file is split into chunks of 80 words with a 20-word overlap.
2. Each chunk is embedded with `gemini-embedding-2`.
3. The 3 chunks closest to the question (cosine similarity) are sent to the model.
4. The answer is shown with its sources and the retrieved passages.

## Decisions
- "Not in the documents" is shown if the model finds no answer or cites no valid passage.
- Embeddings are kept in memory and rebuilt on each run, which suits a few small files.
- The sample documents are made up. Replace them with your own `.txt` files.
