# Hotel Recommendation Application

A content-based hotel recommender that combines Python text processing, cosine similarity, and a Streamlit interface. This is an independent data science portfolio project demonstrating how to rank travel preferences against hotel descriptions.

## How it works

1. Load a hotel CSV and validate its schema.
2. Filter hotels by the selected destination country.
3. Tokenize hotel tags and user preferences into bag-of-words vectors.
4. Compute cosine similarity between the preference vector and each hotel's tags.
5. Rank hotels by similarity, then guest rating, and remove duplicate hotel records.
6. Display recommendations and explain their matching scores.

The cosine score measures word overlap rather than the probability that a traveler will like a hotel. Empty preferences return results ordered by guest rating.

## Run locally

Requires Python 3.10 or newer.

```bash
git clone https://github.com/hebahahmad/hotel-recommandation-application.git
cd hotel-recommandation-application
python -m venv .venv
```

Activate the virtual environment:

```powershell
.venv\Scripts\Activate.ps1
```

On macOS or Linux, use `source .venv/bin/activate`.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The application uses a bundled demo dataset by default. No API keys are required.

## Data

The included `data/sample_hotels.csv` has 20 **fictional** hotel records across France, Italy, the Netherlands, and the United Kingdom. Names, ratings, amenities, and addresses are illustrative; do not use them to book accommodation.

The original project's hotel dataset is not available in this repository. To use your own permitted dataset, upload a UTF-8 CSV in the sidebar with these columns:

| Column | Description |
| --- | --- |
| Hotel_Name | Hotel name |
| Hotel_Address | Hotel address |
| Country | Country (optional if a supported country appears at the end of the address) |
| Tags | Plain text or list-formatted preferences and amenities |
| Average_Score | Guest rating between 0 and 10 |

Invalid rows are skipped. Uploaded files are processed in memory and are not written to disk by the app. Use only data you are authorized to share.

## Project structure

```text
app.py                    # Streamlit application
recommender.py            # CSV validation, tokenization, cosine similarity, ranking
data/sample_hotels.csv    # Fictional demo dataset
tests/test_recommender.py  # Unit tests of recommendation logic
tests/test_app.py         # Streamlit smoke test
requirements.txt          # Application dependency
```

## Testing

```bash
python -m unittest discover -s tests -v
```

The tests cover country aliases, matching, ranking, duplicates, invalid data, the bundled dataset, and an application interaction.

## Limitations and future work

- The demo dataset is fictional and small; no real hotel quality or ranking accuracy is claimed.
- Bag-of-words matching does not understand synonyms or deeper semantic meaning.
- Ratings are only a tie-breaker, not a measure of user preference fit.
- Future work: evaluate on a documented, appropriately licensed dataset, compare TF-IDF and semantic embeddings, and measure ranking quality using relevance labels.

## Author

Hebah Ahmad
