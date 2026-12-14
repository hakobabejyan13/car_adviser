# 🚗 Hybrid Car Adviser

A chat assistant that recommends used cars from a database of ~9,700 listings
(year, brand, model, price, mileage, body style, engine, gearbox, color, condition and a link to each listing).

It combines two kinds of search:

- **Vector search**: the query and the listings are embedded with
  [`paraphrase-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L6-v2)
  and compared by cosine similarity.
- **Knowledge graph**: cars are linked to their attributes (brand, year, price, body style, …) with NetworkX
  and scored by how well they match the query.

Hard filters are parsed from the message, for example brand, model, price range ("under 15k", "between 5000 and 10000"),
year ("2015 or newer"), color, gearbox, engine and body style. Follow-ups like "only black ones" narrow the previous search.
Other questions go to an LLM through the [Groq API](https://console.groq.com/).

## Setup

Requires Python 3.10+.

```bash
git clone https://github.com/hakobabejyan13/car_adviser.git
cd car_adviser
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and put your Groq API key there:

```
GROQ_API_KEY=your_groq_api_key_here
```

The embedding model is downloaded from Hugging Face the first time the app starts. To use a local copy instead, put it in `saved_model/saved_model/`.

## Run

```bash
python launch_gradio.py
```

Open http://127.0.0.1:7860, click **Initialize System**, then start chatting. Example messages:

- `I want a BMW under $15,000`
- `top 5 Toyota SUV from 2015`
- `only automatic ones`
- `why is the first one so cheap?`

A console version is also available: `python car_adviser_hybrid.py`.

## Files

| File | Purpose |
|------|---------|
| `car_adviser_hybrid.py` | Search engine: filters, vector + graph ranking, Groq calls |
| `car_adviser_gradio.py` | Web UI with chat, attribute search and similar-car finder |
| `launch_gradio.py` | Checks dependencies and data files, then starts the UI |
| `embeddings.npy` | Precomputed embeddings of the listings |
| `texts.pkl` | Listing texts and URLs |

## Notes

- The data is a snapshot of listings and is not updated live. Prices and availability may have changed.
- In `car_adviser_gradio.py`, `share=False` keeps the app local. Setting it to `True` creates a public link that anyone can use with your API key.
