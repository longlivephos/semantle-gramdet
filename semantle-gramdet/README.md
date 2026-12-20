# semantle-gramdet

Code for the paper *Gram-Determinant-Based Guess Selection for Target Localization
in Word Embedding Space: A Case Study on Semantle*

In progress >__< : embedding preparation and linear-algebra helpers.

```bash
pip install -r requirements.txt
python -c "import gensim.downloader as api; print(api.load('word2vec-google-news-300', return_path=True))"
python experiments/prepare_data.py --w2v <path printed above>
```
