# QuickBite Truth Engine

[Compare QuickBite policies](https://truth-engine-43dl.onrender.com/) · Start with the minimum order value, then switch to the free cancellation window. The public comparison needs no API key. Allow time for the first visit if the app is asleep.


### Try the source comparison without a key

From `truth_engine/`, install `streamlit` and `python-dotenv`, then run `python -m streamlit run app.py`. The first screen compares the conflicting minimum orders in the policy manual and archived wiki. Choose other topics from the menu. This mode runs the rule-based detector over all bundled documents. For model-based queries, follow the full setup below.


How should a support assistant answer when an archived wiki contradicts the policy manual? This Streamlit app ranks sources by authority, combines keyword and semantic retrieval, and flags conflicting answers.

## Run the app

From the repository root in a Python 3.10 virtual environment, run the following commands.

```sh
cd truth_engine
python -m pip install -r requirements.txt
cp .env.example .env
```

Set a Gemini or Groq key in the local `.env` and run `python -m streamlit run app.py`. Choose the configured provider. The first run downloads embedding weights. Cross-encoder reranking is enabled locally by default and disabled in the Render blueprint.

Try asking “What is the minimum order value?” Check whether the answer cites the current policy instead of the archived wiki.

[Setup and architecture](truth_engine/README.md) · [Limitations](truth_engine/FAILURE_AND_MITIGATION.md) · [Deployment configuration](render.yaml)
