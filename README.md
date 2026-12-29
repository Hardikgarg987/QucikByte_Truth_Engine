# QuickBite Truth Engine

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
