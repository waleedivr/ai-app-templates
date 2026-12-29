# ai-app-templates

Four templates for AI application code that you can actually run: a chatbot, a
document question-answering pipeline (RAG), a text classifier and a
JSON extractor.

Two rules shaped this repository:

1. **It runs before you have a key.** With no API key set, every template runs
   in offline demo mode, so you can read the code, run the tests and see the
   output shape before spending anything.
2. **The code is the documentation.** No framework, no hidden prompt layers.
   Each template is one file you can read in a few minutes, and the model
   provider is a single interface with three implementations.

The core uses only the Python standard library. The provider calls are plain
`urllib` requests, so there is no SDK to install, pin or break.

## What's inside

| Template | File | What it does | Offline behaviour |
| --- | --- | --- | --- |
| Chatbot | `apptemplates/chatbot.py` | Multi-turn chat with a system prompt and a bounded history | Canned deterministic reply |
| RAG | `apptemplates/rag.py` | Loads `.md`/`.txt`, chunks, indexes, retrieves, answers with citations | Extractive answer from the best passage |
| Classification | `apptemplates/classify.py` | Labels text into your own label set | Keyword scoring over a built-in keyword map |
| Extraction | `apptemplates/extract.py` | Pulls fields out of text as JSON | Regex rules for ids, amounts, dates, emails, phones |

## Quickstart

```bash
git clone https://github.com/waleedivr/ai-app-templates.git
cd ai-app-templates

python -m apptemplates demo                 # all four templates, no key needed
python -m unittest discover -s tests -v     # 24 tests, no network
```

Real output of `python -m apptemplates demo` on a clean checkout:

```text
provider: mock (offline demo mode)

1) chatbot
   Demo mode: no model is configured, so this is a canned answer.
   You asked: Hi, my order has not arrived yet.
   Set AI_PROVIDER and the matching API key to get a real answer.

2) RAG over data/docs
   Orders inside Cairo and Giza arrive in 2 to 4 business days. [1]
   source: shipping-policy.md (score 0.274)
   source: shipping-policy.md (score 0.153)

3) classification
   billing      1.00  <- I was charged twice, please refund the duplicate payment.
   technical    1.00  <- The app crashes every time I try to log in.
   shipping     1.00  <- Where is my shipment? The courier tracking has not moved i

4) extraction
   {"invoice_id": "INV-2291", "order_id": "ORD-5521", "date": "2026-12-24", "amount": "1,450 EGP", "email": "sara@example.com", "phone": "+20 100 001 9101", "_method": "rules"}
```

## Using a real model

```bash
export AI_PROVIDER=openai
export OPENAI_API_KEY=sk-...

python -m apptemplates chat
```

or

```bash
export AI_PROVIDER=anthropic
export ANTHROPIC_API_KEY=sk-ant-...

python -m apptemplates rag --question "How long does delivery take inside Cairo?"
```

`AI_PROVIDER` is optional: if it is empty, the code picks the first provider
whose key is present and falls back to the mock. `.env.example` lists every
variable.

## CLI reference

| Command | What it does |
| --- | --- |
| `python -m apptemplates providers` | Show the active provider and which keys are set |
| `python -m apptemplates demo` | Run all four templates offline |
| `python -m apptemplates chat [--message "..."]` | Interactive chat, or one message and exit |
| `python -m apptemplates rag --question "..." [--docs data/docs] [-k 3] [--json]` | Answer from a folder of documents |
| `python -m apptemplates classify --text "..." [--labels a,b,c] [--json]` | Label a message |
| `python -m apptemplates extract --text "..." --fields email,amount,date` | Extract fields as JSON |

Every command also accepts `--provider mock|openai|anthropic`, and
`classify`/`extract` read from `--file` or stdin when `--text` is not given.

## Template 1: chatbot

```python
from apptemplates import Chatbot

bot = Chatbot()                       # provider from the environment
print(bot.reply("Where is my order?"))
print(len(bot.history))               # user + assistant turns, trimmed to 12
```

`Chatbot` keeps the system prompt separate from the history and trims the
history to `history_limit` turns, so a long session does not slowly grow the
prompt (and the bill).

## Template 2: RAG

```python
from apptemplates import VectorIndex, answer, get_llm

index = VectorIndex.from_folder("data/docs")
result = answer("How long does delivery take inside Cairo?", index, get_llm(), k=3)
print(result["answer"])
print(result["sources"])   # file, chunk position and similarity score
```

The pipeline:

1. `load_documents(folder)` reads `.md` and `.txt` files.
2. `chunk_text(text, max_chars=600)` splits on paragraphs, then sentences, and
   adds the previous sentence as overlap so an answer is not cut in half.
3. `embed(text)` turns a chunk into a 512-dimension vector with signed feature
   hashing: deterministic across runs, no model download, no dependency.
4. `VectorIndex.search(query, k)` ranks by cosine similarity.
5. `answer()` sends the top passages to the model with a citation instruction,
   or answers extractively when the mock provider is active.

This is deliberately a lexical index. It is honest about what it is: it finds
the passages that share vocabulary with the question. For a few thousand
passages of policy, FAQ or manual text it works well and costs nothing. When
you need semantic recall across paraphrases, replace `embed()` with a real
embedding API; nothing else has to change.

## Template 3: classification

```python
from apptemplates import classify

result = classify("I was charged twice, please refund the duplicate payment")
print(result.label, result.confidence, result.method)   # billing 1.0 rules
```

* With a real provider, the model is asked for JSON `{label, confidence, reason}`.
* If the reply is not valid JSON, or names a label outside your set, the rules
  answer instead. A classifier that degrades is worth more than one that raises.
* Custom labels: pass `labels=("sales", "support", "spam")` and add matching
  keywords to `apptemplates/classify.KEYWORDS` for the offline path.

The built-in label set covers the five kinds of message a small business gets
most: billing, shipping, technical, cancellation and general. Keywords are
listed in English and Arabic.

## Template 4: extraction

```python
from apptemplates import extract

text = ("Order ORD-5521 shipped 2026-12-24 for 1,450 EGP. Invoice INV-2291. "
        "Contact sara@example.com or +20 100 001 9101.")
print(extract(text, ["order_id", "invoice_id", "date", "amount", "email", "phone"]))
```

```json
{
  "order_id": "ORD-5521",
  "invoice_id": "INV-2291",
  "date": "2026-12-24",
  "amount": "1,450 EGP",
  "email": "sara@example.com",
  "phone": "+20 100 001 9101",
  "_method": "rules"
}
```

Built-in fields: `email`, `phone`, `amount`, `date`, `invoice_id`, `order_id`,
`customer_id`, `currency`. Ask for any other field and a real provider fills it;
with the mock provider unknown fields come back as `null` instead of being
invented, so the output shape never changes between environments.

Two details worth knowing: the phone pattern validates that a candidate has at
least nine digits and is not a date (a naive pattern happily reads
`2026-12-24` as a phone number), and id patterns are case-sensitive so the word
"order" is not mistaken for the prefix of an order id.

## Adding a provider

```python
from apptemplates.llm import LLM, PROVIDERS, Message

class MyProvider(LLM):
    name = "myprovider"

    def complete(self, messages, *, temperature=0.2, max_tokens=800):
        # messages: list[Message(role, content)]
        return "..."

PROVIDERS["myprovider"] = MyProvider
```

Then `AI_PROVIDER=myprovider`. Anything with a `complete()` method that returns
text works; `get_llm()` is the only place that knows about provider names.

## Optional web UI

```bash
pip install streamlit
streamlit run streamlit_app.py
```

Three tabs: chat, ask-the-docs, and a classify/extract workbench. Streamlit is
the only third-party dependency in the project and it is optional; the CLI and
the library need nothing.

## Project layout

```text
ai-app-templates/
├── apptemplates/
│   ├── llm.py          # provider interface + OpenAI, Anthropic, mock
│   ├── rag.py          # load, chunk, embed, search, answer
│   ├── classify.py     # rules + model classification
│   ├── extract.py      # regex fields + model fill
│   ├── chatbot.py      # chat history and REPL
│   └── cli.py          # argument parsing and commands
├── data/
│   ├── docs/           # sample policy documents used by the RAG demo
│   └── tickets.csv     # sample support messages
├── tests/test_apptemplates.py
├── streamlit_app.py
├── .env.example
└── requirements.txt
```

## Tests

```bash
python -m unittest discover -s tests -v
```

24 tests, all offline. They cover provider selection, chunking and embedding
stability, retrieval ranking, the extractive answer path, the real-provider
path with a fake LLM, classification fallback when the model returns garbage,
extraction edge cases, history trimming, and the CLI commands end to end.

## Limits, stated plainly

* Hashed embeddings are lexical. Paraphrases with no shared words will miss.
* The mock provider is a stand-in for wiring and demos, not a small model.
* Keyword classification is a floor, not a ceiling: it is fast, explainable and
  offline, and it will miss sarcasm, mixed intents and long messages.
* Extraction returns the first match per field, so a document with two invoices
  needs a loop over segments, not a single call.

## License

MIT. See [LICENSE](LICENSE).
