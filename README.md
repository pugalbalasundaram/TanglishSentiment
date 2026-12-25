# 🗣️ TanglishSentiment

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![Dependencies](https://img.shields.io/badge/dependencies-none%20(stdlib%20only)-brightgreen)
![Tests](https://img.shields.io/badge/tests-13%20passing-brightgreen)
![License](https://img.shields.io/badge/license-MIT-blue)

**Sentiment classifier for Tanglish** — Tamil written in English letters,
mixed with English, the way millions of people actually type:
*"padam semma nalla iruku, vera level!"* → **POSITIVE**.
Zero dependencies: pure Python standard library.

## 🎯 Problem

Off-the-shelf sentiment tools are trained on English (or Tamil script).
Tanglish — romanised Tamil code-mixed with English — falls through the gap:
words like `semma`, `mokka`, `nalla`, `kashtam` and postposed negation like
`nalla illa` ("not good") are invisible to them. TanglishSentiment is a
transparent, explainable lexicon engine built for exactly this text.

## ✨ Features

- **Tanglish + English lexicon** — 100+ scored words (`nalla`, `super`,
  `semma`, `mokka`, `waste`, `kashtam`, `sandhosham`, …) in `[-2, +2]`
- **Negation handling** — both English preposed (`not good`) and Tanglish
  postposed (`nalla illa`, `pudikave illa`)
- **Intensifiers & diminishers** — `romba kashtam` hurts more than `kashtam`;
  `konjam kashtam` hurts less
- **Multi-word phrases** — `vera level`, `semma nalla`, `waste of time`, `mokka padam`
- **Real-world text** — elongated letters (`superrrrr` → `super`) and emoji (🔥 😍 👎)
- **Explainable** — every result lists each token's contribution and the rule applied
- **Three interfaces** — web demo, CLI (single text, stdin batch, JSON), importable module
- **12/12** on the bundled labelled sample set (`examples/samples.json`)

## 🛠️ Tech Stack

| Layer | Tech |
|---|---|
| Engine | Python 3.9+ stdlib (`re`, `argparse`, `json`) |
| Web demo | `http.server` + vanilla HTML/CSS/JS (`static/index.html`) |
| Tests | `unittest` (13 tests) |
| Dependencies | **None** — no `pip install` needed |

## 🏗️ Architecture

```mermaid
flowchart LR
    U[User] -->|Tanglish text| UI[static/index.html]
    UI -->|POST /api/classify| APP[app.py<br/>http.server]
    CLI[CLI<br/>tanglish.py main] --> ENG
    APP --> ENG[tanglish.classify]
    ENG --> PH[Phrase matching<br/>vera level · waste of time]
    ENG --> TOK[Tokenize +<br/>elongation normalise]
    TOK --> LEX[Lexicon lookup<br/>Tanglish + English]
    LEX --> RULES[Negation window<br/>intensifier / diminisher]
    PH --> AGG[Aggregate score<br/>+ emoji signals]
    RULES --> AGG
    AGG --> OUT[Label · score · confidence<br/>token contributions]
```

## 🚀 Setup & Run

Requires Python 3.9+. Nothing to install.

```bash
git clone https://github.com/pugalbalasundaram/TanglishSentiment.git
cd TanglishSentiment

# Web demo
python3 app.py --port 8001     # → http://localhost:8001

# CLI — single text
python3 tanglish.py "padam semma nalla iruku, vera level"
# POSITIVE  score=4.5  confidence=0.86

python3 tanglish.py "padam nalla illa, mokka" --json

# CLI — batch via stdin
printf 'super nalla app\nmokka waste\nmeeting 3 manikku\n' | python3 tanglish.py

# Tests
python3 -m unittest discover -s tests -v
```

API: `POST /api/classify` with `{"text": "..."}` or `{"texts": ["...", "..."]}`
(batch, with summary counts). `GET /api/health`, `GET /api/samples` also available.

## 📁 Project Structure

```text
TanglishSentiment/
├── tanglish.py            # core engine + CLI (lexicon, rules, scoring)
├── app.py                 # stdlib web server + JSON API
├── static/index.html      # web demo with clickable samples
├── examples/samples.json  # 12 labelled Tanglish phrases
└── tests/test_tanglish.py
```

## 🔮 Future Scope

- Larger labelled Tanglish corpus (social-media comments) + evaluation report
- ML model (TF-IDF + logistic regression / fine-tuned IndicBERT) benchmarked
  against this lexicon baseline
- Tamil-script (தமிழ்) support via transliteration
- Aspect-based sentiment (acting, music, story…) for movie reviews

## 👤 Author

**Pugal Balasundaram** — AI/ML Engineer (LLMs, RAG, NLP, Python)
GitHub: [github.com/pugalbalasundaram](https://github.com/pugalbalasundaram)

## 📄 License

MIT — see [LICENSE](LICENSE).
