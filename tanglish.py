"""TanglishSentiment — Tamil-English (Tanglish) sentiment classifier.

Lexicon-based scoring (stdlib only) with:
- Tanglish + English sentiment lexicon
- negation handling  (illa / kedayadhu / not / never ...)
- intensifiers & diminishers (romba, semma, very / konjam, slightly)
- multi-word phrases (vera level, waste of time ...)
- elongated-letter normalisation (superrrr -> super)
- emoji signals
"""
from __future__ import annotations

import argparse
import json
import re
import sys

# word -> polarity strength in [-2, 2]
LEXICON: dict[str, float] = {
    # Tanglish positive
    "nalla": 1.5, "nallaa": 1.5, "super": 2.0, "semma": 2.0, "mass": 1.5,
    "vera": 1.0, "sema": 2.0, "arputham": 2.0, "azhagana": 1.5, "azhagu": 1.5,
    "sandhosham": 1.5, "sandhoshama": 1.5, "jolly": 1.5, "pudichiruku": 1.5,
    "pudikkum": 1.5, "pidikkum": 1.5, "pidichiruku": 1.5, "ishtam": 1.0,
    "nandri": 1.0, "vaazhthukkal": 1.5, "superb": 2.0, "sirappu": 1.5,
    "kalakkal": 1.5, "tharam": 1.5, "gethu": 1.5, "massu": 1.5,
    "inbam": 1.5, "magizhchi": 1.5, "perumai": 1.0, "nambikkai": 1.0,
    "sugam": 1.0, "asathal": 2.0, "pinniduchu": 1.5, "vetri": 1.5,
    # Tanglish negative
    "mokka": -2.0, "waste": -2.0, "sappa": -1.5, "bore": -1.5,
    "boring": -1.5, "kashtam": -1.5, "kashtama": -1.5, "sogam": -1.5,
    "kovam": -1.5, "veruppu": -2.0, "pudikala": -1.5, "pidikala": -1.5,
    "pudikkala": -1.5, "mosam": -2.0, "mosama": -2.0, "kevalam": -2.0,
    "thollai": -1.5, "prachana": -1.0, "prachanai": -1.0, "sanda": -1.0,
    "azhugai": -1.5, "bayam": -1.0, "salippu": -1.5, "kaduppu": -1.5,
    "erichal": -1.5, "vetti": -1.0, "summa": -0.5, "tholvi": -1.5,
    "aabathu": -1.5, "kavalai": -1.5, "varutham": -1.5, "paavam": -1.0,
    # English positive
    "good": 1.5, "great": 2.0, "excellent": 2.0, "amazing": 2.0,
    "awesome": 2.0, "love": 2.0, "loved": 2.0, "like": 1.0, "liked": 1.0,
    "happy": 1.5, "best": 2.0, "beautiful": 1.5, "fantastic": 2.0,
    "wonderful": 2.0, "perfect": 2.0, "enjoy": 1.5, "enjoyed": 1.5,
    "thanks": 1.0, "thank": 0.5, "nice": 1.5, "cool": 1.0, "brilliant": 2.0,
    "success": 1.5, "win": 1.5, "won": 1.5,
    # English negative
    "bad": -1.5, "worst": -2.0, "terrible": -2.0, "awful": -2.0,
    "hate": -2.0, "hated": -2.0, "sad": -1.5, "angry": -1.5,
    "disappointed": -1.5, "disappointing": -1.5, "poor": -1.5,
    "useless": -2.0, "fail": -1.5, "failed": -1.5, "failure": -1.5,
    "problem": -1.0, "slow": -1.0, "wrong": -1.0, "stupid": -1.5,
    "horrible": -2.0, "pathetic": -2.0,
}

PHRASES: dict[str, float] = {
    "vera level": 2.0, "semma nalla": 2.5, "romba nalla": 2.5,
    "mass kaatita": 2.0, "waste of time": -2.5, "waste of money": -2.5,
    "mokka padam": -2.5, "time waste": -2.0, "very good": 2.5,
    "not good": -1.5, "pudikave illa": -2.0, "pidikave illa": -2.0,
}

NEGATIONS = {"illa", "illai", "kedayadhu", "kedayathu", "not", "no", "never",
             "don't", "dont", "doesn't", "isn't", "can't", "cannot", "illaama"}
INTENSIFIERS = {"romba": 1.6, "rombaa": 1.6, "very": 1.5, "so": 1.3,
                "semmaya": 1.6, "extremely": 1.8, "really": 1.4, "too": 1.3,
                "miga": 1.5, "adhigama": 1.4}
DIMINISHERS = {"konjam": 0.6, "konjama": 0.6, "slightly": 0.6, "little": 0.7,
               "somewhat": 0.7, "orru": 0.8}

EMOJI = {"😍": 2.0, "❤️": 2.0, "🔥": 1.5, "😊": 1.5, "😀": 1.5, "👍": 1.5,
         "🎉": 1.5, "😡": -2.0, "😢": -1.5, "😭": -1.5, "👎": -1.5,
         "💩": -2.0, "🤮": -2.0, "😴": -1.0}


def normalize_word(word: str) -> str:
    """Collapse 3+ repeated letters: superrrr -> super, nallaaa -> nalla(a->a)."""
    collapsed = re.sub(r"(.)\1{2,}", r"\1", word)
    # also try single-repeat collapse for lookup fallback handled by caller
    return collapsed


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z']+", text.lower())


def _lookup(word: str) -> float | None:
    if word in LEXICON:
        return LEXICON[word]
    collapsed = normalize_word(word)
    if collapsed in LEXICON:
        return LEXICON[collapsed]
    doubled = re.sub(r"(.)\1+", r"\1", word)  # nallaa -> nala (fallback miss ok)
    return LEXICON.get(doubled)


def classify(text: str) -> dict:
    """Classify *text*. Returns label, scores, confidence and token evidence."""
    if not text or not text.strip():
        raise ValueError("Text is required.")
    lowered = text.lower()
    contributions: list[dict] = []
    score = 0.0

    consumed = lowered
    for phrase, value in sorted(PHRASES.items(), key=lambda kv: -len(kv[0])):
        if phrase in consumed:
            count = consumed.count(phrase)
            score += value * count
            contributions.append({"token": phrase, "base": value, "applied": round(value * count, 2),
                                  "note": "phrase"})
            consumed = consumed.replace(phrase, " ")

    tokens = tokenize(consumed)
    negate_window = 0
    multiplier = 1.0
    multiplier_window = 0

    prev_was_sentiment = False
    for token in tokens:
        if token in NEGATIONS:
            # Tanglish negation is often postposed: "nalla illa" = not good.
            if prev_was_sentiment and contributions:
                last = contributions[-1]
                score -= 2 * last["applied"]
                last["applied"] = round(-last["applied"], 2)
                last["note"] += ", negated (postposed)"
                prev_was_sentiment = False
            else:
                negate_window = 3
            continue
        if token in INTENSIFIERS:
            multiplier, multiplier_window = INTENSIFIERS[token], 2
            continue
        if token in DIMINISHERS:
            multiplier, multiplier_window = DIMINISHERS[token], 2
            continue
        value = _lookup(token)
        if value is not None:
            applied = value * multiplier
            note = "lexicon"
            if multiplier != 1.0:
                note += f" ×{multiplier}"
            if negate_window > 0:
                applied = -applied
                note += ", negated"
            score += applied
            contributions.append({"token": token, "base": value,
                                  "applied": round(applied, 2), "note": note})
            multiplier, multiplier_window, negate_window = 1.0, 0, 0
            prev_was_sentiment = True
        else:
            prev_was_sentiment = False
            if negate_window > 0:
                negate_window -= 1
            if multiplier_window > 0:
                multiplier_window -= 1
                if multiplier_window == 0:
                    multiplier = 1.0

    for emoji, value in EMOJI.items():
        if emoji in text:
            count = text.count(emoji)
            score += value * count
            contributions.append({"token": emoji, "base": value,
                                  "applied": round(value * count, 2), "note": "emoji"})

    # squash to (-1, 1) so long texts don't explode
    normalized = score / (abs(score) + 2.0) if score else 0.0
    if normalized >= 0.15:
        label = "positive"
    elif normalized <= -0.15:
        label = "negative"
    else:
        label = "neutral"
    confidence = round(min(0.55 + abs(normalized) * 0.45, 0.99), 2) if contributions else 0.5

    return {
        "text": text,
        "label": label,
        "score": round(score, 2),
        "normalized_score": round(normalized, 3),
        "confidence": confidence,
        "contributions": contributions,
    }


def classify_batch(texts: list[str]) -> dict:
    results = [classify(t) for t in texts if t.strip()]
    summary = {"positive": 0, "negative": 0, "neutral": 0}
    for r in results:
        summary[r["label"]] += 1
    return {"results": results, "summary": summary, "total": len(results)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tanglish", description="Tanglish sentiment classifier")
    parser.add_argument("text", nargs="*", help="text to classify (or pipe lines via stdin)")
    parser.add_argument("--json", action="store_true", help="output JSON")
    args = parser.parse_args(argv)

    if args.text:
        result = classify(" ".join(args.text))
        print(json.dumps(result, indent=2, ensure_ascii=False) if args.json
              else f"{result['label'].upper()}  score={result['score']}  "
                   f"confidence={result['confidence']}")
        return 0
    lines = [line.rstrip("\n") for line in sys.stdin if line.strip()]
    if not lines:
        parser.error("give text as arguments or pipe lines on stdin")
    batch = classify_batch(lines)
    if args.json:
        print(json.dumps(batch, indent=2, ensure_ascii=False))
    else:
        for r in batch["results"]:
            print(f"{r['label']:<9} {r['score']:>6}  {r['text']}")
        print(f"\nSummary: {batch['summary']}  (total {batch['total']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
