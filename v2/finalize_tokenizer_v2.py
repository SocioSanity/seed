"""Re-run benchmark with lossless decode and write manifest.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, r"D:\seed_v2")
import build_and_train_tokenizer_v2 as t
from tokenizers import Tokenizer

OUT = t.OUT
SPECIAL = t.SPECIAL_TOKENS


def decode(tok, ids):
    return tok.decode(ids, skip_special_tokens=False)


def tokens_and_words(tok, text):
    enc = tok.encode(text)
    decoded = decode(tok, enc.ids)
    uid = t.unk_id(tok)
    unk = enc.ids.count(uid) if uid is not None else 0
    words = len(t.WORD_RE.findall(text))
    chars = len(text)
    n = max(len(enc.ids), 1)
    return {
        "chars": chars,
        "tokens": len(enc.ids),
        "words": words,
        "unknowns": unk,
        "chars_per_token": round(chars / n, 4),
        "tokens_per_word": round(len(enc.ids) / max(words, 1), 4),
        "roundtrip_ok": decoded == text,
        "roundtrip_decoded_preview": None if decoded == text else repr(decoded[:200]),
    }


def sample_pieces(tok, text, limit=80):
    enc = tok.encode(text)
    return {
        "text": text,
        "n_tokens": len(enc.ids),
        "pieces": enc.tokens[:limit],
        "roundtrip_ok": decode(tok, enc.ids) == text,
    }


def main():
    meta = json.loads((OUT / "metadata.json").read_text(encoding="utf-8"))
    meta["decode_api"] = (
        "tokenizer.decode(ids, skip_special_tokens=False) is required for "
        "lossless roundtrip because HuggingFace tokenizers default to skipping "
        "special tokens. Chat/control markers are reserved at ids 0-12."
    )
    (OUT / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    toks = t.load_tokenizers()
    # confirm specials
    v2 = toks["seed_v2_150k"]
    vocab = v2.get_vocab()
    special_ids = {s: vocab.get(s) for s in SPECIAL}
    print("special_ids", special_ids)

    cats = t.category_texts()
    report = {
        "compared": list(toks.keys()),
        "vocab": {},
        "special_tokens_seed_v2": SPECIAL,
        "special_token_ids": special_ids,
        "decode_mode": "skip_special_tokens=False",
        "categories": {},
        "roundtrip_suite": {},
        "sample_splits": {},
        "confirmations": {},
    }
    for name, tok in toks.items():
        report["vocab"][name] = {
            "vocab_size": tok.get_vocab_size(),
            "unk_id": t.unk_id(tok),
        }

    for cat, text in cats.items():
        report["categories"][cat] = {
            "chars": len(text),
            "words": len(t.WORD_RE.findall(text)),
        }
        for name, tok in toks.items():
            report["categories"][cat][name] = tokens_and_words(tok, text)

    v2 = toks["seed_v2_150k"]
    rt_pass = 0
    rt_fail = []
    for s in t.ROUNDTRIP_CASES:
        enc = v2.encode(s)
        dec = decode(v2, enc.ids)
        if dec == s:
            rt_pass += 1
        else:
            rt_fail.append({"text": repr(s), "decoded": repr(dec), "pieces": enc.tokens})
    cat_rt = {}
    for cat, text in cats.items():
        enc = v2.encode(text)
        ok = decode(v2, enc.ids) == text
        cat_rt[cat] = ok
        if ok:
            rt_pass += 1
        else:
            rt_fail.append({"text": f"<category {cat} len={len(text)}>", "ok": False})

    total_rt = len(t.ROUNDTRIP_CASES) + len(cats)
    report["roundtrip_suite"] = {
        "cases": total_rt,
        "passed": rt_pass,
        "failed": len(rt_fail),
        "pass_rate": round(rt_pass / max(total_rt, 1), 4),
        "failures": rt_fail,
        "category_roundtrip": cat_rt,
    }

    arith = "12345 + 67890 = 80235"
    py_ind = "def foo():\n    x = 12345\n        y = 67890\n"
    report["sample_splits"] = {
        "arithmetic": {name: sample_pieces(tok, arith) for name, tok in toks.items()},
        "python_indent": {name: sample_pieces(tok, py_ind) for name, tok in toks.items()},
    }

    arith_tokens = v2.encode(arith).tokens
    digits = [tokn for tokn in arith_tokens if any(ch.isdigit() for ch in tokn)]
    single_digit = all(
        sum(ch.isdigit() for ch in tokn) == 1 for tokn in digits
    ) and list("123456789080235") == [
        next(ch for ch in tokn if ch.isdigit()) for tokn in digits
    ]
    total_unk = sum(report["categories"][c]["seed_v2_150k"]["unknowns"] for c in cats)
    vocab_ok = report["vocab"]["seed_v2_150k"]["vocab_size"] == t.VOCAB_SIZE
    rt_ok = report["roundtrip_suite"]["failed"] == 0
    report["confirmations"] = {
        "vocab_size_exact_150000": vocab_ok,
        "unknowns_total_on_benchmark": total_unk,
        "unknowns_are_zero": total_unk == 0,
        "lossless_roundtrip_100_percent": rt_ok,
        "single_digit_splitting": single_digit,
        "arithmetic_tokens": arith_tokens,
        "python_indent_tokens": v2.encode(py_ind).tokens,
        "special_token_ids": special_ids,
    }

    table = []
    for cat in cats:
        row = {"category": cat, "chars": report["categories"][cat]["chars"]}
        for name in toks:
            m = report["categories"][cat][name]
            row[f"{name}_chars_per_token"] = m["chars_per_token"]
            row[f"{name}_tokens_per_word"] = m["tokens_per_word"]
            row[f"{name}_tokens"] = m["tokens"]
            row[f"{name}_unknowns"] = m["unknowns"]
            row[f"{name}_roundtrip"] = m["roundtrip_ok"]
        table.append(row)
    report["table"] = table
    report["training"] = {
        "seconds": meta.get("training_seconds"),
        "corpus_mb": meta.get("corpus_mb"),
        "domain_mb": meta.get("domain_mb"),
        "training_started": meta.get("training_started"),
        "training_finished": meta.get("training_finished"),
    }

    (OUT / "benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    names = list(toks.keys())
    print(f"{'category':12} " + " ".join(f"{n:>18}" for n in names) + "  (chars/token)")
    for row in table:
        cells = " ".join(f"{row[f'{n}_chars_per_token']:18.4f}" for n in names)
        print(f"{row['category']:12} {cells}")
    print("tokens/word:")
    for row in table:
        cells = " ".join(f"{row[f'{n}_tokens_per_word']:18.4f}" for n in names)
        print(f"{row['category']:12} {cells}")
    print("confirmations:", json.dumps(report["confirmations"], indent=2))

    t.write_manifest(meta, report)
    print("QUALITY OK" if (vocab_ok and total_unk == 0 and rt_ok and single_digit) else "QUALITY FAIL")


if __name__ == "__main__":
    main()
