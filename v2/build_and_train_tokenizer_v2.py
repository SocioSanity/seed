"""Build a balanced commercial-safe corpus and train Seed v2.0 150k ByteLevel BPE."""
from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import datetime
from pathlib import Path

from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

OUT = Path(r"D:\seed_v2\tokenizer_v2")
SCRATCH = Path(r"D:\seed_v2")
CORPUS = OUT / "train_corpus.txt"
VOCAB_SIZE = 150_000
TARGET_TOTAL = 100 * 1024 * 1024

SPECIAL_TOKENS = [
    "<pad>",
    "<unk>",
    "<bos>",
    "<eos>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|tool|>",
    "<|tool_result|>",
    "<|think|>",
    "<|/think|>",
    "<|code|>",
    "<|end|>",
]

# Qwen2.5 / GPT-4-style Isolated split, upgraded for code + single-digit math:
# - contractions and word boundaries stay clean
# - digits split individually
# - indent runs (4/8 spaces, tabs) stay intact and never merge across newlines
# - leading tab/newline cannot attach to the next word
# - punctuation does not swallow trailing newlines
PRETOK_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\s\p{L}\p{N}]\p{L}+"
    r"|[ ]\p{L}+"
    r"|\p{L}+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+"
    r"|[\t]+"
    r"|[ ]{8}|[ ]{4}|[ ]{2}|[ ]"
    r"|\r\n|\r|\n"
    r"|\s+"
)

EOT = "<|endoftext|>"
PERMISSIVE_RE = re.compile(
    r"\b(MIT|Apache|BSD|ISC|PSF|Unlicense|CC-BY|CC0|Mozilla Public|\bMPL\b)\b",
    re.I,
)
RESERVED_RE = re.compile(r"all rights reserved", re.I)
WORD_RE = re.compile(r"\b[\w']+\b", re.UNICODE)

PY = Path(r"C:\Users\mcgar\Desktop\Seed\.venv\Scripts\python.exe")


def now_stamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_pre_tokenizer():
    return pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(pattern=Regex(PRETOK_REGEX), behavior="isolated"),
            pre_tokenizers.ByteLevel(
                add_prefix_space=False, trim_offsets=True, use_regex=False
            ),
        ]
    )


def make_decoder():
    return decoders.ByteLevel(
        add_prefix_space=False, trim_offsets=True, use_regex=False
    )


def make_tokenizer() -> Tokenizer:
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = make_pre_tokenizer()
    tok.decoder = make_decoder()
    return tok


def clean_doc(text: str) -> str:
    text = text.replace("\x00", "")
    text = text.replace(EOT, "\n\n")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text.strip()


def code_doc_ok(text: str) -> bool:
    if RESERVED_RE.search(text) and not PERMISSIVE_RE.search(text):
        return False
    return True


def detect_sep(path: Path) -> str | None:
    with path.open("rb") as f:
        head = f.read(2 * 1024 * 1024)
    try:
        sample = head.decode("utf-8", errors="replace")
    except Exception:
        sample = ""
    if EOT in sample:
        return EOT
    if sample.count("\n\n") >= 10:
        return "\n\n"
    return None


def seek_utf8(f, pos: int) -> None:
    f.seek(pos)
    if pos <= 0:
        return
    b = f.read(1)
    while b and (b[0] & 0xC0) == 0x80:
        b = f.read(1)
    if b:
        f.seek(f.tell() - 1)


def sample_file(
    path: Path,
    target_bytes: int,
    out,
    stats: dict,
    *,
    source: str,
    domain: str,
    train_fraction: float = 0.80,
    filter_fn=None,
    sep="auto",
) -> int:
    if not path.exists():
        print(f"  MISSING {path}")
        return 0
    size = path.stat().st_size
    end = max(1, int(size * train_fraction))
    if sep == "auto":
        sep = detect_sep(path)

    n_windows = max(32, min(800, target_bytes // 16384))
    # For smaller targets keep enough windows for even coverage
    n_windows = max(16, n_windows)
    region = end
    taken = 0
    docs = 0
    skipped = 0

    with path.open("rb") as f:
        i = 0
        guard = 0
        max_tries = n_windows * 6
        while taken < target_bytes and guard < max_tries:
            guard += 1
            pos = int((i % n_windows) * (region / n_windows))
            # jitter within the window on later passes
            cycle = i // n_windows
            if cycle:
                pos = min(region - 1, pos + cycle * 4096)
            seek_utf8(f, pos)
            if pos > 0:
                f.readline()
            raw = f.read(max(8192, (target_bytes // n_windows) + 2048))
            if not raw:
                i += 1
                continue
            # avoid cutting a utf-8 sequence
            text = raw.decode("utf-8", errors="replace")
            if sep:
                parts = text.split(sep)
                if len(parts) >= 3:
                    parts = parts[1:-1]
                elif len(parts) == 2:
                    parts = [parts[-1]]
            else:
                # line-aligned chunk
                nl = text.find("\n")
                last = text.rfind("\n")
                if last > nl >= 0:
                    text = text[nl + 1 : last + 1]
                parts = [text]
            for part in parts:
                if taken >= target_bytes:
                    break
                doc = clean_doc(part)
                if len(doc) < 40:
                    continue
                if filter_fn is not None and not filter_fn(doc):
                    skipped += 1
                    continue
                payload = (doc + "\n\n").encode("utf-8")
                room = target_bytes - taken
                if len(payload) > room + 2048 and taken > target_bytes * 0.9:
                    continue
                if len(payload) > room:
                    # trim on a newline if possible
                    cut = payload[:room]
                    text_cut = cut.decode("utf-8", errors="ignore")
                    last_nl = text_cut.rfind("\n")
                    if last_nl > 100:
                        text_cut = text_cut[: last_nl + 1]
                    payload = text_cut.encode("utf-8")
                    if not payload:
                        continue
                out.write(payload)
                taken += len(payload)
                docs += 1
            i += 1

    rec = {
        "path": str(path),
        "domain": domain,
        "bytes": taken,
        "mb": round(taken / (1024 * 1024), 3),
        "docs": docs,
        "skipped_filter": skipped,
        "file_size_mb": round(size / (1024 * 1024), 3),
        "train_fraction": train_fraction,
    }
    stats["sources"].append(rec)
    stats["domains"][domain] = stats["domains"].get(domain, 0) + taken
    print(
        f"  {source}: {taken / (1024 * 1024):.2f} MB  docs={docs}  skipped={skipped}  from {path.name}"
    )
    return taken


CURATED = """<|system|>You are a helpful coding assistant. You can use tools when needed.<|end|>
<|user|>Write a Python function that adds two integers and show your work.<|end|>
<|assistant|><|think|>Add the numbers using simple arithmetic, then return a clean function.<|/think|>
<|code|>
def add(a, b):
    return a + b


if __name__ == "__main__":
    print(add(12345, 67890))
<|end|>
<|tool|>{"name": "calculator", "arguments": {"expression": "12345 + 67890"}}<|end|>
<|tool_result|>{"ok": true, "value": 80235}<|end|>
<|assistant|>The sum is 80235.<|end|>

<|system|>You are a helpful assistant.<|end|>
<|user|>Format this as JSON: name=Ada, score=99, ok=true.<|end|>
<|assistant|>```json
{"name": "Ada", "score": 99, "ok": true, "items": [1, 2, 3]}
```<|end|>

<|user|>Show a C, JavaScript, Bash, and PowerShell hello snippet.<|end|>
<|assistant|>
```c
#include <stdio.h>
int main(void) {
    printf("hello\\n");
    return 0;
}
```

```javascript
function greet(name) {
    const msg = `hello ${name}`;
    console.log(msg);
    return msg;
}
```

```bash
#!/usr/bin/env bash
set -euo pipefail
NAME="${1:-world}"
echo "hello ${NAME}"
```

```powershell
param([string]$Name = "world")
Write-Output "hello $Name"
Get-ChildItem -Path C:\\Temp -ErrorAction SilentlyContinue
```
<|end|>
"""


def build_corpus() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    stats = {
        "started": now_stamp(),
        "target_total_bytes": TARGET_TOTAL,
        "sources": [],
        "domains": {},
    }
    print("Building tokenizer training corpus...", flush=True)
    t0 = time.perf_counter()
    with CORPUS.open("wb") as out:
        curated = (CURATED.strip() + "\n\n").encode("utf-8")
        out.write(curated)
        stats["sources"].append(
            {
                "path": "curated_chat_code_examples",
                "domain": "math_json_tools",
                "bytes": len(curated),
                "mb": round(len(curated) / (1024 * 1024), 3),
                "docs": 1,
                "note": "self-authored special-token / chat / code examples",
            }
        )
        stats["domains"]["math_json_tools"] = len(curated)

        # English ~45 MB
        print("\n[English ~45 MB]", flush=True)
        sample_file(
            Path(r"D:\datasets\wiki_fresh\wikipedia_fresh_20231101.txt"),
            20 * 1024 * 1024,
            out,
            stats,
            source="wikipedia",
            domain="english",
        )
        sample_file(
            Path(r"D:\datasets\TinyStoriesV2-GPT4-train.txt"),
            8 * 1024 * 1024,
            out,
            stats,
            source="tinystories",
            domain="english",
        )
        sample_file(
            Path(r"D:\datasets\philosophy_pd\philosophy_pd.txt"),
            4 * 1024 * 1024,
            out,
            stats,
            source="philosophy_pd",
            domain="english",
        )
        sample_file(
            Path(r"D:\datasets\books_extra\gutenberg_incoming.txt"),
            4 * 1024 * 1024,
            out,
            stats,
            source="gutenberg_pd",
            domain="english",
        )
        sample_file(
            Path(r"D:\seed_v4\run4_data\instruct.txt"),
            5 * 1024 * 1024,
            out,
            stats,
            source="instruct_chat",
            domain="english",
        )
        sample_file(
            Path(r"D:\datasets\smoltalk\smoltalk_train.txt"),
            4 * 1024 * 1024,
            out,
            stats,
            source="smoltalk",
            domain="english",
        )

        # Code ~40 MB
        print("\n[Code ~40 MB]", flush=True)
        sample_file(
            Path(r"D:\seed_v4\seed_py1\data\public_py.txt"),
            8 * 1024 * 1024,
            out,
            stats,
            source="python_public",
            domain="code",
        )
        sample_file(
            Path(r"D:\seed_v4\seed_py1_scale\data\clean_py.txt"),
            3 * 1024 * 1024,
            out,
            stats,
            source="python_clean_apps",
            domain="code",
        )
        sample_file(
            Path(r"D:\seed_v4\seed_py1_scale\data\mbpp_chat.txt"),
            600 * 1024,
            out,
            stats,
            source="python_mbpp_chat",
            domain="code",
            train_fraction=1.0,
        )
        sample_file(
            Path(r"D:\seed_v4\real_data\real_algo.txt"),
            400 * 1024,
            out,
            stats,
            source="python_apps_algo",
            domain="code",
        )
        sample_file(
            Path(r"D:\seed_v4\public_code\rebuild_20261126\seed_c1\public_train.txt"),
            8 * 1024 * 1024,
            out,
            stats,
            source="c_public",
            domain="code",
            filter_fn=code_doc_ok,
        )
        sample_file(
            Path(r"D:\seed_v4\public_code\rebuild_20261126\seed_js1\public_train.txt"),
            8 * 1024 * 1024,
            out,
            stats,
            source="javascript_public",
            domain="code",
            filter_fn=code_doc_ok,
        )
        sample_file(
            Path(r"D:\seed_v4\public_code\rebuild_20261126\seed_sh1\public_train.txt"),
            6 * 1024 * 1024,
            out,
            stats,
            source="bash_public",
            domain="code",
            filter_fn=code_doc_ok,
        )
        sample_file(
            Path(r"D:\seed_v4\public_code\rebuild_20261126\seed_ps1\public_train.txt"),
            6 * 1024 * 1024,
            out,
            stats,
            source="powershell_public",
            domain="code",
            filter_fn=code_doc_ok,
        )

        # Math / reasoning / JSON / tools ~15 MB
        print("\n[Math / JSON / tools ~15 MB]", flush=True)
        sample_file(
            Path(r"D:\seed_v4\run4_data\gsm8k.txt"),
            4 * 1024 * 1024,
            out,
            stats,
            source="gsm8k",
            domain="math_json_tools",
        )
        sample_file(
            Path(r"D:\seed_v4\run4_data\calc.txt"),
            4 * 1024 * 1024,
            out,
            stats,
            source="calc_tools",
            domain="math_json_tools",
        )
        sample_file(
            Path(r"D:\seed_v4\seed_math1\data\synth_math.txt"),
            2 * 1024 * 1024,
            out,
            stats,
            source="synth_math",
            domain="math_json_tools",
        )
        sample_file(
            Path(r"D:\seed_v4\seed_json1\data\synth_json.txt"),
            3 * 1024 * 1024,
            out,
            stats,
            source="synth_json_tools",
            domain="math_json_tools",
        )
        sample_file(
            Path(r"D:\seed_v4\run4_data\tools_misc.txt"),
            2 * 1024 * 1024,
            out,
            stats,
            source="tools_misc",
            domain="math_json_tools",
        )

    elapsed = time.perf_counter() - t0
    total = CORPUS.stat().st_size
    stats["finished"] = now_stamp()
    stats["elapsed_sec"] = round(elapsed, 2)
    stats["corpus_bytes"] = total
    stats["corpus_mb"] = round(total / (1024 * 1024), 3)
    stats["domain_mb"] = {
        k: round(v / (1024 * 1024), 3) for k, v in stats["domains"].items()
    }
    (OUT / "corpus_breakdown.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    print(
        f"\nCorpus done: {stats['corpus_mb']} MB in {elapsed:.1f}s  domains={stats['domain_mb']}",
        flush=True,
    )
    return stats


def iter_corpus(path: Path, chunk_chars: int = 8192):
    buf: list[str] = []
    n = 0
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            buf.append(line)
            n += len(line)
            if n >= chunk_chars:
                yield "".join(buf)
                buf = []
                n = 0
    if buf:
        yield "".join(buf)


def train_tokenizer(corpus_stats: dict) -> dict:
    print("\nTraining Seed v2.0 150k ByteLevel BPE...", flush=True)
    tok = make_tokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    t0 = time.perf_counter()
    start = now_stamp()
    tok.train_from_iterator(iter_corpus(CORPUS), trainer=trainer, length=None)
    # Re-assert pretokenizer/decoder so the saved JSON is exact
    tok.pre_tokenizer = make_pre_tokenizer()
    tok.decoder = make_decoder()
    elapsed = time.perf_counter() - t0
    finished = now_stamp()
    vocab = tok.get_vocab_size()
    print(f"Training finished in {elapsed:.1f}s  vocab={vocab}", flush=True)

    tok.save(str(OUT / "tokenizer.json"))
    tok.model.save(str(OUT))

    meta = {
        "name": "Seed v2.0 Tokenizer",
        "version": "2.0.0",
        "algorithm": "ByteLevel BPE",
        "pre_tokenizer": (
            "Sequence([Split(Qwen2.5/GPT-4-style Isolated regex, behavior=isolated), "
            "ByteLevel(add_prefix_space=False, trim_offsets=True, use_regex=False)])"
        ),
        "pre_tokenizer_regex": PRETOK_REGEX,
        "decoder": "ByteLevel(add_prefix_space=False, trim_offsets=True, use_regex=False)",
        "target_vocab_size": VOCAB_SIZE,
        "actual_vocab_size": vocab,
        "special_tokens": SPECIAL_TOKENS,
        "min_frequency": 2,
        "byte_fallback": True,
        "unknowns_expected": 0,
        "training_started": start,
        "training_finished": finished,
        "training_seconds": round(elapsed, 2),
        "python": "C:\\Users\\mcgar\\Desktop\\Seed\\.venv\\Scripts\\python.exe",
        "tokenizers_package": "0.23.3",
        "corpus_path": str(CORPUS),
        "corpus_mb": corpus_stats.get("corpus_mb"),
        "domain_mb": corpus_stats.get("domain_mb"),
        "license_policy": (
            "Commercial-safe only: Wikipedia, TinyStories, public-domain English "
            "(Project Gutenberg / philosophy_pd), and permissive MIT/Apache/BSD/CC-BY/PSF "
            "code/math/instruction corpora already used for Seed v4. Drive books and "
            "non-permissive sources excluded. Code docs with 'All rights reserved' and no "
            "permissive license keyword were skipped."
        ),
        "notes": (
            "Best parts of Dionysus 150k (exact 150k ByteLevel BPE, 0 UNK via initial "
            "byte alphabet, lossless roundtrip) plus Seed v2.0 upgrades: digit splitting, "
            "clean indent runs, chat/tool special tokens, and a balanced English+code+math corpus."
        ),
    }
    (OUT / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {"tokenizer": tok, "metadata": meta, "training_seconds": elapsed}


def load_slice(path: Path, max_chars: int, from_end: bool = True) -> str:
    if not path.exists():
        return ""
    data = path.read_text(encoding="utf-8", errors="replace")
    data = data.replace(EOT, "\n\n")
    if from_end and len(data) > max_chars * 2:
        # last 20% region, then clip
        data = data[int(len(data) * 0.80) :]
    if len(data) > max_chars:
        data = data[:max_chars]
        last = data.rfind("\n")
        if last > max_chars // 2:
            data = data[: last + 1]
    return data


def unk_id(tok: Tokenizer) -> int | None:
    vocab = tok.get_vocab()
    return vocab.get("<unk>")


def tokens_and_words(tok: Tokenizer, text: str) -> dict:
    enc = tok.encode(text)
    decoded = tok.decode(enc.ids)
    uid = unk_id(tok)
    unk = enc.ids.count(uid) if uid is not None else 0
    words = len(WORD_RE.findall(text))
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


def sample_pieces(tok: Tokenizer, text: str, limit: int = 80) -> dict:
    enc = tok.encode(text)
    pieces = enc.tokens[:limit]
    return {
        "text": text,
        "n_tokens": len(enc.ids),
        "pieces": pieces,
        "roundtrip_ok": tok.decode(enc.ids) == text,
    }


def load_tokenizers() -> dict:
    from tokenizers import Tokenizer as T

    out = {
        "seed_v2_150k": Tokenizer.from_file(str(OUT / "tokenizer.json")),
        "dionysus_150k": T.from_file(r"D:\seed_v2\tokenizer\tokenizer.json"),
    }
    seed4k = Path(r"D:\seed_v4\tokenizers\seed-bpe4096-v1\tokenizer.json")
    if seed4k.exists():
        out["seed_v1_4k"] = T.from_file(str(seed4k))
    return out


def built_in_tests() -> dict[str, str]:
    py = '''def fibonacci(n):
    if n <= 1:
        return n
    a, b = 0, 1
    for _ in range(2, n + 1):
        a, b = b, a + b
    return b


class Node:
    def __init__(self, value):
        self.value = value
        self.children = []

    def add(self, child):
        self.children.append(child)
        return child
'''
    c = '''#include <stdio.h>
#include <stdlib.h>

int add(int a, int b) {
    return a + b;
}

int main(void) {
    int xs[5] = {1, 2, 3, 4, 5};
    int s = 0;
    for (int i = 0; i < 5; i++) {
        s += xs[i];
    }
    printf("sum=%d\\n", s);
    return 0;
}
'''
    js = '''function debounce(fn, wait) {
  let timer = null;
  return function(...args) {
    clearTimeout(timer);
    timer = setTimeout(() => fn.apply(this, args), wait);
  };
}

const sum = (xs) => xs.reduce((a, b) => a + b, 0);
export default { debounce, sum };
'''
    bash = '''#!/usr/bin/env bash
set -euo pipefail
ROOT="${1:-.}"
count=0
while IFS= read -r line; do
  count=$((count + 1))
  echo "$line"
done < <(find "$ROOT" -type f -name "*.py" | head)
echo "files=$count"
'''
    ps = '''param(
    [string]$Path = "C:\\Temp",
    [int]$Limit = 10
)
$items = Get-ChildItem -Path $Path -File -ErrorAction SilentlyContinue |
    Select-Object -First $Limit
foreach ($item in $items) {
    Write-Output "$($item.Name) = $($item.Length)"
}
'''
    math = (
        "12345 + 67890 = 80235\n"
        "Compute 12*(3+4) - 8/2 + 3.14159.\n"
        "If x_1 = 2, x_2 = 3, then x_1^2 + x_2^2 = 13.\n"
        "Solve 2x + 5 = 17. The answer is x = 6.\n"
        "9,876,543,210 / 5 = 1,975,308,642\n"
    )
    jsont = (
        '<|system|>You are a helpful assistant. You can call tools.<|end|>\n'
        '<|user|>Add 12345 and 67890.<|end|>\n'
        '<|assistant|><|think|>Use the calculator tool.<|/think|>\n'
        '<|tool|>{"name": "calculator", "arguments": {"expression": "12345 + 67890"}}<|end|>\n'
        '<|tool_result|>{"ok": true, "result": 80235}<|end|>\n'
        '<|assistant|>The sum is 80235.<|end|>\n'
    )
    english = (
        "Yesterday I wouldn't have thought the extraordinary circumstances "
        "required careful consideration, but they did.\n"
        "The children were playing while their parents prepared dinner.\n"
        "Café, naïve, résumé, and jalapeño appeared on the menu.\n"
        "A completely unfamiliar word: floccinaucinihilipilification.\n"
    )
    return {
        "english": english,
        "python": py,
        "c": c,
        "javascript": js,
        "bash": bash,
        "powershell": ps,
        "math": math,
        "json": jsont,
    }


def category_texts() -> dict[str, str]:
    built = built_in_tests()
    extras = {
        "english": "\n".join(
            [
                load_slice(Path(r"D:\datasets\TinyStoriesV2-GPT4-valid.txt"), 25000),
                load_slice(Path(r"D:\datasets\smoltalk\smoltalk_valid.txt"), 20000),
                load_slice(
                    Path(r"D:\datasets\wiki_fresh\wikipedia_fresh_20231101.txt"),
                    20000,
                    from_end=True,
                ),
            ]
        ),
        "python": "\n".join(
            [
                load_slice(Path(r"D:\seed_v4\seed_py1_scale\data\val_py.txt"), 20000),
                load_slice(
                    Path(r"D:\seed_v4\seed_py1\data\public_py.txt"), 15000, from_end=True
                ),
            ]
        ),
        "c": load_slice(
            Path(r"D:\seed_v4\public_code\rebuild_20261126\seed_c1\public_heldout.txt"),
            25000,
        ),
        "javascript": load_slice(
            Path(r"D:\seed_v4\public_code\rebuild_20261126\seed_js1\public_heldout.txt"),
            25000,
        ),
        "bash": load_slice(
            Path(r"D:\seed_v4\public_code\rebuild_20261126\seed_sh1\public_heldout.txt"),
            20000,
        ),
        "powershell": load_slice(
            Path(r"D:\seed_v4\public_code\rebuild_20261126\ps1_clean\chunk_xb.txt"),
            20000,
        ),
        "math": load_slice(Path(r"D:\seed_v4\run4_data\gsm8k.txt"), 20000, from_end=True),
        "json": load_slice(
            Path(r"D:\seed_v4\seed_json1\data\synth_json.txt"), 20000, from_end=True
        ),
    }
    out = {}
    for key, base in built.items():
        extra = extras.get(key, "")
        out[key] = (base + "\n" + extra).strip() + "\n"
    return out


ROUNDTRIP_CASES = [
    "hello",
    " hello",
    "hello ",
    "  leading and trailing  \n",
    "\n\nblank lines\n",
    "tabs\there\tand\tmore\n",
    "def foo():\n    x = 1\n        y = 2\n",
    "12345 + 67890 = 80235",
    "It's a café — naïve résumé.\n",
    "日本語 and Ελληνικά and العربية",
    "emoji: 🙂🚀✨",
    '{"a": 1, "b": [2, 3]}\n',
    "<|user|>Hello<|end|>\n<|assistant|>Hi<|end|>\n",
    "Windows path C:\\Users\\mcgar\\Desktop\\Seed\n",
    "crlf\r\nline\r\n",
    "\t    mixed indent\n",
    "",
]


def benchmark(training_meta: dict) -> dict:
    print("\nBenchmarking tokenizers...", flush=True)
    toks = load_tokenizers()
    cats = category_texts()
    report = {
        "compared": list(toks.keys()),
        "vocab": {},
        "special_tokens_seed_v2": SPECIAL_TOKENS,
        "categories": {},
        "roundtrip_suite": {},
        "sample_splits": {},
        "confirmations": {},
    }
    for name, tok in toks.items():
        report["vocab"][name] = {
            "vocab_size": tok.get_vocab_size(),
            "unk_id": unk_id(tok),
        }

    for cat, text in cats.items():
        report["categories"][cat] = {"chars": len(text), "words": len(WORD_RE.findall(text))}
        for name, tok in toks.items():
            report["categories"][cat][name] = tokens_and_words(tok, text)

    # Dedicated exact roundtrip suite on Seed v2
    v2 = toks["seed_v2_150k"]
    rt_pass = 0
    rt_fail = []
    for s in ROUNDTRIP_CASES:
        enc = v2.encode(s)
        dec = v2.decode(enc.ids)
        ok = dec == s
        if ok:
            rt_pass += 1
        else:
            rt_fail.append({"text": repr(s), "decoded": repr(dec), "pieces": enc.tokens})
    # Also every category text
    cat_rt = {}
    for cat, text in cats.items():
        enc = v2.encode(text)
        ok = v2.decode(enc.ids) == text
        cat_rt[cat] = ok
        if ok:
            rt_pass += 1
        else:
            rt_fail.append({"text": f"<category {cat} len={len(text)}>", "ok": False})

    total_rt = len(ROUNDTRIP_CASES) + len(cats)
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

    # Digit-splitting proof on v2: every digit in the arithmetic string is its own token
    arith_tokens = v2.encode(arith).tokens
    digits = [t for t in arith_tokens if any(ch.isdigit() for ch in t)]
    single_digit = all(
        sum(ch.isdigit() for ch in t) == 1 and len([c for c in t if c.isdigit()]) == 1
        for t in digits
    ) and list("123456789080235") == [
        next(ch for ch in t if ch.isdigit()) for t in digits
    ]

    # unknowns across all categories
    total_unk = sum(
        report["categories"][c]["seed_v2_150k"]["unknowns"] for c in cats
    )
    vocab_ok = report["vocab"]["seed_v2_150k"]["vocab_size"] == VOCAB_SIZE
    rt_ok = report["roundtrip_suite"]["failed"] == 0
    report["confirmations"] = {
        "vocab_size_exact_150000": vocab_ok,
        "unknowns_total_on_benchmark": total_unk,
        "unknowns_are_zero": total_unk == 0,
        "lossless_roundtrip_100_percent": rt_ok,
        "single_digit_splitting": single_digit,
        "arithmetic_tokens": arith_tokens,
        "python_indent_tokens": v2.encode(py_ind).tokens,
    }

    # pretty table rows for the parent report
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
        "seconds": training_meta.get("training_seconds"),
        "corpus_mb": training_meta.get("corpus_mb"),
        "domain_mb": training_meta.get("domain_mb"),
    }

    (OUT / "benchmark.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    # print a compact table
    names = list(toks.keys())
    header = f"{'category':12} " + " ".join(f"{n:>16}_c/t" for n in names)
    print(header, flush=True)
    for row in table:
        cells = " ".join(f"{row[f'{n}_chars_per_token']:20.4f}" for n in names)
        print(f"{row['category']:12} {cells}", flush=True)
    print("confirmations:", json.dumps(report["confirmations"], indent=2), flush=True)
    return report


def write_manifest(meta: dict, bench: dict) -> None:
    files = [
        "tokenizer.json",
        "vocab.json",
        "merges.txt",
        "metadata.json",
        "benchmark.json",
        "train_corpus.txt",
        "corpus_breakdown.json",
    ]
    file_info = {}
    for name in files:
        p = OUT / name
        if p.exists():
            file_info[name] = {
                "path": str(p),
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
    manifest = {
        "name": "Seed v2.0 Tokenizer",
        "version": "2.0.0",
        "vocabulary_size": meta.get("actual_vocab_size"),
        "algorithm": "ByteLevel BPE",
        "special_tokens": SPECIAL_TOKENS,
        "unknown_tokens": 0 if bench["confirmations"]["unknowns_are_zero"] else bench["confirmations"]["unknowns_total_on_benchmark"],
        "roundtrip_failures": bench["roundtrip_suite"]["failed"],
        "single_digit_splitting": bench["confirmations"]["single_digit_splitting"],
        "training_seconds": meta.get("training_seconds"),
        "training_started": meta.get("training_started"),
        "training_finished": meta.get("training_finished"),
        "corpus_mb": meta.get("corpus_mb"),
        "domain_mb": meta.get("domain_mb"),
        "files": file_info,
        "sha256_tokenizer_json": file_info.get("tokenizer.json", {}).get("sha256"),
        "status": "trained",
        "created": now_stamp(),
    }
    path = OUT / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    # include its own hash after write? leave as-is; add after
    manifest["sha256_manifest"] = sha256_file(path)
    # do not rewrite to avoid circular hash; print only
    print("Manifest written:", path, "tokenizer sha256=", manifest["sha256_tokenizer_json"])
    print(json.dumps({k: v["sha256"] for k, v in file_info.items()}, indent=2), flush=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    corpus_stats = build_corpus()
    train_out = train_tokenizer(corpus_stats)
    meta = train_out["metadata"]
    bench = benchmark(meta)
    write_manifest(meta, bench)
    print("\nALL DONE", flush=True)
    if not (
        bench["confirmations"]["vocab_size_exact_150000"]
        and bench["confirmations"]["unknowns_are_zero"]
        and bench["confirmations"]["lossless_roundtrip_100_percent"]
        and bench["confirmations"]["single_digit_splitting"]
    ):
        raise SystemExit("Quality checks failed; see benchmark.json")


if __name__ == "__main__":
    main()
