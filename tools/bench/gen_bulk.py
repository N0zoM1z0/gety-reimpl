"""Generate a bulk synthetic corpus for performance runs.

Usage: python3 -I tools/bench/gen_bulk.py OUT_DIR [N_DOCS] [SEED]

N_DOCS text and Markdown files (default 100 000) of 300-3000 bytes in a
two-level folder tree, with Zipf-distributed words from a fixed pseudo
vocabulary plus common English words, so that both rare and very common
terms exist. Deterministic for a given seed.
"""

import os
import random
import sys

COMMON = ("the of and to in is for on with as by at from this that report budget galaxy telescope "
          "recipe noodle invoice travel memory search index query compiler kernel latency garden").split()


def main():
    out = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 100_000
    rng = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 7)
    syll = ["ka", "lo", "mi", "ra", "ten", "vos", "qui", "zel", "bar", "nu", "sti", "or", "pex", "dra", "fen", "gu"]
    vocab = COMMON + ["".join(rng.choice(syll) for _ in range(rng.randint(2, 4))) for _ in range(30_000)]
    weights = [1.0 / (i + 1) ** 1.05 for i in range(len(vocab))]
    cum = []
    acc = 0.0
    for w in weights:
        acc += w
        cum.append(acc)
    for i in range(n):
        d = os.path.join(out, f"d{i // 10_000:02}", f"s{(i // 100) % 100:02}")
        if i % 100 == 0:
            os.makedirs(d, exist_ok=True)
        words = rng.choices(vocab, cum_weights=cum, k=rng.randint(50, 500))
        title_words = rng.choices(vocab[:2000], k=rng.randint(1, 3))
        ext = ".md" if i % 3 == 0 else ".txt"
        name = "_".join(title_words) + f"_{i}{ext}"
        lines = [" ".join(words[j:j + 12]) for j in range(0, len(words), 12)]
        with open(os.path.join(d, name), "w", encoding="utf-8") as f:
            if ext == ".md":
                f.write("# " + " ".join(title_words) + "\n\n")
            f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
