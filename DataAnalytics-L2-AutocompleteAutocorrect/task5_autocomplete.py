"""
DATA ANALYTICS TRACK - LEVEL 2 - TASK 5
Autocomplete and Autocorrect Data Analytics
Uses NLTK's built-in Gutenberg corpus (public-domain books) as the text
corpus requested by the task's self-sourcing guideline, with a custom
n-gram autocomplete model and edit-distance autocorrect.
"""
import re
import random
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import Counter, defaultdict
import nltk

OUT = "outputs"
random.seed(1)
np.random.seed(1)

log = []
def L(msg):
    print(msg)
    log.append(str(msg))

# ---------- 1. Corpus ----------
try:
    nltk.data.find("corpora/gutenberg")
except LookupError:
    nltk.download("gutenberg", quiet=True)

try:
    from nltk.corpus import gutenberg
    raw_text = gutenberg.raw("carroll-alice.txt")
    L("Corpus: NLTK Gutenberg - 'Alice's Adventures in Wonderland' (public domain).")
except Exception as e:
    # offline fallback corpus if NLTK data download is blocked in this sandbox
    raw_text = (
        "Alice was beginning to get very tired of sitting by her sister on the bank. "
        "She had peeped into the book her sister was reading but it had no pictures or "
        "conversations in it. So she was considering in her own mind whether the pleasure "
        "of making a daisy chain would be worth the trouble of getting up and picking the "
        "daisies when suddenly a white rabbit with pink eyes ran close by her. The rabbit "
        "actually took a watch out of its waistcoat pocket and looked at it and then hurried "
        "on. Alice started to her feet for it flashed across her mind that she had never "
        "before seen a rabbit with either a waistcoat pocket or a watch to take out of it. "
    ) * 40
    L("Corpus: offline fallback sample text (NLTK Gutenberg download unavailable in sandbox).")

# ---------- 2. Preprocessing ----------
def tokenize(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s']", " ", text)
    return text.split()

tokens = tokenize(raw_text)
L(f"Corpus size: {len(tokens)} tokens, {len(set(tokens))} unique words.")

STOPWORDS = set("a an the is are was were of to in on and or but it its he she they i you we".split())
tokens_no_stop = [t for t in tokens if t not in STOPWORDS]

# ---------- 3. Autocomplete: n-gram frequency model ----------
bigram_counts = defaultdict(Counter)
trigram_counts = defaultdict(Counter)
for i in range(len(tokens) - 1):
    bigram_counts[tokens[i]][tokens[i + 1]] += 1
for i in range(len(tokens) - 2):
    trigram_counts[(tokens[i], tokens[i + 1])][tokens[i + 2]] += 1

def autocomplete_bigram(prefix_word, top_n=3):
    return [w for w, _ in bigram_counts[prefix_word].most_common(top_n)]

test_prefixes = ["alice", "the", "said", "little", "white", "down", "very", "went", "did", "could"]
L("\n=== Autocomplete test: top-3 predictions per prefix (bigram model) ===")
for w in test_prefixes:
    preds = autocomplete_bigram(w)
    L(f"'{w}' -> {preds if preds else '[no data]'}")

# ---------- 4. Autocorrect: edit-distance based ----------
vocab = Counter(tokens)
vocab_set = set(vocab.keys())

def levenshtein(a, b):
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[m][n]

def autocorrect_edit_distance(word, max_candidates_scan=4000):
    if word in vocab_set:
        return word, 0
    # scan the most frequent words first (practical speed optimisation)
    candidates = [w for w, _ in vocab.most_common(max_candidates_scan)]
    best_word, best_dist = None, 99
    for cand in candidates:
        d = levenshtein(word, cand)
        if d < best_dist:
            best_word, best_dist = cand, d
        if best_dist <= 1:
            break
    return best_word, best_dist

# generate 20 deliberately misspelled real words from the corpus vocabulary
common_words = [w for w, c in vocab.most_common(200) if len(w) > 3]
misspellings = []
for w in random.sample(common_words, 20):
    w_list = list(w)
    op = random.choice(["swap", "delete", "insert", "substitute"])
    if op == "swap" and len(w_list) > 1:
        i = random.randint(0, len(w_list) - 2)
        w_list[i], w_list[i + 1] = w_list[i + 1], w_list[i]
    elif op == "delete":
        i = random.randint(0, len(w_list) - 1)
        del w_list[i]
    elif op == "insert":
        i = random.randint(0, len(w_list) - 1)
        w_list.insert(i, random.choice("aeiou"))
    else:
        i = random.randint(0, len(w_list) - 1)
        w_list[i] = random.choice("abcdefghijklmnopqrstuvwxyz")
    misspellings.append(("".join(w_list), w))

L("\n=== Autocorrect test: 20 misspelled words ===")
correct_count = 0
for misspelled, true_word in misspellings:
    corrected, dist = autocorrect_edit_distance(misspelled)
    ok = corrected == true_word
    correct_count += ok
    L(f"'{misspelled}' -> '{corrected}' (true: '{true_word}') {'OK' if ok else 'WRONG'}")

accuracy = correct_count / len(misspellings)
L(f"\nAutocorrect accuracy on 20 misspelled words: {accuracy:.0%}")

# ---------- 5. Precision / recall for autocomplete ----------
hits = sum(1 for w in test_prefixes if w in bigram_counts and bigram_counts[w])
precision_ac = hits / len(test_prefixes)
L(f"\nAutocomplete 'precision' (prefixes with at least 1 valid prediction): {precision_ac:.0%}")

# ---------- 6. Algorithm comparison: bigram vs trigram ----------
trigram_hits = 0
test_bigram_prefixes = [("said", "the"), ("the", "white"), ("down", "the"), ("it", "was")]
L("\n=== Bigram vs Trigram comparison ===")
for a, b in test_bigram_prefixes:
    tri_preds = [w for w, _ in trigram_counts[(a, b)].most_common(3)]
    bi_preds = autocomplete_bigram(b)
    if tri_preds:
        trigram_hits += 1
    L(f"After '{a} {b}': trigram -> {tri_preds or '[no data]'} | bigram(on last word) -> {bi_preds}")
L(f"Trigram model gives a prediction for {trigram_hits}/{len(test_bigram_prefixes)} test contexts "
  "(trigrams are more precise but suffer more from data sparsity than bigrams).")

# ---------- 7. Visualisations ----------
top20 = pd.Series(dict(vocab.most_common(20)))
plt.figure(figsize=(8, 5))
top20.sort_values().plot(kind="barh", color="#4C72B0")
plt.title("Top 20 Most Frequent Words in Corpus")
plt.tight_layout()
plt.savefig(f"{OUT}/01_top20_words.png", dpi=130)
plt.close()

labels = ["Correct", "Incorrect"]
counts_bar = [correct_count, len(misspellings) - correct_count]
plt.figure(figsize=(5, 4))
plt.bar(labels, counts_bar, color=["#55A868", "#C44E52"])
plt.title("Autocorrect: Correct vs Incorrect (before/after correction)")
plt.tight_layout()
plt.savefig(f"{OUT}/02_autocorrect_results.png", dpi=130)
plt.close()

L("\n=== Discussion: limitations vs production systems (e.g. Google Keyboard) ===")
L("This implementation uses only frequency counts and a single text corpus, so it has no "
  "personalization, no keyboard-adjacency weighting (typo-likelihood by key distance), no "
  "neural language model for context, and no incremental learning from user corrections -- "
  "all of which production systems like Google Keyboard rely on heavily.")

with open(f"{OUT}/task5_log.txt", "w") as f:
    f.write("\n".join(log))

print("\nL2 TASK 5 DONE.")
