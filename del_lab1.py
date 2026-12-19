import collections
import csv
import html
import math
import os
import random
import re
import time
import urllib.request

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FAST = False            # True: 30k training articles, 2 epochs (smoke test)
SEEDS = [0]             # use [0, 1, 2] on a GPU to average the ablation over 3 seeds
EPOCHS = 2 if FAST else 4
BATCH = 128
MAX_LEN = 64            # tokens per article
MAX_WORD_LEN = 15       # characters per token for the char branch
VOCAB_SIZE = 40_000
NOISE_LEVELS = [0.0, 0.1, 0.2, 0.3]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASSES = ["World", "Sports", "Business", "Sci/Tech"]
torch.set_num_threads(max(1, os.cpu_count() or 1))
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
print("device:", DEVICE)


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)

# %% [markdown]
# ## 1. Data

# %%
URL = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/{}.csv"


def load_split(name):
    path = f"ag_news_{name}.csv"
    if not os.path.exists(path):
        urllib.request.urlretrieve(URL.format(name), path)
    labels, texts = [], []
    with open(path, encoding="utf-8") as fh:
        for row in csv.reader(fh):
            labels.append(int(row[0]) - 1)
            text = (row[1] + " . " + row[2]).replace("\\", " ")
            # AG News stores some characters as broken HTML entities, e.g. "it #39;s", "#36;5" or "quot;"
            text = re.sub(r"\s?#(\d+);", r"&#\1;", text).replace(" quot;", ' "')
            texts.append(html.unescape(text))
    return texts, np.array(labels)


train_texts, train_y = load_split("train")
test_texts, test_y = load_split("test")
rng = np.random.default_rng(0)
perm = rng.permutation(len(train_texts))
n_val = 6000
val_ids, tr_ids = perm[:n_val], perm[n_val:]
if FAST:
    tr_ids = tr_ids[:30_000]
print(f"train {len(tr_ids)}, validation {len(val_ids)}, test {len(test_texts)}")
print("class counts (train):", np.bincount(train_y[tr_ids]))
print("example:", CLASSES[train_y[0]], "|", train_texts[0][:150])

# %% [markdown]
# ### Tokenisation and vocabularies
# Lower-cased word tokens (letters/digits with internal apostrophes, plus punctuation). The word vocabulary
# keeps the 40,000 most frequent training words; index 0 is padding, 1 is `<unk>`. The character vocabulary is
# every character seen in training words.

# %%
TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[^\sa-z0-9]")


def tokenize(text):
    return TOKEN_RE.findall(text.lower())


train_tok = [tokenize(t) for t in train_texts]
test_tok = [tokenize(t) for t in test_texts]
counts = collections.Counter(w for i in tr_ids for w in train_tok[i])
itos = ["<pad>", "<unk>"] + [w for w, _ in counts.most_common(VOCAB_SIZE - 2)]
stoi = {w: i for i, w in enumerate(itos)}
chars = sorted({c for w in itos[2:] for c in w})
ctoi = {c: i + 2 for i, c in enumerate(chars)}          # 0 pad, 1 unknown char
lens = np.array([len(t) for t in train_tok])
print(f"word vocab {len(itos):,} (of {len(counts):,} distinct), char vocab {len(ctoi) + 2}")
print(f"tokens per article: median {int(np.median(lens))}, 95th pct {int(np.percentile(lens, 95))}, max {lens.max()}")


def encode(tok_lists):
    N = len(tok_lists)
    W = np.zeros((N, MAX_LEN), dtype=np.int64)
    C = np.zeros((N, MAX_LEN, MAX_WORD_LEN), dtype=np.uint8)
    for n, toks in enumerate(tok_lists):
        for t, w in enumerate(toks[:MAX_LEN]):
            W[n, t] = stoi.get(w, 1)
            for k, ch in enumerate(w[:MAX_WORD_LEN]):
                C[n, t, k] = ctoi.get(ch, 1)
    return torch.from_numpy(W), torch.from_numpy(C)


t0 = time.time()
Wtr, Ctr = encode([train_tok[i] for i in tr_ids])
Wva, Cva = encode([train_tok[i] for i in val_ids])
Ytr, Yva = torch.from_numpy(train_y[tr_ids]), torch.from_numpy(train_y[val_ids])
print(f"encoded in {time.time() - t0:.1f} s")

# %% [markdown]
# ### Synthetic spelling errors
# Each word of 4+ letters is corrupted with probability *p* by one random edit, as in typing errors: swap two
# neighbouring letters, drop a letter, insert a letter, or replace a letter with a neighbouring key on a QWERTY
# keyboard. The first letter is left alone. A fixed seed makes the noisy test sets identical for every model.

# %%
KEYBOARD = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
NEIGH = {}
for r, row in enumerate(KEYBOARD):
    for c, ch in enumerate(row):
        n = [row[c + d] for d in (-1, 1) if 0 <= c + d < len(row)]
        for rr in (r - 1, r + 1):
            if 0 <= rr < 3:
                n += [KEYBOARD[rr][cc] for cc in (c - 1, c, c + 1) if 0 <= cc < len(KEYBOARD[rr])]
        NEIGH[ch] = n


def typo(word, rng):
    i = rng.randrange(1, len(word) - 1)
    op = rng.choice(["swap", "delete", "insert", "replace"])
    if op == "swap":
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if op == "delete":
        return word[:i] + word[i + 1:]
    if op == "insert":
        return word[:i] + rng.choice(NEIGH.get(word[i], "aeiou")) + word[i:]
    return word[:i] + rng.choice(NEIGH.get(word[i], "aeiou")) + word[i + 1:]


def add_noise(tok_lists, p, seed=123):
    rng = random.Random(seed)
    return [[typo(w, rng) if len(w) >= 4 and w.isalpha() and rng.random() < p else w for w in toks]
            for toks in tok_lists]


test_sets = {}
for p in NOISE_LEVELS:
    toks = add_noise(test_tok, p) if p > 0 else test_tok
    W, C = encode(toks)
    oov = ((W == 1).sum() / (W > 0).sum()).item()
    test_sets[p] = (W, C, torch.from_numpy(test_y))
    print(f"noise {p:.0%}: out-of-vocabulary tokens {oov:.1%}  e.g. {' '.join(toks[3][:14])}")

# %% [markdown]
# ## 2. Models

# %%
class MeanEmbedding(nn.Module):
    """A: average of the word embeddings of the article (padding excluded), then a linear layer."""

    def __init__(self, vocab, dim=128, n_classes=4, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim, padding_idx=0)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(dim, n_classes)

    def forward(self, w, c=None):
        m = (w > 0).float().unsqueeze(-1)
        z = (self.emb(w) * m).sum(1) / m.sum(1).clamp(min=1)
        return self.fc(self.drop(z))


class CharWordEncoder(nn.Module):
    """Per-token character CNN: char embeddings -> conv over letters -> max over the word."""

    def __init__(self, n_chars, char_dim=24, n_filters=64, kernel=3):
        super().__init__()
        self.emb = nn.Embedding(n_chars, char_dim, padding_idx=0)
        self.conv = nn.Conv1d(char_dim, n_filters, kernel, padding=1)
        self.out_dim = n_filters

    def forward(self, c):                       # c: (B, L, Wc)
        B, L, Wc = c.shape
        x = self.emb(c.view(B * L, Wc).long()).transpose(1, 2)        # (B*L, char_dim, Wc)
        h = F.relu(self.conv(x))
        h = h.masked_fill((c.view(B * L, 1, Wc) == 0), -1e4).max(2).values
        h = h.masked_fill(h <= -1e4 + 1, 0.0)                      # padding tokens -> zero vector
        return h.view(B, L, -1)


class TextCNN(nn.Module):
    """Multi-kernel 1D CNN over tokens (Kim 2014). Token features: word embedding, char-CNN vector, or both."""

    def __init__(self, vocab, n_chars, kernel_sizes=(3, 4, 5), n_filters=100, word_dim=128,
                 use_word=True, use_char=False, n_classes=4, dropout=0.5):
        super().__init__()
        assert use_word or use_char
        self.use_word, self.use_char = use_word, use_char
        in_dim = 0
        if use_word:
            self.emb = nn.Embedding(vocab, word_dim, padding_idx=0)
            in_dim += word_dim
        if use_char:
            self.char = CharWordEncoder(n_chars)
            in_dim += self.char.out_dim
        self.emb_drop = nn.Dropout(0.25)
        self.convs = nn.ModuleList(nn.Conv1d(in_dim, n_filters, k) for k in kernel_sizes)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(n_filters * len(kernel_sizes), n_classes)

    def token_features(self, w, c):
        parts = []
        if self.use_word:
            parts.append(self.emb(w))
        if self.use_char:
            parts.append(self.char(c))
        return self.emb_drop(torch.cat(parts, -1))

    def forward(self, w, c=None, return_maps=False):
        x = self.token_features(w, c).transpose(1, 2)          # (B, D, L)
        maps = [F.relu(conv(x)) for conv in self.convs]          # one feature map per kernel size
        pooled = torch.cat([m.max(2).values for m in maps], 1)  # max over time
        out = self.fc(self.drop(pooled))
        return (out, maps) if return_maps else out


N_CHARS = len(ctoi) + 2
MODELS = {
    "A  Mean embedding": lambda: MeanEmbedding(len(itos)),
    "B  CNN, kernel 3": lambda: TextCNN(len(itos), N_CHARS, kernel_sizes=(3,), n_filters=300),
    "C  CNN, kernels 3-4-5": lambda: TextCNN(len(itos), N_CHARS),
    "D  CNN 3-4-5 + char fusion": lambda: TextCNN(len(itos), N_CHARS, use_char=True),
    "E  CNN 3-4-5, char only": lambda: TextCNN(len(itos), N_CHARS, use_word=False, use_char=True),
}
for name, make in MODELS.items():
    print(f"{name:28s} {sum(p.numel() for p in make().parameters()):>10,} parameters")

# %% [markdown]
# Model B gets 300 filters of width 3 so that its convolution layer has the same number of output features (300)
# as C (100 filters × 3 widths). The B vs C comparison then isolates the effect of mixing kernel sizes.
#
# ## 3. Training and evaluation

# %%
def iterate(W, C, Y, batch, shuffle, gen=None):
    idx = torch.randperm(len(W), generator=gen) if shuffle else torch.arange(len(W))
    for i in range(0, len(W), batch):
        j = idx[i:i + batch]
        yield W[j].to(DEVICE), C[j].to(DEVICE), Y[j].to(DEVICE)


@torch.no_grad()
def predict(model, W, C, batch=512):
    model.eval()
    out = []
    for w, c, _ in iterate(W, C, torch.zeros(len(W), dtype=torch.long), batch, False):
        out.append(model(w, c).argmax(1).cpu())
    return torch.cat(out).numpy()


def macro_f1(y, p, k=4):
    f = []
    for c in range(k):
        tp = ((p == c) & (y == c)).sum()
        prec, rec = tp / max((p == c).sum(), 1), tp / max((y == c).sum(), 1)
        f.append(2 * prec * rec / max(prec + rec, 1e-12))
    return float(np.mean(f))


def train_model(make, seed, epochs=EPOCHS, lr=1e-3, verbose=True):
    set_seed(seed)
    model = make().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    steps = epochs * math.ceil(len(Wtr) / BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr * 2, total_steps=steps, pct_start=0.2)
    gen = torch.Generator().manual_seed(seed)
    hist, best, t_start = {"loss": [], "val_acc": []}, (-1, None), time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for w, c, y in iterate(Wtr, Ctr, Ytr, BATCH, True, gen):
            loss = F.cross_entropy(model(w, c), y)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(y)
            n += len(y)
        va = (predict(model, Wva, Cva) == Yva.numpy()).mean()
        hist["loss"].append(tot / n)
        hist["val_acc"].append(va)
        if va > best[0]:
            best = (va, {k: v.detach().clone() for k, v in model.state_dict().items()})
        if verbose:
            print(f"  epoch {ep}: train loss {tot / n:.4f}, val acc {va:.4f}  ({time.time() - t_start:.0f} s)")
    model.load_state_dict(best[1])
    hist["train_time"] = time.time() - t_start
    return model, hist


results, histories, trained = [], {}, {}
for name, make in MODELS.items():
    for seed in SEEDS:
        print(f"{name}  (seed {seed})")
        model, hist = train_model(make, seed)
        row = dict(model=name, seed=seed, params=sum(p.numel() for p in model.parameters()),
                   train_time=hist["train_time"], val_acc=max(hist["val_acc"]))
        for p, (W, C, Y) in test_sets.items():
            pred = predict(model, W, C)
            row[f"acc@{p:.0%}"] = (pred == Y.numpy()).mean()
            if p == 0:
                row["macro_f1"] = macro_f1(Y.numpy(), pred)
        results.append(row)
        histories[(name, seed)] = hist
        trained[name] = model
        print(f"  -> test acc {row['acc@0%']:.4f}, macro-F1 {row['macro_f1']:.4f}, "
              f"acc with 20% typos {row['acc@20%']:.4f}")

# %% [markdown]
# ## 4. Results and ablation

# %%
import pandas as pd

df = pd.DataFrame(results)
agg = df.groupby("model", sort=False).agg(
    params=("params", "first"), train_s=("train_time", "mean"),
    clean_acc=("acc@0%", "mean"), clean_sd=("acc@0%", "std"), macro_f1=("macro_f1", "mean"),
    typo10=("acc@10%", "mean"), typo20=("acc@20%", "mean"), typo30=("acc@30%", "mean"))
agg["drop@30%"] = agg["clean_acc"] - agg["typo30"]
pd.options.display.float_format = "{:.4f}".format
print(agg.drop(columns=["clean_sd"] if len(SEEDS) == 1 else []).to_string())

# %%
names = list(agg.index)
colors = ["#9aa3b2", "#6c8ebf", "#2f6db5", "#e0a526", "#b5651d"]
fig, ax = plt.subplots(1, 2, figsize=(15, 4.4))
x = np.arange(len(names))
ax[0].bar(x, agg["clean_acc"] * 100, color=colors)
for i, v in enumerate(agg["clean_acc"] * 100):
    ax[0].text(i, v + 0.05, f"{v:.2f}", ha="center", fontsize=9)
ax[0].set_xticks(x, [n.split("  ")[0] for n in names])
ax[0].set_ylim(agg["clean_acc"].min() * 100 - 1.5, agg["clean_acc"].max() * 100 + 0.8)
ax[0].set_ylabel("test accuracy (%)")
ax[0].set_title("Clean test set")
NOISE_COL = {0.0: "clean_acc", 0.1: "typo10", 0.2: "typo20", 0.3: "typo30"}
for i, n in enumerate(names):
    ax[1].plot([p * 100 for p in NOISE_LEVELS], [agg.loc[n, NOISE_COL[p]] * 100 for p in NOISE_LEVELS],
               "o-", color=colors[i], label=n, lw=2)
ax[1].set_xlabel("words with a spelling error (%)")
ax[1].set_ylabel("test accuracy (%)")
ax[1].set_title("Robustness to spelling errors")
ax[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Ablation: contribution of each component
# Differences in test accuracy (percentage points). Positive = the component helps.

# %%
def gap(a, b, col):
    return 100 * (agg.loc[a, col] - agg.loc[b, col])


A, B, C, D, E = names
abl = pd.DataFrame([
    ("Convolution vs bag of embeddings", "C - A", gap(C, A, "clean_acc"), gap(C, A, "typo20"), gap(C, A, "typo30")),
    ("Multiple kernel sizes vs one", "C - B", gap(C, B, "clean_acc"), gap(C, B, "typo20"), gap(C, B, "typo30")),
    ("Adding the char branch (extension)", "D - C", gap(D, C, "clean_acc"), gap(D, C, "typo20"), gap(D, C, "typo30")),
    ("Keeping word embeddings in the fusion", "D - E", gap(D, E, "clean_acc"), gap(D, E, "typo20"), gap(D, E, "typo30")),
], columns=["component", "comparison", "clean (pp)", "20% typos (pp)", "30% typos (pp)"])
print(abl.to_string(index=False, float_format="{:+.2f}".format))

# %%
fig, ax = plt.subplots(1, 2, figsize=(14, 3.6))
for i, n in enumerate(names):
    h = histories[(n, SEEDS[0])]
    ax[0].plot(range(1, len(h["loss"]) + 1), h["loss"], "o-", color=colors[i], label=n)
    ax[1].plot(range(1, len(h["val_acc"]) + 1), np.array(h["val_acc"]) * 100, "o-", color=colors[i], label=n)
ax[0].set_title("training loss")
ax[1].set_title("validation accuracy (%)")
for a in ax:
    a.set_xlabel("epoch")
ax[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Confusion matrices: main CNN vs the extension, clean test set

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
for ax, n in zip(axes, (C, D)):
    W, Cc, Y = test_sets[0.0]
    p = predict(trained[n], W, Cc)
    cm = np.zeros((4, 4), dtype=int)
    np.add.at(cm, (Y.numpy(), p), 1)
    ax.imshow(cm, cmap="Blues")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(4), CLASSES)
    ax.set_yticks(range(4), CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(n)
    ax.grid(False)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Where the extension helps: misspelled articles
# Test articles at 30% noise that the word-only CNN (C) gets wrong and the fused model (D) gets right.
# Words that became `<unk>` are in brackets.

# %%
W30, C30, Y30 = test_sets[0.3]
pc, pd_ = predict(trained[C], W30, C30), predict(trained[D], W30, C30)
noisy_tok = add_noise(test_tok, 0.3)
fixed = np.where((pc != Y30.numpy()) & (pd_ == Y30.numpy()))[0]
broken = np.where((pc == Y30.numpy()) & (pd_ != Y30.numpy()))[0]
print(f"C wrong, D right: {len(fixed)} articles;  C right, D wrong: {len(broken)} articles\n")
for i in fixed[:5]:
    shown = " ".join(f"[{w}]" if stoi.get(w, 1) == 1 else w for w in noisy_tok[i][:30])
    print(f"true {CLASSES[test_y[i]]:9s} | C: {CLASSES[pc[i]]:9s} | D: {CLASSES[pd_[i]]:9s}\n   {shown} ...\n")

# %% [markdown]
# ### What the convolution filters respond to
# For the main CNN (C), the n-grams that most strongly activate a few filters of each width across the test set.

# %%
@torch.no_grad()
def top_ngrams(model, n_docs=3000, filters_per_k=2, top=4):
    model.eval()
    W, Cc, _ = test_sets[0.0]
    _, maps = model(W[:n_docs].to(DEVICE), Cc[:n_docs].to(DEVICE), return_maps=True)
    report = []
    for conv, m in zip(model.convs, maps):
        k = conv.kernel_size[0]
        strongest = m.max(2).values.mean(0).argsort(descending=True)[:filters_per_k]
        for f in strongest.tolist():
            vals = m[:, f, :]
            flat = vals.flatten().argsort(descending=True)
            seen, grams = set(), []
            for idx in flat.tolist():
                d, t = divmod(idx, vals.shape[1])
                g = " ".join(itos[i] for i in W[d, t:t + k].tolist() if i > 0)
                if g and g not in seen:
                    seen.add(g)
                    grams.append(g)
                if len(grams) == top:
                    break
            report.append((k, f, grams))
    return report


for k, f, grams in top_ngrams(trained[C]):
    print(f"width {k}, filter {f:3d}:  " + "  |  ".join(grams))

# %% [markdown]
# ## 5. Conclusions
#
# Read the numbers above together with these points (the exact values depend on the run and the seed):
#
# 1. **CNN vs baseline (C vs A).** The multi-kernel CNN is more accurate than averaging embeddings because it sees
#    word order inside local windows (phrases such as "oil prices" or "world cup") instead of a bag of words.
# 2. **Multi-kernel (C vs B).** At an equal number of pooled features, mixing widths 3, 4 and 5 gives a small
#    change in clean accuracy. On AG News most of the signal is in short phrases, so this gap is small and should be
#    judged over several seeds (`SEEDS = [0, 1, 2]`).
# 3. **Extension (D vs C).** Character features change clean accuracy only slightly, but the word-only model
#    degrades fast once words are misspelled (each misspelling becomes `<unk>`), while the fused model keeps most of
#    its accuracy. The extension's contribution is the gap in the 20% and 30% typo columns of the ablation table.
# 4. **Both halves matter (D vs E).** Characters alone are weaker on clean text; word embeddings bring the meaning of
#    known words, characters bring robustness for unknown or misspelled ones.
