"""
why_inference.py  --  core library of the Code-Mixed "Why?" Generator
=====================================================================
Everything needed to (a) preprocess Hinglish text, (b) define our own PyTorch
networks, (c) load a saved model and (d) produce a prediction + evidence-based
"Why?" explanation.

The notebook writes this file once and imports it, so training and inference
use EXACTLY the same normalisation / tokenisation / model code. The file is also
copied into the saved model folder, so after a Colab restart the model can be
used without re-running any training cell.

Pretrained weights: NONE. All layers (word embeddings, char-CNN, CNN, BiLSTM,
attention, classifier) are randomly initialised and trained from scratch.
"""
import json
import os
import random
import re
import shutil
import unicodedata
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LABEL_NAMES = {0: "NON-AGGRESSIVE", 1: "ABUSIVE / AGGRESSIVE"}
PAD, UNK = "<pad>", "<unk>"
NORMALIZER_VERSION = "1.0"


# --------------------------------------------------------------------------- #
# Utilities
# --------------------------------------------------------------------------- #
def set_seed(seed):
    """Make runs reproducible (python, numpy, torch CPU + GPU)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    """GPU if available, otherwise CPU (everything in this project runs on CPU too, just slower)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sigmoid_np(z):
    z = np.asarray(z, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


# --------------------------------------------------------------------------- #
# Hinglish text normalisation
# --------------------------------------------------------------------------- #
# Heuristic Devanagari -> Roman transliteration so that Hindi written in Devanagari
# and Hindi written in Roman letters share vocabulary. It is a simple rule-based
# scheme (inherent 'a', matras, virama, schwa deletion at word end) -- not perfect.
_DEV_CONS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n", "च": "ch", "छ": "chh", "ज": "j",
    "झ": "jh", "ञ": "n", "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n", "त": "t",
    "थ": "th", "द": "d", "ध": "dh", "न": "n", "प": "p", "फ": "f", "ब": "b", "भ": "bh",
    "म": "m", "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh", "ष": "sh", "स": "s", "ह": "h",
}
_DEV_NUKTA = {"क": "q", "ख": "kh", "ग": "g", "ज": "z", "ड": "r", "ढ": "rh", "फ": "f", "य": "y"}
_DEV_VOWELS = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u", "ऋ": "ri", "ए": "e",
    "ऐ": "ai", "ओ": "o", "औ": "au", "ऑ": "o", "ऍ": "e",
}
_DEV_MATRA = {
    "ा": "aa", "ि": "i", "ी": "i", "ु": "u", "ू": "u", "ृ": "ri", "े": "e",
    "ै": "ai", "ो": "o", "ौ": "au", "ॉ": "o", "ॅ": "e",
}
_DEV_OTHER = {"ं": "n", "ँ": "n", "ः": "h", "।": ".", "ऽ": ""}
for _i, _d in enumerate("०१२३४५६७८९"):
    _DEV_OTHER[_d] = str(_i)


def devanagari_to_roman(text):
    """Replace every Devanagari word in `text` by a Roman-letter approximation."""
    def conv(m):
        w = m.group(0)
        out, i, n = [], 0, len(w)
        ends_inherent = False
        while i < n:
            ch = w[i]
            ends_inherent = False
            if ch in _DEV_CONS:
                base = _DEV_CONS[ch]
                j = i + 1
                if j < n and w[j] == "़":          # nukta
                    base = _DEV_NUKTA.get(ch, base)
                    j += 1
                nxt = w[j] if j < n else ""
                if nxt in _DEV_MATRA:
                    out.append(base + _DEV_MATRA[nxt])
                    i = j + 1
                elif nxt == "्":                   # virama: no inherent vowel
                    out.append(base)
                    i = j + 1
                else:
                    out.append(base + "a")
                    ends_inherent = True
                    i = j
            elif ch in _DEV_VOWELS:
                out.append(_DEV_VOWELS[ch]); i += 1
            elif ch in _DEV_OTHER:
                out.append(_DEV_OTHER[ch]); i += 1
            else:
                i += 1
        s = "".join(out)
        if ends_inherent and s.endswith("a"):          # schwa deletion at word end
            s = s[:-1]
        return " " + s + " "
    return re.sub(r"[ऀ-ॿ]+", conv, text)


# Canonical spellings for very common Hinglish variants (spelling is not standardised online).
_VARIANT_GROUPS = {
    "nahi": ["nahin", "nhi", "nai", "nhin", "naheen", "nahee", "nahii"],
    "hai": ["hain", "hei"],
    "kya": ["kyaa", "kia"],
    "kyun": ["kyu", "kyon", "kyo", "kyuun"],
    "kyunki": ["kyonki", "kyuki", "kyunke"],
    "bahut": ["bohot", "bahot", "bhut", "bohut", "bhot", "bahuut", "bahat"],
    "acha": ["accha", "achha", "acchha", "achcha", "achchha", "acha"],
    "aap": ["ap"],
    "tum": ["tm", "tumm"],
    "tumhe": ["tumhein", "tumhen", "tumhey"],
    "mujhe": ["mjhe", "mujhey", "mjhko"],
    "hum": ["hm", "ham"],
    "log": ["logo", "logon", "loge", "logg"],
    "ye": ["yeh", "yah", "yh"],
    "wo": ["woh", "vo", "voh", "vah", "wah"],
    "kuch": ["kuchh", "kch", "kuchch"],
    "sab": ["sabhi", "sb", "sabi"],
    "yaar": ["yar", "yaaar", "yr", "yaarr"],
    "kaise": ["kese", "kaisey", "kaisay"],
    "kaisa": ["kesa", "kaisaa"],
    "isliye": ["islie", "isiliye", "isliyee"],
    "lekin": ["lekn", "lkin", "lakin"],
    "sirf": ["srf", "sirph"],
    "ganda": ["gandi", "gande", "gandey", "gandaa"],
    "bewakoof": ["bewkoof", "bevkoof", "bewakuf", "bevakoof", "bewkuf"],
    "chutiya": ["chutiye", "chutia", "chutiyaa", "chutiyo"],
    "saala": ["sala", "saale", "saalaa"],
    "kamina": ["kamine", "kameena", "kameene", "kamini"],
    "kutta": ["kutte", "kuttaa", "kutiya"],
    "nikamma": ["nikammi", "nikamme", "nikama"],
    "ghatiya": ["ghatia", "ghatiyaa"],
    "pagal": ["pagl", "paagal", "pagall"],
    "gadha": ["gadhe", "gadhaa"],
    "harami": ["haramy", "haraami", "haramkhor"],
    "nikal": ["nikalo", "nikaal", "nikalna", "nikaalo", "nikaal"],
    "maaro": ["maro", "maar", "maarna", "marna"],
}
HINGLISH_VARIANTS = {v: canon for canon, vs in _VARIANT_GROUPS.items() for v in vs}

_URL = re.compile(r"(https?://\S+|www\.\S+)", re.I)
_MENTION = re.compile(r"@\w+")
_HASHTAG = re.compile(r"#(\w+)")
_LETTER_REPEAT = re.compile(r"([a-z])\1{2,}")
_PUNCT_REPEAT = re.compile(r"([!?])\1{2,}")
_TOKEN = re.compile(r"[a-z0-9]+|[!?]|[^\x00-\x7f\s]")


def normalize_text(text):
    """Unicode-normalise, mask URLs/@mentions, transliterate Devanagari, lowercase, squeeze repeats."""
    t = unicodedata.normalize("NFKC", "" if text is None else str(text))
    t = _URL.sub(" url ", t)
    t = _MENTION.sub(" user ", t)
    t = _HASHTAG.sub(r" \1 ", t)
    t = devanagari_to_roman(t)
    t = t.lower()
    t = _LETTER_REPEAT.sub(r"\1\1", t)      # "bahuuuut" -> "bahuut"
    t = _PUNCT_REPEAT.sub(r"\1\1", t)       # "!!!!!" -> "!!"
    return re.sub(r"\s+", " ", t).strip()


def tokenize(text):
    """normalize -> split into words / !? / emoji -> map spelling variants to a canonical form."""
    toks = _TOKEN.findall(normalize_text(text))
    return [HINGLISH_VARIANTS.get(t, t) for t in toks]


# --------------------------------------------------------------------------- #
# Vocabulary + encoding (padding / truncation)
# --------------------------------------------------------------------------- #
class Vocab:
    """Index 0 = <pad>, 1 = <unk>. Built from TRAINING data only."""

    def __init__(self, itos):
        self.itos = list(itos)
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, token):
        return self.stoi.get(token, 1)

    @classmethod
    def build_words(cls, token_lists, min_freq=1, max_size=None):
        cnt = Counter(t for toks in token_lists for t in toks)
        items = [t for t, c in cnt.most_common() if c >= min_freq]
        if max_size:
            items = items[:max_size]
        return cls([PAD, UNK] + items)

    @classmethod
    def build_chars(cls, token_lists, min_freq=1):
        cnt = Counter(ch for toks in token_lists for t in toks for ch in t)
        return cls([PAD, UNK] + [c for c, n in cnt.most_common() if n >= min_freq])


def encode_tokens(token_lists, word_vocab, char_vocab, max_len, max_chars):
    """token lists -> dict of tensors: words [N,L], chars [N,L,C] (int16), lengths [N]."""
    n = len(token_lists)
    words = np.zeros((n, max_len), dtype=np.int64)
    chars = np.zeros((n, max_len, max_chars), dtype=np.int16)
    lengths = np.ones(n, dtype=np.int64)               # at least 1 (empty comment -> one <pad>)
    for i, toks in enumerate(token_lists):
        toks = toks[:max_len]
        lengths[i] = max(len(toks), 1)
        for j, t in enumerate(toks):
            words[i, j] = word_vocab.encode(t)
            for k, ch in enumerate(t[:max_chars]):
                chars[i, j, k] = char_vocab.encode(ch)
    return {"words": torch.from_numpy(words), "chars": torch.from_numpy(chars),
            "lengths": torch.from_numpy(lengths)}


def batch_to_device(enc, idx, device):
    """Select rows `idx`, trim padding to the longest sequence in the batch, move to device."""
    idx = torch.as_tensor(idx, dtype=torch.long)
    lengths = enc["lengths"][idx]
    lmax = int(lengths.max())
    words = enc["words"][idx][:, :lmax].to(device)
    chars = enc["chars"][idx][:, :lmax].long().to(device)
    return words, chars, lengths.to(device)


# --------------------------------------------------------------------------- #
# OUR OWN neural networks (all trained from scratch)
# --------------------------------------------------------------------------- #
class CharCNN(nn.Module):
    """Encodes every word from its characters (robust to Hinglish spelling variation)."""

    def __init__(self, n_chars, char_dim=24, n_filters=64, kernel=3):
        super().__init__()
        self.emb = nn.Embedding(n_chars, char_dim, padding_idx=0)
        self.conv = nn.Conv1d(char_dim, n_filters, kernel, padding=kernel // 2)

    def forward(self, chars):                          # chars [B, L, C]
        b, l, c = chars.shape
        x = self.emb(chars.reshape(b * l, c))           # [B*L, C, E]
        x = F.relu(self.conv(x.transpose(1, 2)))        # [B*L, F, C]
        return x.max(dim=2).values.reshape(b, l, -1)    # [B, L, F]


class HinglishNet(nn.Module):
    """
    arch = "bilstm"          : embeddings -> BiLSTM -> last hidden states -> MLP
    arch = "bilstm_attn"     : embeddings -> BiLSTM -> additive attention pooling -> MLP
    arch = "cnn_bilstm_attn" : embeddings -> 1-D CNN (local n-grams) -> BiLSTM -> attention -> MLP
    Word embedding (+ optional char-CNN word vector) is the input of every variant.
    Output: ONE logit; probability(ABUSIVE / AGGRESSIVE) = sigmoid(logit); loss = BCEWithLogits.
    """
    ARCHS = ("bilstm", "bilstm_attn", "cnn_bilstm_attn")

    def __init__(self, vocab_size, n_chars, arch="bilstm_attn", embed_dim=200, hidden=128,
                 layers=1, dropout=0.4, use_char=True, char_dim=24, char_filters=64,
                 conv_filters=128, conv_kernel=3, attn_dim=64):
        super().__init__()
        if arch not in self.ARCHS:
            raise ValueError(f"arch must be one of {self.ARCHS}")
        self.arch = arch
        self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.char = CharCNN(n_chars, char_dim, char_filters) if use_char else None
        in_dim = embed_dim + (char_filters if use_char else 0)
        self.emb_drop = nn.Dropout(dropout)
        self.conv = None
        rnn_in = in_dim
        if arch.startswith("cnn"):
            self.conv = nn.Conv1d(in_dim, conv_filters, conv_kernel, padding=conv_kernel // 2)
            rnn_in = conv_filters
        self.lstm = nn.LSTM(rnn_in, hidden, num_layers=layers, batch_first=True,
                            bidirectional=True, dropout=dropout if layers > 1 else 0.0)
        self.use_attn = arch.endswith("attn")
        if self.use_attn:
            self.attn_proj = nn.Linear(2 * hidden, attn_dim)
            self.attn_vec = nn.Linear(attn_dim, 1, bias=False)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, hidden), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, words, chars, lengths, return_attention=False):
        b, l = words.shape
        x = self.emb(words)                                           # [B, L, E]
        if self.char is not None:
            x = torch.cat([x, self.char(chars)], dim=-1)              # [B, L, E+F]
        x = self.emb_drop(x)
        if self.conv is not None:
            x = F.relu(self.conv(x.transpose(1, 2))).transpose(1, 2)  # [B, L, conv_filters]
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True,
                                                   enforce_sorted=False)
        out, (h_n, _) = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=l)  # [B, L, 2H]
        alpha = None
        if self.use_attn:
            mask = torch.arange(l, device=words.device)[None, :] < lengths[:, None]       # [B, L]
            scores = self.attn_vec(torch.tanh(self.attn_proj(out))).squeeze(-1)           # [B, L]
            scores = scores.masked_fill(~mask, -1e9)
            alpha = torch.softmax(scores, dim=1)
            rep = (alpha.unsqueeze(-1) * out).sum(dim=1)                                  # [B, 2H]
        else:
            rep = torch.cat([h_n[-2], h_n[-1]], dim=1)   # last-layer forward + backward final states
        logits = self.head(rep).squeeze(-1)                                               # [B]
        return (logits, alpha) if return_attention else logits


@torch.no_grad()
def predict_logits(model, enc, device, batch_size=256, return_attention=False):
    """Raw logits for an encoded dataset (optionally the attention weights per sample)."""
    model.eval()
    n = len(enc["lengths"])
    out, atts = [], []
    for s in range(0, n, batch_size):
        idx = torch.arange(s, min(s + batch_size, n))
        w, c, l = batch_to_device(enc, idx, device)
        if return_attention:
            lg, al = model(w, c, l, return_attention=True)
            if al is not None:
                for row, ln in zip(al.cpu().numpy(), l.cpu().tolist()):
                    atts.append(row[:ln])
        else:
            lg = model(w, c, l)
        out.append(lg.float().cpu().numpy())
    logits = np.concatenate(out) if out else np.zeros(0)
    return (logits, atts) if return_attention else logits


# --------------------------------------------------------------------------- #
# Small, EDITABLE keyword lists used ONLY for the descriptive part of the explanation.
# They never change the model's prediction. They are incomplete by design.
# --------------------------------------------------------------------------- #
PERSONAL_INSULT_TERMS = {
    "bewakoof", "idiot", "stupid", "fool", "chutiya", "kamina", "saala", "nikamma",
    "ghatiya", "kutta", "pagal", "gadha", "harami", "loser", "dumb", "moron", "useless",
    "badtameez", "nalayak", "jahil", " मूर्ख", "ullu", "dhakkan", "bakwas", "loser",
}
APPEARANCE_INSULT_TERMS = {
    "ugly", "ganda", "mota", "moti", "patla", "kala", "kali", "badsoorat",
    "bhadda", "sundar-nahi", "bekaar-dikhte",
}
# Backward-compatible alias used by existing explanation/UI code.
INSULT_TERMS = PERSONAL_INSULT_TERMS | APPEARANCE_INSULT_TERMS
IDENTITY_TERMS = {
    # religion
    "hindu", "muslim", "musalman", "islam", "christian", "isai", "sikh", "jain", "buddhist",
    "jew", "yahudi", "brahmin", "dalit", "jat", "yadav",
    # nationality / region / ethnicity
    "pakistani", "pakistan", "bangladeshi", "chinese", "african", "bihari", "madrasi", "punjabi",
    "bengali", "nepali", "afghan", "kashmiri", "rohingya", "immigrant", "refugee", "indian",
    # gender / sexuality
    "woman", "women", "aurat", "aurten", "ladki", "ladkiyan", "mahila", "gay", "lesbian", "trans", "hijra",
}
_GROUP_DETERMINERS = {"ye", "wo", "in", "un", "sab", "all", "these", "those"}
_GROUP_NOUNS = {"log", "people", "community", "jaati", "qaum", "quom", "samaj"}
EXCLUSION_CUES = {
    "nikal", "bhagao", "bhaga", "maaro", "kaat", "kaato", "khatam", "mitao", "jalao", "barbad",
    "kill", "hang", "expel", "deport", "marwa",
}


def extract_cues(tokens):
    """Keyword/pattern cues found in the token list (for the descriptive explanation only)."""
    unique = list(dict.fromkeys(tokens))
    personal = [t for t in unique if t in PERSONAL_INSULT_TERMS]
    appearance = [t for t in unique if t in APPEARANCE_INSULT_TERMS]
    insults = list(dict.fromkeys(personal + appearance))
    identities = [t for t in unique if t in IDENTITY_TERMS or (t.endswith("s") and t[:-1] in IDENTITY_TERMS)]
    exclusion = [t for t in unique if t in EXCLUSION_CUES]
    group_ref = any(a in _GROUP_DETERMINERS and b in _GROUP_NOUNS for a, b in zip(tokens, tokens[1:]))
    return {"insults": insults, "personal_abuse": personal, "appearance_abuse": appearance,
            "identities": identities, "exclusion": exclusion, "group_ref": group_ref}


def _quote(words):
    return ", ".join(f"“{w}”" for w in words)


def compose_explanation(pred, conf, evidence_words, cues, low_conf):
    """Explain evidence under the project's broad targeted-abuse policy."""
    name = LABEL_NAMES[pred]
    ins, ide, exc, grp = cues["insults"], cues["identities"], cues["exclusion"], cues["group_ref"]
    personal, appearance = cues.get("personal_abuse", []), cues.get("appearance_abuse", [])
    s = f"The model predicts {name} with {conf:.0%} confidence."
    if evidence_words:
        s += f" The strongest word-level evidence was {_quote(evidence_words)}."
    else:
        s += " No single word dominated the decision; it rests on the overall wording."
    parts = [s]
    categories = []
    if personal: categories.append(f"personal insult wording ({_quote(personal)})")
    if appearance: categories.append(f"appearance-related insult wording ({_quote(appearance)})")
    if ide: categories.append(f"identity/community references ({_quote(ide)})")
    if exc: categories.append(f"aggressive or exclusion wording ({_quote(exc)})")
    if categories:
        parts.append("Detected language cues: " + "; ".join(categories) + ".")
    if pred == 1:
        parts.append("Under the intended project policy, the positive class represents aggression/abuse in the source corpus; it is not a claim that every item is identity-based hate. The detected cues are evidence, not proof of target or intent.")
    elif ins or ide or exc or grp:
        parts.append("The classifier returned NON-HATE despite one or more abuse-related cues. This may be a false negative or a context-dependent use; review the full comment. A keyword cue alone does not establish that the wording is a targeted insult.")
    else:
        parts.append("No configured abuse or identity cues were recognised. NON-HATE does not necessarily mean polite or positive.")
    if low_conf:
        parts.append("Confidence is low (under 65%), so treat this result as uncertain.")
    return " ".join(parts)

DISCLAIMER = ("This explanation combines the trained model's word-removal scores with editable cue lists. "
              "Cue detection does not itself prove a target or intent and does not override the classifier. "
              "Most importantly, predictions follow the labels used for training: NPRISM-only training does "
              "not establish reliable personal-abuse classification under the broader project policy.")
MIN_EVIDENCE_DROP = 0.02


# --------------------------------------------------------------------------- #
# Saved-model wrapper: load / predict / explain / save
# --------------------------------------------------------------------------- #
class WhyPredictor:
    def __init__(self, model, word_vocab, char_vocab, cfg, device=None):
        self.device = device or get_device()
        self.model = model.to(self.device).eval()
        self.word_vocab, self.char_vocab, self.cfg = word_vocab, char_vocab, cfg
        self.max_len = int(cfg["max_len"])
        self.max_chars = int(cfg["max_chars"])
        self.temperature = float(cfg.get("temperature", 1.0))
        self.threshold = float(cfg.get("threshold", 0.5))
        self.arch = cfg["arch"]

    # ---- persistence ------------------------------------------------------- #
    @staticmethod
    def save(model_dir, model, word_vocab, char_vocab, arch, model_params, max_len, max_chars,
             temperature, label_mapping, training_config, evaluation_results, threshold=0.5):
        os.makedirs(model_dir, exist_ok=True)
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()},
                   os.path.join(model_dir, "model.pt"))
        cfg = {"arch": arch, "model_params": model_params, "max_len": max_len, "max_chars": max_chars,
               "temperature": temperature, "threshold": float(threshold), "n_words": len(word_vocab),
               "n_chars": len(char_vocab)}
        files = {
            "config.json": cfg,
            "vocab.json": {"words": word_vocab.itos, "chars": char_vocab.itos},
            "tokenizer_config.json": {"normalizer_version": NORMALIZER_VERSION, "lowercase": True,
                                      "unicode": "NFKC", "devanagari_transliteration": True,
                                      "spelling_variants": len(HINGLISH_VARIANTS),
                                      "token_regex": _TOKEN.pattern, "max_len": max_len,
                                      "max_chars": max_chars},
            "label_mapping.json": label_mapping,
            "training_config.json": training_config,
            "evaluation_results.json": evaluation_results,
        }
        for name, obj in files.items():
            with open(os.path.join(model_dir, name), "w", encoding="utf-8") as f:
                json.dump(obj, f, indent=2, ensure_ascii=False, default=_json_default)
        shutil.copy(os.path.abspath(__file__), os.path.join(model_dir, "why_inference.py"))
        return model_dir

    @classmethod
    def load(cls, model_dir, device=None):
        device = device or get_device()
        with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        with open(os.path.join(model_dir, "vocab.json"), encoding="utf-8") as f:
            v = json.load(f)
        word_vocab, char_vocab = Vocab(v["words"]), Vocab(v["chars"])
        model = HinglishNet(len(word_vocab), len(char_vocab), arch=cfg["arch"], **cfg["model_params"])
        state = torch.load(os.path.join(model_dir, "model.pt"), map_location="cpu")
        model.load_state_dict(state)
        return cls(model, word_vocab, char_vocab, cfg, device)

    # ---- prediction -------------------------------------------------------- #
    def _logits_from_tokens(self, token_lists, return_attention=False):
        enc = encode_tokens(token_lists, self.word_vocab, self.char_vocab, self.max_len, self.max_chars)
        return predict_logits(self.model, enc, self.device, batch_size=128, return_attention=return_attention)

    def proba_from_tokens(self, token_lists):
        """Calibrated P(ABUSIVE / AGGRESSIVE) for already-tokenised comments."""
        return sigmoid_np(self._logits_from_tokens(token_lists) / self.temperature)

    def predict_proba(self, texts):
        """Calibrated P(ABUSIVE / AGGRESSIVE) for a list of raw comments."""
        return self.proba_from_tokens([tokenize(t)[:self.max_len] for t in texts])

    def predict(self, texts):
        return (self.predict_proba(texts) >= self.threshold).astype(int)

    # ---- explanation ------------------------------------------------------- #
    def analyze(self, text, top_k=4):
        """Label + calibrated confidence + evidence words + natural-language explanation."""
        text = "" if text is None else str(text)
        all_tokens = tokenize(text)
        tokens = all_tokens[:self.max_len]
        if not tokens:
            raise ValueError("The comment has no analysable words after cleaning.")
        # variant 0 = full comment, variant i = comment WITHOUT token i (occlusion / leave-one-out)
        variants = [tokens] + [tokens[:i] + tokens[i + 1:] for i in range(len(tokens))]
        logits, atts = self._logits_from_tokens(variants, return_attention=True)
        p = sigmoid_np(logits / self.temperature)
        p_hate = float(p[0])
        pred = int(p_hate >= self.threshold)
        conf = p_hate if pred == 1 else 1.0 - p_hate
        p_pred_full = p_hate if pred == 1 else 1.0 - p_hate
        p_pred_var = p[1:] if pred == 1 else 1.0 - p[1:]
        drops = p_pred_full - p_pred_var            # >0: token SUPPORTS the predicted class
        attn = atts[0] if atts else None
        rows = [{"token": t, "importance": float(drops[i]),
                 "attention": (float(attn[i]) if attn is not None else None)} for i, t in enumerate(tokens)]
        order = [i for i in np.argsort(-drops) if drops[i] >= MIN_EVIDENCE_DROP and tokens[i] not in ("!", "?")][:top_k]
        evidence = [rows[i] for i in order]
        cues = extract_cues(tokens)
        low_conf = conf < 0.65
        explanation = compose_explanation(pred, conf, [e["token"] for e in evidence], cues, low_conf)
        return {
            "text": text, "label": pred, "label_name": LABEL_NAMES[pred], "confidence": float(conf),
            "p_hate": p_hate, "p_hate_uncalibrated": float(sigmoid_np(logits[0])),
            "tokens": rows, "evidence": evidence, "evidence_idx": [int(i) for i in order],
            "insult_terms": cues["insults"], "personal_abuse_terms": cues.get("personal_abuse", []),
            "appearance_abuse_terms": cues.get("appearance_abuse", []), "identity_terms": cues["identities"],
            "exclusion_cues": cues["exclusion"], "group_reference": bool(cues["group_ref"]),
            "low_confidence": bool(low_conf), "explanation": explanation, "disclaimer": DISCLAIMER,
            "truncated": len(all_tokens) > self.max_len, "attention_available": attn is not None,
        }
