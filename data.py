"""
Data pipeline for privacy-preserving split LLM inference.

Supports:
    - Enron email corpus (primary PII dataset)
    - Dolly-15K (development/fallback)
    - Any HuggingFace text dataset

NER tagging:
    Uses spaCy to automatically tag PII tokens (PERSON, ORG, GPE, DATE, 
    EMAIL, PHONE). Produces a binary privacy_mask per sample aligned
    with the tokenizer's subword tokenization.
"""

import re
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from transformers import PreTrainedTokenizer


# =============================================================================
#  NER Tagger (spaCy-based, automatic PII detection)
# =============================================================================

class NERTagger:
    """
    Tags tokens as private (1) or non-private (0) using spaCy NER.

    PII entity types: PERSON, ORG, GPE, LOC, DATE, TIME, MONEY, CARDINAL
    Also detects email addresses and phone numbers via regex.
    """

    # Map PII type strings to integer IDs for efficient batching
    PII_TYPE_MAP = {
        "": 0,          # non-PII
        "PERSON": 1,
        "ORG": 2,
        "GPE": 3,
        "LOC": 3,       # merge with GPE
        "DATE": 4,
        "TIME": 4,      # merge with DATE
        "EMAIL": 5,
        "PHONE": 6,
        "MONEY": 7,
        "CARDINAL": 7,  # merge with MONEY
        "FAC": 8,
        "NORP": 8,      # merge with FAC
    }

    # Reverse map for display (only main types)
    PII_TYPE_NAMES = {
        0: "NON_PII", 1: "PERSON", 2: "ORG", 3: "GPE",
        4: "DATE", 5: "EMAIL", 6: "PHONE", 7: "NUMBER", 8: "OTHER",
    }

    def __init__(self, model_name="en_core_web_sm"):
        import spacy
        try:
            self.nlp = spacy.load(model_name, disable=["parser", "lemmatizer"])
        except OSError:
            print(f"[NER] Downloading spaCy model: {model_name}")
            from spacy.cli import download
            download(model_name)
            self.nlp = spacy.load(model_name, disable=["parser", "lemmatizer"])

        self.pii_labels = {
            "PERSON", "ORG", "GPE", "LOC", "DATE", "TIME",
            "MONEY", "CARDINAL", "FAC", "NORP",
        }

        # Regex for emails and phone numbers (spaCy misses these)
        self.email_re = re.compile(
            r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
        )
        self.phone_re = re.compile(
            r'(?:\+?\d{1,3}[-.\s]?)?\(?\d{2,4}\)?[-.\s]?\d{3,4}[-.\s]?\d{3,4}'
        )

    def get_pii_char_spans(self, text, max_chars=5000):
        """
        Returns list of (start, end, label) character spans for PII.
        Truncates to max_chars to avoid spaCy memory issues.
        """
        text = text[:max_chars]
        spans = []

        # spaCy NER
        doc = self.nlp(text)
        for ent in doc.ents:
            if ent.label_ in self.pii_labels:
                spans.append((ent.start_char, ent.end_char, ent.label_))

        # Regex for emails
        for m in self.email_re.finditer(text):
            spans.append((m.start(), m.end(), "EMAIL"))

        # Regex for phone numbers
        for m in self.phone_re.finditer(text):
            spans.append((m.start(), m.end(), "PHONE"))

        return spans

    def create_token_mask(self, text, tokenizer, max_length):
        """
        Create a binary privacy mask aligned with tokenizer output.

        Returns:
            privacy_mask: [max_length] tensor, 1 = PII token, 0 = non-PII
            pii_types: [max_length] list of PII type strings (or "")
        """
        # Get PII character spans
        pii_spans = self.get_pii_char_spans(text)

        # Tokenize with offset mapping
        encoding = tokenizer(
            text,
            max_length=max_length,
            truncation=True,
            padding="max_length",
            return_offsets_mapping=True,
            return_tensors="pt",
        )

        offsets = encoding["offset_mapping"][0]  # [max_length, 2]
        privacy_mask = torch.zeros(max_length, dtype=torch.long)
        pii_types = [""] * max_length

        for i, (tok_start, tok_end) in enumerate(offsets):
            tok_start, tok_end = tok_start.item(), tok_end.item()
            if tok_start == 0 and tok_end == 0:
                continue  # special token or padding

            for span_start, span_end, label in pii_spans:
                # Check overlap between token span and PII span
                if tok_start < span_end and tok_end > span_start:
                    privacy_mask[i] = 1
                    pii_types[i] = label
                    break

        return privacy_mask, pii_types


# =============================================================================
#  Dataset
# =============================================================================

class TextDataset(Dataset):
    """
    Text dataset with optional NER privacy masks.
    """

    def __init__(self, texts, tokenizer, max_length=256,
                 ner_tagger=None):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.ner_tagger = ner_tagger

        # Check if tokenizer supports offset mapping (fast tokenizer)
        self.use_offsets = hasattr(tokenizer, 'is_fast') and tokenizer.is_fast

        # Pre-tokenize and optionally tag NER
        self.samples = []
        print(f"[Data] Processing {len(texts)} samples...")

        for i, text in enumerate(texts):
            if not text or len(text.strip()) < 10:
                continue

            # Truncate long texts early (256 tokens ≈ ~1500 chars typically)
            text = text[:5000]

            # Tokenize once, with offset mapping if NER is needed
            tok_kwargs = dict(
                max_length=max_length,
                truncation=True,
                padding="max_length",
                return_tensors="pt",
            )
            if ner_tagger is not None and self.use_offsets:
                tok_kwargs["return_offsets_mapping"] = True

            encoding = tokenizer(text, **tok_kwargs)

            input_ids = encoding["input_ids"].squeeze(0)
            attention_mask = encoding["attention_mask"].squeeze(0)
            labels = input_ids.clone()
            labels[attention_mask == 0] = -100  # ignore padding

            sample = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
            }

            # NER tagging using offset mapping from the SAME tokenization
            if ner_tagger is not None:
                if self.use_offsets:
                    offsets = encoding["offset_mapping"].squeeze(0)
                    pii_spans = ner_tagger.get_pii_char_spans(text)
                    privacy_mask = torch.zeros(max_length, dtype=torch.long)
                    pii_type_ids = torch.zeros(max_length, dtype=torch.long)

                    for j, (tok_start, tok_end) in enumerate(offsets):
                        ts, te = tok_start.item(), tok_end.item()
                        if ts == 0 and te == 0:
                            continue
                        for ss, se, label in pii_spans:
                            if ts < se and te > ss:
                                privacy_mask[j] = 1
                                pii_type_ids[j] = NERTagger.PII_TYPE_MAP.get(
                                    label, 8  # default to OTHER
                                )
                                break

                    sample["privacy_mask"] = privacy_mask
                    sample["pii_type_ids"] = pii_type_ids
                else:
                    # Fallback for slow tokenizers: no offset info
                    privacy_mask = torch.zeros(max_length, dtype=torch.long)
                    pii_type_ids = torch.zeros(max_length, dtype=torch.long)
                    sample["privacy_mask"] = privacy_mask
                    sample["pii_type_ids"] = pii_type_ids
                    if i == 0:
                        print("[WARN] Slow tokenizer: NER mask disabled")

            self.samples.append(sample)

            if (i + 1) % 5000 == 0:
                print(f"  Processed {i + 1}/{len(texts)}")

        # Print PII stats
        if ner_tagger is not None:
            total_tokens = sum(s["attention_mask"].sum().item() for s in self.samples)
            pii_tokens = sum(s["privacy_mask"].sum().item() for s in self.samples)
            pii_pct = pii_tokens / total_tokens * 100 if total_tokens > 0 else 0
            print(f"[Data] PII stats: {pii_tokens:.0f}/{total_tokens:.0f} "
                  f"tokens are PII ({pii_pct:.1f}%)")

            # Per-type counts
            from collections import Counter
            type_counts = Counter()
            for s in self.samples:
                for tid in s["pii_type_ids"].tolist():
                    if tid > 0:
                        type_counts[tid] += 1
            for tid, count in sorted(type_counts.items()):
                name = NERTagger.PII_TYPE_NAMES.get(tid, f"UNK_{tid}")
                print(f"  {name}: {count} tokens")

        print(f"[Data] {len(self.samples)} valid samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


# =============================================================================
#  Dataset Loaders
# =============================================================================

def load_enron_texts(max_samples=None):
    """Load Enron email corpus from HuggingFace."""
    from datasets import load_dataset

    print("[Data] Loading Enron email corpus...")
    ds = load_dataset("LLM-PBE/enron-email", split="train")

    texts = []
    for item in ds:
        # Try common field names
        text = item.get("text") or item.get("email") or item.get("content")
        if text is None:
            # Use first string field
            for v in item.values():
                if isinstance(v, str) and len(v) > 20:
                    text = v
                    break
        if text:
            texts.append(text)

        if max_samples and len(texts) >= max_samples:
            break

    print(f"[Data] Loaded {len(texts)} Enron emails")
    return texts


def load_dolly_texts(max_samples=None):
    """Load Dolly-15K from HuggingFace."""
    from datasets import load_dataset

    print("[Data] Loading Dolly-15K...")
    ds = load_dataset("databricks/databricks-dolly-15k", split="train")

    texts = []
    for item in ds:
        parts = []
        if item.get("instruction"):
            parts.append(item["instruction"])
        if item.get("context"):
            parts.append(item["context"])
        if item.get("response"):
            parts.append(item["response"])
        text = "\n".join(parts)
        if text:
            texts.append(text)

        if max_samples and len(texts) >= max_samples:
            break

    print(f"[Data] Loaded {len(texts)} Dolly samples")
    return texts


def load_generic_texts(dataset_name, text_field=None, max_samples=None):
    """Load any HuggingFace text dataset."""
    from datasets import load_dataset

    print(f"[Data] Loading {dataset_name}...")
    ds = load_dataset(dataset_name, split="train")

    texts = []
    for item in ds:
        if text_field:
            text = item.get(text_field, "")
        else:
            # Auto-detect text field
            for key in ["text", "content", "email", "body", "document"]:
                if key in item and isinstance(item[key], str):
                    text = item[key]
                    break
            else:
                text = str(list(item.values())[0])

        if text and len(text.strip()) > 10:
            texts.append(text)

        if max_samples and len(texts) >= max_samples:
            break

    print(f"[Data] Loaded {len(texts)} samples")
    return texts


def create_dataloaders(dataset_name, tokenizer, max_length=256,
                       batch_size=8, max_samples=None, val_ratio=0.1,
                       text_field=None, num_workers=4, use_ner=False):
    """
    Create train and val dataloaders.

    Args:
        dataset_name: "enron", "dolly", or any HuggingFace dataset name
        use_ner: if True, compute NER privacy masks
    """
    # Load texts
    if dataset_name in ("enron", "LLM-PBE/enron-email"):
        texts = load_enron_texts(max_samples)
    elif dataset_name in ("dolly", "databricks/databricks-dolly-15k"):
        texts = load_dolly_texts(max_samples)
    else:
        texts = load_generic_texts(dataset_name, text_field, max_samples)

    # NER tagger
    ner_tagger = None
    if use_ner:
        print("[Data] Initializing NER tagger...")
        ner_tagger = NERTagger()

    # Build dataset
    dataset = TextDataset(texts, tokenizer, max_length, ner_tagger)

    # Split
    val_size = int(len(dataset) * val_ratio)
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )

    # Custom collate (all fields are tensors now)
    def collate_fn(batch):
        result = {}
        for key in batch[0]:
            result[key] = torch.stack([item[key] for item in batch])
        return result

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
        collate_fn=collate_fn,
    )

    return train_loader, val_loader