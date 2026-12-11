"""Passage retrieval, NLI scoring and evidence-cache loading (Methods 3.3)."""

from pathlib import Path

import numpy as np

TOP_K = 6

BGE_MODEL = "BAAI/bge-m3"
BGE_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
NLI_MODEL = "cross-encoder/nli-deberta-v3-small"
NLI_REVISION = "fa2804872c3b4bd748f38c0185cc85775361e735"


ANCHORS = (
    "little interest or pleasure in doing things", "feeling down depressed or hopeless",
    "trouble falling or staying asleep or sleeping too much",
    "feeling tired or having little energy", "poor appetite or overeating",
    "feeling bad about yourself or that you are a failure or have let your family down",
    "trouble concentrating on things such as reading or watching television",
    "moving or speaking so slowly that other people could have noticed, or being fidgety or restless",
)


HYPOTHESES = (
    "I have lost interest or pleasure in things I usually enjoy.",
    "I feel depressed, down, or hopeless.",
    "I have trouble sleeping or sleep too much.",
    "I feel unusually tired or have little energy.",
    "My appetite or amount of eating has changed in a way that bothers me.",
    "I think badly of myself or feel that I have failed.",
    "I have difficulty concentrating.",
    "I am unusually slow or have difficulty sitting still.",
)


POSITIVE = (
    "I enjoy my usual activities less than before.",
    "I have been feeling sad or hopeless.",
    "I have problems with my sleep.",
    "I feel exhausted or low in energy.",
    "I have an unusually poor appetite or eat much more than usual.",
    "I think I am a failure or have let others down.",
    "It is hard for me to stay focused.",
    "I have been unusually slowed down or restless.",
)


ABSENCE = (
    "I still enjoy and take interest in my usual activities.",
    "I have not been feeling down or hopeless.",
    "I sleep normally and have no trouble sleeping.",
    "I have my usual energy and do not feel unusually tired.",
    "My appetite and eating habits are normal for me.",
    "I feel okay about myself and do not see myself as a failure.",
    "I can concentrate without difficulty.",
    "I move at my normal pace and do not feel restless.",
)


def trim_shared(tokenizer, text, budget):
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if len(tokens) <= budget:
        return text
    limit = budget
    shortened = tokenizer.decode(tokens[:limit], skip_special_tokens=True)
    while len(tokenizer.encode(shortened, add_special_tokens=False)) > budget:
        limit -= 1
        shortened = tokenizer.decode(tokens[:limit], skip_special_tokens=True)
    return shortened


def signed_direction(probs):
    return probs[:, 1] - probs[:, 0]


NEIGHBOR_TOKENS = 16


MAX_PAIR_TOKENS = 112


def recent_hypothesis(text):
    return "In the past two weeks, " + text


def contextual_premise(tokenizer, target, previous, following, budget):
    """Fit neighbors around the intact target, in chronological order."""
    return "\n".join(part for part in contextual_parts(tokenizer, target, previous, following, budget) if part)


def contextual_parts(tokenizer, target, previous, following, budget):
    """Return the retained neighbors separately for matched context ablations."""
    target_tokens = len(tokenizer.encode(target, add_special_tokens=False))
    if target_tokens >= budget:
        return "", target, ""
    before = tokenizer.encode(previous, add_special_tokens=False)[-NEIGHBOR_TOKENS:] if previous else []
    after = tokenizer.encode(following, add_special_tokens=False)[:NEIGHBOR_TOKENS] if following else []
    while before or after:
        parts = (tokenizer.decode(before, skip_special_tokens=True), target,
                 tokenizer.decode(after, skip_special_tokens=True))
        premise = "\n".join(p for p in parts if p)
        if len(tokenizer.encode(premise, add_special_tokens=False)) <= budget:
            assert target in premise
            return parts
        if len(before) >= len(after):
            before = before[1:]
        else:
            after = after[:-1]
    return "", target, ""


def retrieval_inputs(corpus, dev, anchors, tokenizer, budget, *, locations=None):
    short, with_context, items, groups = [], [], [], []
    for i in dev:
        texts = corpus.texts[i]
        similarity = corpus.embeddings[i] @ anchors.T
        ranked = np.argsort(-similarity, axis=0, kind="stable")[:TOP_K]
        windows = {
            int(t): contextual_premise(tokenizer, texts[t], texts[t - 1] if t > 0 else "",
                                       texts[t + 1] if t + 1 < len(texts) else "", budget)
            for t in np.unique(ranked)
        }
        for j in range(len(HYPOTHESES)):
            start = len(short)
            turns = ranked[:, j]
            short.extend(texts[t] for t in turns)
            with_context.extend(windows[t] for t in turns)
            items.extend([j] * len(turns))
            if locations is not None:
                locations.extend((int(i), int(t)) for t in turns)
            groups.append(slice(start, len(short)))
    return short, with_context, items, groups


def packed_text(tokenizer, text, prev, follow, budget):
    before, target, after = contextual_parts(tokenizer, text, prev, follow, budget)
    full = "\n".join(part for part in (before, target, after) if part)
    neighbors = "\n".join(part for part in (before, after) if part)
    return trim_shared(tokenizer, full, budget), trim_shared(tokenizer, target, budget), neighbors


def encode_anchors(checkpoint):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    encoder = AutoModel.from_pretrained(checkpoint, local_files_only=True, dtype=dtype).eval().to(device)
    with torch.inference_mode():
        inputs = tokenizer(list(ANCHORS), padding=True, truncation=True, max_length=64, return_tensors="pt")
        vectors = encoder(**inputs.to(device)).last_hidden_state[:, 0].float()
        return torch.nn.functional.normalize(vectors, dim=-1).cpu().numpy()


def score_passages(corpus, bge_checkpoint, nli_checkpoint):
    """Return full, focal and neighbor NLI margins and retrieved row positions.

    Checkpoints are local directories. Corpus embeddings must already be
    aligned with the transcript rows and produced with the BGE revision above.
    """
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    anchors = encode_anchors(bge_checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(nli_checkpoint, local_files_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = AutoModelForSequenceClassification.from_pretrained(
        nli_checkpoint, local_files_only=True, dtype=dtype).eval().to(device)
    assert model.config.id2label == {0: "contradiction", 1: "entailment", 2: "neutral"}
    templates = (*HYPOTHESES, *map(recent_hypothesis, HYPOTHESES), *POSITIVE, *ABSENCE)
    budget = MAX_PAIR_TOKENS - max(len(tokenizer.encode(h, add_special_tokens=False)) for h in templates)
    budget -= tokenizer.num_special_tokens_to_add(pair=True)
    subjects = np.arange(len(corpus.pids))
    locations = []
    _, context, items, groups = retrieval_inputs(corpus, subjects, anchors, tokenizer, budget, locations=locations)
    if not all(group.stop - group.start == TOP_K for group in groups):
        raise ValueError("The published protocol requires at least six transcript rows per interview.")
    full = [(trim_shared(tokenizer, text, budget), item) for text, item in zip(context, items, strict=True)]
    focal, neighbors = [], []
    windows = {}
    for (subject, turn), item in zip(locations, items, strict=True):
        key = (subject, turn)
        if key not in windows:
            rows = corpus.texts[subject]
            windows[key] = packed_text(tokenizer, rows[turn], rows[turn - 1] if turn else "",
                                       rows[turn + 1] if turn + 1 < len(rows) else "", budget)
        _, center, adjacent = windows[key]
        focal.append((center, item))
        neighbors.append((adjacent, item))

    def probabilities(premises, hypotheses):
        ordering = sorted(range(len(premises)), key=lambda i: len(premises[i]))
        scores = np.empty((len(ordering), 3), dtype=np.float32)
        batch_size = 64 if device.type == "cuda" else 32
        with torch.inference_mode():
            for start in range(0, len(ordering), batch_size):
                indices = ordering[start:start + batch_size]
                batch = tokenizer([premises[i] for i in indices], [hypotheses[i] for i in indices],
                                  padding=True, truncation="only_first", max_length=MAX_PAIR_TOKENS,
                                  return_tensors="pt")
                logits = model(**batch.to(device)).logits.float()
                scores[indices] = logits.softmax(dim=1).cpu().numpy()
        assert np.isfinite(scores).all()
        return scores

    def margins(pairs):
        unique = list(dict.fromkeys((text, item) for text, item in pairs if text))
        if not unique:
            return np.zeros(len(pairs), dtype=np.float32)
        premises, item_indices = zip(*unique)
        hypotheses = [queries[item] for queries in (HYPOTHESES, POSITIVE) for item in item_indices]
        first, second = np.split(probabilities(list(premises) * 2, hypotheses), 2)
        lookup = dict(zip(unique, signed_direction(0.5 * (first + second))))
        return np.array([lookup.get(pair, 0.) for pair in pairs], dtype=np.float32)

    shape = (len(subjects), len(HYPOTHESES), TOP_K)
    turns = np.array([turn for _, turn in locations], dtype=int).reshape(shape)
    full_margin, focal_margin, neighbor_margin = (margins(pairs).reshape(shape) for pairs in (full, focal, neighbors))
    return full_margin, focal_margin, neighbor_margin, turns


def load_original_evidence(corpus, evidence_dir):
    """Load the three locally generated archives used for the paper's E-DAIC run."""
    evidence_dir = Path(evidence_dir)
    shape = (len(corpus.pids), len(HYPOTHESES), TOP_K)
    file = evidence_dir / "dual_polarity" / "posterior_inputs.npz"
    with np.load(file, allow_pickle=False) as stored:
        np.testing.assert_array_equal(stored["pids"], corpus.pids)
        n, budget = int(stored["real_rows"]), int(stored["budget"])
        full = signed_direction(0.5 * (stored["positive"][:n] + stored["paraphrase"][:n])).reshape(shape)
    focal, neighbors = (np.zeros_like(full) for _ in range(2))
    turns = np.empty(shape, dtype=int)
    for split, path in (
        (corpus.split != "test", "edaic_target_context_attribution/development_directions.npz"),
        (corpus.split == "test", "edaic_bounded_official_evaluation/heldout_directions.npz"),
    ):
        with np.load(evidence_dir / path, allow_pickle=False) as stored:
            np.testing.assert_array_equal(stored["ids"], corpus.pids[split])
            assert budget == int(stored["budget"])
            dims = turns[split].shape
            turns[split] = stored["turns"]
            focal[split], neighbors[split] = (stored[key].reshape(dims) for key in ("target", "neighbors"))
    return full, focal, neighbors, turns
