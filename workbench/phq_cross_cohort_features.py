"""Build matched local English and Chinese transcript evidence for shared PHQ items."""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from edaic_context_abstention import summarize
from edaic_dual_polarity import POSITIVE, trim_shared
from edaic_evidence_context import contextual_premise
from edaic_item_evidence_prototype import ANCHORS, BGE, HYPOTHESES, ROOT, TOP_K, Corpus, load


OUT = ROOT / "workbench" / "shared_phq_cross_cohort"
CN_ROOT = Path(r"F:\dataset\CMDC")
MODEL_ID = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
REVISION = "8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c"
MODEL = ROOT / "hf_cache" / "hub" / "models--MoritzLaurer--mDeBERTa-v3-base-mnli-xnli" / "snapshots" / REVISION
CN_ANCHORS = (
    "做事缺乏兴趣或乐趣", "心情低落、抑郁或绝望", "入睡困难、睡眠不稳或睡得过多", "感到疲倦或没有活力",
    "食欲不振或吃得过多", "自责、觉得自己是失败者或让家人失望", "难以集中注意力", "动作或说话过慢，或者容易坐立不安",
)
CN_HYPOTHESES = (
    "我对平常喜欢的事情失去了兴趣，做起来也没有乐趣。", "我感到心情低落、抑郁或绝望。",
    "我睡不着、睡不安稳，或者睡得太多。", "我感到异常疲惫或没有精神。",
    "我的食欲或吃东西的量出现了让我困扰的变化。", "我觉得自己很差或是个失败者。",
    "我难以集中注意力。", "我的动作异常缓慢，或者我很难安静地坐着。",
)
CN_PARAPHRASES = (
    "我不如以前那样喜欢平常的活动了。", "我一直感到难过或看不到希望。", "我的睡眠出了问题。",
    "我觉得精疲力尽，或者一点劲也没有。", "我的胃口特别差，或者吃得比平时多很多。",
    "我觉得自己失败了，或者让别人失望了。", "我很难保持专注。", "我变得异常迟缓或坐立不安。",
)
SPLIT_CN = re.compile(r"[。！？!?；;]+")
PHQ_COLUMNS = tuple(f"PHQ-{i}" for i in range(1, 10))


def cmdc_metadata():
    expected = load("cmdc_m3")
    meta = pd.read_excel(CN_ROOT / "part8" / "SubjectInfo.xlsx")
    meta["ID"] = meta.ID.astype(str).str.strip()
    duplicated = set(meta.loc[meta.ID.duplicated(keep=False), "ID"])
    meta = meta.drop_duplicates("ID", keep="first").set_index("ID").loc[expected["ids"]]
    nine = meta.loc[:, PHQ_COLUMNS].to_numpy(float)
    assert np.isin(nine, (0, 1, 2, 3)).all()
    np.testing.assert_array_equal(nine.sum(axis=1), meta.PHQtotal.to_numpy())
    np.testing.assert_array_equal(nine.sum(axis=1), expected["phq"])
    np.testing.assert_array_equal(meta.MDD.to_numpy(), expected["mdd"])
    return meta.index.to_numpy(str), nine, meta.MDD.to_numpy(int), np.array([p in duplicated for p in meta.index])


def cmdc_segments(ids):
    sessions, boundaries = [], []
    roots = sorted(d for d in CN_ROOT.iterdir() if d.is_dir() and re.fullmatch(r"part\d+", d.name))
    for pid in ids:
        folder = next(root / pid for root in roots if (root / pid).is_dir())
        parts, question = [], []
        for index, file in enumerate(sorted(folder.glob("Q*.txt"))):
            answer = file.read_text(encoding="utf-8-sig").strip()
            clauses = [part.strip() for part in SPLIT_CN.split(answer) if len(part.strip()) > 2]
            parts.extend(clauses)
            question.extend([index] * len(clauses))
        assert len(parts) > 0
        sessions.append(parts)
        boundaries.append(question)
    return sessions, boundaries


def encode_bge(text, tokenizer, model, device):
    rows = []
    with torch.inference_mode():
        for offset in range(0, len(text), 24):
            batch = tokenizer(text[offset:offset + 24], padding=True, truncation=True, max_length=64, return_tensors="pt")
            cls = model(**batch.to(device)).last_hidden_state[:, 0].float()
            rows.append(torch.nn.functional.normalize(cls, dim=-1).cpu().numpy())
    return np.concatenate(rows)


def requested_pairs(texts, chunks, embeddings, anchors, tokenizer, budget, *, locations=None):
    premises, item_ids = [], []
    for turns, groups, vectors in zip(texts, chunks, embeddings):
        assert len(turns) == len(groups) == len(vectors)
        sims = vectors @ anchors.T
        ranks = np.argsort(-sims, axis=0, kind="stable")[:TOP_K]
        windows = {}
        for turn in np.unique(ranks):
            before = turns[turn - 1] if turn > 0 and groups[turn - 1] == groups[turn] else ""
            after = turns[turn + 1] if turn + 1 < len(turns) and groups[turn + 1] == groups[turn] else ""
            window = contextual_premise(tokenizer, turns[turn], before, after, budget)
            windows[turn] = trim_shared(tokenizer, window, budget)
        for j in range(len(anchors)):
            premises.extend(windows[t] for t in ranks[:, j])
            premises.extend([""] * (TOP_K - len(ranks)))
            item_ids.extend([j] * TOP_K)
            if locations is not None:
                # Leave enough space between question responses that their windows cannot overlap.
                locations.extend(int(t) + 3 * int(groups[t]) for t in ranks[:, j])
                locations.extend([-1] * (TOP_K - len(ranks)))
    return premises, item_ids


def multilingual_scores(premises, hypotheses, tokenizer, model, device):
    labels = {label.lower(): int(index) for index, label in model.config.id2label.items()}
    columns = (labels["contradiction"], labels["entailment"], labels["neutral"])
    result = np.zeros((len(premises), 3), dtype=np.float32)
    result[:, 2] = 1.0
    order = sorted((i for i, text in enumerate(premises) if text), key=lambda i: len(premises[i]))
    print(f"Local multilingual NLI on {len(order)} input pairs", flush=True)
    size = 48 if device.type == "cuda" else 12
    with torch.inference_mode():
        for start in range(0, len(order), size):
            ids = order[start:start + size]
            batch = tokenizer([premises[i] for i in ids], [hypotheses[i] for i in ids], padding=True,
                              truncation="only_first", max_length=112, return_tensors="pt")
            logits = model(**batch.to(device)).logits.float()
            result[ids] = logits.softmax(dim=-1)[:, columns].cpu().numpy()
            if start and start % (size * 100) == 0:
                print(f"  {start}/{len(order)}", flush=True)
    assert np.isfinite(result).all()
    return result


def direction_features(p, q, n, n_items=len(ANCHORS)):
    shape = (n, n_items, TOP_K)
    one = (p[:, 1] - p[:, 0]).reshape(shape)
    extra = (q[:, 1] - q[:, 0]).reshape(shape)
    multiple = 0.5 * (one + extra)
    return {"single": summarize(one, balanced=False), "signed": summarize(multiple, balanced=False),
            "unsigned": summarize(np.abs(multiple), balanced=False)}


def build(*, retain_slot_inputs=False):
    OUT.mkdir(exist_ok=True)
    source_path, target_path = OUT / "source_features.npz", OUT / "target_features.npz"
    slots_path = OUT / "turn_slot_inputs.npz"
    original_cached = source_path.exists() and target_path.exists()
    if original_cached and (not retain_slot_inputs or slots_path.exists()):
        return
    torch.set_num_threads(2)
    source = Corpus()
    ids, nine, mdd, duplicate = cmdc_metadata()
    texts, question = cmdc_segments(ids)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    bge_tok = AutoTokenizer.from_pretrained(BGE, local_files_only=True)
    bge = AutoModel.from_pretrained(BGE, local_files_only=True, dtype=dtype).eval().to(device)
    source_anchors = encode_bge(list(ANCHORS), bge_tok, bge, device)
    target_anchors = encode_bge(list(CN_ANCHORS), bge_tok, bge, device)
    offsets = np.r_[0, np.cumsum([len(session) for session in texts])]
    target_flat = encode_bge([t for session in texts for t in session], bge_tok, bge, device)
    target_embeddings = [target_flat[a:b] for a, b in zip(offsets[:-1], offsets[1:])]
    del bge
    if device.type == "cuda":
        torch.cuda.empty_cache()
    nli_tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    nli = AutoModelForSequenceClassification.from_pretrained(MODEL, local_files_only=True, use_safetensors=True,
                                                            dtype=dtype).eval().to(device)
    bank = (*HYPOTHESES, *POSITIVE, *CN_HYPOTHESES, *CN_PARAPHRASES)
    budget = 112 - max(len(nli_tok.encode(t, add_special_tokens=False)) for t in bank)
    budget -= nli_tok.num_special_tokens_to_add(pair=True)
    en_slots, cn_slots = ([] if retain_slot_inputs else None for _ in range(2))
    en_text, en_item = requested_pairs(source.texts, [[0] * len(t) for t in source.texts], source.embeddings,
                                       source_anchors, nli_tok, budget, locations=en_slots)
    cn_text, cn_item = requested_pairs(texts, question, target_embeddings, target_anchors, nli_tok, budget,
                                      locations=cn_slots)
    n_en = len(en_text)
    p = multilingual_scores(en_text + cn_text,
                            [HYPOTHESES[j] for j in en_item] + [CN_HYPOTHESES[j] for j in cn_item], nli_tok, nli, device)
    q = multilingual_scores(en_text + cn_text,
                            [POSITIVE[j] for j in en_item] + [CN_PARAPHRASES[j] for j in cn_item], nli_tok, nli, device)
    source_features = direction_features(p[:n_en], q[:n_en], len(source.pids))
    target_features = direction_features(p[n_en:], q[n_en:], len(ids))
    if retain_slot_inputs:
        if original_cached:
            for path, id_values, features in ((source_path, source.pids, source_features), (target_path, ids, target_features)):
                with np.load(path, allow_pickle=False) as archived:
                    np.testing.assert_array_equal(archived["pids"], id_values)
                    np.testing.assert_allclose(archived["signed"], features["signed"], rtol=0, atol=1e-7)
        direction = 0.5 * ((p[:, 1] - p[:, 0]) + (q[:, 1] - q[:, 0]))
        shape = (len(ANCHORS), TOP_K)
        np.savez_compressed(slots_path, source_pids=source.pids, target_pids=ids,
                            source_positions=np.asarray(en_slots).reshape(-1, *shape),
                            target_positions=np.asarray(cn_slots).reshape(-1, *shape),
                            source_direction=direction[:n_en].reshape(-1, *shape),
                            target_direction=direction[n_en:].reshape(-1, *shape))
    if original_cached:
        return
    np.savez_compressed(source_path, pids=source.pids, items=source.items, global_text=source.mean, **source_features)
    np.savez_compressed(target_path, pids=ids, items=nine[:, :8], ninth=nine[:, 8], mdd=mdd, duplicate=duplicate,
                        global_text=np.stack([u.mean(axis=0) for u in target_embeddings]), **target_features)
    (OUT / "feature_details.json").write_text(json.dumps({
        "source_subjects": len(source.pids), "target_subjects": len(ids), "target_mdd": int(mdd.sum()),
        "duplicate_identifier_included": int(duplicate.sum()), "target_all_nine_items_valid": len(ids),
        "symptom_anchors_per_language": len(ANCHORS), "retrieved_segments_per_item": TOP_K,
        "global": "Mean of L2-normalized BGE-M3 segment embeddings in both cohorts.",
        "local_context": "Neighboring segments only. In CMDC, context is restricted to the same question response.",
        "multilingual_nli": f"{MODEL_ID}@{REVISION}", "premise_budget": budget,
        "hypothesis_banks": {"english": [HYPOTHESES, POSITIVE], "chinese": [CN_HYPOTHESES, CN_PARAPHRASES]},
        "privacy": "All transcript processing is local. Only public pre-trained weights are downloaded.",
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    build()
