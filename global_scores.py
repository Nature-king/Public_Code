"""The paper's global E-DAIC feature design and initial score models (Methods 3.2)."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler


ITEM_COLUMNS = (
    "PHQ8_1_NoInterest", "PHQ8_2_Depressed", "PHQ8_3_Sleep", "PHQ8_4_Tired",
    "PHQ8_5_Appetite", "PHQ8_6_Failure", "PHQ8_7_Concentration", "PHQ8_8_Psychomotor",
)


class Corpus:
    def __init__(self, dataset_dir, cache_dir):
        dataset_dir = Path(dataset_dir)
        self.cache_dir = Path(cache_dir)
        load = self.load_cache
        meta = load("edaic_m3")
        utterances = load("edaic_utt_m3")
        self.pids = meta["pids"].astype(int)
        self.split = meta["split"]
        self.total = meta["y"].astype(float)
        labels = pd.read_csv(dataset_dir / "labels" / "detailed_lables.csv")
        labels.columns = labels.columns.str.strip()
        self.items = labels.set_index("Participant").loc[self.pids, list(ITEM_COLUMNS)].to_numpy(float)
        np.testing.assert_array_equal(self.items.sum(axis=1), self.total)
        np.testing.assert_array_equal(utterances["pids"], self.pids)
        assert np.isin(self.items, [0, 1, 2, 3]).all()
        offsets = utterances["off"]
        self.embeddings = [
            utterances["flat"][start:end].astype(np.float32)
            for start, end in zip(offsets[:-1], offsets[1:])
        ]
        self.texts = []
        for pid, embedding in zip(self.pids, self.embeddings):
            transcript = pd.read_csv(dataset_dir / "data" / f"{pid}_P" / f"{pid}_Transcript.csv")
            text = [str(t).strip() for t in transcript["Text"] if str(t).strip()]
            assert len(embedding) == len(text) and text, f"Embedding/text mismatch for {pid}"
            self.texts.append(text)
        self.documents = [" ".join(text) for text in self.texts]
        self.mean = np.stack([u.mean(axis=0) for u in self.embeddings])
    def load_cache(self, name):
        with np.load(self.cache_dir / (name + ".npz"), allow_pickle=False) as data:
            if hasattr(self, "pids") and "pids" in data:
                np.testing.assert_array_equal(data["pids"], self.pids)
            return dict(data)



class GlobalFeatures:
    def __init__(self, corpus):
        self.corpus = corpus
        load = corpus.load_cache
        n = len(corpus.total)
        large = load("edaic_large")
        extra = load("edaic_large_extra")
        chunks = load("edaic_large_chunks")
        long = load("edaic_large_long")
        pooled = load("edaic_large_pool")
        av = load("edaic_av")
        self.audio = load("edaic_w2v")["w2v"]
        utt = load("edaic_utt")
        self.text_embeddings = [v[valid > 0.5] for v, valid in zip(utt["U"], utt["mask"])]
        multiscale = [
            large["GP"], extra["c4"].reshape(n, -1), chunks["c10"].reshape(n, -1), chunks["tm"],
            long["GP"], long["chunk"].reshape(n, -1),
        ]
        self.before_tfidf = sum(x.shape[1] for x in multiscale)
        self.before_symptoms = self.before_tfidf + pooled["maxp"].shape[1] + pooled["topic"].shape[1]
        self.fixed = np.hstack([
            *multiscale, pooled["maxp"], pooled["topic"],
            load("edaic_m3")["ST"], av["audio"], av["visual"], load("edaic_stats_rich")["stats"],
        ]).astype(np.float64)

    def tfidf_view(self, train, indices):
        vectorizer = TfidfVectorizer(ngram_range=(1, 1), min_df=2, sublinear_tf=True)
        vectorizer.fit([self.corpus.documents[i] for i in train])
        tfidf = []
        for i in indices:
            embedding = self.text_embeddings[i]
            texts = self.corpus.texts[i][:len(embedding)]
            assert len(texts) == len(embedding)
            mass = np.asarray(vectorizer.transform(texts).sum(axis=1)).ravel()
            vector = mass @ embedding if mass.sum() > 1e-9 else np.zeros(1024)
            norm = np.linalg.norm(vector)
            tfidf.append(vector / norm if norm > 0.0 else vector)
        return np.stack(tfidf)


class MeanReplacementFeatures(GlobalFeatures):
    """Fold-local V8 design used by the paper, with the global mean in eight reserved slots."""

    def __init__(self, corpus):
        super().__init__(corpus)
        copies = np.tile(corpus.mean, (1, corpus.items.shape[1]))
        self.symptoms = np.pad(copies, ((0, 0), (0, 3 * corpus.items.shape[1])))
        self.cached_tfidf = corpus.load_cache("edaic_large_pool")["tfidf"]
        self.official_train = np.flatnonzero(corpus.split != "test")
        self.official_test = np.flatnonzero(corpus.split == "test")

    def for_fold(self, train, evaluate):
        indices = np.r_[train, evaluate]
        is_official = np.array_equal(train, self.official_train) and np.array_equal(evaluate, self.official_test)
        tfidf = self.cached_tfidf[indices] if is_official else self.tfidf_view(train, indices)
        # Centering leaves at most n-1 independent training directions. A null direction
        # can have tiny training variance and amplify held scores during standardization.
        components = min(128, len(train)-1, self.audio.shape[1])
        audio_pca = PCA(n_components=components, random_state=0).fit(self.audio[train])
        pca_scores = audio_pca.transform(self.audio[indices])
        negligible = audio_pca.singular_values_ <= audio_pca.singular_values_[0]*1e-12
        pca_scores[:, negligible] = 0.
        if components < 128:
            pca_scores = np.pad(pca_scores, ((0, 0), (0, 128-components)))
        a, b = self.before_tfidf, self.before_symptoms
        values = np.column_stack([
            self.fixed[indices, :a], tfidf, self.fixed[indices, a:b],
            self.symptoms[indices], self.fixed[indices, b:], pca_scores,
        ])
        assert values.shape[1] == 31070
        scaled = StandardScaler().fit(values[:len(train)]).transform(values)
        return scaled[:len(train)], scaled[len(train):]


def global_predictions(features, corpus, train, evaluate, include_total=True):
    x, z = features.for_fold(train, evaluate)
    return predict_global_from_design(x, z, corpus.items[train], corpus.total[train], include_total)


def predict_global_from_design(x, z, observed_items, outcome, include_total=True):
    item_model = Ridge(alpha=1e4).fit(x, observed_items)
    item_pred = item_model.predict(z)
    if not include_total:
        return item_pred
    models = (PLSRegression(3, scale=False), PLSRegression(4, scale=False), Ridge(alpha=1e4))
    total = np.mean([m.fit(x, outcome).predict(z).ravel() for m in models], axis=0)
    return total, item_pred


def fold_baselines(corpus, global_features, train, test):
    item_oof = np.zeros_like(corpus.items[train])
    total_oof = np.zeros_like(corpus.total[train])
    for inner_train, inner_test in KFold(5, shuffle=True, random_state=42).split(train):
        total_oof[inner_test], item_oof[inner_test] = global_predictions(
            global_features, corpus, train[inner_train], train[inner_test])
    total, items = global_predictions(global_features, corpus, train, test)
    return item_oof, total_oof, items, total
