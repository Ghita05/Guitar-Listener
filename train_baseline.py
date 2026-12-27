"""Step 2: classic machine learning. Each frame is judged alone."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tabs.data import load_features, split_by_player
from tabs.metrics import evaluate

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--features", default="features")
parser.add_argument("--test-player", type=int, default=0)
parser.add_argument("--max-frames", type=int, default=30000, help="training frames to sample")
parser.add_argument("--out", default="runs")
args = parser.parse_args()

train, _, test = split_by_player(load_features(args.features), args.test_player)
x = np.concatenate([c["x"] for c in train])
y = np.concatenate([c["y"] for c in train])
keep = np.random.default_rng(42).permutation(len(x))[: args.max_frames]
x, y = x[keep], y[keep]

models = {
    # one classifier per string
    "logistic_regression": make_pipeline(
        StandardScaler(), MultiOutputClassifier(LogisticRegression(C=0.01, max_iter=1000))),
    # one forest that predicts the 6 strings together
    "random_forest": RandomForestClassifier(100, min_samples_leaf=3, n_jobs=-1, random_state=42),
}
Path(args.out).mkdir(parents=True, exist_ok=True)
for name, model in models.items():
    model.fit(x, y)
    scores = evaluate(model.predict, test)
    print(name, scores)
    result = {"model": name, "test_player": args.test_player, **scores}
    (Path(args.out) / f"{name}_p{args.test_player}.json").write_text(json.dumps(result, indent=2))
