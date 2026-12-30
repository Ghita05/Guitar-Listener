"""Step 3: train the CNN, with or without the Transformer."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from tabs.data import augment, load_features, move_up_the_neck, split_by_player
from tabs.metrics import evaluate
from tabs.models import TabNet, predict_clip

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--context", choices=["none", "alone", "transformer"], default="none")
parser.add_argument("--features", default="features")
parser.add_argument("--test-player", type=int, default=0)
parser.add_argument("--epochs", type=int, default=40)
parser.add_argument("--patience", type=int, default=6, help="stop after this many epochs without progress")
parser.add_argument("--window", type=int, default=200, help="frames per example (200 = 4.6 s)")
parser.add_argument("--batch", type=int, default=16)
parser.add_argument("--lr", type=float, default=5e-4)
parser.add_argument("--augment", action="store_true", help="vary the tone and noise of the training clips")
parser.add_argument("--move", action="store_true", help="also move training clips up the neck, to learn high frets")
parser.add_argument("--plucks", action="store_true", help="also learn when each string is plucked")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--out", default="runs")
args = parser.parse_args()

torch.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)
device = "cuda" if torch.cuda.is_available() else "cpu"
train, val, test = split_by_player(load_features(args.features), args.test_player)
print(f"{device} | train {len(train)}  val {len(val)}  test {len(test)} clips")


def epoch_batches():
    """Cut every training clip into windows, from a new random start each epoch."""
    windows = []
    for clip in train:
        first = rng.integers(0, max(1, min(args.window, len(clip["x"]) - args.window + 1)))
        for a in range(first, len(clip["x"]) - args.window + 1, args.window):
            b = a + args.window
            windows.append((clip["x"][a:b], clip["y"][a:b], clip["plucks"][a:b]))
    if not windows:
        raise SystemExit("Clips are shorter than --window.")
    order = rng.permutation(len(windows))
    for i in range(0, len(order), args.batch):
        xs, ys, ps = zip(*(windows[j] for j in order[i : i + args.batch]))
        if args.move:           # half of the windows are moved up the neck
            xs, ys = zip(*(move_up_the_neck(x, y, rng) if rng.random() < 0.5 else (x, y) for x, y in zip(xs, ys)))
        if args.augment:
            xs = [augment(x, rng) for x in xs]
        yield (torch.from_numpy(np.stack(xs)).to(device),
               torch.from_numpy(np.stack(ys)).to(device),
               torch.from_numpy(np.stack(ps)).to(device))


model = TabNet(args.context, plucks=args.plucks).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
loss_fn = nn.CrossEntropyLoss()
# plucks are rare (a few % of the frames), so each one counts five times
pluck_loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(5.0, device=device))
name = {"none": "cnn", "alone": "cnn_alone", "transformer": "cnn_transformer"}[args.context]
name += ("_aug" if args.augment else "") + ("_move" if args.move else "") + ("_plucks" if args.plucks else "")
Path(args.out).mkdir(parents=True, exist_ok=True)
checkpoint = Path(args.out) / f"{name}_p{args.test_player}.pt"
best, waited, history = -1.0, 0, []

for epoch in range(1, args.epochs + 1):
    model.train()
    losses = []
    for x, y, p in epoch_batches():
        # six questions per frame, one per string, averaged into one loss
        frets = model(x)
        if args.plucks:
            frets, plucks = frets
        loss = loss_fn(frets.flatten(0, 2), y.flatten())
        if args.plucks:
            loss = loss + pluck_loss_fn(plucks, p)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.item())
    scores = evaluate(lambda c: predict_clip(model, c, args.window), val)
    history.append({"epoch": epoch, "loss": float(np.mean(losses)), **scores})
    print(f"epoch {epoch:3d}  loss {np.mean(losses):.3f}  val {scores}")
    if scores["tab_f1"] > best:
        best, waited = scores["tab_f1"], 0
        torch.save({"context": args.context, "window": args.window, "plucks": args.plucks,
                    "weights": model.state_dict()}, checkpoint)
    elif best > 0:      # early on, networks answer "silent" everywhere (score 0): don't stop there
        waited += 1
        if waited >= args.patience:
            break

# the test player is only used here, once, with the best validation model
model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["weights"])
scores = evaluate(lambda c: predict_clip(model, c, args.window), test)
print("TEST", scores)
result = {"model": name, "test_player": args.test_player, **scores, "history": history}
(Path(args.out) / f"{name}_p{args.test_player}.json").write_text(json.dumps(result, indent=2))
