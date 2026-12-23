from pathlib import Path
import torch
from music21 import converter, corpus
from model import MusicLSTM, SEQ

def to_tokens(score):
    part = score.parts[0] if score.parts else score
    tokens = []
    for n in part.flatten().notes:  # notes and chords
        pitches = ".".join(str(p.midi) for p in n.pitches)
        length = min(max(round(float(n.duration.quarterLength) * 4) / 4, 0.25), 4.0)
        if pitches:
            tokens.append(f"{pitches}|{length}")
    return tokens

# Your own MIDI files in the midi folder are used first.
# If there are none, Bach pieces that come with music21 are used.
files = list(Path("midi").glob("*.mid*"))
if files:
    songs = [to_tokens(converter.parse(f)) for f in files]
else:
    songs = [to_tokens(corpus.parse(p)) for p in corpus.getComposer("bach")[:120]]

vocab = sorted({t for s in songs for t in s})
index = {t: i for i, t in enumerate(vocab)}
X, y = [], []
for song in songs:
    ids = [index[t] for t in song]
    for i in range(len(ids) - SEQ):
        X.append(ids[i:i + SEQ])
        y.append(ids[i + SEQ])
if not X:
    raise SystemExit("Not enough notes. Add longer MIDI files.")

loader = torch.utils.data.DataLoader(
    torch.utils.data.TensorDataset(torch.tensor(X), torch.tensor(y)),
    batch_size=64, shuffle=True)
model = MusicLSTM(len(vocab))
optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
loss_fn = torch.nn.CrossEntropyLoss()

for epoch in range(30):
    total = 0
    for xb, yb in loader:
        optimizer.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        optimizer.step()
        total += loss.item()
    print(f"Epoch {epoch + 1}/30  loss {total / len(loader):.3f}")
    torch.save({"model": model.state_dict(), "vocab": vocab,
                "seeds": [x for x in X[::50]]}, "music_model.pt")
