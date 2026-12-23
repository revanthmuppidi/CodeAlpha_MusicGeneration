import torch.nn as nn

SEQ = 32  # number of previous notes the model looks at

class MusicLSTM(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.embed = nn.Embedding(size, 96)
        self.lstm = nn.LSTM(96, 256, num_layers=2, batch_first=True, dropout=0.3)
        self.out = nn.Linear(256, size)

    def forward(self, x):
        y, _ = self.lstm(self.embed(x))
        return self.out(y[:, -1])
