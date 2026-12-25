import torch.nn as nn

class BrainTumorCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for a, b in [(1, 32), (32, 64), (64, 128)]:
            layers.extend([nn.Conv2d(a, b, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)])
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 4))

    def forward(self, x):
        return self.classifier(self.features(x))
