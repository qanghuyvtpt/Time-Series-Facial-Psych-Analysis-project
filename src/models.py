"""Research models: Adaptive ResNet50 and temporal LSTM (PyTorch)."""
import torch
from torch import nn


class AdaptiveLeakyReLU(nn.Module):
    def __init__(self, alpha_max=0.1, alpha_min=0.01, decay=0.001):
        super().__init__()
        self.alpha_max, self.alpha_min, self.decay = alpha_max, alpha_min, decay
        self.register_buffer("step", torch.zeros(()))

    def forward(self, x):
        alpha = self.alpha_min + (self.alpha_max - self.alpha_min) * torch.exp(-self.decay * self.step)
        if self.training:
            self.step.add_(1)
        return torch.where(x >= 0, x, alpha * x)


class HybridPooling(nn.Module):
    def __init__(self):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(0.5))

    def forward(self, x):
        a = self.alpha.clamp(0, 1)
        return a * x.amax((-2, -1)) + (1 - a) * x.mean((-2, -1))


class AdaptiveResNet50(nn.Module):
    """ResNet50 backbone with the paper's hybrid pooling and adaptive activation."""
    def __init__(self, num_classes=7, embedding_dim=128, pretrained=False):
        super().__init__()
        try:
            from torchvision.models import resnet50, ResNet50_Weights
        except Exception as exc:
            raise RuntimeError("Install compatible torch and torchvision to use ResNet50") from exc
        backbone = resnet50(weights=ResNet50_Weights.DEFAULT if pretrained else None)
        self.features = nn.Sequential(*list(backbone.children())[:-2])
        self.pool = HybridPooling()
        self.activation = AdaptiveLeakyReLU()
        self.embedding = nn.Sequential(nn.Linear(2048, embedding_dim), nn.ReLU())
        self.classifier = nn.Linear(embedding_dim, num_classes) if num_classes else None
        self.embedding_dim = embedding_dim

    def forward(self, x, return_embedding=False):
        x = self.embedding(self.pool(self.activation(self.features(x))))
        return x if return_embedding or self.classifier is None else self.classifier(x)


class TemporalLSTM(nn.Module):
    """Generate continuous latent states, never discrete emotion labels."""
    def __init__(self, input_dim=128, hidden_dim=64, latent_dim=32):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.latent = nn.Linear(hidden_dim, latent_dim)
        self.input_projection = nn.Linear(input_dim, latent_dim)

    def forward(self, x):
        return self.latent(self.lstm(x)[0])

    def loss(self, x, z, beta=0.1):
        smooth = (z[:, 1:] - z[:, :-1]).pow(2).sum(-1).mean() if z.size(1) > 1 else z.new_zeros(())
        preserve = (z - self.input_projection(x)).pow(2).sum(-1).mean()
        return smooth + beta * preserve, smooth, preserve
