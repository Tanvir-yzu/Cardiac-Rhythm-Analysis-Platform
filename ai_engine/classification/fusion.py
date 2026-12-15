
import torch
import torch.nn as nn


class ConvBlock1D(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=7,
        pool=True
    ):
        super().__init__()

        padding = kernel_size // 2

        layers = [
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=padding,
                bias=False
            ),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv1d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        ]

        if pool:
            layers.append(
                nn.MaxPool1d(kernel_size=2)
            )

        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class ECGMorphologyBranch(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(

            ConvBlock1D(1, 32),

            ConvBlock1D(32, 64),

            ConvBlock1D(64, 128),

            ConvBlock1D(128, 256),

        )

        self.pool = nn.AdaptiveAvgPool1d(1)

        self.embedding = nn.Sequential(

            nn.Flatten(),

            nn.Linear(256, 128),

            nn.BatchNorm1d(128),

            nn.ReLU(inplace=True),

            nn.Dropout(0.30),

        )

    def forward(self, x):

        x = self.features(x)

        x = self.pool(x)

        return self.embedding(x)


class RRFeatureBranch(nn.Module):

    def __init__(self, input_features=5):
        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_features, 64),

            nn.BatchNorm1d(64),

            nn.ReLU(inplace=True),

            nn.Dropout(0.20),

            nn.Linear(64, 32),

            nn.BatchNorm1d(32),

            nn.ReLU(inplace=True),

        )

    def forward(self, x):
        return self.network(x)


class V5aFusionModel(nn.Module):

    def __init__(
        self,
        num_classes=5,
        rr_features=5
    ):
        super().__init__()

        self.morphology_branch = (
            ECGMorphologyBranch()
        )

        self.rr_branch = RRFeatureBranch(
            input_features=rr_features
        )

        self.classifier = nn.Sequential(

            nn.Linear(160, 128),

            nn.BatchNorm1d(128),

            nn.ReLU(inplace=True),

            nn.Dropout(0.35),

            nn.Linear(128, num_classes),

        )

    def forward(
        self,
        ecg,
        rr
    ):

        morphology_embedding = (
            self.morphology_branch(ecg)
        )

        rr_embedding = (
            self.rr_branch(rr)
        )

        fused = torch.cat(
            [
                morphology_embedding,
                rr_embedding
            ],
            dim=1
        )

        return self.classifier(fused)


if __name__ == "__main__":

    model = V5aFusionModel()

    dummy_ecg = torch.randn(8, 1, 360)

    dummy_rr = torch.randn(8, 5)

    output = model(
        dummy_ecg,
        dummy_rr
    )

    print("ECG input:", dummy_ecg.shape)

    print("RR input:", dummy_rr.shape)

    print("Output:", output.shape)

    print(
        "Parameters:",
        sum(
            p.numel()
            for p in model.parameters()
        )
    )
