from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class ProtoPNet(nn.Module):
    """
    ProtoPNet implementation for binary skin cancer classification.

    Key pieces:
      - feature extractor (backbone)
      - add-on layers to compress channels
      - learnable prototype vectors
      - linear classifier over prototype similarity scores
    """

    def __init__(
        self,
        num_classes: int = 2,
        num_prototypes: int = 200,
        prototype_dim: int = 128,
        backbone: str = "resnet50",
        pretrained: bool = True,
    ) -> None:
        super().__init__()

        self.num_classes = num_classes
        self.num_prototypes = num_prototypes
        self.prototype_dim = prototype_dim

        self.features, feature_channels = self._make_backbone(backbone, pretrained)
        self.add_on_layers = nn.Sequential(
            nn.Conv2d(feature_channels, 256, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, prototype_dim, kernel_size=1),
            nn.Sigmoid(),
        )

        self.prototype_vectors = nn.Parameter(
            torch.rand(num_prototypes, prototype_dim, 1, 1), requires_grad=True
        )

        # Map each prototype to a class (balanced assignment).
        class_ids = torch.arange(num_prototypes) % num_classes
        self.register_buffer("prototype_class_identity", class_ids)

        self.last_layer = nn.Linear(num_prototypes, num_classes, bias=False)
        self._init_last_layer()

    @staticmethod
    def _make_backbone(backbone: str, pretrained: bool):
        if backbone == "resnet50":
            weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            model = models.resnet50(weights=weights)
            layers = [
                model.conv1,
                model.bn1,
                model.relu,
                model.maxpool,
                model.layer1,
                model.layer2,
                model.layer3,
                model.layer4,
            ]
            return nn.Sequential(*layers), 2048
        raise ValueError(f"Unsupported backbone: {backbone}")

    def _init_last_layer(self) -> None:
        with torch.no_grad():
            weight = torch.full(
                (self.num_classes, self.num_prototypes), fill_value=-0.5
            )
            for p_idx, class_id in enumerate(self.prototype_class_identity.tolist()):
                weight[class_id, p_idx] = 1.0
            self.last_layer.weight.copy_(weight)

    def conv_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.add_on_layers(self.features(x))

    def _l2_convolution(self, x: torch.Tensor) -> torch.Tensor:
        # Squared L2 distance to each prototype at each spatial location.
        x2 = x * x
        x2_patch_sum = F.conv2d(x2, weight=torch.ones_like(self.prototype_vectors))
        p2 = (self.prototype_vectors * self.prototype_vectors).sum(dim=(1, 2, 3)).view(
            -1, 1, 1
        )
        xp = F.conv2d(x, weight=self.prototype_vectors)
        distances = F.relu(x2_patch_sum - 2 * xp + p2)
        return distances

    @staticmethod
    def distance_to_similarity(distances: torch.Tensor) -> torch.Tensor:
        return torch.log((distances + 1.0) / (distances + 1e-4))

    def prototype_activations(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        conv_output = self.conv_features(x)
        distances = self._l2_convolution(conv_output)

        # Global min-pooling over spatial dimensions for each prototype.
        min_distances = torch.amin(distances, dim=(2, 3))
        similarity = self.distance_to_similarity(min_distances)
        return similarity, min_distances

    def forward(self, x: torch.Tensor):
        prototype_similarity, min_distances = self.prototype_activations(x)
        logits = self.last_layer(prototype_similarity)
        return logits, min_distances

    def set_last_layer_incorrect_connection(self, incorrect_strength: float = -0.5) -> None:
        with torch.no_grad():
            positive = torch.zeros_like(self.last_layer.weight)
            for p_idx, class_id in enumerate(self.prototype_class_identity.tolist()):
                positive[class_id, p_idx] = 1
            negative = 1 - positive
            self.last_layer.weight.copy_(positive + incorrect_strength * negative)
