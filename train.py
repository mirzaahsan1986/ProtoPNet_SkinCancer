from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from protopnet_skin.dataset import ISIC2016Dataset
from protopnet_skin.model import ProtoPNet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ProtoPNet on ISIC 2016")
    parser.add_argument("--train-images", type=Path, required=True)
    parser.add_argument("--val-images", type=Path, required=True)
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--val-csv", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--num-prototypes", type=int, default=200)
    parser.add_argument("--prototype-dim", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save-dir", type=Path, default=Path("checkpoints"))
    return parser.parse_args()


def make_loaders(args: argparse.Namespace):
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_tfms = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
            normalize,
        ]
    )
    val_tfms = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            normalize,
        ]
    )

    train_ds = ISIC2016Dataset(args.train_images, args.train_csv, transform=train_tfms)
    val_ds = ISIC2016Dataset(args.val_images, args.val_csv, transform=val_tfms)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)
    return train_loader, val_loader


def cluster_separation_cost(
    min_distances: torch.Tensor,
    labels: torch.Tensor,
    prototype_class_identity: torch.Tensor,
):
    # Distances: [batch, num_prototypes]
    p_class = prototype_class_identity.unsqueeze(0).expand(labels.size(0), -1)
    labels_exp = labels.unsqueeze(1).expand_as(p_class)

    same_class = p_class == labels_exp
    other_class = ~same_class

    large = torch.finfo(min_distances.dtype).max
    cluster_dist = torch.where(same_class, min_distances, large)
    sep_dist = torch.where(other_class, min_distances, large)

    cluster_cost = torch.amin(cluster_dist, dim=1).mean()
    separation_cost = -torch.amin(sep_dist, dim=1).mean()
    return cluster_cost, separation_cost


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss, total_correct, total = 0.0, 0, 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits, _ = model(images)
            loss = F.cross_entropy(logits, labels)

            total_loss += loss.item() * labels.size(0)
            total_correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)

    return total_loss / max(total, 1), total_correct / max(total, 1)


def train(args: argparse.Namespace) -> None:
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    train_loader, val_loader = make_loaders(args)

    model = ProtoPNet(
        num_classes=2,
        num_prototypes=args.num_prototypes,
        prototype_dim=args.prototype_dim,
        backbone="resnet50",
        pretrained=True,
    ).to(device)

    optimizer = Adam(model.parameters(), lr=args.lr)

    args.save_dir.mkdir(parents=True, exist_ok=True)
    best_val_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0

        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}"):
            images = images.to(device)
            labels = labels.to(device)

            logits, min_distances = model(images)
            ce = F.cross_entropy(logits, labels)
            cluster, separation = cluster_separation_cost(
                min_distances, labels, model.prototype_class_identity
            )
            l1 = model.last_layer.weight.abs().mean()

            loss = ce + 0.8 * cluster + 0.08 * separation + 1e-4 * l1

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * labels.size(0)

        train_loss = running_loss / len(train_loader.dataset)
        val_loss, val_acc = evaluate(model, val_loader, device)

        print(
            f"epoch={epoch} train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), args.save_dir / "best_protopnet.pt")

    torch.save(model.state_dict(), args.save_dir / "last_protopnet.pt")


if __name__ == "__main__":
    train(parse_args())
