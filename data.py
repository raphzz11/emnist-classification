
import torch
from torch.utils.data import DataLoader, random_split, Dataset
from torchvision import datasets, transforms

class NumpyImageDataset(Dataset):
    def __init__(self, images, labels, transform):
        self.images = images
        self.labels = labels
        self.transform = transform
        self.to_pil = transforms.ToPILImage()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = self.to_pil(self.images[idx])
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.labels[idx])

def get_transforms(augment=False):
    if augment:
        train_tf = transforms.Compose([
            transforms.RandomAffine(degrees=10, translate=(0.08, 0.08), scale=(0.9, 1.1), shear=10),
            transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ])
    else:
        train_tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    return train_tf, test_tf

def _load_with_torchvision(data_dir, train, transform, download):
    return datasets.EMNIST(root=data_dir, split="balanced", train=train, transform=transform, download=download)

def _load_with_emnist_pkg(train, transform):
    from emnist import extract_training_samples, extract_test_samples
    if train:
        images, labels = extract_training_samples('balanced')
    else:
        images, labels = extract_test_samples('balanced')
    return NumpyImageDataset(images, labels, transform)

def load_emnist_balanced(data_dir="./data", train=True, transform=None, download=True):
    try:
        return _load_with_torchvision(data_dir, train, transform, download)
    except Exception:
        return _load_with_emnist_pkg(train, transform)

def make_loaders(batch_size=128, val_split=0.1, augment=True, num_workers=2, seed=42, data_dir="./data"):
    g = torch.Generator().manual_seed(seed)
    train_tf, test_tf = get_transforms(augment=augment)
    full_train = load_emnist_balanced(data_dir=data_dir, train=True, transform=train_tf, download=True)
    n_val = int(len(full_train) * val_split)
    n_train = len(full_train) - n_val
    train_ds, val_ds = random_split(full_train, [n_train, n_val], generator=g)
    if hasattr(val_ds.dataset, "transform"):
        val_ds.dataset.transform = test_tf
    test_ds = load_emnist_balanced(data_dir=data_dir, train=False, transform=test_tf, download=True)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return train_loader, val_loader, test_loader
