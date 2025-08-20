import argparse, torch
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import matplotlib.pyplot as plt
from data import make_loaders
from models.cnn import SmallCharCNN

def plot_confusion(cm, classes, outfile="confusion_matrix.png"):
    fig = plt.figure(figsize=(10, 10))
    plt.imshow(cm, interpolation='nearest')
    plt.title('Confusion matrix')
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=90)
    plt.yticks(tick_marks, classes)
    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    fig.savefig(outfile, bbox_inches='tight')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, test_loader = make_loaders(batch_size=256, augment=False)
    loader = val_loader if args.split == "val" else test_loader
    num_classes = 47
    model = SmallCharCNN(num_classes=num_classes).to(device)
    state = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(state["model_state"])
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.append(preds)
            all_targets.append(y.numpy())
    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)
    print(classification_report(y_true, y_pred, digits=4))
    cm = confusion_matrix(y_true, y_pred)
    plot_confusion(cm, classes=list(range(num_classes)))

if __name__ == "__main__":
    main()
