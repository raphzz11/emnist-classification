import argparse, torch
from PIL import Image
from torchvision import transforms
from models.cnn import SmallCharCNN

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--image", type=str, required=True)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SmallCharCNN(num_classes=47).to(device)
    state = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(state["model_state"])
    model.eval()
    tf = transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((28,28)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    img = Image.open(args.image).convert("L")
    x = tf(img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
        pred = logits.argmax(dim=1).item()
    print(f"Predicted class index: {pred}")

if __name__ == "__main__":
    main()
