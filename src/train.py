import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from src.model import BrainTumorCNN


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data/raw/Training')
    parser.add_argument('--epochs', type=int, default=5)
    args = parser.parse_args()
    torch.manual_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    transform = transforms.Compose([transforms.Grayscale(), transforms.Resize((128, 128)), transforms.ToTensor()])
    dataset = datasets.ImageFolder(args.data, transform=transform)
    if len(dataset.classes) != 4 or len(dataset) < 5:
        raise ValueError('Expected four class folders and at least five images.')
    n = max(1, int(len(dataset)*0.2))
    train, val = random_split(dataset, [len(dataset)-n, n], generator=torch.Generator().manual_seed(42))
    model = BrainTumorCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = torch.nn.CrossEntropyLoss()
    for epoch in range(args.epochs):
        model.train()
        for x, y in DataLoader(train, batch_size=32, shuffle=True):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
        model.eval()
        correct = 0
        with torch.no_grad():
            for x, y in DataLoader(val, batch_size=32):
                correct += (model(x.to(device)).argmax(1).cpu() == y).sum().item()
        print(f'Epoch {epoch+1}: exploratory validation accuracy {correct/len(val):.3f}')
    Path('models').mkdir(exist_ok=True)
    torch.save({'state_dict': model.cpu().state_dict(), 'classes': dataset.classes}, 'models/classifier.pt')

if __name__ == '__main__':
    main()
