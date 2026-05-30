import os
os.environ['TORCH_CUDNN_V8_API_DISABLE'] = '1'

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
import numpy as np
from tqdm import tqdm

torch.backends.cudnn.benchmark = False
device = torch.device("cuda")

def main():
    # 数据增强（含随机擦除）
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.5, scale=(0.02, 0.2), value='random')
    ])

    full_train = datasets.ImageFolder("data_celeb/train", transform=transform)
    full_test  = datasets.ImageFolder("data_celeb/test", transform=transform)

    # 5000 张训练子集，平衡速度与精度
    train_idx = np.random.choice(len(full_train), 5000, replace=False)
    train_set = Subset(full_train, train_idx)

    print(f"训练子集: {len(train_set)} 张, 测试集: {len(full_test)} 张")

    train_loader = DataLoader(train_set, batch_size=64, shuffle=True, num_workers=0)
    test_loader  = DataLoader(full_test, batch_size=64, shuffle=False, num_workers=0)

    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    model.classifier[1] = nn.Linear(1280, 2)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.Adam(model.parameters(), lr=0.002, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10, eta_min=1e-6)

    epochs = 10
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} (训练)", ncols=80)
        for imgs, lbls in pbar:
            imgs, lbls = imgs.to(device), lbls.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), lbls)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for imgs, lbls in tqdm(test_loader, desc=f"Epoch {epoch+1}/{epochs} (测试)", ncols=80):
                imgs, lbls = imgs.to(device), lbls.to(device)
                outputs = model(imgs)
                _, preds = torch.max(outputs, 1)
                total += lbls.size(0)
                correct += (preds == lbls).sum().item()
        acc = 100 * correct / total
        print(f"Epoch {epoch+1} 完成, 损失: {total_loss/len(train_loader):.4f}, 准确率: {acc:.2f}%\n")
        scheduler.step()

    torch.save(model.state_dict(), "vision_model.pth")
    print("最终模型已保存为 vision_model.pth")

if __name__ == '__main__':
    main()