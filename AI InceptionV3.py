import os
import torch
import torch.nn as nn
from torchvision import transforms, datasets, models
from torch.utils.data import DataLoader, WeightedRandomSampler
import numpy as np
#无手稳定94%
#有手87.50%

# ---------------- SE模块（注意力） ----------------
class SEModule(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SEModule, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

# ---------------- InceptionV3 + SE ----------------
class InceptionV3WithSE(nn.Module):
    def __init__(self, num_classes=3, pretrained=True):
        super(InceptionV3WithSE, self).__init__()
        self.base_model = models.inception_v3(weights=models.Inception_V3_Weights.IMAGENET1K_V1 if pretrained else None)

        # 修改分类层
        in_features = self.base_model.fc.in_features
        self.base_model.fc = nn.Linear(in_features, num_classes)

        # SE 模块：添加在 Mixed_7c 输出后
        self.se = SEModule(channels=2048)

    def forward(self, x):
        # InceptionV3 默认输入 299x299
        x = self.base_model.Conv2d_1a_3x3(x)
        x = self.base_model.Conv2d_2a_3x3(x)
        x = self.base_model.Conv2d_2b_3x3(x)
        x = self.base_model.maxpool1(x)
        x = self.base_model.Conv2d_3b_1x1(x)
        x = self.base_model.Conv2d_4a_3x3(x)
        x = self.base_model.maxpool2(x)

        x = self.base_model.Mixed_5b(x)
        x = self.base_model.Mixed_5c(x)
        x = self.base_model.Mixed_5d(x)
        x = self.base_model.Mixed_6a(x)
        x = self.base_model.Mixed_6b(x)
        x = self.base_model.Mixed_6c(x)
        x = self.base_model.Mixed_6d(x)
        x = self.base_model.Mixed_6e(x)
        x = self.base_model.Mixed_7a(x)
        x = self.base_model.Mixed_7b(x)
        x = self.base_model.Mixed_7c(x)

        # 添加 SE 注意力
        x = self.se(x)

        # 平均池化 + Dropout + 分类层
        x = self.base_model.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.base_model.dropout(x)
        x = self.base_model.fc(x)
        return x

# ---------------- 参数设置 ----------------
train_dir = "./data-picture-3/data1-h/train"
test_dir = "./data-picture-3/data1-h/test"
num_classes = 3
num_epochs = 200
batch_size = 16
lr = 0.0001
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)
# ---------------- 图像预处理 ----------------
transform = transforms.Compose([
    transforms.Resize((299, 299)),  # InceptionV3 输入为 299x299
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ---------------- 加载数据集 ----------------
train_dataset = datasets.ImageFolder(root=train_dir, transform=transform)
test_dataset = datasets.ImageFolder(root=test_dir, transform=transform)

# ---------------- 使用 WeightedRandomSampler ----------------
train_labels = [label for _, label in train_dataset]
class_counts = np.bincount(train_labels)
class_weights = 1. / class_counts
sample_weights = [class_weights[label] for label in train_labels]
sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# ---------------- 模型、损失函数、优化器 ----------------
model = InceptionV3WithSE(num_classes=num_classes, pretrained=True).to(device)
class_weights_tensor = torch.FloatTensor(class_weights).to(device)
criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

# ---------------- 训练 + 测试 ----------------
for epoch in range(num_epochs):
    model.train()
    train_loss = 0.0
    train_correct, train_total = 0, 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        train_correct += (preds == labels).sum().item()
        train_total += labels.size(0)

    train_acc = train_correct / train_total * 100

    # ---- 测试 ----
    model.eval()
    test_loss = 0.0
    test_correct, test_total = 0, 0
    class_correct = [0] * num_classes
    class_total = [0] * num_classes

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            test_loss += loss.item()

            _, preds = torch.max(outputs, 1)
            test_correct += (preds == labels).sum().item()
            test_total += labels.size(0)

            for i in range(labels.size(0)):
                label = labels[i].item()
                pred = preds[i].item()
                if label == pred:
                    class_correct[label] += 1
                class_total[label] += 1

    test_acc = test_correct / test_total * 100

    print(f"Epoch {epoch+1}/{num_epochs} "
          f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
          f"Test Loss: {test_loss:.4f} Acc: {test_acc:.2f}%")

    for i in range(num_classes):
        if class_total[i] > 0:
            print(f"  Class {i} Accuracy: {class_correct[i]}/{class_total[i]} = {100 * class_correct[i]/class_total[i]:.2f}%")
        else:
            print(f"  Class {i} Accuracy: No samples")

    # 保存模型
    if (epoch + 1) % 1 == 0:
        os.makedirs("aiv3", exist_ok=True)
        torch.save(model.state_dict(), f"aiv3/model_epoch_{epoch+1}.pth")
