# 导入必要库
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, recall_score
import matplotlib.pyplot as plt
import seaborn as sns


# 数据准备阶段
def load_and_preprocess_data(filepath):
    # 加载数据集
    df = pd.read_csv(filepath)

    # 数据清洗
    df = df[~(df == -1).any(axis=1)]  # 移除无效样本
    df[' Label'] = df[' Label'].apply(lambda x: 0 if x == 'BENIGN' else 1)  # 标签编码

    # 特征工程
    selected_features = [
        ' Flow Duration', ' Destination Port', ' Total Fwd Packets', ' Total Backward Packets',
        'Flow Bytes/s', ' Flow Packets/s', ' Flow IAT Mean',
        ' Flow IAT Std', ' Flow IAT Max', ' Flow IAT Min'
    ]
    X = df[selected_features].values
    y = df[' Label'].values

    # 处理无穷大和过大值
    X = np.nan_to_num(X, nan=0.0, posinf=np.finfo(np.float64).max, neginf=np.finfo(np.float64).min)
    
    # 归一化处理
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    # 数据分割
    X_train, X_temp, y_train, y_temp = train_test_split(
        X_scaled, y, test_size=0.3, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


# 模型定义
class TrafficClassifier(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.layers(x)


# 训练函数
def train_model(model, device, train_loader, optimizer, criterion, epochs):
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target.view(-1, 1))
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        print(f'Train Epoch: {epoch} \tLoss: {running_loss / len(train_loader):.6f}')


# 对抗样本生成
def generate_adversarial_samples(model, device, data, target, epsilon):
    data.requires_grad = True
    output = model(data)
    loss = nn.BCELoss()(output, target.view(-1, 1))
    model.zero_grad()
    loss.backward()
    perturbation = epsilon * torch.sign(data.grad.data)
    adv_data = data + perturbation
    adv_data = torch.clamp(adv_data, 0, 1)
    return adv_data.detach()


# 对抗训练
def adversarial_training(model, device, train_loader, optimizer, criterion, epsilon, epochs):
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)

            # 原始样本训练
            optimizer.zero_grad()
            output = model(data)
            loss_orig = criterion(output, target.view(-1, 1))
            loss_orig.backward()
            optimizer.step()
            total_loss += loss_orig.item()

            # 对抗样本训练
            adv_data = generate_adversarial_samples(model, device, data, target, epsilon)
            optimizer.zero_grad()
            output_adv = model(adv_data)
            loss_adv = criterion(output_adv, target.view(-1, 1))
            loss_adv.backward()
            optimizer.step()
            total_loss += loss_adv.item()

        print(f'Epoch {epoch}\tAverage Loss: {total_loss / (2 * len(train_loader)):.6f}')


# 评估函数
def evaluate_model(model, device, test_loader):
    model.eval()
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = (output > 0.5).float().cpu().numpy()
            all_preds.extend(pred.flatten())
            all_targets.extend(target.cpu().numpy().flatten())
    
    acc = accuracy_score(all_targets, all_preds)
    f1 = f1_score(all_targets, all_preds)
    rec = recall_score(all_targets, all_preds)
    return acc, f1, rec


# 主程序
if __name__ == "__main__":
    # 参数配置
    BATCH_SIZE = 64
    EPOCHS = 20
    EPSILON = 0.01  # 对抗扰动强度

    # 设备配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 数据加载
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_preprocess_data('data/Tuesday-WorkingHours.pcap_ISCX.csv')

    # 数据加载器
    train_dataset = torch.utils.data.TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    )
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    # 模型实例化
    input_dim = X_train.shape[1]
    model_normal = TrafficClassifier(input_dim).to(device)
    model_adv = TrafficClassifier(input_dim).to(device)

    # 优化器配置
    optimizer_normal = optim.Adam(model_normal.parameters(), lr=0.001)
    optimizer_adv = optim.Adam(model_adv.parameters(), lr=0.001)

    # 损失函数
    criterion = nn.BCELoss()

    # 训练普通模型
    print("Training Normal Model:")
    train_model(model_normal, device, train_loader, optimizer_normal, criterion, EPOCHS)

    # 对抗训练
    print("\nTraining Adversarial Model:")
    adversarial_training(model_adv, device, train_loader, optimizer_adv, criterion, EPSILON, EPOCHS)

    # 评估
    print("\nEvaluating Models:")
    test_dataset = torch.utils.data.TensorDataset(
        torch.tensor(X_test, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)
    )
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 普通模型评估
    normal_acc, normal_f1, normal_rec = evaluate_model(model_normal, device, test_loader)
    print(f"Normal Model - Accuracy: {normal_acc:.4f}, F1: {normal_f1:.4f}, Recall: {normal_rec:.4f}")

    # 对抗模型评估
    adv_acc, adv_f1, adv_rec = evaluate_model(model_adv, device, test_loader)
    print(f"Adversarial Model - Accuracy: {adv_acc:.4f}, F1: {adv_f1:.4f}, Recall: {adv_rec:.4f}")

    # 结果可视化
    metrics = ['Accuracy', 'F1 Score', 'Recall']
    scores = [normal_acc, normal_f1, normal_rec, adv_acc, adv_f1, adv_rec]
    models = ['Normal'] * 3 + ['Adversarial'] * 3
    df = pd.DataFrame({'Model': models, 'Metric': metrics * 2, 'Score': scores})

    plt.figure(figsize=(10, 6))
    sns.barplot(x='Metric', y='Score', hue='Model', data=df)
    plt.title('Model Performance Comparison')
    plt.ylabel('Score')
    plt.show()