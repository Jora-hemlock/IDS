# 模型定义模块
import torch
import torch.nn as nn
import math

class NormalDefenseModel(nn.Module):
    """普通防御模型 - 基于原始数据训练的MLP模型"""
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

class AdversarialDefenseModel(nn.Module):
    """对抗防御模型 - 基于FGSM对抗训练的MLP模型"""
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

class DualDefenseModel(nn.Module):
    """双重防御模型 - Transformer + FGSM的双重防御模型"""
    def __init__(self, input_dim, d_model=64, nhead=4, num_layers=2, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        
        # 输入投影层
        self.input_projection = nn.Linear(input_dim, d_model)
        
        # 位置编码
        self.pos_encoder = PositionalEncoding(d_model, dropout)
        
        # Transformer编码器
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dropout=dropout, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # 添加序列维度: (batch_size, seq_len, input_dim)
        x = x.unsqueeze(1)
        
        # 输入投影
        x = self.input_projection(x)
        
        # 位置编码
        x = self.pos_encoder(x)
        
        # Transformer编码
        x = self.transformer_encoder(x)
        
        # 取序列的第一个位置作为分类特征
        x = x[:, 0, :]
        
        # 分类
        return self.classifier(x)

class PositionalEncoding(nn.Module):
    """位置编码"""
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.size(1), :].transpose(0, 1)
        return self.dropout(x)

def generate_adversarial_samples(model, device, data, target, epsilon):
    """生成对抗样本"""
    data.requires_grad = True
    output = model(data)
    loss = nn.BCELoss()(output, target.view(-1, 1))
    model.zero_grad()
    loss.backward()
    perturbation = epsilon * torch.sign(data.grad.data)
    adv_data = data + perturbation
    adv_data = torch.clamp(adv_data, 0, 1)
    return adv_data.detach()

def save_model(model, filepath):
    """保存模型"""
    torch.save(model.state_dict(), filepath)
    print(f"模型已保存到: {filepath}")

def load_model(model, filepath, device):
    """加载模型"""
    model.load_state_dict(torch.load(filepath, map_location=device))
    model.eval()
    print(f"模型已从 {filepath} 加载")
    return model