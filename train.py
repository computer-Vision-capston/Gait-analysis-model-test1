import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm

# GPU 설정 표시시
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"사용 장치: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# 보행 데이터셋
class GaitDataset(Dataset):
    def __init__(self, csv_path, max_len=300):
        self.data = pd.read_csv(csv_path)
        self.max_len = max_len
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        
        # 특징 로드
        features = np.load(row['features_path'])
        label = row['label']
        
        # 시퀀스 길이 맞추기 (패딩 or 자르기)
        if len(features) < self.max_len:
            pad_len = self.max_len - len(features)
            features = np.vstack([features, np.zeros((pad_len, features.shape[1]))])
        else:
            features = features[:self.max_len]
        
        return torch.FloatTensor(features), torch.LongTensor([label])

# Bi-LSTM 보행 질병 분류 모델
class GaitClassifier(nn.Module):   
    def __init__(self, input_dim, hidden_dim=128, num_layers=2, num_classes=3, dropout=0.3):
        super(GaitClassifier, self).__init__()
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.fc1 = nn.Linear(hidden_dim * 2, 64)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(64, num_classes)
    
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_output = lstm_out[:, -1, :]
        
        out = self.fc1(last_output)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        
        return out

# 학습 및 평가
class Trainer:  
    def __init__(self, model, device='cuda'):
        self.model = model.to(device)
        self.device = device
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='max', factor=0.5, patience=5
        )
        
        self.train_losses = []
        self.train_accs = []
        self.val_accs = []
    
    def train_epoch(self, train_loader):
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc="Training")
        for features, labels in pbar:
            features = features.to(self.device)
            labels = labels.squeeze().to(self.device)
            
            outputs = self.model(features)
            loss = self.criterion(outputs, labels)
            
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # 진행률 표시
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
        
        avg_loss = total_loss / len(train_loader)
        accuracy = 100. * correct / total
        
        return avg_loss, accuracy
    
    def evaluate(self, val_loader):
        self.model.eval()
        correct = 0
        total = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for features, labels in tqdm(val_loader, desc="Evaluating"):
                features = features.to(self.device)
                labels = labels.squeeze().to(self.device)
                
                outputs = self.model(features)
                _, predicted = outputs.max(1)
                
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        accuracy = 100. * correct / total
        return accuracy, all_preds, all_labels
    
    def train(self, train_loader, val_loader, epochs=50, save_path='best_model.pth'):
        best_acc = 0
        
        print(f"\n{'='*60}")
        print(f"학습 시작 (Total Epochs: {epochs})")
        print(f"{'='*60}\n")
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch+1}/{epochs}")
            print("-" * 60)
            
            # 학습
            train_loss, train_acc = self.train_epoch(train_loader)
            self.train_losses.append(train_loss)
            self.train_accs.append(train_acc)
            
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            
            # 검증
            val_acc, _, _ = self.evaluate(val_loader)
            self.val_accs.append(val_acc)
            
            print(f"Val Acc: {val_acc:.2f}%")
            
            # 학습률 조정
            self.scheduler.step(val_acc)
            
            # 베스트 모델 저장
            if val_acc > best_acc:
                best_acc = val_acc
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'accuracy': best_acc,
                    'train_losses': self.train_losses,
                    'train_accs': self.train_accs,
                    'val_accs': self.val_accs,
                }, save_path)
                print(f"Best model saved (Acc: {best_acc:.2f}%)")
        
        print(f"\n{'='*60}")
        print(f"학습 완료 Best Val Accuracy: {best_acc:.2f}%")
        print(f"{'='*60}")
        
        return best_acc


def main():
    print("=" * 60)
    print("보행 질병 분류 모델 학습")
    print("=" * 60)
    
    # 데이터 로드
    print("\n[1단계] 데이터 로드")
    
    processed_csv = 'preprocessed_data/processed_list.csv'
    if not os.path.exists(processed_csv):
        print(f"{processed_csv} 파일이 없습니다")
        return
    
    df = pd.read_csv(processed_csv)
    print(f"총 데이터: {len(df)}개")
    print(f"\n클래스별 분포:")
    for label_name in ['NM', 'PD', 'KOA']:
        count = len(df[df['label_name'] == label_name])
        print(f"  {label_name}: {count}개")
    
    # 2. 훈련/검증/테스트집합으로 쪼개기
    print("\n[2단계] 데이터 분할 (Train 80% / Val 10% / Test 10%)")
    
    train_df, temp_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df['label']
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, random_state=42, stratify=temp_df['label']
    )
    
    # CSV 저장
    train_df.to_csv('preprocessed_data/train.csv', index=False)
    val_df.to_csv('preprocessed_data/val.csv', index=False)
    test_df.to_csv('preprocessed_data/test.csv', index=False)
    
    print(f"Train: {len(train_df)}개, Val: {len(val_df)}개, Test: {len(test_df)}개")
    
    # 3. 데이터 로더 생성
    print("\n[3단계] 데이터 로더 생성")
    
    train_dataset = GaitDataset('preprocessed_data/train.csv', max_len=300)
    val_dataset = GaitDataset('preprocessed_data/val.csv', max_len=300)
    test_dataset = GaitDataset('preprocessed_data/test.csv', max_len=300)
    
    batch_size = 8  # 데이터 적으면 작게
    
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )
    
    # 특징 차원 확인
    sample_features, _ = train_dataset[0]
    input_dim = sample_features.shape[1]
    seq_len = sample_features.shape[0]
    
    print(f"시퀀스 길이: {seq_len}")
    print(f"특징 차원: {input_dim}")
    
    # 4. 모델 생성
    print("\n[4단계] 모델 생성")
    
    model = GaitClassifier(
        input_dim=input_dim,
        hidden_dim=128,
        num_layers=2,
        num_classes=3,
        dropout=0.3
    )
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"총 파라미터: {total_params:,}개")
    
    # 5. 학습
    print("\n[5단계] 학습")
    
    trainer = Trainer(model, device=device)
    best_acc = trainer.train(
        train_loader,
        val_loader,
        epochs=50,
        save_path='best_gait_model.pth'
    )
    
    # 6. 최종 테스트
    print("\n[6단계] 최종 테스트")
    
    checkpoint = torch.load('best_gait_model.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    trainer.model = model.to(device)
    
    test_acc, test_preds, test_labels = trainer.evaluate(test_loader)
    
    print(f"\n{'='*60}")
    print(f"최종 Test Accuracy: {test_acc:.2f}%")
    print(f"{'='*60}")
    
    # 분류 리포트
    print("\n📊 분류 리포트:")
    print(classification_report(
        test_labels, test_preds,
        target_names=['Normal (NM)', 'Parkinson (PD)', 'Arthritis (KOA)']
    ))
    
    print("\n📈 혼동 행렬:")
    cm = confusion_matrix(test_labels, test_preds)
    print("        NM   PD  KOA")
    for i, row in enumerate(cm):
        label = ['NM ', 'PD ', 'KOA'][i]
        print(f"{label}  {row}")
    
    print("\n✅ 모든 작업 완료!")
    print(f"모델 저장: best_gait_model.pth")


if __name__ == "__main__":
    main()