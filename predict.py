import torch
import torch.nn as nn
import numpy as np
import json
from pathlib import Path

# 앞서 만든 클래스들 import (같은 구조 사용)
from data import GaitAnalyzer, KeypointsProcessor

# 모델 구조 (train.py와 동일)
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

# 학습된 모델로 예측
class GaitPredictor:
    def __init__(self, model_path='best_gait_model.pth', device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.analyzer = GaitAnalyzer()
        self.processor = KeypointsProcessor()
        
        # 레이블 매핑
        self.label_names = {
            0: 'Normal (정상)',
            1: 'Parkinson (파킨슨)',
            2: 'Arthritis (관절염)'
        }
        
        # 모델 로드
        print(f"모델 로딩 중 ({model_path})")
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # 입력 차원 추론 (학습 데이터에서)
        self.input_dim = self._get_input_dim()
        
        # 모델 생성 및 가중치 로드
        self.model = GaitClassifier(
            input_dim=self.input_dim,
            hidden_dim=128,
            num_layers=2,
            num_classes=3,
            dropout=0.3
        )
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        print(f"모델 로드 완료 (정확도: {checkpoint['accuracy']:.2f}%)")
        print(f"사용 장치: {self.device}\n")
    
    # 학습 데이터에서 특징 차원 추론
    def _get_input_dim(self):
        import pandas as pd
        train_csv = 'preprocessed_data/train.csv'
        
        if Path(train_csv).exists():
            df = pd.read_csv(train_csv)
            sample_feature = np.load(df.iloc[0]['features_path'])
            return sample_feature.shape[1]
        else:
            # 기본값 (13개 관절 * 3좌표 + 13개 속도 = 52)
            return 52
    
    # 영상 파일 예측
    def predict_video(self, video_path, max_len=300):
        print(f"{'='*60}")
        print(f"영상 분석 중: {video_path}")
        print(f"{'='*60}\n")
        
        # 1. 키포인트 추출
        print("[1단계] 키포인트 추출 진행")
        keypoints_data, detection_rate = self.analyzer.extract_keypoints(video_path)
        
        if keypoints_data is None:
            print("영상을 확인할 수 없습니니다.")
            return None
        
        print(f"감지율: {detection_rate:.1f}%")
        
        if detection_rate < 50:
            print("감지율이 낮습니다. 결과가 부정확할 수 있습니다.")
        
        # 임시 JSON 저장
        temp_json = 'temp_keypoints.json'
        self.analyzer.save_keypoints(keypoints_data, temp_json)
        
        # 2. 특징 추출
        print("\n[2단계] 특징 추출 진행")
        features = self.processor.process_video(temp_json)
        print(f"  - 특징 shape: {features.shape}")
        
        # 3. 시퀀스 길이 맞추기
        if len(features) < max_len:
            pad_len = max_len - len(features)
            features = np.vstack([features, np.zeros((pad_len, features.shape[1]))])
        else:
            features = features[:max_len]
        
        # 4. 텐서 변환
        features_tensor = torch.FloatTensor(features).unsqueeze(0)  # (1, seq_len, feature_dim)
        features_tensor = features_tensor.to(self.device)
        
        # 5. 예측
        print("\n[3단계] 질병 예측 진행")
        with torch.no_grad():
            outputs = self.model(features_tensor)
            probabilities = torch.softmax(outputs, dim=1).cpu().numpy()[0]
            predicted_class = outputs.argmax(1).item()
        
        # 결과 정리
        result = {
            'predicted_class': predicted_class,
            'predicted_label': self.label_names[predicted_class],
            'probabilities': {
                self.label_names[i]: float(prob) 
                for i, prob in enumerate(probabilities)
            },
            'detection_rate': detection_rate
        }
        
        # 임시 파일 삭제
        Path(temp_json).unlink(missing_ok=True)
        
        return result
    
    # 결과 출력
    def print_result(self, result):
        if result is None:
            return
        
        print(f"\n{'='*60}")
        print("예측 결과")
        print(f"{'='*60}")
        
        print(f"\n예측: {result['predicted_label']}")
        print(f"\n확률 분포:")
        for label, prob in result['probabilities'].items():
            bar_length = int(prob * 40)
            bar = '█' * bar_length + '░' * (40 - bar_length)
            print(f"  {label:20s} {bar} {prob*100:5.1f}%")
        
        print(f"\n감지율: {result['detection_rate']:.1f}%")
        
        # 신뢰도 평가
        max_prob = max(result['probabilities'].values())
        if max_prob > 0.8:
            confidence = "높음"
            emoji = "✅"
        elif max_prob > 0.6:
            confidence = "중간"
            emoji = "⚠️"
        else:
            confidence = "낮음"
            emoji = "❌"
        
        print(f"\n{emoji} 신뢰도: {confidence} ({max_prob*100:.1f}%)")
        print(f"{'='*60}\n")

# 실행
def main():
    import sys
    
    print("=" * 60)
    print("보행 질병 예측 시스템")
    print("=" * 60)
    
    # 예측기 생성
    try:
        predictor = GaitPredictor(
            model_path='best_gait_model.pth',
            device='cuda'  # 또는 'cpu'
        )
    except FileNotFoundError:
        print("모델 파일(best_gait_model.pth)을 찾을 수 없습니다.")
        print("먼저 train.py로 모델을 학습하세요.")
        return
    
    # 명령줄 인자로 영상 경로 받기
    if len(sys.argv) > 1:
        video_path = sys.argv[1]
    else:
        # 기본 경로
        video_path = input("\n분석할 영상 경로를 입력하세요: ").strip()
    
    if not Path(video_path).exists():
        print(f"영상 파일을 찾을 수 없습니다: {video_path}")
        return
    
    # 예측
    result = predictor.predict_video(video_path)
    
    # 결과 출력
    predictor.print_result(result)
    
    # 결과 JSON 저장 (선택사항)
    save_result = input("결과를 JSON 파일로 저장하시겠습니까? (y/n): ").lower()
    if save_result == 'y':
        import json
        output_path = 'prediction_result.json'
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"결과 저장: {output_path}")


if __name__ == "__main__":
    main()