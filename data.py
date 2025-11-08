import os
import cv2
import mediapipe as mp
import numpy as np
import json
import pandas as pd
from tqdm import tqdm
from datetime import datetime

class GaitAnalyzer:
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=0.3,
            min_tracking_confidence=0.3
        )
    
    # 영상에서 키포인트 추출
    def extract_keypoints(self, video_path):
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            return None, 0
        
        keypoints_data = {
            'video_info': {
                'path': video_path,
                'fps': cap.get(cv2.CAP_PROP_FPS),
                'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                'timestamp': datetime.now().isoformat()
            },
            'frames': []
        }
        
        frame_idx = 0
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.pose.process(image_rgb)
            
            frame_data = {'frame_idx': frame_idx, 'landmarks': None}
            
            if results.pose_landmarks:
                landmarks = []
                for idx, landmark in enumerate(results.pose_landmarks.landmark):
                    landmarks.append({
                        'id': idx,
                        'name': self.mp_pose.PoseLandmark(idx).name,
                        'x': landmark.x,
                        'y': landmark.y,
                        'z': landmark.z,
                        'visibility': landmark.visibility
                    })
                frame_data['landmarks'] = landmarks
            
            keypoints_data['frames'].append(frame_data)
            frame_idx += 1
        
        cap.release()
        
        # 감지율 계산
        detected_frames = sum(1 for f in keypoints_data['frames'] if f['landmarks'] is not None)
        total_frames = len(keypoints_data['frames'])
        detection_rate = (detected_frames / total_frames) * 100 if total_frames > 0 else 0
        
        return keypoints_data, detection_rate
    
    # 키포인트 저장
    def save_keypoints(self, keypoints_data, output_path):
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(keypoints_data, f, indent=2, ensure_ascii=False)

# 키포인트 데이터 전처리
class KeypointsProcessor:
    IMPORTANT_JOINTS = {
        'nose': 0,
        'left_shoulder': 11,
        'right_shoulder': 12,
        'left_elbow': 13,
        'right_elbow': 14,
        'left_wrist': 15,
        'right_wrist': 16,
        'left_hip': 23,
        'right_hip': 24,
        'left_knee': 25,
        'right_knee': 26,
        'left_ankle': 27,
        'right_ankle': 28,
    }
    
    def __init__(self):
        self.joint_indices = list(self.IMPORTANT_JOINTS.values())
    
    def load_keypoints(self, json_path):
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data
    
    def extract_sequence(self, keypoints_data):
        sequence = []
        
        for frame_data in keypoints_data['frames']:
            if frame_data['landmarks'] is None:
                if len(sequence) > 0:
                    sequence.append(sequence[-1])
                else:
                    sequence.append(np.zeros((len(self.joint_indices), 3)))
                continue
            
            frame_joints = []
            landmarks = frame_data['landmarks']
            
            for joint_idx in self.joint_indices:
                landmark = landmarks[joint_idx]
                frame_joints.append([landmark['x'], landmark['y'], landmark['z']])
            
            sequence.append(np.array(frame_joints))
        
        return np.array(sequence)
    
    def normalize_sequence(self, sequence):
        left_hip_idx = self.joint_indices.index(self.IMPORTANT_JOINTS['left_hip'])
        right_hip_idx = self.joint_indices.index(self.IMPORTANT_JOINTS['right_hip'])
        
        hip_center = (sequence[:, left_hip_idx, :] + sequence[:, right_hip_idx, :]) / 2
        normalized = sequence - hip_center[:, np.newaxis, :]
        
        left_shoulder_idx = self.joint_indices.index(self.IMPORTANT_JOINTS['left_shoulder'])
        right_shoulder_idx = self.joint_indices.index(self.IMPORTANT_JOINTS['right_shoulder'])
        
        shoulder_widths = np.linalg.norm(
            sequence[:, left_shoulder_idx, :] - sequence[:, right_shoulder_idx, :],
            axis=1
        )
        avg_shoulder_width = np.mean(shoulder_widths)
        
        if avg_shoulder_width > 0:
            normalized = normalized / avg_shoulder_width
        
        return normalized
    
    def extract_features(self, sequence):
        # 좌표 flatten
        coords = sequence.reshape(sequence.shape[0], -1)
        
        # 속도
        velocities = np.diff(sequence, axis=0)
        velocities = np.vstack([np.zeros((1, velocities.shape[1], 3)), velocities])
        velocity_magnitudes = np.linalg.norm(velocities, axis=2)
        
        # 모든 특징 결합
        features = np.concatenate([coords, velocity_magnitudes], axis=1)
        
        return features
    
    def process_video(self, json_path):
        keypoints_data = self.load_keypoints(json_path)
        sequence = self.extract_sequence(keypoints_data)
        normalized = self.normalize_sequence(sequence)
        features = self.extract_features(normalized)
        
        return features

# 전체 데이터셋 전처리 (중단 후 이어서 가능 기능 추가 버전)
class DatasetPreprocessor:
    def __init__(self, dataset_root):
        self.dataset_root = dataset_root
        self.analyzer = GaitAnalyzer()
        self.processor = KeypointsProcessor()
        
        # 레이블 매핑
        self.label_map = {
            'NM': 0,   # 정상
            'PD': 1,   # 파킨슨
            'KOA': 2   # 관절염
        }
    
    # 데이터셋 전체 스캔
    def scan_dataset(self):
        video_list = []
        
        videos_dir = os.path.join(self.dataset_root, 'videos')
        
        for label_name in ['NM', 'PD', 'KOA']:
            label_dir = os.path.join(videos_dir, label_name)
            
            if not os.path.exists(label_dir):
                continue
            
            # 하위 폴더 탐색
            for root, dirs, files in os.walk(label_dir):
                for file in files:
                    if file.lower().endswith(('.mov', '.mp4', '.avi')):
                        video_path = os.path.join(root, file)
                        video_list.append({
                            'video_path': video_path,
                            'video_name': file,
                            'label_name': label_name,
                            'label': self.label_map[label_name]
                        })
        
        print(f"총 {len(video_list)}개 영상 발견")
        for label_name, label in self.label_map.items():
            count = sum(1 for v in video_list if v['label'] == label)
            print(f"  - {label_name}: {count}개")
        
        return video_list
    
    # 전체 영상 전처리 ( 중단 시 이어서 가능 기능)
    def preprocess_all(self, output_dir='preprocessed_data', min_detection_rate=50):
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'keypoints'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'features'), exist_ok=True)
        
        # 이미 처리된 파일 확인
        processed_csv = os.path.join(output_dir, 'processed_list.csv')
        if os.path.exists(processed_csv):
            already_processed_df = pd.read_csv(processed_csv)
            processed_names = set(already_processed_df['base_name'].values)
            print(f"이미 처리된 영상: {len(processed_names)}개 (스킵됨)")
            processed_data = already_processed_df.to_dict('records')
        else:
            processed_names = set()
            processed_data = []
        
        failed_csv = os.path.join(output_dir, 'failed_list.csv')
        if os.path.exists(failed_csv):
            failed_df = pd.read_csv(failed_csv)
            failed_videos = failed_df.to_dict('records')
        else:
            failed_videos = []
        
        # 데이터셋 스캔
        video_list = self.scan_dataset()
        
        # 처리할 영상만 필터링
        videos_to_process = [v for v in video_list 
                            if os.path.splitext(v['video_name'])[0] not in processed_names]
        
        print(f"\n{'='*60}")
        print(f"전처리 시작 (남은 영상: {len(videos_to_process)}개)")
        print(f"{'='*60}\n")
        
        if len(videos_to_process) == 0:
            print("모든 영상이 이미 처리되었습니다")
            return pd.DataFrame(processed_data)
        
        for idx, video_info in enumerate(tqdm(videos_to_process, desc="전처리 진행")):
            video_path = video_info['video_path']
            video_name = video_info['video_name']
            label = video_info['label']
            
            base_name = os.path.splitext(video_name)[0]
            
            try:
                # 키포인트 추출
                keypoints_data, detection_rate = self.analyzer.extract_keypoints(video_path)
                
                if keypoints_data is None:
                    failed_videos.append({
                        'video_name': video_name,
                        'reason': 'Failed to open video'
                    })
                    pd.DataFrame(failed_videos).to_csv(failed_csv, index=False)
                    continue
                
                if detection_rate < min_detection_rate:
                    failed_videos.append({
                        'video_name': video_name,
                        'reason': f'Low detection rate ({detection_rate:.1f}%)'
                    })
                    pd.DataFrame(failed_videos).to_csv(failed_csv, index=False)
                    continue
                
                # 키포인트 저장
                keypoints_path = os.path.join(output_dir, 'keypoints', f'{base_name}.json')
                self.analyzer.save_keypoints(keypoints_data, keypoints_path)
                
                # 특징 추출
                features = self.processor.process_video(keypoints_path)
                
                # 특징 저장
                features_path = os.path.join(output_dir, 'features', f'{base_name}.npy')
                np.save(features_path, features)
                
                processed_data.append({
                    'video_name': video_name,
                    'base_name': base_name,
                    'keypoints_path': keypoints_path,
                    'features_path': features_path,
                    'label': label,
                    'label_name': video_info['label_name'],
                    'detection_rate': detection_rate,
                    'num_frames': len(keypoints_data['frames'])
                })
                
                # 진행상황 주기적으로 저장 (이어서 하기 기능, 5개마다)
                if len(processed_data) % 5 == 0:
                    pd.DataFrame(processed_data).to_csv(processed_csv, index=False)
                
            except Exception as e:
                failed_videos.append({
                    'video_name': video_name,
                    'reason': str(e)
                })
                pd.DataFrame(failed_videos).to_csv(failed_csv, index=False)
                print(f"\n {video_name} 처리 실패: {e}")
        
        # 최종 저장
        processed_df = pd.DataFrame(processed_data)
        processed_df.to_csv(processed_csv, index=False)
        
        if failed_videos:
            pd.DataFrame(failed_videos).to_csv(failed_csv, index=False)
        
        # 통계 출력
        print(f"\n{'='*60}")
        print("전처리 완료")
        print(f"{'='*60}")
        print(f"성공: {len(processed_data)}개")
        print(f"실패: {len(failed_videos)}개")
        
        if len(processed_data) > 0:
            print(f"\n클래스별 분포:")
            for label_name, label in self.label_map.items():
                count = len(processed_df[processed_df['label'] == label])
                print(f"  - {label_name}: {count}개")
            
            print(f"\n평균 감지율: {processed_df['detection_rate'].mean():.1f}%")
            print(f"평균 프레임 수: {processed_df['num_frames'].mean():.0f}")
        
        return processed_df


# 실행
if __name__ == "__main__":
    # 데이터셋 루트 경로
    dataset_root = './dataset'
    
    preprocessor = DatasetPreprocessor(dataset_root)
    processed_df = preprocessor.preprocess_all(
        output_dir='preprocessed_data',
        min_detection_rate=50
    )
    
    print(f"\n전처리 완료 preprocessed_data 폴더 확인하여 전처리 작업 확인")