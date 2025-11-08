import cv2
import mediapipe as mp
import numpy as np
import json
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
    
    def record_only(self, duration=10, output_path='walking.mp4'):
        """순수 녹화만 (스켈레톤 없이)"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ 카메라를 열 수 없습니다.")
            return False
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        fps = 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        print(f"\n📹 {duration}초 녹화 준비")
        print("💡 팁:")
        print("  - 카메라에서 2~3m 떨어지세요")
        print("  - 전신이 다 나오게 하세요")
        print("  - 자연스럽게 걸으세요\n")
        
        # 3초 카운트다운
        for i in range(3, 0, -1):
            ret, frame = cap.read()
            if ret:
                cv2.putText(frame, f"Starting in {i}...", 
                           (width//2 - 100, height//2), 
                           cv2.FONT_HERSHEY_SIMPLEX, 
                           2, (0, 0, 255), 3)
                cv2.imshow('Recording', frame)
                cv2.waitKey(1000)
        
        frame_count = 0
        max_frames = duration * fps
        
        print("녹화 시작!")
        
        while frame_count < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            
            # 남은 시간 표시
            remaining = int((max_frames - frame_count) / fps)
            cv2.putText(frame, f"REC {remaining}s", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                       1, (0, 0, 255), 2)
            
            # 녹화 표시 (빨간 원)
            cv2.circle(frame, (width - 30, 30), 10, (0, 0, 255), -1)
            
            out.write(frame)
            cv2.imshow('Recording', frame)
            frame_count += 1
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("녹화 중단됨")
                break
        
        cap.release()
        out.release()
        cv2.destroyAllWindows()
        
        print(f"✅ 녹화 완료: {output_path} ({frame_count} 프레임)")
        return frame_count > 0
    
    def play_video(self, video_path):
        """녹화된 영상 재생"""
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"❌ 영상을 열 수 없습니다: {video_path}")
            return False
        
        print(f"\n재생 중... (Space: 일시정지, Q: 종료)")
        
        paused = False
        
        while cap.isOpened():
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    break
                
                cv2.imshow('Playback - Check your recording', frame)
            
            key = cv2.waitKey(30) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord(' '):
                paused = not paused
        
        cap.release()
        cv2.destroyAllWindows()
        return True
    
    def extract_keypoints(self, video_path):
        """녹화된 영상에서 키포인트 추출"""
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"❌ 영상을 열 수 없습니다: {video_path}")
            return None
        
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
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"\n🔍 키포인트 추출 중...")
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # RGB 변환 및 포즈 감지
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
            
            # 진행률 표시
            if frame_idx % 30 == 0:
                progress = (frame_idx / total_frames) * 100
                print(f"  진행률: {progress:.1f}% ({frame_idx}/{total_frames} 프레임)")
        
        cap.release()
        
        # 통계
        detected_frames = sum(1 for f in keypoints_data['frames'] if f['landmarks'] is not None)
        detection_rate = (detected_frames / total_frames) * 100 if total_frames > 0 else 0
        
        print(f"\n✅ 키포인트 추출 완료")
        print(f"  - 전체 프레임: {total_frames}")
        print(f"  - 감지된 프레임: {detected_frames} ({detection_rate:.1f}%)")
        
        if detection_rate < 70:
            print(f"  ⚠️  감지율이 낮습니다. 재녹화를 권장합니다.")
        elif detection_rate >= 90:
            print(f"  ✨ 감지율이 우수합니다!")
        
        return keypoints_data
    
    def create_skeleton_video(self, video_path, output_path='skeleton_overlay.mp4'):
        """스켈레톤 오버레이된 영상 생성"""
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"❌ 영상을 열 수 없습니다: {video_path}")
            return False
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_idx = 0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        detected_count = 0
        
        print(f"\n🎨 스켈레톤 오버레이 영상 생성 중...")
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # MediaPipe 분석
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.pose.process(image_rgb)
            
            # 스켈레톤 그리기
            if results.pose_landmarks:
                self.mp_drawing.draw_landmarks(
                    frame,
                    results.pose_landmarks,
                    self.mp_pose.POSE_CONNECTIONS,
                    self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),
                    self.mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2)
                )
                detected_count += 1
                
                # 감지 성공 표시
                cv2.putText(frame, "DETECTED", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                           0.7, (0, 255, 0), 2)
            else:
                cv2.putText(frame, "NOT DETECTED", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                           0.7, (0, 0, 255), 2)
            
            out.write(frame)
            frame_idx += 1
            
            # 진행률 표시
            if frame_idx % 30 == 0:
                progress = (frame_idx / total_frames) * 100
                print(f"  진행률: {progress:.1f}% ({frame_idx}/{total_frames} 프레임)")
        
        cap.release()
        out.release()
        
        detection_rate = (detected_count / total_frames) * 100 if total_frames > 0 else 0
        print(f"\n✅ 스켈레톤 영상 생성 완료: {output_path}")
        print(f"  - 감지율: {detection_rate:.1f}%")
        
        return True
    
    def save_keypoints(self, keypoints_data, output_path='keypoints.json'):
        """키포인트 데이터를 JSON으로 저장"""
        if keypoints_data is None:
            print("❌ 저장할 데이터가 없습니다.")
            return False
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(keypoints_data, f, indent=2, ensure_ascii=False)
        print(f"✅ 저장 완료: {output_path}")
        return True

# 사용 예시
if __name__ == "__main__":
    analyzer = GaitAnalyzer()
    
    print("=" * 60)
    print("보행 분석 전처리 시스템 (녹화 후 분석 방식)")
    print("=" * 60)
    
    # 1단계: 녹화
    while True:
        print("\n[1단계] 영상 녹화")
        input("준비되면 Enter를 누르세요...")
        
        video_path = 'walking.mp4'
        success = analyzer.record_only(duration=10, output_path=video_path)
        
        if not success:
            print("녹화 실패. 다시 시도하세요.")
            continue
        
        # 2단계: 재생 확인
        print("\n[2단계] 녹화 확인")
        analyzer.play_video(video_path)
        
        response = input("\n녹화 결과가 만족스러운가요? (y/n): ").lower()
        
        if response == 'y':
            break
        else:
            print("다시 녹화합니다...\n")
    
    # 3단계: 키포인트 추출
    print("\n[3단계] 키포인트 추출")
    keypoints_data = analyzer.extract_keypoints(video_path)
    
    if keypoints_data:
        # 4단계: 데이터 저장
        print("\n[4단계] 데이터 저장")
        analyzer.save_keypoints(keypoints_data, 'keypoints.json')
        
        # 5단계: 스켈레톤 오버레이 영상 생성 (선택사항)
        response = input("\n스켈레톤 오버레이 영상을 생성할까요? (y/n): ").lower()
        if response == 'y':
            print("\n[5단계] 스켈레톤 영상 생성")
            analyzer.create_skeleton_video(video_path, 'skeleton_overlay.mp4')
        
        print("\n" + "=" * 60)
        print("✅ 전처리 파이프라인 완료!")
        print("=" * 60)
        print("생성된 파일:")
        print(f"  - walking.mp4 (원본 영상)")
        print(f"  - keypoints.json (추출된 키포인트)")
        if response == 'y':
            print(f"  - skeleton_overlay.mp4 (스켈레톤 오버레이)")
    else:
        print("\n❌ 키포인트 추출 실패")