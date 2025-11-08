import cv2
import mediapipe as mp
import numpy as np
import json
from datetime import datetime

class GaitAnalyzer:
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        
        # 파라미터 최적화
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,  # 비디오 모드
            model_complexity=1,  # 0(가벼움), 1(중간), 2(정확함) - 1이 균형 좋음
            smooth_landmarks=True,  # 랜드마크 스무딩
            enable_segmentation=False,
            min_detection_confidence=0.3,  # 낮춤 (0.5 → 0.3)
            min_tracking_confidence=0.3   # 낮춤 (0.5 → 0.3)
        )
        
        self.last_landmarks = None  # 이전 프레임 저장
        self.missing_frames = 0
        
    def record_with_skeleton(self, duration=10, output_path='walking.mp4'):
        """실시간 스켈레톤 보면서 녹화 + 개선된 피드백"""
        cap = cv2.VideoCapture(0)
        
        # 비디오 설정
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        fps = 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        print(f"\n📹 {duration}초 녹화 시작!")
        print("💡 팁:")
        print("  - 카메라에서 2~3m 떨어지세요")
        print("  - 전신이 다 나오게 하세요")
        print("  - 천천히 자연스럽게 걸으세요")
        print("  - 'q' 키로 중단 가능\n")
        
        # 3초 카운트다운
        for i in range(3, 0, -1):
            ret, frame = cap.read()
            if ret:
                # 가이드 박스 그리기
                guide_x1, guide_y1 = int(width * 0.3), int(height * 0.1)
                guide_x2, guide_y2 = int(width * 0.7), int(height * 0.9)
                cv2.rectangle(frame, (guide_x1, guide_y1), (guide_x2, guide_y2), 
                             (0, 255, 0), 2)
                cv2.putText(frame, "Stay in this area", 
                           (guide_x1, guide_y1 - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                cv2.putText(frame, f"Starting in {i}...", 
                           (width//2 - 100, height//2), 
                           cv2.FONT_HERSHEY_SIMPLEX, 
                           2, (0, 0, 255), 3)
                cv2.imshow('Recording', frame)
                cv2.waitKey(1000)
        
        frame_count = 0
        max_frames = duration * fps
        detected_count = 0
        missing_streak = 0
        
        while frame_count < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            
            # MediaPipe로 스켈레톤 감지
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
                self.last_landmarks = results.pose_landmarks
                detected_count += 1
                missing_streak = 0
                
                # 감지 성공 표시
                cv2.putText(frame, "DETECTED", 
                           (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 
                           0.7, (0, 255, 0), 2)
            else:
                missing_streak += 1
                
                # 이전 프레임 스켈레톤 반투명으로 표시 (참고용)
                if self.last_landmarks and missing_streak < 10:
                    overlay = frame.copy()
                    self.mp_drawing.draw_landmarks(
                        overlay,
                        self.last_landmarks,
                        self.mp_pose.POSE_CONNECTIONS,
                        self.mp_drawing.DrawingSpec(color=(128, 128, 128), thickness=1, circle_radius=2),
                        self.mp_drawing.DrawingSpec(color=(128, 128, 128), thickness=1)
                    )
                    cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
                
                # 경고 메시지
                cv2.putText(frame, "NOT DETECTED!", 
                           (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 
                           0.7, (0, 0, 255), 2)
                
                if missing_streak > 15:
                    cv2.putText(frame, "Move closer to camera", 
                               (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 
                               0.6, (0, 165, 255), 2)
            
            # 남은 시간 표시
            remaining = int((max_frames - frame_count) / fps)
            cv2.putText(frame, f"REC {remaining}s", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                       1, (0, 0, 255), 2)
            
            # 감지율 실시간 표시
            if frame_count > 0:
                detection_rate = (detected_count / frame_count) * 100
                color = (0, 255, 0) if detection_rate > 80 else (0, 165, 255) if detection_rate > 50 else (0, 0, 255)
                cv2.putText(frame, f"Detection: {detection_rate:.0f}%", 
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 
                           0.7, color, 2)
            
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
        
        # 최종 통계
        final_detection_rate = (detected_count / frame_count) * 100 if frame_count > 0 else 0
        print(f"\n✅ 녹화 완료: {output_path}")
        print(f"   - 전체 프레임: {frame_count}")
        print(f"   - 감지된 프레임: {detected_count} ({final_detection_rate:.1f}%)")
        
        if final_detection_rate < 70:
            print(f"   ⚠️ 감지율이 낮습니다. 다시 녹화를 권장합니다.")
        
        return frame_count > 0, final_detection_rate
    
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
        """영상에서 스켈레톤 키포인트 추출 + 보간"""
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
        
        print(f"\n키포인트 추출 중...")
        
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
            
            if frame_idx % 30 == 0:
                progress = (frame_idx / total_frames) * 100
                print(f"  진행률: {progress:.1f}% ({frame_idx}/{total_frames} 프레임)")
        
        cap.release()
        
        # 통계
        detected_frames = sum(1 for f in keypoints_data['frames'] if f['landmarks'] is not None)
        detection_rate = (detected_frames / total_frames) * 100
        
        print(f"\n✅ 키포인트 추출 완료")
        print(f"  - 전체 프레임: {total_frames}")
        print(f"  - 감지된 프레임: {detected_frames} ({detection_rate:.1f}%)")
        
        if detection_rate < 70:
            print(f"  ⚠️ 감지율이 낮습니다. 재녹화를 권장합니다.")
        
        return keypoints_data
    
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
    print("보행 분석 전처리 시스템 (개선 버전)")
    print("=" * 60)
    
    while True:
        print("\n[1단계] 영상 녹화")
        print("준비사항:")
        print("  ✓ 카메라에서 2~3m 떨어지기")
        print("  ✓ 전신이 화면에 나오는지 확인")
        print("  ✓ 조명 충분한지 확인")
        input("\n준비되면 Enter를 누르세요...")
        
        video_path = 'walking.mp4'
        success, detection_rate = analyzer.record_with_skeleton(duration=10, output_path=video_path)
        
        if not success:
            print("녹화 실패. 다시 시도하세요.")
            continue
        
        # 자동 재녹화 제안
        if detection_rate < 70:
            retry = input(f"\n감지율이 {detection_rate:.0f}%로 낮습니다. 다시 녹화할까요? (y/n): ").lower()
            if retry == 'y':
                continue
        
        # 재생 확인
        print("\n[2단계] 녹화 확인")
        analyzer.play_video(video_path)
        
        response = input("\n녹화 결과가 만족스러운가요? (y/n): ").lower()
        
        if response == 'y':
            break
        else:
            print("다시 녹화합니다...\n")
    
    # 키포인트 추출
    print("\n[3단계] 키포인트 추출")
    keypoints_data = analyzer.extract_keypoints(video_path)
    
    if keypoints_data:
        print("\n[4단계] 데이터 저장")
        analyzer.save_keypoints(keypoints_data, 'keypoints.json')
        
        print("\n" + "=" * 60)
        print("✅ 전처리 파이프라인 완료!")
        print("=" * 60)
        print(f"생성된 파일:")
        print(f"  - {video_path} (원본 영상)")
        print(f"  - keypoints.json (추출된 키포인트)")
    else:
        print("\n❌ 키포인트 추출 실패")