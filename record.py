import cv2
import os
from pathlib import Path

class VideoRecorder:
    
    def __init__(self):
        pass
    
    def record_video(self, duration=10, output_path='recorded_video.mp4'):
        # 웹캠 열기
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("카메라를 열 수 없습니다.")
            return False
        
        # 비디오 설정
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        fps = 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        print(f"{duration}초 동안 녹화합니다.")
        print("카메라에서 2-3m 떨어져서 전신이 보이도록 서주세요.")
        print("준비되면 카운트다운이 시작됩니다.\n")
        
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
            
            # 녹화 중 표시 (빨간 원)
            cv2.circle(frame, (width - 30, 30), 10, (0, 0, 255), -1)
            
            out.write(frame)
            cv2.imshow('Recording', frame)
            frame_count += 1
            
            # q키로 중단 가능
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("녹화 중단됨")
                break
        
        cap.release()
        out.release()
        cv2.destroyAllWindows()
        
        print(f"녹화 완료: {output_path} ({frame_count} 프레임)")
        return frame_count > 0
    
    def play_video(self, video_path):
        # 녹화된 영상 재생
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"영상을 열 수 없습니다: {video_path}")
            return False
        
        print("재생 중... (Space: 일시정지, Q: 종료)")
        
        paused = False
        
        while cap.isOpened():
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    break
                
                cv2.imshow('Playback', frame)
            
            key = cv2.waitKey(30) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord(' '):
                paused = not paused
        
        cap.release()
        cv2.destroyAllWindows()
        return True


if __name__ == "__main__":
    recorder = VideoRecorder()
    
    print("=" * 60)
    print("보행 영상 녹화 프로그램")
    print("=" * 60)
    
    # 저장 폴더 생성
    output_dir = 'recorded_videos'
    os.makedirs(output_dir, exist_ok=True)
    
    while True:
        print("\n[녹화 시작]")
        input("준비되면 Enter를 누르세요...")
        
        # 파일명 생성 (타임스탬프)
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        video_path = os.path.join(output_dir, f'gait_{timestamp}.mp4')
        
        # 녹화
        success = recorder.record_video(duration=10, output_path=video_path)
        
        if not success:
            print("녹화 실패. 다시 시도하세요.")
            continue
        
        # 재생 확인
        print("\n[녹화 확인]")
        recorder.play_video(video_path)
        
        # 만족 여부 확인
        response = input("\n녹화 결과가 만족스러운가요? (y/n): ").lower()
        
        if response == 'y':
            print(f"\n녹화 완료! 파일: {video_path}")
            
            # 추가 녹화 여부
            more = input("추가로 녹화하시겠습니까? (y/n): ").lower()
            if more != 'y':
                break
        else:
            # 불만족시 파일 삭제
            if Path(video_path).exists():
                Path(video_path).unlink()
                print("파일이 삭제되었습니다. 다시 녹화합니다.")
    
    print("\n" + "=" * 60)
    print("녹화 완료!")
    print(f"저장 위치: {output_dir}/")
    print(f"\n이제 predict.py로 예측할 수 있습니다:")
    print(f"python predict.py {video_path}")
    print("=" * 60)