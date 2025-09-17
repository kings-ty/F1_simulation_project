import cv2
import numpy as np
import os
from ultralytics import YOLO
import matplotlib.pyplot as plt
import time

class F1VideoAnalyzer:
    def __init__(self):
        self.model = None
        self.video_path = None
        self.cars_history = []
        
    def setup_vehicle_detection(self):
        """YOLO 모델 설정 (차량 감지용)"""
        try:
            # YOLOv8 사용 (처음 실행시 자동 다운로드)
            self.model = YOLO('yolov8n.pt')  # nano 버전 (빠름)
            print("YOLO 모델 로드 완료")
            return True
        except Exception as e:
            print(f"YOLO 모델 로드 실패: {e}")
            return False
    
    def detect_f1_cars(self, frame):
        """프레임에서 F1 차량 감지"""
        if self.model is None:
            return []
            
        results = self.model(frame, verbose=False)
        cars = []
        
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # 클래스 확인 (2=car, 5=bus, 7=truck 등을 모두 차량으로 간주)
                    class_id = int(box.cls)
                    if class_id in [2, 5, 7]:  # 차량 관련 클래스들
                        x1, y1, x2, y2 = box.xyxy[0]
                        confidence = box.conf[0]
                        
                        if confidence > 0.3:  # 신뢰도 30% 이상
                            cars.append({
                                'bbox': [int(x1), int(y1), int(x2), int(y2)],
                                'confidence': float(confidence),
                                'center': [int((x1 + x2) / 2), int((y1 + y2) / 2)]
                            })
        return cars
    
    def track_cars_between_frames(self, current_cars, previous_cars, max_distance=100):
        """프레임 간 차량 추적 (간단한 거리 기반 매칭)"""
        if not previous_cars:
            return list(range(len(current_cars)))
        
        tracked_cars = []
        used_prev_indices = set()
        
        for curr_car in current_cars:
            curr_center = curr_car['center']
            best_match_idx = -1
            best_distance = float('inf')
            
            for prev_idx, prev_car in enumerate(previous_cars):
                if prev_idx in used_prev_indices:
                    continue
                    
                prev_center = prev_car['center']
                distance = np.sqrt((curr_center[0] - prev_center[0])**2 + 
                                 (curr_center[1] - prev_center[1])**2)
                
                if distance < max_distance and distance < best_distance:
                    best_distance = distance
                    best_match_idx = prev_idx
            
            if best_match_idx != -1:
                tracked_cars.append(best_match_idx)
                used_prev_indices.add(best_match_idx)
            else:
                tracked_cars.append(-1)  # 새로운 차량
        
        return tracked_cars
    
    def calculate_speed_kmh(self, car_positions, fps=30, pixel_to_meter=0.1):
        """차량 속도 계산 (km/h 단위로 근사)"""
        if len(car_positions) < 2:
            return 0
            
        pos1 = car_positions[-2]['center']
        pos2 = car_positions[-1]['center']
        
        # 픽셀 거리 계산
        dx = pos2[0] - pos1[0]
        dy = pos2[1] - pos1[1]
        pixel_distance = np.sqrt(dx**2 + dy**2)
        
        # 미터로 변환 후 km/h로 계산
        meter_distance = pixel_distance * pixel_to_meter
        speed_ms = meter_distance * fps
        speed_kmh = speed_ms * 3.6
        
        return speed_kmh
    
    def analyze_racing_line(self, car_tracks, min_track_length=10):
        """레이싱 라인 분석"""
        racing_lines = []
        
        for track in car_tracks:
            if len(track) >= min_track_length:
                line_points = [car['center'] for car in track]
                racing_lines.append(line_points)
        
        return racing_lines
    
    def draw_analysis_overlay(self, frame, cars, car_tracks, frame_info):
        """분석 결과를 프레임에 오버레이"""
        display_frame = frame.copy()
        
        # 차량 바운딩 박스 및 정보 표시
        for i, car in enumerate(cars):
            bbox = car['bbox']
            conf = car['confidence']
            center = car['center']
            
            # 바운딩 박스
            cv2.rectangle(display_frame, 
                         (bbox[0], bbox[1]), (bbox[2], bbox[3]), 
                         (0, 255, 0), 2)
            
            # 중심점
            cv2.circle(display_frame, tuple(center), 5, (255, 0, 0), -1)
            
            # 차량 ID 및 신뢰도
            cv2.putText(display_frame, f'Car {i+1}: {conf:.2f}', 
                       (bbox[0], bbox[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.5, (255, 255, 0), 1)
            
            # 속도 표시 (추적 데이터가 있는 경우)
            if len(car_tracks) > i and len(car_tracks[i]) >= 2:
                speed = self.calculate_speed_kmh(car_tracks[i][-10:])  # 최근 10프레임 기준
                cv2.putText(display_frame, f'{speed:.0f} km/h', 
                           (bbox[0], bbox[3]+20), cv2.FONT_HERSHEY_SIMPLEX, 
                           0.5, (0, 255, 255), 1)
        
        # 레이싱 라인 그리기
        racing_lines = self.analyze_racing_line(car_tracks)
        colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]
        
        for line_idx, line in enumerate(racing_lines):
            color = colors[line_idx % len(colors)]
            if len(line) > 1:
                for i in range(1, len(line)):
                    cv2.line(display_frame, tuple(line[i-1]), tuple(line[i]), color, 2)
        
        # 프레임 정보 표시
        info_y = 30
        for key, value in frame_info.items():
            cv2.putText(display_frame, f'{key}: {value}', 
                       (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.7, (255, 255, 255), 2)
            info_y += 30
        
        return display_frame
    
    def process_video(self, video_path, start_time=0, duration=60, output_video=None):
        """F1 동영상 메인 처리 함수"""
        self.video_path = video_path
        
        if not os.path.exists(video_path):
            print(f"비디오 파일을 찾을 수 없습니다: {video_path}")
            return
            
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("동영상을 열 수 없습니다")
            return
            
        # 비디오 정보
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"비디오 정보: {width}x{height}, {fps:.1f}fps, 총 {total_frames} 프레임")
        
        # 시작 위치로 이동
        start_frame = int(start_time * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        
        # 출력 비디오 설정 (선택사항)
        out = None
        if output_video:
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))
        
        # 추적 변수들
        car_tracks = []  # 각 차량의 위치 히스토리
        frame_count = 0
        max_frames = int(duration * fps) if duration > 0 else total_frames
        previous_cars = []
        
        print(f"분석 시작: {duration}초 동안 처리 (최대 {max_frames} 프레임)")
        
        start_time_processing = time.time()
        
        try:
            while frame_count < max_frames:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # 차량 감지
                current_cars = self.detect_f1_cars(frame)
                
                # 차량 추적
                if previous_cars:
                    track_indices = self.track_cars_between_frames(current_cars, previous_cars)
                    
                    # 추적 데이터 업데이트
                    new_car_tracks = [[] for _ in range(len(current_cars))]
                    for curr_idx, track_idx in enumerate(track_indices):
                        if track_idx >= 0 and track_idx < len(car_tracks):
                            new_car_tracks[curr_idx] = car_tracks[track_idx] + [current_cars[curr_idx]]
                        else:
                            new_car_tracks[curr_idx] = [current_cars[curr_idx]]
                    car_tracks = new_car_tracks
                else:
                    car_tracks = [[car] for car in current_cars]
                
                # 프레임 정보
                frame_info = {
                    'Frame': f'{frame_count}/{max_frames}',
                    'Cars': len(current_cars),
                    'Time': f'{frame_count/fps:.1f}s',
                    'FPS': f'{fps:.1f}'
                }
                
                # 분석 결과 오버레이
                display_frame = self.draw_analysis_overlay(frame, current_cars, car_tracks, frame_info)
                
                # 화면 표시
                cv2.imshow('F1 Video Analysis', display_frame)
                
                # 비디오 저장
                if out:
                    out.write(display_frame)
                
                # 이전 프레임 정보 저장
                previous_cars = current_cars
                frame_count += 1
                
                # 키 입력 처리
                key = cv2.waitKey(1) & 0xFF
                if key == 27:  # ESC
                    break
                elif key == ord('s'):  # 스크린샷
                    cv2.imwrite(f'f1_analysis_frame_{frame_count}.jpg', display_frame)
                    print(f"스크린샷 저장: f1_analysis_frame_{frame_count}.jpg")
                elif key == ord('p'):  # 일시정지
                    print("일시정지... 아무 키나 누르면 계속")
                    cv2.waitKey(0)
        
        except KeyboardInterrupt:
            print("사용자에 의해 중단됨")
        
        # 정리
        processing_time = time.time() - start_time_processing
        cap.release()
        if out:
            out.release()
        cv2.destroyAllWindows()
        
        # 분석 결과 보고서
        self.generate_analysis_report(car_tracks, frame_count, processing_time, fps)
    
    def generate_analysis_report(self, car_tracks, total_frames, processing_time, fps):
        """분석 결과 보고서 생성"""
        print("\n" + "="*50)
        print("🏎️  F1 비디오 분석 결과")
        print("="*50)
        
        print(f"📊 처리 통계:")
        print(f"   총 프레임: {total_frames}")
        print(f"   처리 시간: {processing_time:.1f}초")
        print(f"   처리 속도: {total_frames/processing_time:.1f} FPS")
        print(f"   실시간 비율: {(total_frames/processing_time)/fps:.1f}x")
        
        if car_tracks:
            print(f"\n🚗 차량 추적 결과:")
            print(f"   최대 동시 추적 차량: {len(car_tracks)}")
            
            for i, track in enumerate(car_tracks):
                if len(track) > 10:  # 최소 10프레임 이상 추적된 차량만
                    max_speed = max([self.calculate_speed_kmh(track[j:j+5]) 
                                   for j in range(len(track)-4)]) if len(track) > 4 else 0
                    print(f"   차량 {i+1}: {len(track)} 프레임 추적, 최대 속도 {max_speed:.0f} km/h")
        
        # 차량 수 변화 그래프
        car_counts = [len([t for t in car_tracks if len(t) > frame_idx]) 
                     for frame_idx in range(min(total_frames, 1000))]
        
        if len(car_counts) > 10:
            plt.figure(figsize=(12, 6))
            plt.plot(car_counts)
            plt.title('시간에 따른 감지된 차량 수')
            plt.xlabel('프레임')
            plt.ylabel('차량 수')
            plt.grid(True)
            plt.savefig('f1_analysis_report.png')
            plt.show()
            print(f"\n📈 분석 그래프 저장: f1_analysis_report.png")

# 메인 실행 함수
def main():
    analyzer = F1VideoAnalyzer()
    
    print("🏎️ F1 비디오 분석기")
    print("-" * 30)
    
    # YOLO 모델 설정
    print("YOLO 모델 로딩 중...")
    if not analyzer.setup_vehicle_detection():
        print("❌ YOLO 모델 설정 실패")
        return
    print("✅ YOLO 모델 로드 완료")
    
    # 비디오 파일 입력
    video_path = r"C:\Users\phot1\Downloads\racing-cam.webm"
    if not os.path.exists(video_path):
        print("❌ 파일이 존재하지 않습니다")
        return
    
    # 분석 옵션
    try:
        start_time = float(input("⏰ 시작 시간(초, 기본값 0): ") or "0")
        duration = float(input("⏱️ 분석 시간(초, 기본값 60, 0=전체): ") or "60")
        
        # 출력 비디오 저장 여부
        save_output = input("💾 분석 결과를 비디오로 저장하시겠습니까? (y/N): ").lower().startswith('y')
        output_path = None
        if save_output:
            output_path = f"f1_analysis_output_{int(time.time())}.avi"
            print(f"📹 출력 파일: {output_path}")
        
    except ValueError:
        print("❌ 잘못된 입력값")
        return
    
    print("\n🚀 분석 시작!")
    print("키보드 단축키:")
    print("  ESC: 종료")
    print("  S: 스크린샷 저장")
    print("  P: 일시정지")
    print("-" * 30)
    
    # 분석 실행
    analyzer.process_video(video_path, start_time, duration, output_path)
    
    print("\n✅ 분석 완료!")

if __name__ == "__main__":
    main()