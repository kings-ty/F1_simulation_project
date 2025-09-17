import cv2
import numpy as np
import requests
from urllib.request import urlopen
import threading
import time
from queue import Queue
import json

class RealStereoVision:
    def __init__(self, phone_ip='10.70.8.125'):
        self.webcam = None
        self.phone_ip = phone_ip
        self.phone_url = f"http://{phone_ip}:8080/shot.jpg"

        # 스테레오 이미지 저장용
        self.left_frame = None   # 웹캠 (왼쪽)
        self.right_frame = None  # 폰 카메라 (오른쪽)

        # 동기화용 큐
        self.frame_queue = Queue(maxsize=2)

        # 스테레오 매칭 파라미터
        self.stereo = cv2.StereoBM_create(numDisparities=64, blockSize=15)

    def setup_webcam(self):
        """웹캠 설정"""
        self.webcam = cv2.VideoCapture(0)
        if not self.webcam.isOpened():
            print("웹캠 연결 실패")
            return False

        # 해상도 설정
        self.webcam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.webcam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        print("웹캠 연결 성공!")
        return True

    def test_phone_connection(self):
        """폰 카메라 연결 테스트"""
        try:
            response = requests.get(f"http://{self.phone_ip}:8080", timeout=3)
            print("안드로이드 폰 카메라 연결 성공!")
            return True
        except:
            print("안드로이드 폰 연결 실패")
            print(f"확인사항: http://{self.phone_ip}:8080 에서 IP Webcam 앱이 실행 중인지 확인")
            return False

    def get_phone_frame(self):
        """폰에서 이미지 한 장 가져오기"""
        try:
            response = requests.get(self.phone_url, timeout=1)
            img_array = np.array(bytearray(response.content), dtype=np.uint8)
            frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            return frame
        except:
            return None

    def get_webcam_frame(self):
        """웹캠에서 프레임 가져오기"""
        ret, frame = self.webcam.read()
        if ret:
            return frame
        return None

    def detect_coffee_cup(self, frame, camera_name):
        """커피컵 검출"""
        if frame is None:
            return frame, None

        # HSV 변환
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # 커피컵 색상 범위 (갈색/베이지 계열)
        lower_brown = np.array([10, 30, 30])
        upper_brown = np.array([30, 255, 200])

        # 마스크 생성
        mask = cv2.inRange(hsv, lower_brown, upper_brown)

        # 노이즈 제거
        kernel = np.ones((5,5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # 컨투어 찾기
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        result_frame = frame.copy()
        cup_info = None

        if contours:
            # 가장 큰 컨투어 (커피컵일 가능성)
            largest_contour = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest_contour)

            if area > 800:  # 최소 크기 필터
                x, y, w, h = cv2.boundingRect(largest_contour)
                center_x = x + w//2
                center_y = y + h//2

                # 시각화
                cv2.rectangle(result_frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.circle(result_frame, (center_x, center_y), 8, (0, 255, 0), -1)

                # 정보 표시
                cv2.putText(result_frame, f"Cup in {camera_name}", (x, y-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.putText(result_frame, f"Size: {area:.0f}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                cup_info = {
                    'center_x': center_x,
                    'center_y': center_y,
                    'area': area,
                    'bbox': (x, y, w, h)
                }

        return result_frame, cup_info

    def calculate_disparity(self, left_frame, right_frame):
        """스테레오 매칭으로 disparity 계산"""
        if left_frame is None or right_frame is None:
            return None

        # 두 프레임을 같은 크기로 맞추기
        height = min(left_frame.shape[0], right_frame.shape[0])
        width = min(left_frame.shape[1], right_frame.shape[1])

        left_resized = cv2.resize(left_frame, (width, height))
        right_resized = cv2.resize(right_frame, (width, height))

        # 그레이스케일 변환
        left_gray = cv2.cvtColor(left_resized, cv2.COLOR_BGR2GRAY)
        right_gray = cv2.cvtColor(right_resized, cv2.COLOR_BGR2GRAY)

        # 스테레오 매칭
        disparity = self.stereo.compute(left_gray, right_gray)

        # disparity 정규화 (시각화용)
        disparity_normalized = cv2.normalize(disparity, None, 0, 255, cv2.NORM_MINMAX)
        disparity_colored = cv2.applyColorMap(disparity_normalized.astype(np.uint8), cv2.COLORMAP_JET)

        return disparity_colored

    def estimate_depth_from_disparity(self, left_cup, right_cup, baseline=10, focal_length=500):
        """두 카메라에서 검출된 컵의 위치로 실제 깊이 계산"""
        if left_cup is None or right_cup is None:
            return None

        # disparity = 두 이미지에서 같은 객체의 x좌표 차이
        disparity_pixels = abs(left_cup['center_x'] - right_cup['center_x'])

        if disparity_pixels > 0:
            # 깊이 = (baseline * focal_length) / disparity
            # baseline: 두 카메라 간 거리 (cm)
            # focal_length: 카메라 초점거리 (픽셀 단위)
            depth = (baseline * focal_length) / disparity_pixels
            return depth

        return None

    def run_stereo_vision(self):
        """실제 스테레오 비전 실행"""
        # 창 설정
        cv2.namedWindow('Webcam (Left)', cv2.WINDOW_NORMAL)
        cv2.namedWindow('Phone (Right)', cv2.WINDOW_NORMAL)
        cv2.namedWindow('Disparity Map', cv2.WINDOW_NORMAL)

        # 창 크기 및 위치 설정
        cv2.resizeWindow('Webcam (Left)', 320, 240)
        cv2.resizeWindow('Phone (Right)', 320, 240)
        cv2.resizeWindow('Disparity Map', 320, 240)

        cv2.moveWindow('Webcam (Left)', 50, 50)
        cv2.moveWindow('Phone (Right)', 380, 50)
        cv2.moveWindow('Disparity Map', 710, 50)

        print("\n=== 진짜 스테레오 비전 실행 ===")
        print("키 조작:")
        print("  's': 스테레오 이미지 쌍 저장")
        print("  'c': 캘리브레이션 모드")
        print("  'q': 종료")
        print("\n커피컵을 두 카메라 사이에 놓고 거리를 변경해보세요!")

        while True:
            # 웹캠 프레임 (왼쪽)
            webcam_frame = self.get_webcam_frame()
            # 폰 프레임 (오른쪽)
            phone_frame = self.get_phone_frame()

            if webcam_frame is not None:
                # 커피컵 검출 (왼쪽)
                left_processed, left_cup = self.detect_coffee_cup(webcam_frame, "Left")
                cv2.imshow('Webcam (Left)', left_processed)
                self.left_frame = webcam_frame

            if phone_frame is not None:
                # 커피컵 검출 (오른쪽)
                right_processed, right_cup = self.detect_coffee_cup(phone_frame, "Right")
                cv2.imshow('Phone (Right)', right_processed)
                self.right_frame = phone_frame

                # 스테레오 매칭 및 깊이 계산
                if self.left_frame is not None:
                    disparity_map = self.calculate_disparity(self.left_frame, self.right_frame)
                    if disparity_map is not None:
                        cv2.imshow('Disparity Map', disparity_map)

                    # 실제 깊이 추정
                    if left_cup is not None and right_cup is not None:
                        depth = self.estimate_depth_from_disparity(left_cup, right_cup)
                        if depth is not None:
                            print(f"커피컵 추정 거리: {depth:.1f} cm")

            # 키 입력 처리
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                timestamp = int(time.time())
                if self.left_frame is not None:
                    cv2.imwrite(f'stereo_left_{timestamp}.jpg', self.left_frame)
                if self.right_frame is not None:
                    cv2.imwrite(f'stereo_right_{timestamp}.jpg', self.right_frame)
                print(f"스테레오 이미지 쌍 저장: {timestamp}")
            elif key == ord('c'):
                print("캘리브레이션 모드는 향후 구현 예정")

        self.cleanup()

    def cleanup(self):
        """리소스 정리"""
        if self.webcam:
            self.webcam.release()
        cv2.destroyAllWindows()

def main():
    print("=== 진짜 스테레오 비전 시스템 ===")
    phone_ip = input("안드로이드 폰 IP 주소 (기본값: 10.70.8.125): ").strip()
    if not phone_ip:
        phone_ip = '10.70.8.125'

    stereo_system = RealStereoVision(phone_ip)

    # 웹캠 설정
    if not stereo_system.setup_webcam():
        return

    # 폰 카메라 연결 확인
    if not stereo_system.test_phone_connection():
        print("폰 카메라 없이 웹캠만으로 계속합니다...")

    # 스테레오 비전 실행
    stereo_system.run_stereo_vision()

if __name__ == "__main__":
    main()