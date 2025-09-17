import cv2
import numpy as np
import requests
from urllib.request import urlopen
ip_address = '10.70.8.125'
class DualCameraSystem:
    def __init__(self):
        self.webcam = None
        self.phone_url = None
        
    def setup_webcam(self, camera_id=0):
        """노트북 웹캠 설정"""
        self.webcam = cv2.VideoCapture(camera_id)
        if not self.webcam.isOpened():
            print(f"웹캠 {camera_id}번 연결 실패")
            return False
        print("웹캠 연결 성공!")
        return True
    
    def setup_phone_camera(self, ip_address):
        """안드로이드 폰 카메라 설정 (IP Webcam 앱 사용)"""
        # IP Webcam 앱의 기본 URL 형태
        self.phone_url = f"http://{ip_address}:8080/video"
        
        # 연결 테스트
        try:
            response = requests.get(f"http://{ip_address}:8080", timeout=5)
            print("안드로이드 폰 카메라 연결 성공!")
            return True
        except:
            print("안드로이드 폰 연결 실패")
            return False
    
    def get_frame_from_phone(self):
        """폰에서 프레임 가져오기"""
        try:
            # 타임아웃을 매우 짧게 설정
            img_resp = urlopen(self.phone_url, timeout=0.1)
            img_np = np.array(bytearray(img_resp.read()), dtype=np.uint8)
            frame = cv2.imdecode(img_np, -1)
            return frame
        except:
            return None
    
    def get_frame_from_webcam(self):
        """웹캠에서 프레임 가져오기"""
        ret, frame = self.webcam.read()
        if ret:
            return frame
        return None
    
    def run_dual_camera(self):
        """두 카메라 동시 실행"""
        # 창 설정
        cv2.namedWindow('Webcam', cv2.WINDOW_NORMAL)
        cv2.namedWindow('Phone Camera', cv2.WINDOW_NORMAL)

        # 창 크기 설정 (640x320)
        cv2.resizeWindow('Webcam', 640, 320)
        cv2.resizeWindow('Phone Camera', 640, 320)

        # 창 위치 설정 (나란히 배치)
        cv2.moveWindow('Webcam', 100, 100)
        cv2.moveWindow('Phone Camera', 750, 100)

        # 빈 프레임 미리 생성 (리소스 절약)
        blank_frame = np.zeros((320, 640, 3), dtype=np.uint8)
        cv2.putText(blank_frame, 'Phone Camera Not Connected', (150, 160),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        phone_connection_failed = False
        frame_count = 0

        while True:
            frame_count += 1

            # 웹캠 프레임 (항상 처리)
            webcam_frame = self.get_frame_from_webcam()

            if webcam_frame is not None:
                # 프레임 크기 조정
                webcam_resized = cv2.resize(webcam_frame, (640, 320))
                cv2.imshow('Webcam', webcam_resized)

            # 폰 프레임 (매 5프레임마다만 시도해서 리소스 절약)
            if frame_count % 5 == 0 and not phone_connection_failed:
                phone_frame = self.get_frame_from_phone()
                if phone_frame is not None:
                    phone_resized = cv2.resize(phone_frame, (640, 320))
                    cv2.imshow('Phone Camera', phone_resized)
                else:
                    # 연결 실패가 계속되면 시도 중단
                    phone_connection_failed = True
                    cv2.imshow('Phone Camera', blank_frame)
            elif phone_connection_failed:
                # 연결 실패시 빈 프레임만 표시
                cv2.imshow('Phone Camera', blank_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                # 'r' 키로 폰 카메라 재연결 시도
                phone_connection_failed = False
                print("폰 카메라 재연결 시도...")
            elif key == ord('s'):
                # 동시 캡처
                if webcam_frame is not None:
                    cv2.imwrite('webcam_capture.jpg', webcam_frame)
                    print("웹캠 이미지 저장!")

        self.cleanup()
    
    def cleanup(self):
        """리소스 정리"""
        if self.webcam:
            self.webcam.release()
        cv2.destroyAllWindows()

# 사용 방법
def main():
    dual_cam = DualCameraSystem()
    
    # 1. 웹캠 설정
    if not dual_cam.setup_webcam(0):  # 0번이 안되면 1번 시도
        if not dual_cam.setup_webcam(1):
            print("사용 가능한 웹캠이 없습니다.")
            return
    
    # 2. 안드로이드 폰 설정 (IP 주소 입력 필요)
    phone_ip = ip_address
    if not dual_cam.setup_phone_camera(phone_ip):
        print("폰 카메라 연결에 실패했지만 웹캠만으로 계속합니다.")
    
    # 3. 실행
    print("두 카메라 실행 중... 'q'로 종료, 's'로 동시 캡처")
    dual_cam.run_dual_camera()

if __name__ == "__main__":
    main()

# ========== 추가: 스테레오 비전용 개선 버전 ==========

class StereoVisionSystem:
    def __init__(self):
        self.dual_cam = DualCameraSystem()
        self.webcam_matrix = None
        self.phone_matrix = None
        
    def calibrate_cameras(self):
        """두 카메라 캘리브레이션"""
        # 체스보드 패턴 설정
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        pattern_size = (9, 6)  # 체스보드 내부 코너 수
        
        # 3D 점들 (체스보드는 Z=0 평면에 있다고 가정)
        objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
        objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)
        
        objpoints = []  # 3D 점들
        webcam_imgpoints = []  # 웹캠 2D 점들
        phone_imgpoints = []   # 폰 2D 점들
        
        print("체스보드를 두 카메라에 보여주세요. 'c'로 캡처, 'q'로 캘리브레이션 시작")
        
        while True:
            webcam_frame = self.dual_cam.get_frame_from_webcam()
            phone_frame = self.dual_cam.get_frame_from_phone()
            
            if webcam_frame is not None and phone_frame is not None:
                gray_webcam = cv2.cvtColor(webcam_frame, cv2.COLOR_BGR2GRAY)
                gray_phone = cv2.cvtColor(phone_frame, cv2.COLOR_BGR2GRAY)
                
                # 체스보드 코너 찾기
                ret_webcam, corners_webcam = cv2.findChessboardCorners(gray_webcam, pattern_size, None)
                ret_phone, corners_phone = cv2.findChessboardCorners(gray_phone, pattern_size, None)
                
                # 두 카메라 모두에서 코너가 발견되면 표시
                if ret_webcam and ret_phone:
                    cv2.drawChessboardCorners(webcam_frame, pattern_size, corners_webcam, ret_webcam)
                    cv2.drawChessboardCorners(phone_frame, pattern_size, corners_phone, ret_phone)
                
                cv2.imshow('Webcam Calibration', webcam_frame)
                cv2.imshow('Phone Calibration', phone_frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('c') and ret_webcam and ret_phone:
                    # 캘리브레이션 데이터 수집
                    corners_webcam = cv2.cornerSubPix(gray_webcam, corners_webcam, (11,11), (-1,-1), criteria)
                    corners_phone = cv2.cornerSubPix(gray_phone, corners_phone, (11,11), (-1,-1), criteria)
                    
                    objpoints.append(objp)
                    webcam_imgpoints.append(corners_webcam)
                    phone_imgpoints.append(corners_phone)
                    
                    print(f"캘리브레이션 이미지 {len(objpoints)}개 수집됨")
                
                elif key == ord('q'):
                    break
        
        if len(objpoints) >= 10:
            print("캘리브레이션 계산 중...")
            
            # 개별 카메라 캘리브레이션
            ret_webcam, mtx_webcam, dist_webcam, _, _ = cv2.calibrateCamera(
                objpoints, webcam_imgpoints, gray_webcam.shape[::-1], None, None)
            ret_phone, mtx_phone, dist_phone, _, _ = cv2.calibrateCamera(
                objpoints, phone_imgpoints, gray_phone.shape[::-1], None, None)
            
            self.webcam_matrix = mtx_webcam
            self.phone_matrix = mtx_phone
            
            print("캘리브레이션 완료!")
            print(f"웹캠 내부 행렬:\n{mtx_webcam}")
            print(f"폰 내부 행렬:\n{mtx_phone}")
            
            return True
        else:
            print("캘리브레이션 이미지가 부족합니다. 최소 10개 필요")
            return False

# 실행 예제
def run_stereo_calibration():
    stereo_system = StereoVisionSystem()
    
    # 카메라 설정
    if not stereo_system.dual_cam.setup_webcam():
        return
    
    phone_ip = input("안드로이드 폰 IP: ")
    if not stereo_system.dual_cam.setup_phone_camera(phone_ip):
        return
    
    # 캘리브레이션
    stereo_system.calibrate_cameras()