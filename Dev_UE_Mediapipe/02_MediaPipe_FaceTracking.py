import cv2
import mediapipe as mp
from pythonosc import udp_client

# ==========================================
# 1. OSC 통신 클라이언트 설정
# ==========================================
OSC_IP = "172.30.1.21"
OSC_PORT = 8000
client = udp_client.SimpleUDPClient(OSC_IP, OSC_PORT)


# ==========================================
# 2. Hand Tracking 모듈 (클래스 분리)
# ==========================================
class HandTracker:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,  # 양손 인식 활성화
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.prev_detected_hands = set()

    def process(self, frame, image_rgb):
        result = self.hands.process(image_rgb)
        current_detected_hands = set()

        if result.multi_hand_landmarks and result.multi_handedness:
            for hand_landmarks, handedness in zip(result.multi_hand_landmarks, result.multi_handedness):
                # MediaPipe 자체 기준 좌우 라벨 ('Left' or 'Right')
                hand_label = handedness.classification[0].label
                current_detected_hands.add(hand_label)

                # 손바닥 중심 계산 (손목 + 손가락 시작 마디 인덱스들의 평균치)
                center_indices = [0, 5, 9, 13, 17]
                avg_x = sum([hand_landmarks.landmark[i].x for i in center_indices]) / len(center_indices)
                avg_y = sum([hand_landmarks.landmark[i].y for i in center_indices]) / len(center_indices)

                # OSC 전송: /LeftHand/Center 또는 /RightHand/Center
                client.send_message(f"/{hand_label}Hand/Center", [avg_x, avg_y])

                # 시각화 화면 표시용 픽셀 좌표 변환
                h, w, _ = frame.shape
                cx, cy = int(avg_x * w), int(avg_y * h)
                
                # 왼손은 Blue, 오른손은 Green으로 시각적 분리
                color = (255, 0, 0) if hand_label == "Left" else (0, 255, 0)
                
                cv2.circle(frame, (cx, cy), 8, color, -1)
                cv2.putText(frame, f"{hand_label} Hand", (cx - 30, cy - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                self.mp_drawing.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)

        # 화면 앵글 밖으로 사라진 손(Exit) 감지 및 OSC 노티파이
        missing_hands = self.prev_detected_hands - current_detected_hands
        for hand_label in missing_hands:
            client.send_message(f"/{hand_label}Hand/exit", 0)

        self.prev_detected_hands = current_detected_hands
        return frame


# ==========================================
# 3. Face Mesh Tracking 모듈 (클래스 분리)
# ==========================================
class FaceTracker:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,       # 메인 타겟 1명 집중 추적
            refine_landmarks=True, # 눈동자, 입술 주변 디테일 피팅 활성화
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.face_present_prev = False

    def process(self, frame, image_rgb):
        result = self.face_mesh.process(image_rgb)
        face_present_current = False

        if result.multi_face_landmarks:
            face_present_current = True
            for face_landmarks in result.multi_face_landmarks:
                # 얼굴의 고정 중심점 기준: 1번 랜드마크 (코끝 Nose Tip)
                nose_tip = face_landmarks.landmark[1]
                
                # OSC 전송: /Face/Center (3차원 정규화 공간 좌표 x, y, z 전달)
                client.send_message("/Face/Center", [nose_tip.x, nose_tip.y, nose_tip.z])

                # 픽셀 스케일링 가시화
                h, w, _ = frame.shape
                nx, ny = int(nose_tip.x * w), int(nose_tip.y * h)
                cv2.circle(frame, (nx, ny), 5, (0, 255, 255), -1)

                # -------------------------------------------------------------
                # [안전 가이드라인] MediaPipe 라이브러리 철자 오류 예외 처리 구간
                # -------------------------------------------------------------
                try:
                    # L이 1개인 경우 (대부분의 윈도우 환경 최신 패키지 빌드)
                    tessellation_connection = self.mp_face_mesh.FACEMESH_TESSELATION
                    tessellation_style = self.mp_drawing_styles.get_default_face_mesh_tesselation_style()
                except AttributeError:
                    # L이 2개인 경우 (일부 리눅스 컨테이너 인프라 및 구버전 백업 대응)
                    tessellation_connection = self.mp_face_mesh.FACEMESH_TESSELLATION
                    tessellation_style = self.mp_drawing_styles.get_default_face_mesh_tessellation_style()

                # A. 얼굴 전면 마스크 그물망(Mesh Tessellation Layer) 렌더링
                self.mp_drawing.draw_landmarks(
                    image=frame,
                    landmark_list=face_landmarks,
                    connections=tessellation_connection,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=tessellation_style
                )
                
                # B. 이목구비 윤곽선 선명화 레이어(Contours Layer) 오버레이
                self.mp_drawing.draw_landmarks(
                    image=frame,
                    landmark_list=face_landmarks,
                    connections=self.mp_face_mesh.FACEMESH_CONTOURS,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=self.mp_drawing_styles.get_default_face_mesh_contours_style()
                )
        
        # 얼굴 이탈 예외 처리 핸들러
        if self.face_present_prev and not face_present_current:
            client.send_message("/Face/exit", 0)
            
        self.face_present_prev = face_present_current
        return frame


# ==========================================
# 4. 메인 루프 (Main Executable Pipeline)
# ==========================================
def main():
    cap = cv2.VideoCapture(0)
    
    # 클래스 모듈 초기 인스턴스화
    hand_tracker = HandTracker()
    face_tracker = FaceTracker()

    print("🚀 인공지능 Hand 및 Face 마스크 트래커 가동 시작 (ESC를 누르면 종료)")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("⚠️ 비디오 프레임을 읽어올 수 없습니다.")
            break

        # 디스플레이 매핑 직관성을 위해 좌우 거울 플립 및 미디어파이프 전용 RGB 포맷팅
        frame = cv2.flip(frame, 1)
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # 파이프라인 순차 실행 알고리즘
        frame = hand_tracker.process(frame, image_rgb)
        frame = face_tracker.process(frame, image_rgb)

        # 통합 그래픽스 출력 뷰포트
        cv2.imshow("Unified AI Interaction (Hand & Face Mesh)", frame)
        
        # 키 인터럽트 리스너 (ESC 키 입력 시 루프 파괴)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    # 가용 시스템 자원 언로드 해제
    cap.release()
    cv2.destroyAllWindows()
    print("👋 트래킹 시스템이 정상적으로 종료되었습니다.")


if __name__ == "__main__":
    main()