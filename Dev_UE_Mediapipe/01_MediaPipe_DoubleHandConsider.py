import cv2
import mediapipe as mp
from pythonosc import udp_client

# 1. OSC 설정
OSC_IP = "172.30.1.21"
OSC_PORT = 8000
client = udp_client.SimpleUDPClient(OSC_IP, OSC_PORT)

# 2. MediaPipe 설정 (최대 손의 개수를 2개로 확장)
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,            # 양손 인식을 위해 2로 변경
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# 웹캠 시작
cap = cv2.VideoCapture(0)

# 이전 프레임에서 탐지되었던 손들의 라벨을 기억하기 위한 셋 (Exit 메시지 송신용)
prev_detected_hands = set()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # 거울 모드 및 RGB 변환
    frame = cv2.flip(frame, 1)
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = hands.process(image_rgb)
    
    current_detected_hands = set()

    if result.multi_hand_landmarks and result.multi_handedness:
        # zip을 이용해 랜드마크 정보와 좌우 판별 정보를 동시에 순회
        for hand_landmarks, handedness in zip(result.multi_hand_landmarks, result.multi_handedness):
            
            # MediaPipe가 판별한 손의 라벨 ('Left' 또는 'Right')
            raw_label = handedness.classification[0].label
            
            # cv2.flip(거울모드)을 사용했으므로 실제 체감 방향과 일치시키기 위해 라벨 매핑 확인
            # 만약 실제 내 오른손을 들었을 때 Left로 간주된다면 아래 주석을 해제하여 반전시키세요.
            # hand_label = "Right" if raw_label == "Left" else "Left"
            hand_label = raw_label 

            current_detected_hands.add(hand_label)

            # 중심을 계산할 landmark 인덱스 (손목 + 손가락 시작점)
            center_indices = [0, 5, 9, 13, 17]
            avg_x = sum([hand_landmarks.landmark[i].x for i in center_indices]) / len(center_indices)
            avg_y = sum([hand_landmarks.landmark[i].y for i in center_indices]) / len(center_indices)

            # 동적 OSC 주소 생성 및 전송 (예: /LeftHand/Center 또는 /RightHand/Center)
            osc_address = f"/{hand_label}Hand/Center"
            client.send_message(osc_address, [avg_x, avg_y])

            # 시각화 (화면 표시용 좌표 계산)
            h, w, _ = frame.shape
            cx, cy = int(avg_x * w), int(avg_y * h)
            
            # 왼손은 파란색, 오른손은 초록색으로 구분하여 시각화
            color = (255, 0, 0) if hand_label == "Left" else (0, 255, 0)
            cv2.circle(frame, (cx, cy), 10, color, -1)
            cv2.putText(frame, f"{hand_label} Center", (cx - 40, cy - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
    # 에러 및 예외 핸들링: 이전 프레임에는 있었으나 이번 프레임에 사라진 손에 대해 exit 전송
    missing_hands = prev_detected_hands - current_detected_hands
    for hand_label in missing_hands:
        client.send_message(f"/{hand_label}Hand/exit", 0)

    # 손이 아무것도 검지되지 않았을 때 화면에 경고 텍스트 표시
    if not current_detected_hands:
        cv2.putText(frame, "No hand detected", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        
    # 현재 탐지된 손의 상태를 다음 프레임으로 전달
    prev_detected_hands = current_detected_hands

    cv2.imshow("Multi-Hand Tracking (OSC)", frame)
    if cv2.waitKey(1) & 0xFF == 27: # ESC 누르면 종료
        break

cap.release()
cv2.destroyAllWindows()