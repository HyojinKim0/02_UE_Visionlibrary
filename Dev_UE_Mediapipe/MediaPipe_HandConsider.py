import cv2
import mediapipe as mp
from pythonosc import udp_client

# OSC 설정
OSC_IP = "172.30.1.21"
OSC_PORT = 8000
client = udp_client.SimpleUDPClient(OSC_IP, OSC_PORT)

# MediaPipe 설정
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# 웹캠 시작
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = hands.process(image_rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            # 중심을 계산할 landmark 인덱스
            center_indices = [0, 5, 9, 13, 17]  # 손목 + 손가락 시작점

            avg_x = sum([hand_landmarks.landmark[i].x for i in center_indices]) / len(center_indices)
            avg_y = sum([hand_landmarks.landmark[i].y for i in center_indices]) / len(center_indices)

            # OSC 전송
            client.send_message("/hand/center", [avg_x, avg_y])

            # 시각화
            h, w, _ = frame.shape
            cx, cy = int(avg_x * w), int(avg_y * h)
            cv2.circle(frame, (cx, cy), 10, (0, 255, 0), -1)
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
    else:
        # 손이 감지되지 않을 때 텍스트 표시
        cv2.putText(frame, "No hand detected", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        
        client.send_message(f"/hand/exit", 0)

    cv2.imshow("Hand Center Tracking", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()