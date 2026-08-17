import cv2
import mediapipe as mp
import time

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True
)

cap = cv2.VideoCapture(0)

closed_time = None

while True:

    ret, frame = cap.read()

    if not ret:
        print("Camera open aagala")
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:

        face = results.multi_face_landmarks[0]

        # Left eye landmarks
        top = face.landmark[159]
        bottom = face.landmark[145]

        eye_distance = abs(top.y - bottom.y)

        # Eye closed
        if eye_distance < 0.015:

            if closed_time is None:
                closed_time = time.time()

            duration = time.time() - closed_time

            cv2.putText(
                frame,
                "DROWSINESS DETECTED!",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )

            if duration > 2:

                cv2.putText(
                    frame,
                    "WAKE UP!",
                    (30, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    3
                )

        else:
            closed_time = None

    cv2.imshow("AI Smart Co-Driver", frame)

    # ESC = Close
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()