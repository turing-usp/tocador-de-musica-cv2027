import math

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Importa o modelo pra indentificar a mao

base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    num_hands=2,
)
detector = vision.HandLandmarker.create_from_options(options)

# Os pontos da antena. Os limites sao o maximo e minimo que o ponto A se desloca na horizontal e o ponto B na vertical
limites_A = (0.1, 0.40)
limites_B = (0.2, 0.8)
ponto_A = (0.25, 0.98)
ponto_B = (0.98, 0.5)

distancia_A = None
distancia_B = None

# Inicializacao da camera

cap = cv2.VideoCapture(0)

while True:
    mao_A = None
    mao_B = None

    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    maos_detectadas = []
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    resultado = detector.detect(mp_image)
    maos_brutas = resultado.hand_landmarks

    for mao in maos_brutas:
        centro = mao[9]
        maos_detectadas.append((centro.x, centro.y))

    # Distincao das maos e calcula da distancia entre as maos e os pontos
    for x, y in maos_detectadas:
        if x > 0.5:
            mao_B = (x, y)
        else:
            mao_A = (x, y)

    altura, largura, _ = frame.shape

    if mao_A != None and ponto_A != None:
        l_min, l_max = limites_A
        x_m, y_m = mao_A
        x_p = max(l_min, min(l_max, x_m))
        y_p = ponto_A[1]
        ponto_A = (x_p, y_p)

        distancia_A = math.hypot(x_m - x_p, y_m - y_p)

        px_x = int(mao_A[0] * largura)
        px_y = int(mao_A[1] * altura)
        cv2.circle(frame, (px_x, px_y), 5, (0, 255, 0), -1)

        pontox_x = int(ponto_A[0] * largura)
        pontox_y = int(ponto_A[1] * altura)
        cv2.circle(frame, (pontox_x, pontox_y), 10, (0, 255, 0), -1)
        cv2.line(frame, (px_x, px_y), (pontox_x, pontox_y), (0, 255, 0), 2)

        texto = f"Dist : {distancia_A:.2f}"
        cv2.putText(
            frame,
            texto,
            (px_x + 25, px_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

    else:
        distancia_A = None

    if mao_B != None and ponto_B != None:
        l_min, l_max = limites_B
        x_m, y_m = mao_B
        x_p = ponto_B[0]
        y_p = max(l_min, min(l_max, y_m))
        ponto_B = (x_p, y_p)

        distancia_B = math.hypot(x_m - x_p, y_m - y_p)

        px_x = int(mao_B[0] * largura)
        px_y = int(mao_B[1] * altura)
        cv2.circle(frame, (px_x, px_y), 5, (0, 0, 255), -1)

        pontox_x = int(ponto_B[0] * largura)
        pontox_y = int(ponto_B[1] * altura)
        cv2.circle(frame, (pontox_x, pontox_y), 10, (0, 0, 255), -1)
        cv2.line(frame, (px_x, px_y), (pontox_x, pontox_y), (0, 0, 255), 2)

        texto = f"Dist : {distancia_B:.2f}"
        cv2.putText(
            frame,
            texto,
            (px_x + 25, px_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
        )
    else:
        distancia_B = None

    cv2.imshow("Camera", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
