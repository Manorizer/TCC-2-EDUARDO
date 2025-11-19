import cv2
import math
from ultralytics import YOLO
import numpy as np
import matplotlib.pyplot as plt

# --- Função para calcular o ângulo ---
def calcular_angulo(p1, p2, p3):
    x1, y1 = p1; x2, y2 = p2; x3, y3 = p3
    radianos = math.atan2(y3 - y2, x3 - x2) - math.atan2(y1 - y2, x1 - x2)
    angulo = math.degrees(radianos)
    angulo = abs(angulo)
    if angulo > 180: angulo = 360 - angulo
    return angulo

# Carrega o modelo YOLOv8s-pose
model = YOLO('yolov8s-pose.pt')

# Abre o arquivo de vídeo
video_path = 'videos/video4.mp4'
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print(f"Erro ao abrir o vídeo: {video_path}")
    exit()

print("Analisando o vídeo... Pressione 'q' na janela do vídeo para sair.")

# Listas para armazenar o histórico de ângulos
hist_angulo_cotovelo = []
hist_angulo_ombro = []

# Listas de pontos e conexões focadas no lado direito
pontos_a_desenhar = [6, 8, 10, 12]
conexoes_a_desenhar = [(6, 8), (8, 10), (6, 12)]

# Loop para ler cada frame do vídeo
while cap.isOpened():
    success, frame = cap.read()
    if success:
        results = model(frame, verbose=False)
        if results[0].keypoints and len(results[0].keypoints.xy) > 0:
            keypoints = results[0].keypoints.xy[0]
            
            # (Código de Desenho e Cálculo)
            for p1_idx, p2_idx in conexoes_a_desenhar:
                if keypoints[p1_idx][0] > 0 and keypoints[p2_idx][0] > 0:
                    p1 = tuple(np.array(keypoints[p1_idx].cpu(), dtype=int))
                    p2 = tuple(np.array(keypoints[p2_idx].cpu(), dtype=int))
                    cv2.line(frame, p1, p2, (0, 255, 0), 2)
            for i in pontos_a_desenhar:
                 if keypoints[i][0] > 0:
                    ponto = tuple(np.array(keypoints[i].cpu(), dtype=int))
                    cv2.circle(frame, ponto, 5, (0, 0, 255), -1)
            
            ombro_d, cotovelo_d, punho_d = keypoints[6], keypoints[8], keypoints[10]
            anca_d = keypoints[12]
            if ombro_d[0] > 0 and cotovelo_d[0] > 0 and punho_d[0] > 0:
                angulo_cotovelo = calcular_angulo(ombro_d.tolist(), cotovelo_d.tolist(), punho_d.tolist())
                hist_angulo_cotovelo.append(angulo_cotovelo)
                cv2.putText(frame, f"Cotovelo: {int(angulo_cotovelo)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            if anca_d[0] > 0 and ombro_d[0] > 0 and cotovelo_d[0] > 0:
                angulo_ombro = calcular_angulo(anca_d.tolist(), ombro_d.tolist(), cotovelo_d.tolist())
                hist_angulo_ombro.append(angulo_ombro)
                cv2.putText(frame, f"Ombro: {int(angulo_ombro)}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

        cv2.imshow("Analise Biomecanica - TCC Eduardo", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    else:
        break

# Libera os recursos
cap.release()
cv2.destroyAllWindows()

# Geração do gráfico
if hist_angulo_cotovelo:
    # --- BLOCO DO GRÁFICO ATUALIZADO ---
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Plota as linhas dos ângulos
    ax.plot(hist_angulo_cotovelo, label='Ângulo do Cotovelo')
    ax.plot(hist_angulo_ombro, label='Ângulo do Ombro')
    
    # --- NOVO: Análise e plotagem dos momentos-chave ---
    angulos_cotovelo_np = np.array(hist_angulo_cotovelo)
    
    # 1. Encontrar e plotar a Flexão Máxima
    idx_flexao = np.argmin(angulos_cotovelo_np)
    angulo_min = angulos_cotovelo_np[idx_flexao]
    ax.axvline(x=idx_flexao, color='r', linestyle='--', label=f'Flexão Máxima ({angulo_min:.1f}°)')
    ax.plot(idx_flexao, angulo_min, 'ro') # Adiciona um ponto vermelho no local
    
    # 2. Encontrar e plotar a Extensão Máxima
    idx_extensao = np.argmax(angulos_cotovelo_np)
    angulo_max = angulos_cotovelo_np[idx_extensao]
    ax.axvline(x=idx_extensao, color='g', linestyle='--', label=f'Extensão Máxima ({angulo_max:.1f}°)')
    ax.plot(idx_extensao, angulo_max, 'go') # Adiciona um ponto verde no local
    # --- FIM DO NOVO BLOCO ---
    
    ax.set_title('Variação dos Ângulos do Braço Durante o Arremesso')
    ax.set_xlabel('Frame do Vídeo')
    ax.set_ylabel('Ângulo (graus)')
    ax.legend() # A legenda agora incluirá as linhas de flexão/extensão
    ax.grid(True)
    
    fig.subplots_adjust(right=0.75)

    media_cotovelo = np.mean(hist_angulo_cotovelo) if hist_angulo_cotovelo else 0
    media_ombro = np.mean(hist_angulo_ombro) if hist_angulo_ombro else 0
    texto_resumo = (f"Médias dos Ângulos:\n\n"
                    f"Cotovelo: {media_cotovelo:.2f}°\n\n"
                    f"Ombro: {media_ombro:.2f}°")
    fig.text(0.77, 0.85, texto_resumo, fontsize=10,
             verticalalignment='top',
             bbox=dict(boxstyle='round,pad=0.5', fc='wheat', alpha=0.5))
    
    plt.show()