import cv2
import os

# --- Configurações ---
video_path = 'videos/arremesso_1.mp4'  # Coloque o nome do seu vídeo aqui
output_folder = 'dataset/images'     # Pasta onde as imagens serão salvas
frame_interval = 5                   # Salvar 1 frame a cada 5 frames do vídeo
# ---------------------

# Cria a pasta de saída se ela não existir
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# Abre o vídeo
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print(f"Erro ao abrir o vídeo: {video_path}")
    exit()

frame_count = 0
saved_count = 0

print(f"Iniciando extração de frames do vídeo '{video_path}'...")

while True:
    # Lê o próximo frame do vídeo
    ret, frame = cap.read()

    # Se 'ret' for False, o vídeo acabou
    if not ret:
        break

    # Verifica se o frame atual deve ser salvo
    if frame_count % frame_interval == 0:
        # Monta o nome do arquivo de imagem (ex: video1_frame_001.jpg)
        file_name = f"arremesso1_frame_{saved_count:04d}.jpg"
        save_path = os.path.join(output_folder, file_name)

        # Salva o frame como uma imagem
        cv2.imwrite(save_path, frame)
        saved_count += 1

    frame_count += 1

# Libera os recursos
cap.release()
print(f"Extração concluída! {saved_count} frames foram salvos na pasta '{output_folder}'.")