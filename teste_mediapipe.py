import cv2
import mediapipe as mp

# --- Inicialização dos módulos do MediaPipe ---
mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

# --- NOME DO ARQUIVO DA SUA IMAGEM DE TESTE ---
# Altere este nome para o nome da sua foto
NOME_ARQUIVO_IMAGEM = 'imagens/foto_4.jpg' # Use o caminho a partir da pasta SISTEMA
# ----------------------------------------------

# Configura o detector de mãos
# static_image_mode=True: otimizado para imagens estáticas
# max_num_hands=1: detectar apenas uma mão para focar na mão de arremesso
# min_detection_confidence=0.5: confiança mínima para a detecção
with mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.5) as hands:

    # Lê a imagem do disco
    image = cv2.imread(NOME_ARQUIVO_IMAGEM)
    if image is None:
        print(f"Erro ao carregar a imagem: {NOME_ARQUIVO_IMAGEM}")
        exit()

    # IMPORTANTE: O MediaPipe espera imagens no formato RGB, mas o OpenCV lê em BGR.
    # Precisamos converter a cor antes de passar para o modelo.
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Processa a imagem e detecta as mãos
    results = hands.process(image_rgb)

    # --- Desenhar os resultados na imagem ---
    if not results.multi_hand_landmarks:
        print("Nenhuma mão foi detectada na imagem.")
    else:
        print("Mão detectada com sucesso! Desenhando os pontos...")
        annotated_image = image.copy()
        # Loop para cada mão detectada (neste caso, apenas uma)
        for hand_landmarks in results.multi_hand_landmarks:
            # Desenha o esqueleto da mão (21 pontos e conexões)
            mp_drawing.draw_landmarks(
                annotated_image,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS) # HAND_CONNECTIONS desenha as linhas entre os pontos
        
        # Mostra a imagem com o esqueleto da mão
        cv2.imshow('Teste de Detecção de Mão com MediaPipe', annotated_image)
        print("Pressione qualquer tecla na janela da imagem para fechar.")
        cv2.waitKey(0)

    cv2.destroyAllWindows()