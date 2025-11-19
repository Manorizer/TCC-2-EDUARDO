import cv2
import math
from ultralytics import YOLO
import numpy as np
import sys
import os

# --- Dicionário de Referência (do seu app.py) ---
REFERENCIAS_BIOMECANICAS = {
    "1.70": {"elbow_angle_prep_ideal": 85.0, "elbow_angle_release_ideal": 165.0},
    "1.80": {"elbow_angle_prep_ideal": 85.0, "elbow_angle_release_ideal": 165.0},
    "1.90": {"elbow_angle_prep_ideal": 85.0, "elbow_angle_release_ideal": 165.0},
    "2.00": {"elbow_angle_prep_ideal": 85.0, "elbow_angle_release_ideal": 165.0}
}
# --- Constantes de Keypoints (do seu app.py) ---
SHOULDER_R, ELBOW_R, WRIST_R, HIP_R = 6, 8, 10, 12
NOSE = 0

# --- Funções de Cálculo (do seu app.py) ---
def calcular_angulo(p1, p2, p3):
    """Calcula o ângulo entre três pontos (p2 é o vértice)."""
    x1, y1 = p1; x2, y2 = p2; x3, y3 = p3
    radianos = math.atan2(y3 - y2, x3 - x2) - math.atan2(y1 - y2, x1 - x2)
    angulo = math.degrees(radianos)
    angulo = abs(angulo)
    if angulo > 180: angulo = 360 - angulo
    return angulo

def calcular_distancia(p1, p2):
    """Calcula a distância euclidiana entre dois pontos."""
    return math.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)

# --- INÍCIO DA LÓGICA DO SCRIPT ---
def analisar_imagem(caminho_imagem, altura_selecionada="1.80"):
    try:
        # 1. Carregar Modelos
        model_pose = YOLO('yolov8s-pose.pt')
        model_detect = YOLO('yolov8s.pt')
        
        # 2. Carregar Imagem
        frame = cv2.imread(caminho_imagem)
        if frame is None:
            print(f"Erro: Não foi possível carregar a imagem em '{caminho_imagem}'")
            return

        # 3. Executar Detecção
        results_pose = model_pose(frame, verbose=False)
        results_detect = model_detect(frame, verbose=False)

        keypoints = np.zeros((17, 2))
        if results_pose[0].keypoints and len(results_pose[0].keypoints.xy) > 0:
            keypoints = results_pose[0].keypoints.xy[0].cpu().numpy()

        # 4. Desenhar Detecção da Bola
        for box in results_detect[0].boxes:
            cls = int(box.cls[0])
            if cls == 37: # Classe "sports ball"
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                ball_center = ((x1 + x2) // 2, (y1 + y2) // 2)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                cv2.circle(frame, ball_center, 10, (255, 255, 0), -1)

        # 5. Análise Biomecânica (se keypoints forem detectados)
        if keypoints[SHOULDER_R][0] > 0 and keypoints[ELBOW_R][0] > 0 and keypoints[WRIST_R][0] > 0 and keypoints[HIP_R][0] > 0:
            
            # Pega os pontos
            ombro_d, cotovelo_d, punho_d = keypoints[SHOULDER_R], keypoints[ELBOW_R], keypoints[WRIST_R]
            anca_d = keypoints[HIP_R]
            
            # Calcula Ângulos
            angulo_cotovelo = calcular_angulo(ombro_d, cotovelo_d, punho_d)
            angulo_ombro = calcular_angulo(anca_d, ombro_d, cotovelo_d)
            
            # Desenha Esqueleto
            pontos_a_desenhar = [SHOULDER_R, ELBOW_R, WRIST_R, HIP_R, NOSE]
            conexoes_a_desenhar = [(SHOULDER_R, ELBOW_R), (ELBOW_R, WRIST_R), (SHOULDER_R, HIP_R)]
            for p1_idx, p2_idx in conexoes_a_desenhar:
                if keypoints[p1_idx][0] > 0 and keypoints[p2_idx][0] > 0:
                    p1=tuple(np.array(keypoints[p1_idx],dtype=int)); p2=tuple(np.array(keypoints[p2_idx],dtype=int))
                    cv2.line(frame, p1, p2, (0, 255, 0), 2)
            for i in pontos_a_desenhar:
                 if keypoints[i][0] > 0:
                    ponto=tuple(np.array(keypoints[i],dtype=int)); cor = (0, 0, 255) if i != NOSE else (255, 0, 0)
                    cv2.circle(frame, ponto, 5, cor, -1)
            
            # Escreve Ângulos na Imagem
            cv2.putText(frame,f"Cotovelo: {int(angulo_cotovelo)} deg",(10,60),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,255),2)
            cv2.putText(frame,f"Ombro: {int(angulo_ombro)} deg",(10,90),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,255),2)
            
            # --- GERAÇÃO DE FEEDBACK NO TERMINAL ---
            print("\n" + "="*40)
            print(f"ANÁLISE DA IMAGEM: {os.path.basename(caminho_imagem)}")
            print(f"Altura de Referência: {altura_selecionada}m")
            print("="*40)

            ref = REFERENCIAS_BIOMECANICAS.get(altura_selecionada, REFERENCIAS_BIOMECANICAS["1.80"])

            # 1. Ângulos Atuais
            print("\n1. Ângulos Atuais:")
            print(f"   - Cotovelo: {angulo_cotovelo:.2f}°")
            print(f"   - Ombro: {angulo_ombro:.2f}°")

            # 2. Análise de Posição (Flexão vs. Extensão)
            print("\n2. Análise de Posição do Cotovelo:")
            ideal_prep = ref['elbow_angle_prep_ideal']
            ideal_release = ref['elbow_angle_release_ideal']
            
            if abs(angulo_cotovelo - ideal_prep) < 15: # Perto de 85°
                print(f"   - Posição: Perto da fase de 'Armamento' ideal ({ideal_prep}°).")
            elif abs(angulo_cotovelo - ideal_release) < 15: # Perto de 165°
                print(f"   - Posição: Perto da fase de 'Liberação' ideal ({ideal_release}°).")
            elif angulo_cotovelo < ideal_prep:
                print("   - Posição: Flexão excessiva (muito fechado).")
            else:
                print("   - Posição: Em trânsito entre armamento e liberação.")

            # 3. Análise de Alinhamento
            print("\n3. Alinhamento Cotovelo/Cabeça:")
            if keypoints[NOSE][0] > 0:
                distancia_ombro_anca_ref = calcular_distancia(ombro_d, anca_d)
                distancia_horizontal_cotovelo_cabeca = abs(cotovelo_d[0] - keypoints[NOSE][0])
                
                if distancia_ombro_anca_ref > 0:
                    alinhamento_normalizado = distancia_horizontal_cotovelo_cabeca / distancia_ombro_anca_ref
                    alinhamento_alvo = 0.10
                    print(f"   - Métrica de Alinhamento (Dist/Tronco): {alinhamento_normalizado:.2f}")
                    if alinhamento_normalizado < alinhamento_alvo: print("     - Feedback: Alinhamento EXCELENTE.")
                    elif alinhamento_normalizado < 0.20: print("     - Feedback: Alinhamento BOM.")
                    else: print("     - Feedback: ATENÇÃO, cotovelo muito afastado da cabeça.")
                else:
                    print("   - Não foi possível calcular (referência do tronco inválida).")
            else:
                print("   - Não foi possível calcular (Nariz não detectado).")
            print("="*40)
        
        else:
            print("Nenhum atleta detectado na imagem.")

        # 6. Exibir Imagem
        print("\nExibindo imagem analisada... Pressione qualquer tecla para fechar.")
        # Redimensionar para exibição se for muito grande
        max_h, max_w = 800, 1000
        h, w, _ = frame.shape
        if h > max_h or w > max_w:
            ratio = min(max_h / h, max_w / w)
            frame = cv2.resize(frame, (int(w * ratio), int(h * ratio)))
            
        cv2.imshow("Analise Biomecanica em Imagem - TCC Eduardo", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    except Exception as e:
        print(f"Ocorreu um erro geral no script: {e}")

# --- Ponto de Entrada do Script ---
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("\nERRO: Você precisa passar o caminho da imagem.")
        print("Uso Correto: python analisar_imagem.py C:\\caminho\\para\\sua\\imagem.jpg")
        print("Ou (se estiver na pasta 'imagens'): python analisar_imagem.py imagens/foto1.jpg")
        exit()

    caminho_imagem = sys.argv[1]
    
    # Opcional: pegar altura do segundo argumento
    altura_atleta = "1.80"
    if len(sys.argv) > 2:
        if sys.argv[2] in REFERENCIAS_BIOMECANICAS:
            altura_atleta = sys.argv[2]
        else:
            print(f"Aviso: Altura '{sys.argv[2]}' não encontrada. Usando padrão '1.80'm.")
            
    if not os.path.exists('videos'):
        os.makedirs('videos')

    analisar_imagem(caminho_imagem, altura_atleta)