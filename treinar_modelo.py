from ultralytics import YOLO

# Carrega o modelo YOLOv8-pose pré-treinado ('s' de small)
model = YOLO('yolov8s-pose.pt')

# Treina o modelo (realiza o fine-tuning)
results = model.train(
    data='basquete_dataset.yaml',  # Arquivo de configuração do dataset
    epochs=50,                   # Número de vezes que o modelo vai "estudar" os dados
    imgsz=640,                   # Tamanho padrão das imagens para o treinamento
    project='runs/train',        # Pasta onde os resultados serão salvos
    name='experimento_arremesso' # Nome específico para este treinamento
)

print("Treinamento concluído!")