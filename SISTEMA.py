import tkinter as tk
from tkinter import filedialog, messagebox, Listbox, SINGLE, END, Toplevel, ttk
import cv2
import math
from ultralytics import YOLO
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from tqdm import tqdm
import os
import threading
from PIL import Image, ImageTk
import sys

def resource_path(relative_path):
    """ Obtém o caminho absoluto para o recurso, funciona para dev e para o PyInstaller """
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)

class NullWriter:
    def write(self, text):
        pass
    def flush(self):
        pass

if sys.stdout is None:
    sys.stdout = NullWriter()
if sys.stderr is None:
    sys.stderr = NullWriter()


# Dicionário de Referência Biomecânica (Baseado nos artigos)
REFERENCIAS_BIOMECANICAS = {
    "1.70": {
        "release_angle_ideal": 52.0, 
        "elbow_peak_angular_velocity_ideal": 900.0, 
        "shoulder_peak_angular_velocity_max": 1000.0, 
        "elbow_angle_prep_ideal": 85.0, 
        "release_height_ideal": 1.10, 
        "elbow_angle_release_ideal": 165.0 
    },
    "1.80": {
        "release_angle_ideal": 52.0,
        "elbow_peak_angular_velocity_ideal": 950.0,
        "shoulder_peak_angular_velocity_max": 1000.0,
        "elbow_angle_prep_ideal": 85.0,
        "release_height_ideal": 1.15,
        "elbow_angle_release_ideal": 165.0 
    },
    "1.90": {
        "release_angle_ideal": 52.0,
        "elbow_peak_angular_velocity_ideal": 1000.0,
        "shoulder_peak_angular_velocity_max": 1000.0,
        "elbow_angle_prep_ideal": 85.0,
        "release_height_ideal": 1.20,
        "elbow_angle_release_ideal": 165.0 
    },
    "2.00": {
        "release_angle_ideal": 52.0,
        "elbow_peak_angular_velocity_ideal": 1050.0,
        "shoulder_peak_angular_velocity_max": 1000.0,
        "elbow_angle_prep_ideal": 85.0,
        "release_height_ideal": 1.25,
        "elbow_angle_release_ideal": 165.0 
    }
}

# Constantes para Keypoints (YOLOv8 Pose)
SHOULDER_R, ELBOW_R, WRIST_R, HIP_R = 6, 8, 10, 12
NOSE, EYE_L, EYE_R, EAR_L, EAR_R = 0, 1, 2, 3, 4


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

def executar_analise_completa(caminho_video_entrada, app_instance, altura_selecionada):
    try:
        model_path = resource_path('yolov8l-pose.pt')
        model_pose = YOLO(model_path)   
        
        cap = cv2.VideoCapture(caminho_video_entrada)
        if not cap.isOpened():
            app_instance.analysis_error(f"Não foi possível abrir o vídeo: {caminho_video_entrada}")
            return

        #CONFIGURAÇÃO DO VÍDEO DE SAÍDA
        frame_w, frame_h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps, total_frames = int(cap.get(cv2.CAP_PROP_FPS)), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        nome_base, _ = os.path.splitext(os.path.basename(caminho_video_entrada))
        
        output_path = f'videos_analisados/{nome_base}_analisado.mp4'
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(output_path, fourcc, fps, (frame_w, frame_h))

        # Históricos de dados
        hist_angulo_cotovelo, hist_angulo_ombro = [], []
        hist_velocidade_cotovelo, hist_velocidade_ombro = [], []
        
        # Variáveis de estado
        angulo_cotovelo_anterior, angulo_ombro_anterior = None, None
        
        frame_inicio_arremesso = -1
        fase_detectada = "PREPARACAO"
        
        distancia_ombro_anca_ref = None
        rom_cotovelo_min, rom_cotovelo_max = 180, 0
        rom_ombro_min, rom_ombro_max = 180, 0
        pico_angulacao_cotovelo = 180
        pico_angulacao_ombro = 180
        
        velocidade_angular_cotovelo = 0
        velocidade_angular_ombro = 0

        pasta_validacao = 'frames_para_validacao'
        if not os.path.exists(pasta_validacao):
            os.makedirs(pasta_validacao, exist_ok=True)
        
        num_frames_para_salvar = min(5, total_frames)
        if num_frames_para_salvar > 0:
            frames_para_salvar = np.random.choice(range(total_frames), num_frames_para_salvar, replace=False)
        else:
            frames_para_salvar = []

        for frame_num in tqdm(range(total_frames), desc="Processando vídeo"):
            success, frame = cap.read()
            if not success: break
            
            # 1. Detecção de Pose
            results_pose = model_pose(frame, verbose=False)
            
            keypoints = np.zeros((17, 2))
            if results_pose[0].keypoints and len(results_pose[0].keypoints.xy) > 0:
                keypoints = results_pose[0].keypoints.xy[0].cpu().numpy()
            
            if keypoints[SHOULDER_R][0] > 0 and keypoints[ELBOW_R][0] > 0 and keypoints[WRIST_R][0] > 0 and keypoints[HIP_R][0] > 0:
                
                # 1. Cálculo dos Ângulos
                ombro_d, cotovelo_d, punho_d = keypoints[SHOULDER_R], keypoints[ELBOW_R], keypoints[WRIST_R]
                anca_d = keypoints[HIP_R]
                
                angulo_cotovelo = calcular_angulo(ombro_d, cotovelo_d, punho_d)
                angulo_ombro = calcular_angulo(anca_d, ombro_d, cotovelo_d)
                
                hist_angulo_cotovelo.append(angulo_cotovelo)
                hist_angulo_ombro.append(angulo_ombro)
                
                pico_angulacao_cotovelo = min(pico_angulacao_cotovelo, angulo_cotovelo)
                pico_angulacao_ombro = min(pico_angulacao_ombro, angulo_ombro)
                
                # 2. Cálculo das Velocidades Angulares
                if angulo_cotovelo_anterior is not None:
                    velocidade_angular_cotovelo = abs(angulo_cotovelo - angulo_cotovelo_anterior) * fps
                    hist_velocidade_cotovelo.append(velocidade_angular_cotovelo)
                else:
                    velocidade_angular_cotovelo = 0
                    hist_velocidade_cotovelo.append(0) 
                
                if angulo_ombro_anterior is not None:
                    velocidade_angular_ombro = abs(angulo_ombro - angulo_ombro_anterior) * fps
                    hist_velocidade_ombro.append(velocidade_angular_ombro)
                else:
                    velocidade_angular_ombro = 0
                    hist_velocidade_ombro.append(0)
                
                angulo_cotovelo_anterior = angulo_cotovelo
                angulo_ombro_anterior = angulo_ombro
                
                # 3. Detecção de Fase (Início do Arremesso)
                if frame_inicio_arremesso == -1:
                    if len(hist_angulo_cotovelo) > 5 and angulo_cotovelo > hist_angulo_cotovelo[-2] + 2:
                        frame_inicio_arremesso = frame_num
                        fase_detectada = "ARREMESSO"
                
                # 5. Cálculo de ROM
                rom_cotovelo_min = min(rom_cotovelo_min, angulo_cotovelo)
                rom_cotovelo_max = max(rom_cotovelo_max, angulo_cotovelo)
                rom_ombro_min = min(rom_ombro_min, angulo_ombro)
                rom_ombro_max = max(rom_ombro_max, angulo_ombro)
                
                # Desenho no Frame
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
                        
                cv2.putText(frame,f"Fase: {fase_detectada}",(10,30),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,0),2)
                cv2.putText(frame,f"Cotovelo: {int(angulo_cotovelo)} deg",(10,60),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,255),2)
                cv2.putText(frame,f"Ombro: {int(angulo_ombro)} deg",(10,90),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,255),2)
                cv2.putText(frame,f"Veloc. Cotovelo: {int(velocidade_angular_cotovelo)} deg/s",(10,120),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,255),2)
            else:
                hist_angulo_cotovelo.append(0)
                hist_angulo_ombro.append(0)
                hist_velocidade_cotovelo.append(0)
                hist_velocidade_ombro.append(0)

            if frame_num in frames_para_salvar:
                nome_arquivo_frame = f"{pasta_validacao}/{nome_base}_frame_{frame_num}.jpg"
                cv2.imwrite(nome_arquivo_frame, frame)
                
            video_writer.write(frame)
            
        cap.release(); video_writer.release()
        
        # CÁLCULOS FINAIS
        rom_cotovelo = rom_cotovelo_max - rom_cotovelo_min
        rom_ombro = rom_ombro_max - rom_ombro_min
        pico_cotovelo = pico_angulacao_cotovelo
        pico_ombro = pico_angulacao_ombro
        
        
        #LÓGICA DE DETECÇÃO DO PRIMEIRO PICO
        frame_liberacao_extensao_max = -1
        angulo_cotovelo_liberacao = rom_cotovelo_max # Fallback

        if hist_angulo_cotovelo:
            frame_pico_flexao = np.argmin(hist_angulo_cotovelo)
            
            if frame_pico_flexao == len(hist_angulo_cotovelo) - 1:
                frame_pico_flexao = 0
            
            max_angle_so_far = hist_angulo_cotovelo[frame_pico_flexao]
            max_frame_so_far = frame_pico_flexao
            
            LIMIAR_QUEDA = 5.0 

            for i in range(frame_pico_flexao + 1, len(hist_angulo_cotovelo)):
                current_angle = hist_angulo_cotovelo[i]
                
                if current_angle > max_angle_so_far:
                    max_angle_so_far = current_angle
                    max_frame_so_far = i
                
                if current_angle < (max_angle_so_far - LIMIAR_QUEDA):
                    frame_liberacao_extensao_max = max_frame_so_far 
                    angulo_cotovelo_liberacao = max_angle_so_far
                    break 
            
            if frame_liberacao_extensao_max == -1:
                frame_liberacao_extensao_max = max_frame_so_far
                angulo_cotovelo_liberacao = max_angle_so_far
        else:
            frame_liberacao_extensao_max = -1
            angulo_cotovelo_liberacao = 0
        
        app_instance.root.after(0, app_instance.analysis_complete, 
                                output_path, hist_angulo_cotovelo, hist_angulo_ombro, 
                                hist_velocidade_cotovelo, hist_velocidade_ombro, nome_base, 
                                frame_inicio_arremesso, frame_liberacao_extensao_max, 
                                rom_cotovelo, rom_ombro, 
                                altura_selecionada, pico_cotovelo, pico_ombro, angulo_cotovelo_liberacao)
        
    except Exception as e:
        app_instance.analysis_error(f"Ocorreu um erro: {e}")

class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Análise Biomecânica de Arremessos - TCC Eduardo")
        self.root.geometry("1000x750")
        
        self.caminho_video = ""
        self.altura_selecionada = "1.80"
        self.historico_analises = []

        container = tk.Frame(root)
        container.pack(side="top", fill="both", expand=True)
        container.grid_rowconfigure(0, weight=1)
        container.grid_columnconfigure(0, weight=1)

        self.frames = {} 
        for F in (TelaPrincipal, TelaResultados, TelaFeedback):
            frame = F(container, self)
            self.frames[F] = frame
            frame.grid(row=0, column=0, sticky="nsew")

        self.show_frame(TelaPrincipal)

    def show_frame(self, cont):
        frame = self.frames[cont]
        if hasattr(frame, 'on_show'):
            frame.on_show()
        frame.tkraise()

    def iniciar_analise_thread(self):
        analysis_thread = threading.Thread(target=executar_analise_completa, args=(self.caminho_video, self, self.altura_selecionada))
        analysis_thread.start()

    def analysis_error(self, error_message):
        self.root.after(0, lambda: messagebox.showerror("Erro na Análise", error_message))
        self.frames[TelaPrincipal].reset_state()
    
    def analysis_complete(self, output_path, hist_cotovelo, hist_ombro, hist_velocidade_cotovelo, hist_velocidade_ombro, nome_video, frame_inicio_arremesso, frame_liberacao_extensao_max, rom_cotovelo, rom_ombro, altura_selecionada, pico_cotovelo, pico_ombro, angulo_cotovelo_liberacao):
        # print("Análise concluída!") # Evitar print em exe sem console
        
        count = sum(1 for analise in self.historico_analises if analise["nome_base"] == nome_video)
        nome_completo = f"{nome_video} (Análise {count + 1})"

        nova_analise = {
            "nome_base": nome_video,
            "nome_completo": nome_completo,
            "output_path": output_path,
            "hist_cotovelo": hist_cotovelo,
            "hist_ombro": hist_ombro,
            "hist_velocidade_cotovelo": hist_velocidade_cotovelo,
            "hist_velocidade_ombro": hist_velocidade_ombro,
            "frame_inicio_arremesso": frame_inicio_arremesso,
            "frame_liberacao_extensao_max": frame_liberacao_extensao_max, 
            "rom_cotovelo": rom_cotovelo,
            "rom_ombro": rom_ombro,
            "altura_selecionada": altura_selecionada,
            "pico_angulacao_cotovelo": pico_cotovelo,  
            "pico_angulacao_ombro": pico_ombro,
            "angulo_cotovelo_liberacao": angulo_cotovelo_liberacao 
        }
        self.historico_analises.append(nova_analise)
        self.show_frame(TelaResultados)

    def reset_app(self):
        if self.frames[TelaResultados].video_player and self.frames[TelaResultados].video_player.isOpened():
            self.frames[TelaResultados].is_playing = False
            self.frames[TelaResultados].video_player.release()
            self.frames[TelaResultados].video_player = None
        self.caminho_video = ""
        self.frames[TelaPrincipal].reset_state()
        self.show_frame(TelaPrincipal)

class TelaPrincipal(tk.Frame):
    def __init__(self, parent, controller):
        tk.Frame.__init__(self, parent)
        self.controller = controller
        self.main_label=tk.Label(self,text="Sistema de Análise Biomecânica",font=("Helvetica",16)); self.main_label.pack(pady=20,padx=10)
        altura_frame = tk.Frame(self); altura_frame.pack(pady=10)
        tk.Label(altura_frame, text="Altura do Jogador (m):", font=("Helvetica", 10)).pack(side="left", padx=5)
        self.altura_var = tk.StringVar(self)
        self.altura_var.set(self.controller.altura_selecionada)
        alturas = list(REFERENCIAS_BIOMECANICAS.keys())
        self.altura_menu = ttk.Combobox(altura_frame, textvariable=self.altura_var, values=alturas, state="readonly")
        self.altura_menu.pack(side="left", padx=5)
        self.altura_menu.bind("<<ComboboxSelected>>", self.atualizar_altura)
        self.btn_importar=tk.Button(self,text="Importar Vídeo",command=self.selecionar_video,font=("Helvetica",12)); self.btn_importar.pack(pady=10)
        self.btn_analisar=tk.Button(self,text="Iniciar Análise",command=self.iniciar_analise,font=("Helvetica",12),state="disabled"); self.btn_analisar.pack(pady=10)
        self.status_label=tk.Label(self,text="Por favor, importe um vídeo para começar.",font=("Helvetica",10)); self.status_label.pack(pady=20)
    def atualizar_altura(self, event):
        self.controller.altura_selecionada = self.altura_var.get()
    def selecionar_video(self):
        path = filedialog.askopenfilename(filetypes=(("Arquivos MP4","*.mp4"),("Todos os arquivos","*.*")))
        if path:
            self.controller.caminho_video = path
            self.status_label.config(text=f"Vídeo selecionado: {os.path.basename(path)}")
            self.btn_analisar.config(state="normal")
    def iniciar_analise(self):
        self.btn_importar.config(state="disabled"); self.btn_analisar.config(state="disabled")
        self.status_label.config(text="Análise em andamento... Aguarde...")
        self.controller.iniciar_analise_thread()
    def reset_state(self):
        self.btn_importar.config(state="normal"); self.btn_analisar.config(state="disabled")
        self.status_label.config(text="Selecione um vídeo para uma nova análise.")

class TelaResultados(tk.Frame):
    def __init__(self, parent, controller):
        tk.Frame.__init__(self, parent)
        self.controller = controller
        self.video_player = None; self.is_paused = False; self.is_playing = False; self.manual_seek = False; self.total_frames = 0
        self.video_label=tk.Label(self); self.video_label.pack(pady=10,padx=10)
        seek_frame = tk.Frame(self); seek_frame.pack(pady=5, fill='x', padx=20)
        self.frame_label = tk.Label(seek_frame, text="Frame: 0 / 0"); self.frame_label.pack(side="top")
        self.slider = ttk.Scale(seek_frame, from_=0, to=1, orient=tk.HORIZONTAL); self.slider.pack(fill='x', expand=True)
        control_frame = tk.Frame(self); control_frame.pack(pady=5)
        self.btn_pause = tk.Button(control_frame, text="Pausar", command=self.toggle_pause); self.btn_pause.pack(side="left", padx=5)
        btn_prosseguir = tk.Button(control_frame, text="Ver Gráfico e Feedback", command=lambda: controller.show_frame(TelaFeedback)); btn_prosseguir.pack(side="left", padx=5)
        btn_voltar = tk.Button(control_frame, text="Fazer Nova Análise", command=controller.reset_app); btn_voltar.pack(side="left", padx=5)
        self.slider.bind("<ButtonRelease-1>", self.on_slider_release)
        self.slider.bind("<ButtonPress-1>", self.on_slider_press)
    def on_show(self):
        self.is_paused = False; self.is_playing = True; self.manual_seek = False
        self.btn_pause.config(text="Pausar")
        analise = self.controller.historico_analises[-1]
        self.play_video(analise["output_path"])
    def on_slider_press(self, event):
        self.manual_seek = True; self.is_paused = True; self.btn_pause.config(text="Continuar")
    def on_slider_release(self, event):
        self.manual_seek = False; self.seek_video(self.slider.get())
        if not self.is_paused: self.update_frame()
    def seek_video(self, value_or_event):
        if isinstance(value_or_event, float) or isinstance(value_or_event, int): frame_to_set = int(value_or_event)
        else: frame_to_set = int(self.slider.get())
        if self.video_player and self.video_player.isOpened():
            self.frame_label.config(text=f"Frame: {frame_to_set} / {self.total_frames}")
            self.video_player.set(cv2.CAP_PROP_POS_FRAMES, frame_to_set)
            self.current_frame = frame_to_set
            self.update_frame(force_update=True)
    def toggle_pause(self, event=None):
        self.is_paused = not self.is_paused
        self.btn_pause.config(text="Continuar" if self.is_paused else "Pausar")
        if not self.is_paused: self.manual_seek = False; self.update_frame()
    def play_video(self, video_path):
        if self.video_player and self.video_player.isOpened():
            self.video_player.release(); self.video_player = None
        self.video_player = cv2.VideoCapture(video_path)
        self.frame_w=int(self.video_player.get(cv2.CAP_PROP_FRAME_WIDTH)); self.frame_h=int(self.video_player.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps=int(self.video_player.get(cv2.CAP_PROP_FPS)); self.total_frames=int(self.video_player.get(cv2.CAP_PROP_FRAME_COUNT))
        self.total_frames = max(1, self.total_frames - 1); self.current_frame = 0
        self.slider.config(to=self.total_frames); self.slider.set(0)
        self.frame_label.config(text=f"Frame: 0 / {self.total_frames}")
        self.update_frame()
    def update_frame(self, force_update=False):
        if not self.is_playing: return
        if not self.is_paused or force_update:
            ret, frame = self.video_player.read()
            if ret:
                self.current_frame = int(self.video_player.get(cv2.CAP_PROP_POS_FRAMES))
                max_w, max_h = 800, 600; h, w, _ = frame.shape; aspect_ratio = w / h
                if w > max_w or h > max_h:
                    if w / max_w > h / max_h: new_w = max_w; new_h = int(new_w / aspect_ratio)
                    else: new_h = max_h; new_w = int(new_h * aspect_ratio)
                    frame = cv2.resize(frame, (new_w, new_h))
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB); img = Image.fromarray(frame); imgtk = ImageTk.PhotoImage(image=img)
                self.video_label.imgtk = imgtk; self.video_label.configure(image=imgtk)
                if not self.manual_seek:
                    self.slider.set(self.current_frame)
                    self.frame_label.config(text=f"Frame: {self.current_frame} / {self.total_frames}")
            else:
                self.video_player.set(cv2.CAP_PROP_POS_FRAMES, 0); self.current_frame = 0; self.slider.set(0)
                self.is_paused = True; self.btn_pause.config(text="Continuar")
        if not self.manual_seek and not self.is_paused and self.is_playing and not force_update:
            self.controller.root.after(int(1000/self.fps), self.update_frame)

class TelaFeedback(tk.Frame):
    def __init__(self, parent, controller):
        tk.Frame.__init__(self, parent)
        self.controller = controller
        self.canvas = None
        label = tk.Label(self, text="Feedback e Análise Gráfica", font=("Helvetica", 16)); label.pack(pady=10, padx=10)
        container_frame = tk.Frame(self); container_frame.pack(fill="both", expand=True, padx=10, pady=10)
        
        self.graph_frame = tk.Frame(container_frame, width=600); self.graph_frame.pack(side="left", fill="both", expand=True)
        self.text_frame = tk.Frame(container_frame, width=300); self.text_frame.pack(side="right", fill="y", padx=10)
        self.feedback_label = tk.Label(self.text_frame, text="Dados Chave:", font=("Helvetica", 12, "bold")); self.feedback_label.pack(anchor="w")
        self.feedback_text = tk.Text(self.text_frame, font=("Helvetica", 10), wrap="word", height=25, width=40); self.feedback_text.pack(anchor="n", pady=5, fill="y", expand=True)
        btn_voltar = tk.Button(self, text="Voltar para o Vídeo", command=lambda: controller.show_frame(TelaResultados)); btn_voltar.pack(side="left", padx=5, pady=10)
        btn_nova_analise = tk.Button(self, text="Fazer Nova Análise", command=controller.reset_app); btn_nova_analise.pack(side="left", padx=5, pady=10)
        
    def on_show(self):
        for widget in self.graph_frame.winfo_children(): widget.destroy()
        
        analise = self.controller.historico_analises[-1]
        self.gerar_graficos(analise)
        self.gerar_feedback(analise)

    def gerar_graficos(self, analise):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=False)
        
        #LÓGICA DE PONTO FINAL
        # 1. Usa oPRIMEIRO PICO de extensão como o fim
        end_index = analise["frame_liberacao_extensao_max"]
        
        if end_index == -1:
            end_index = len(analise["hist_cotovelo"])
        
        # 2. Define o PONTO DE VIRADA (Início da Extensão)
        ponto_de_virada = analise["frame_inicio_arremesso"] if analise["frame_inicio_arremesso"] > -1 else 0
        
        #Define o PONTO INICIAL
        JANELA_DE_PREPARACAO = 30 
        start_index = max(0, ponto_de_virada - JANELA_DE_PREPARACAO)
        
        if start_index >= (end_index - 1) and end_index > 0:
            start_index = 0
            end_index = len(analise["hist_cotovelo"])
        elif not analise["hist_cotovelo"]:
             start_index = 0
             end_index = 0
            
        hist_cotovelo_shot = analise["hist_cotovelo"][start_index:end_index] if analise["hist_cotovelo"] else []
        hist_ombro_shot = analise["hist_ombro"][start_index:end_index] if analise["hist_ombro"] else []
        hist_velocidade_cotovelo_shot = analise["hist_velocidade_cotovelo"][start_index:end_index] if analise["hist_velocidade_cotovelo"] else []
        
        frames_shot = range(len(hist_cotovelo_shot))
        
        if frames_shot:
            ax1.plot(frames_shot, hist_cotovelo_shot, label='Cotovelo', color='blue')
            ax1.plot(frames_shot, hist_ombro_shot, label='Ombro', color='red', linestyle='--')
            ax2.plot(frames_shot, hist_velocidade_cotovelo_shot, label='Velocidade Angular Cotovelo', color='green')
            
            # Marca o Ponto de Extensão Máxima
            frame_ext_max = analise["frame_liberacao_extensao_max"] - start_index
            if 0 <= frame_ext_max < len(frames_shot):
                ax1.axvline(x=frame_ext_max, color='red', linestyle='--', label=f'1º Pico Ext. (Frame {analise["frame_liberacao_extensao_max"]})')
            
        ax1.set_title(f'Ângulos Articulares ({analise["nome_completo"]})'); ax1.set_ylabel('Ângulo (°)'); ax1.set_xlabel(f'Frames (Início: {start_index}, Fim: {end_index})')
        ax1.legend(loc='upper right', fontsize='small'); ax1.grid(True)
        
        ax2.set_title('Velocidade Angular do Cotovelo'); ax2.set_ylabel('Velocidade (°/s)'); ax2.set_xlabel(f'Frames (Início: {start_index}, Fim: {end_index})')
        ax2.legend(loc='upper right', fontsize='small'); ax2.grid(True)
        fig.tight_layout()
        
        self.canvas = FigureCanvasTkAgg(fig, master=self.graph_frame)
        self.canvas.draw(); self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

    def gerar_feedback(self, analise):
        self.feedback_text.delete(1.0, END)
        self.feedback_text.config(state="normal")
        
        rom_cotovelo = analise["rom_cotovelo"]; rom_ombro = analise["rom_ombro"]
        pico_angulacao_cotovelo = analise["pico_angulacao_cotovelo"]; pico_angulacao_ombro = analise["pico_angulacao_ombro"]
        angulo_cotovelo_liberacao_pico = analise["angulo_cotovelo_liberacao"] # Ângulo do "Primeiro Pico"
        
        start = analise["frame_inicio_arremesso"] if analise["frame_inicio_arremesso"] != -1 else 0
        
        
        end = analise["frame_liberacao_extensao_max"]
        if end == -1:
            end = len(analise["hist_velocidade_cotovelo"])
        
        ponto_de_virada = analise["frame_inicio_arremesso"] if analise["frame_inicio_arremesso"] > -1 else 0
        
        JANELA_DE_PREPARACAO = 30 
        start_index = max(0, ponto_de_virada - JANELA_DE_PREPARACAO)
        
        if start_index >= (end - 1) and end > 0: 
            start_index = 0
            end = len(analise["hist_cotovelo"]) 
        elif not analise["hist_cotovelo"]:
             start_index = 0
             end = 0
            
        hist_vel_cotovelo_shot = analise["hist_velocidade_cotovelo"][start_index:end] if analise["hist_velocidade_cotovelo"] else []
        
        velocidade_cotovelo_pico = max(hist_vel_cotovelo_shot) if hist_vel_cotovelo_shot else 0
        
        ref = REFERENCIAS_BIOMECANICAS.get(analise["altura_selecionada"], REFERENCIAS_BIOMECANICAS["1.80"])
        
        feedback = f"--- Análise Biomecânica ({analise['altura_selecionada']}m) ---\n"
        feedback += f"Vídeo: {analise['nome_completo']}\n"
        
        feedback += f"Início do Arremesso (Frame): {start}\n"
        
        feedback += f"Ponto do 1º Pico de Extensão (Frame): {end}\n\n"
        
        # FEEDBACK FLEXAO
        feedback += "1. Fase de Preparação (Flexão Máx):\n"
        feedback += f"   - Cotovelo: {pico_angulacao_cotovelo:.2f}° (Ideal: ~{ref['elbow_angle_prep_ideal']:.0f}°)\n"
        
        ideal_flex = ref['elbow_angle_prep_ideal']
        if pico_angulacao_cotovelo < (ideal_flex - 10):
            feedback += "     - Feedback: Flexão *Excessiva* (Muito fechado). Pode sobrecarregar a articulação e também executar um arremesso com força excessiva, dificultando o acerto.\n"
        elif pico_angulacao_cotovelo < (ideal_flex - 3):
            feedback += "     - Feedback: *Boa Flexão*. Um pouco mais fechado que o ideal, mas ainda eficaz, tente iniciar o movimento de chicote um pouco antes dessa flexão.\n"
        elif pico_angulacao_cotovelo <= (ideal_flex + 3):
            feedback += "     - Feedback: *IDEAL*. Posição de preparação ideal para maximizar o 'efeito chicote' e utilizar a força ideal de arremesso.\n"
        elif pico_angulacao_cotovelo <= (ideal_flex + 10):
            feedback += "     - Feedback: *Boa Posição*. Um pouco mais aberto que o ideal.\n"
        else:
            feedback += "     - Feedback: Flexão *Insuficiente* (Muito aberto). Perde potência de arremesso.\n"
        
        feedback += f"   - Ombro (Mínimo): {pico_angulacao_ombro:.2f}°\n\n"
        
        # FEEDBACK EXTENSÃO
        feedback += "2. Extensão no 1º Pico de Extensão:\n"
        
        angulo_na_soltura = angulo_cotovelo_liberacao_pico # Usa o ângulo do Primeiro Pico
        
        feedback += f"   - Ângulo no 1º Pico: {angulo_na_soltura:.2f}° (Ideal: ~{ref['elbow_angle_release_ideal']:.0f}°)\n"
        
        if angulo_na_soltura >= 175:
             feedback += "     - Feedback: *Hiperextensão*. Extensão máxima, é interessante mas cuidado com o risco de lesão, estender muito pode forçar os seus ligamentos e desgastar rapidamente o seu braço.\n\n"
        elif angulo_na_soltura >= 160:
             feedback += "     - Feedback: *Extensão Ideal*. Boa extensão de braço, atingindo a referência ideal.\n\n"
        elif angulo_na_soltura >= 150:
             feedback += "     - Feedback: *Razoável*. A extensão é boa, mas incompleta. Tente estender um pouquinho mais do seu braço!.\n\n"
        else:
             feedback += "     - Feedback: *Insuficiente*. O cotovelo não estende o suficiente. Tente executar o movimento mais lentamente, observando que o cotovelo se estica por completo para soltar a bola.\n\n"
        
        # FEEDBACK AMPLITUDE
        feedback += "3. Amplitude de Movimento (ROM - Cotovelo):\n"
        feedback += f"   - ROM Total: {rom_cotovelo:.2f}°\n"
        
        if rom_cotovelo > 90:
             feedback += "     - Feedback: *Excelente*. A grande amplitude entre flexão e extensão maximiza o 'efeito chicote'.\n\n"
        elif rom_cotovelo > 80:
             feedback += "     - Feedback: *Ótimo*. Amplitude muito boa, indicando bom uso da articulação.\n\n"
        elif rom_cotovelo > 70:
             feedback += "     - Feedback: *Razoável*. O movimento é um pouco curto, explore mais a flexão e extensão.\n\n"
        else:
             feedback += "     - Feedback: *Baixo*. O movimento é curto e 'empurrado', limitando a potência gerada.\n\n"
        
        # FEEDBACK VELOCIDADE ANGULAR
        feedback += "4. Velocidade Angular de Pico (Cotovelo):\n" 
        feedback += f"   - Pico Encontrado: {velocidade_cotovelo_pico:.2f}°/s\n"
        feedback += f"   - Referência ({analise['altura_selecionada']}m): {ref['elbow_peak_angular_velocity_ideal']:.0f}°/s\n"
        
        ideal_vel = ref['elbow_peak_angular_velocity_ideal']
        if velocidade_cotovelo_pico > (ideal_vel * 1.15):
            feedback += "     - Feedback: *Nível Elite*. Velocidade de braço excepcional, muito acima do ideal.\n"
        elif velocidade_cotovelo_pico > (ideal_vel * 1.0):
            feedback += "     - Feedback: *Excelente*. Velocidade muito alta, indicando grande potência.\n"
        elif velocidade_cotovelo_pico > (ideal_vel * 0.9):
            feedback += "     - Feedback: *IDEAL*. Velocidade perfeitamente alinhada com a referência de atletas proficientes.\n"
        elif velocidade_cotovelo_pico > (ideal_vel * 0.75):
            feedback += "     - Feedback: *Razoável*. A velocidade é boa, mas falta explosão final na extensão.\n"
        else:
            feedback += "     - Feedback: *BAIXA*. É preciso focar em acelerar a extensão do cotovelo para gerar mais potência.\n"
            
        self.feedback_text.insert(1.0, feedback)
        self.feedback_text.config(state="disabled") 

if __name__ == "__main__":
    if not os.path.exists('videos_analisados'):
        os.makedirs('videos_analisados')
    
    #Bloco de salvar frames de validação 
    #if not os.path.exists('frames_para_validacao'):
     #   os.makedirs('frames_para_validacao')
    root = tk.Tk()
    app = App(root)
    root.mainloop()