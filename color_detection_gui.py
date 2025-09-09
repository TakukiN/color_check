"""
色判別システムのGUIアプリケーション
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog, colorchooser
import cv2
import numpy as np
from PIL import Image, ImageTk
import threading
import time
from color_detection import ColorDetectionSystem, ROISettings

class ColorDetectionGUI:
    """色判別システムのGUIクラス"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("Webカメラ色判別システム")
        self.root.geometry("1200x800")
        
        # 色判別システムのインスタンス
        self.detection_system = ColorDetectionSystem()
        
        # GUI変数
        self.is_detecting = False
        self.roi_drawing = False
        self.roi_start = None
        self.roi_end = None
        
        # カメラフレーム用の変数
        self.camera_frame = None
        self.display_frame = None
        
        # 判定結果表示用
        self.result_text = tk.StringVar()
        self.result_text.set("色判別システム - 準備完了")
        
        self.setup_ui()
        self.start_camera_thread()
    
    def setup_ui(self):
        """UIをセットアップ"""
        # メインフレーム
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # 左側パネル（制御）をスクロール可能にする
        left_panel = ttk.Frame(main_frame)
        left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 5))
        
        # スクロール可能なフレームを作成
        canvas = tk.Canvas(left_panel, width=350, height=700)
        scrollbar = ttk.Scrollbar(left_panel, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # 右側パネル（カメラ表示）
        right_panel = ttk.Frame(main_frame)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # 制御パネルの内容
        self.setup_control_panel(scrollable_frame)
        
        # カメラ表示パネルの内容
        self.setup_camera_panel(right_panel)
        
        # マウスホイールでスクロールできるようにする
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        canvas.bind_all("<MouseWheel>", _on_mousewheel)
    
    def setup_control_panel(self, parent):
        """制御パネルをセットアップ"""
        # タイトル
        title_label = ttk.Label(parent, text="色判別制御パネル", font=("Arial", 14, "bold"))
        title_label.pack(pady=(0, 20))
        
        # カメラ制御
        camera_frame = ttk.LabelFrame(parent, text="カメラ制御", padding=5)
        camera_frame.pack(fill=tk.X, pady=(0, 5))
        
        self.start_button = ttk.Button(camera_frame, text="色判別開始", command=self.start_detection)
        self.start_button.pack(side=tk.LEFT, padx=(0, 5))
        
        self.stop_button = ttk.Button(camera_frame, text="停止", command=self.stop_detection, state=tk.DISABLED)
        self.stop_button.pack(side=tk.LEFT)
        
        # 検出モード選択
        mode_frame = ttk.LabelFrame(parent, text="検出モード", padding=5)
        mode_frame.pack(fill=tk.X, pady=(0, 5))
        
        self.mode_var = tk.StringVar(value="Lab")
        mode_radio_frame = ttk.Frame(mode_frame)
        mode_radio_frame.pack(fill=tk.X)
        
        ttk.Radiobutton(mode_radio_frame, text="Lab色空間", variable=self.mode_var, 
                       value="Lab", command=self.change_detection_mode).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Radiobutton(mode_radio_frame, text="RGB差分", variable=self.mode_var, 
                       value="RGB", command=self.change_detection_mode).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Radiobutton(mode_radio_frame, text="HSV差分", variable=self.mode_var, 
                       value="HSV", command=self.change_detection_mode).pack(side=tk.LEFT)
        
        # 計算式と説明の表示
        self.formula_text = tk.StringVar()
        self.formula_text.set("Lab色空間: ΔE = √((L1-L2)² + (a1-a2)² + (b1-b2)²)")
        formula_label = ttk.Label(mode_frame, textvariable=self.formula_text, 
                                font=("Arial", 8), wraplength=320, justify=tk.LEFT)
        formula_label.pack(pady=(3, 0))
        
        # 色空間の説明（コンパクト版）
        explanation_frame = ttk.LabelFrame(parent, text="色空間の説明", padding=5)
        explanation_frame.pack(fill=tk.X, pady=(0, 5))
        
        self.explanation_text = tk.StringVar()
        self.explanation_text.set("Lab: 人間視覚に近い均等色空間。照明変化に強い。\nRGB: 赤緑青の光強度。シンプル高速だが明度変化に敏感。\nHSV: 色相・彩度・明度。色の性質を直感的に表現。")
        explanation_label = ttk.Label(explanation_frame, textvariable=self.explanation_text, 
                                    font=("Arial", 8), wraplength=320, justify=tk.LEFT)
        explanation_label.pack()
        
        # ROI設定
        roi_frame = ttk.LabelFrame(parent, text="ROI設定", padding=5)
        roi_frame.pack(fill=tk.X, pady=(0, 5))
        
        self.roi_enable_var = tk.BooleanVar()
        roi_check = ttk.Checkbutton(roi_frame, text="ROI有効", variable=self.roi_enable_var, 
                                   command=self.toggle_roi)
        roi_check.pack(anchor=tk.W)
        
        roi_control_frame = ttk.Frame(roi_frame)
        roi_control_frame.pack(fill=tk.X, pady=(5, 0))
        
        ttk.Label(roi_control_frame, text="X:").pack(side=tk.LEFT)
        self.roi_x_var = tk.IntVar(value=0)
        roi_x_spin = ttk.Spinbox(roi_control_frame, from_=0, to=1000, width=8, textvariable=self.roi_x_var)
        roi_x_spin.pack(side=tk.LEFT, padx=(5, 10))
        
        ttk.Label(roi_control_frame, text="Y:").pack(side=tk.LEFT)
        self.roi_y_var = tk.IntVar(value=0)
        roi_y_spin = ttk.Spinbox(roi_control_frame, from_=0, to=1000, width=8, textvariable=self.roi_y_var)
        roi_y_spin.pack(side=tk.LEFT, padx=(5, 10))
        
        ttk.Label(roi_control_frame, text="W:").pack(side=tk.LEFT)
        self.roi_w_var = tk.IntVar(value=100)
        roi_w_spin = ttk.Spinbox(roi_control_frame, from_=10, to=1000, width=8, textvariable=self.roi_w_var)
        roi_w_spin.pack(side=tk.LEFT, padx=(5, 10))
        
        ttk.Label(roi_control_frame, text="H:").pack(side=tk.LEFT)
        self.roi_h_var = tk.IntVar(value=100)
        roi_h_spin = ttk.Spinbox(roi_control_frame, from_=10, to=1000, width=8, textvariable=self.roi_h_var)
        roi_h_spin.pack(side=tk.LEFT, padx=(5, 10))
        
        ttk.Button(roi_frame, text="ROI更新", command=self.update_roi).pack(pady=(5, 0))
        
        # 基準色管理
        color_frame = ttk.LabelFrame(parent, text="基準色管理", padding=5)
        color_frame.pack(fill=tk.X, pady=(0, 5))
        
        # 基準色追加
        add_color_frame = ttk.Frame(color_frame)
        add_color_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Label(add_color_frame, text="色名:").pack(side=tk.LEFT)
        self.color_name_var = tk.StringVar()
        color_name_entry = ttk.Entry(add_color_frame, textvariable=self.color_name_var, width=15)
        color_name_entry.pack(side=tk.LEFT, padx=(5, 10))
        
        ttk.Button(add_color_frame, text="色選択", command=self.choose_color).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(add_color_frame, text="現在の色を追加", command=self.add_current_color).pack(side=tk.LEFT)
        
        # しきい値設定
        threshold_frame = ttk.Frame(color_frame)
        threshold_frame.pack(fill=tk.X, pady=(0, 10))
        
        # RGBしきい値
        rgb_threshold_frame = ttk.Frame(threshold_frame)
        rgb_threshold_frame.pack(fill=tk.X, pady=(0, 5))
        ttk.Label(rgb_threshold_frame, text="RGBしきい値:").pack(side=tk.LEFT)
        self.threshold_rgb_var = tk.StringVar(value="10,10,10")
        threshold_rgb_entry = ttk.Entry(rgb_threshold_frame, textvariable=self.threshold_rgb_var, width=15)
        threshold_rgb_entry.pack(side=tk.LEFT, padx=(5, 10))
        
        # ΔEしきい値
        ttk.Label(rgb_threshold_frame, text="ΔEしきい値:").pack(side=tk.LEFT)
        self.threshold_delta_e_var = tk.DoubleVar(value=3.0)
        threshold_delta_e_spin = ttk.Spinbox(rgb_threshold_frame, from_=0.1, to=50.0, increment=0.1, 
                                           width=8, textvariable=self.threshold_delta_e_var)
        threshold_delta_e_spin.pack(side=tk.LEFT, padx=(5, 0))
        
        # HSVしきい値
        hsv_threshold_frame = ttk.Frame(threshold_frame)
        hsv_threshold_frame.pack(fill=tk.X)
        ttk.Label(hsv_threshold_frame, text="HSVしきい値:").pack(side=tk.LEFT)
        self.threshold_hsv_var = tk.StringVar(value="10,20,20")
        threshold_hsv_entry = ttk.Entry(hsv_threshold_frame, textvariable=self.threshold_hsv_var, width=15)
        threshold_hsv_entry.pack(side=tk.LEFT, padx=(5, 10))
        
        ttk.Label(hsv_threshold_frame, text="(H,S,V)").pack(side=tk.LEFT)
        
        # 基準色リスト
        list_frame = ttk.Frame(color_frame)
        list_frame.pack(fill=tk.BOTH, expand=True)
        
        # リストボックスとスクロールバー
        list_scroll_frame = ttk.Frame(list_frame)
        list_scroll_frame.pack(fill=tk.BOTH, expand=True)
        
        self.color_listbox = tk.Listbox(list_scroll_frame, height=6)
        color_scrollbar = ttk.Scrollbar(list_scroll_frame, orient=tk.VERTICAL, command=self.color_listbox.yview)
        self.color_listbox.configure(yscrollcommand=color_scrollbar.set)
        
        self.color_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        color_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # リスト操作ボタン
        list_button_frame = ttk.Frame(list_frame)
        list_button_frame.pack(fill=tk.X, pady=(5, 0))
        
        ttk.Button(list_button_frame, text="削除", command=self.remove_color).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(list_button_frame, text="全削除", command=self.clear_colors).pack(side=tk.LEFT)
        
        # ファイル操作
        file_frame = ttk.LabelFrame(parent, text="ファイル操作", padding=5)
        file_frame.pack(fill=tk.X, pady=(0, 5))
        
        file_button_frame = ttk.Frame(file_frame)
        file_button_frame.pack(fill=tk.X)
        
        ttk.Button(file_button_frame, text="保存", command=self.save_settings).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(file_button_frame, text="読み込み", command=self.load_settings).pack(side=tk.LEFT)
        
        # 判定結果表示
        result_frame = ttk.LabelFrame(parent, text="判定結果", padding=5)
        result_frame.pack(fill=tk.X, pady=(0, 5))
        
        self.result_label = ttk.Label(result_frame, textvariable=self.result_text, 
                                    font=("Arial", 12), wraplength=300)
        self.result_label.pack()
        
        # 現在の色値表示
        color_frame = ttk.LabelFrame(parent, text="現在の色値", padding=5)
        color_frame.pack(fill=tk.X)
        
        self.rgb_text = tk.StringVar()
        self.rgb_text.set("RGB: (0, 0, 0)")
        rgb_label = ttk.Label(color_frame, textvariable=self.rgb_text, font=("Arial", 10))
        rgb_label.pack()
        
        self.hsv_text = tk.StringVar()
        self.hsv_text.set("HSV: (0, 0, 0)")
        hsv_label = ttk.Label(color_frame, textvariable=self.hsv_text, font=("Arial", 10))
        hsv_label.pack()
        
        self.lab_text = tk.StringVar()
        self.lab_text.set("Lab: (0.0, 0.0, 0.0)")
        lab_label = ttk.Label(color_frame, textvariable=self.lab_text, font=("Arial", 10))
        lab_label.pack()
    
    def setup_camera_panel(self, parent):
        """カメラ表示パネルをセットアップ"""
        # カメラ表示ラベル
        self.camera_label = ttk.Label(parent, text="カメラ映像", font=("Arial", 12))
        self.camera_label.pack(pady=(0, 10))
        
        # カメラフレーム表示用のキャンバス
        self.camera_canvas = tk.Canvas(parent, width=640, height=480, bg="black")
        self.camera_canvas.pack()
        
        # マウスイベントのバインド（ROI選択用）
        self.camera_canvas.bind("<Button-1>", self.on_canvas_click)
        self.camera_canvas.bind("<B1-Motion>", self.on_canvas_drag)
        self.camera_canvas.bind("<ButtonRelease-1>", self.on_canvas_release)
    
    def start_camera_thread(self):
        """カメラスレッドを開始"""
        def camera_loop():
            while True:
                if self.detection_system.cap is not None:
                    ret, frame = self.detection_system.cap.read()
                    if ret:
                        self.camera_frame = frame.copy()
                        
                        # メインスレッドでGUI更新を実行
                        self.root.after(0, self.update_display)
                        
                        # 色判別実行
                        if self.is_detecting:
                            result = self.detection_system.detect_color(frame)
                            self.root.after(0, lambda: self.update_result_display(result))
                
                time.sleep(0.05)  # 20FPS（ちらつきを軽減）
        
        camera_thread = threading.Thread(target=camera_loop, daemon=True)
        camera_thread.start()
    
    def update_display(self):
        """カメラ表示を更新"""
        if self.camera_frame is not None:
            try:
                # ROIを描画
                display_frame = self.camera_frame.copy()
                
                if self.roi_enable_var.get():
                    x, y, w, h = self.roi_x_var.get(), self.roi_y_var.get(), self.roi_w_var.get(), self.roi_h_var.get()
                    cv2.rectangle(display_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                
                # 現在のRGB値を表示
                if self.roi_enable_var.get():
                    roi = ROISettings(x, y, w, h, True)
                    rgb = self.detection_system.get_average_rgb(self.camera_frame, roi)
                else:
                    rgb = self.detection_system.get_average_rgb(self.camera_frame, ROISettings())
                
                self.rgb_text.set(f"RGB: {rgb}")
                
                # HSV値も表示
                hsv = self.detection_system.rgb_to_hsv(rgb)
                self.hsv_text.set(f"HSV: {hsv}")
                
                # Lab値も表示
                lab = self.detection_system.rgb_to_lab(rgb)
                self.lab_text.set(f"Lab: ({lab[0]:.1f}, {lab[1]:.1f}, {lab[2]:.1f})")
                
                # フレームをリサイズしてキャンバスに表示
                display_frame = cv2.resize(display_frame, (640, 480))
                display_frame = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                
                # PIL Imageに変換
                image = Image.fromarray(display_frame)
                photo = ImageTk.PhotoImage(image)
                
                # キャンバスに表示（既存の画像を削除せずに更新）
                if hasattr(self, 'camera_canvas_image'):
                    self.camera_canvas.delete(self.camera_canvas_image)
                
                self.camera_canvas_image = self.camera_canvas.create_image(320, 240, image=photo)
                self.camera_canvas.image = photo  # 参照を保持
                
            except Exception as e:
                print(f"表示更新エラー: {e}")
    
    def update_result_display(self, result):
        """判定結果表示を更新"""
        status = result["status"]
        delta_e = result["delta_e"]
        matched_color = result.get("matched_color", "なし")
        detection_mode = result.get("detection_mode", "Lab")
        
        if status == "OK":
            if detection_mode == "Lab":
                self.result_text.set(f"判定: OK\n一致色: {matched_color}\nΔE: {delta_e:.2f}\nモード: {detection_mode}")
            elif detection_mode == "RGB":
                self.result_text.set(f"判定: OK\n一致色: {matched_color}\nRGB差分: {delta_e:.0f}\nモード: {detection_mode}")
            elif detection_mode == "HSV":
                self.result_text.set(f"判定: OK\n一致色: {matched_color}\nHSV差分: {delta_e:.0f}\nモード: {detection_mode}")
            self.result_label.configure(foreground="green")
        elif status == "NG":
            if detection_mode == "Lab":
                self.result_text.set(f"判定: NG\nΔE: {delta_e:.2f}\nモード: {detection_mode}")
            elif detection_mode == "RGB":
                self.result_text.set(f"判定: NG\nRGB差分: {delta_e:.0f}\nモード: {detection_mode}")
            elif detection_mode == "HSV":
                self.result_text.set(f"判定: NG\nHSV差分: {delta_e:.0f}\nモード: {detection_mode}")
            self.result_label.configure(foreground="red")
        else:
            self.result_text.set(f"状態: {status}\nモード: {detection_mode}")
            self.result_label.configure(foreground="black")
    
    def start_detection(self):
        """色判別を開始"""
        if len(self.detection_system.color_references) == 0:
            messagebox.showwarning("警告", "基準色が登録されていません")
            return
        
        self.is_detecting = True
        self.detection_system.start_detection()
        self.start_button.configure(state=tk.DISABLED)
        self.stop_button.configure(state=tk.NORMAL)
        self.result_text.set("色判別実行中...")
    
    def stop_detection(self):
        """色判別を停止"""
        self.is_detecting = False
        self.detection_system.stop_detection()
        self.start_button.configure(state=tk.NORMAL)
        self.stop_button.configure(state=tk.DISABLED)
        self.result_text.set("色判別停止")
    
    def toggle_roi(self):
        """ROIの有効/無効を切り替え"""
        enabled = self.roi_enable_var.get()
        self.detection_system.roi_settings.enabled = enabled
        if enabled:
            self.update_roi()
    
    def update_roi(self):
        """ROI設定を更新"""
        self.detection_system.roi_settings = ROISettings(
            self.roi_x_var.get(),
            self.roi_y_var.get(),
            self.roi_w_var.get(),
            self.roi_h_var.get(),
            self.roi_enable_var.get()
        )
    
    def on_canvas_click(self, event):
        """キャンバスクリック時の処理（ROI選択開始）"""
        if self.roi_enable_var.get():
            self.roi_drawing = True
            self.roi_start = (event.x, event.y)
    
    def on_canvas_drag(self, event):
        """キャンバスドラッグ時の処理（ROI選択中）"""
        if self.roi_drawing and self.roi_start:
            self.roi_end = (event.x, event.y)
            # リアルタイムでROIを描画（簡易版）
            pass
    
    def on_canvas_release(self, event):
        """キャンバスリリース時の処理（ROI選択完了）"""
        if self.roi_drawing and self.roi_start:
            self.roi_end = (event.x, event.y)
            self.roi_drawing = False
            
            # ROI座標を設定
            x1, y1 = self.roi_start
            x2, y2 = self.roi_end
            
            # 座標を正規化
            x = min(x1, x2)
            y = min(y1, y2)
            w = abs(x2 - x1)
            h = abs(y2 - y1)
            
            # スピンボックスの値を更新
            self.roi_x_var.set(x)
            self.roi_y_var.set(y)
            self.roi_w_var.set(w)
            self.roi_h_var.set(h)
            
            # ROI設定を更新
            self.update_roi()
    
    def choose_color(self):
        """色選択ダイアログを表示"""
        color = colorchooser.askcolor(title="基準色を選択")
        if color[0] is not None:
            rgb = tuple(map(int, color[0]))
            name = self.color_name_var.get()
            if not name:
                name = f"色_{len(self.detection_system.color_references) + 1}"
            
            self.add_color_reference(name, rgb)
    
    def add_current_color(self):
        """現在の色を基準色として追加"""
        if self.camera_frame is None:
            messagebox.showwarning("警告", "カメラが起動していません")
            return
        
        # 現在のRGB値を取得
        if self.roi_enable_var.get():
            roi = ROISettings(
                self.roi_x_var.get(),
                self.roi_y_var.get(),
                self.roi_w_var.get(),
                self.roi_h_var.get(),
                True
            )
            rgb = self.detection_system.get_average_rgb(self.camera_frame, roi)
        else:
            rgb = self.detection_system.get_average_rgb(self.camera_frame, ROISettings())
        
        name = self.color_name_var.get()
        if not name:
            name = f"色_{len(self.detection_system.color_references) + 1}"
        
        self.add_color_reference(name, rgb)
    
    def add_color_reference(self, name, rgb):
        """基準色を追加"""
        try:
            threshold_rgb = tuple(map(int, self.threshold_rgb_var.get().split(',')))
            threshold_delta_e = self.threshold_delta_e_var.get()
            threshold_hsv = tuple(map(int, self.threshold_hsv_var.get().split(',')))
            
            self.detection_system.add_color_reference(name, rgb, threshold_rgb, threshold_delta_e, threshold_hsv)
            self.update_color_list()
            
            # 入力フィールドをクリア
            self.color_name_var.set("")
        except Exception as e:
            messagebox.showerror("エラー", f"基準色の追加に失敗しました: {e}")
    
    def change_detection_mode(self):
        """検出モードを変更"""
        mode = self.mode_var.get()
        self.detection_system.detection_mode = mode
        
        # 計算式を更新
        if mode == "Lab":
            self.formula_text.set("Lab色空間: ΔE = √((L1-L2)² + (a1-a2)² + (b1-b2)²)")
        elif mode == "RGB":
            self.formula_text.set("RGB差分: |R1-R2| + |G1-G2| + |B1-B2|")
        elif mode == "HSV":
            self.formula_text.set("HSV差分: |H1-H2| + |S1-S2| + |V1-V2| (色相は円環計算)")
        
        print(f"検出モードを {mode} に変更しました")
    
    def remove_color(self):
        """選択された基準色を削除"""
        selection = self.color_listbox.curselection()
        if selection:
            index = selection[0]
            if index < len(self.detection_system.color_references):
                ref = self.detection_system.color_references[index]
                self.detection_system.remove_color_reference(ref.name)
                self.update_color_list()
    
    def clear_colors(self):
        """すべての基準色を削除"""
        if messagebox.askyesno("確認", "すべての基準色を削除しますか？"):
            self.detection_system.color_references.clear()
            self.update_color_list()
    
    def update_color_list(self):
        """基準色リストを更新"""
        self.color_listbox.delete(0, tk.END)
        for ref in self.detection_system.color_references:
            self.color_listbox.insert(tk.END, f"{ref.name} - RGB{ref.rgb}")
    
    def save_settings(self):
        """設定を保存"""
        filename = filedialog.asksaveasfilename(
            title="設定を保存",
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        if filename:
            self.detection_system.save_references(filename)
            messagebox.showinfo("保存完了", f"設定を保存しました: {filename}")
    
    def load_settings(self):
        """設定を読み込み"""
        filename = filedialog.askopenfilename(
            title="設定を読み込み",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        if filename:
            self.detection_system.load_references(filename)
            self.update_color_list()
            
            # ROI設定を更新
            roi = self.detection_system.roi_settings
            self.roi_x_var.set(roi.x)
            self.roi_y_var.set(roi.y)
            self.roi_w_var.set(roi.width)
            self.roi_h_var.set(roi.height)
            self.roi_enable_var.set(roi.enabled)
            
            # 検出モードを更新
            self.mode_var.set(self.detection_system.detection_mode)
            
            messagebox.showinfo("読み込み完了", f"設定を読み込みました: {filename}")
    
    def on_closing(self):
        """アプリケーション終了時の処理"""
        self.detection_system.release()
        self.root.destroy()

def main():
    """メイン関数"""
    root = tk.Tk()
    app = ColorDetectionGUI(root)
    
    # 終了時の処理を設定
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    
    # アプリケーションを開始
    root.mainloop()

if __name__ == "__main__":
    main()
