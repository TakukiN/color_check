"""
Webカメラを用いた色判別システム
RGB差分比較とLab色空間でのΔE計算による色照合
"""

import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import json
import os
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
import threading
import time

@dataclass
class ColorReference:
    """基準色データクラス"""
    name: str
    rgb: Tuple[int, int, int]
    lab: Tuple[float, float, float]
    hsv: Tuple[int, int, int]
    threshold_rgb: Tuple[int, int, int] = (10, 10, 10)
    threshold_delta_e: float = 3.0
    threshold_hsv: Tuple[int, int, int] = (10, 20, 20)

@dataclass
class ROISettings:
    """ROI設定データクラス"""
    x: int = 0
    y: int = 0
    width: int = 100
    height: int = 100
    enabled: bool = False

class ColorDetectionSystem:
    """色判別システムのメインクラス"""
    
    def __init__(self):
        self.cap = None
        self.is_running = False
        self.color_references: List[ColorReference] = []
        self.roi_settings = ROISettings()
        self.current_frame = None
        self.detection_result = {"status": "Unknown", "delta_e": 0.0, "matched_color": None}
        self.detection_mode = "Lab"  # "Lab", "RGB", "HSV"
        
        # カメラ初期化
        self.init_camera()
        
    def init_camera(self):
        """Webカメラを初期化"""
        try:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                raise Exception("カメラを開けませんでした")
            
            # カメラの設定を最適化
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_FPS, 20)  # フレームレートを20FPSに設定
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # バッファサイズを最小に
            
            print("カメラが正常に初期化されました")
        except Exception as e:
            print(f"カメラ初期化エラー: {e}")
            self.cap = None
    
    def rgb_to_hsv(self, rgb: Tuple[int, int, int]) -> Tuple[int, int, int]:
        """RGB値をHSV色空間に変換"""
        r, g, b = [x / 255.0 for x in rgb]
        
        max_val = max(r, g, b)
        min_val = min(r, g, b)
        diff = max_val - min_val
        
        # V (Value)
        v = int(max_val * 100)
        
        # S (Saturation)
        if max_val == 0:
            s = 0
        else:
            s = int((diff / max_val) * 100)
        
        # H (Hue)
        if diff == 0:
            h = 0
        elif max_val == r:
            h = int(60 * ((g - b) / diff) % 360)
        elif max_val == g:
            h = int(60 * (2 + (b - r) / diff) % 360)
        else:  # max_val == b
            h = int(60 * (4 + (r - g) / diff) % 360)
        
        if h < 0:
            h += 360
            
        return (h, s, v)
    
    def rgb_to_lab(self, rgb: Tuple[int, int, int]) -> Tuple[float, float, float]:
        """RGB値をLab色空間に変換"""
        # RGBを0-1の範囲に正規化
        r, g, b = [x / 255.0 for x in rgb]
        
        # sRGBからXYZへの変換
        def gamma_correction(c):
            if c <= 0.04045:
                return c / 12.92
            else:
                return ((c + 0.055) / 1.055) ** 2.4
        
        r = gamma_correction(r)
        g = gamma_correction(g)
        b = gamma_correction(b)
        
        # sRGB to XYZ変換行列
        x = r * 0.4124564 + g * 0.3575761 + b * 0.1804375
        y = r * 0.2126729 + g * 0.7151522 + b * 0.0721750
        z = r * 0.0193339 + g * 0.1191920 + b * 0.9503041
        
        # XYZ to Lab変換
        def f(t):
            if t > (6/29)**3:
                return t**(1/3)
            else:
                return (1/3) * ((29/6)**2) * t + 4/29
        
        # 標準光源D65の白色点
        xn, yn, zn = 0.95047, 1.00000, 1.08883
        
        fx = f(x / xn)
        fy = f(y / yn)
        fz = f(z / zn)
        
        L = 116 * fy - 16
        a = 500 * (fx - fy)
        b = 200 * (fy - fz)
        
        return (L, a, b)
    
    def calculate_delta_e(self, lab1: Tuple[float, float, float], 
                         lab2: Tuple[float, float, float]) -> float:
        """ΔE（色差）を計算"""
        L1, a1, b1 = lab1
        L2, a2, b2 = lab2
        
        delta_e = np.sqrt((L1 - L2)**2 + (a1 - a2)**2 + (b1 - b2)**2)
        return delta_e
    
    def get_average_rgb(self, frame: np.ndarray, roi: ROISettings) -> Tuple[int, int, int]:
        """ROI内の平均RGB値を取得（ノイズ除去処理付き）"""
        if not roi.enabled:
            # ROIが無効な場合は全体の平均を取得
            h, w = frame.shape[:2]
            roi_region = frame[0:h, 0:w]
        else:
            # ROI領域を取得
            x1, y1 = roi.x, roi.y
            x2, y2 = min(roi.x + roi.width, frame.shape[1]), min(roi.y + roi.height, frame.shape[0])
            roi_region = frame[y1:y2, x1:x2]
        
        if roi_region.size == 0:
            return (0, 0, 0)
        
        # 上下限フィルタ（極端に明るい/暗い画素を除外）
        # 輝度を計算
        gray = cv2.cvtColor(roi_region, cv2.COLOR_BGR2GRAY)
        mean_brightness = np.mean(gray)
        std_brightness = np.std(gray)
        
        # 平均±2σの範囲内の画素のみを使用
        lower_threshold = max(0, mean_brightness - 2 * std_brightness)
        upper_threshold = min(255, mean_brightness + 2 * std_brightness)
        
        mask = (gray >= lower_threshold) & (gray <= upper_threshold)
        
        if np.any(mask):
            filtered_region = roi_region[mask]
            avg_b, avg_g, avg_r = np.mean(filtered_region, axis=0)
        else:
            # フィルタリング後に対象画素がない場合は全体の平均を使用
            avg_b, avg_g, avg_r = np.mean(roi_region, axis=(0, 1))
        
        return (int(avg_r), int(avg_g), int(avg_b))
    
    def rgb_difference_check(self, target_rgb: Tuple[int, int, int], 
                           reference: ColorReference) -> bool:
        """RGB差分比較による判定"""
        r_diff = abs(target_rgb[0] - reference.rgb[0])
        g_diff = abs(target_rgb[1] - reference.rgb[1])
        b_diff = abs(target_rgb[2] - reference.rgb[2])
        
        return (r_diff <= reference.threshold_rgb[0] and 
                g_diff <= reference.threshold_rgb[1] and 
                b_diff <= reference.threshold_rgb[2])
    
    def hsv_difference_check(self, target_rgb: Tuple[int, int, int], 
                           reference: ColorReference) -> bool:
        """HSV差分比較による判定"""
        target_hsv = self.rgb_to_hsv(target_rgb)
        
        # 色相（H）の差分計算（円環状のため特別処理）
        h_diff = abs(target_hsv[0] - reference.hsv[0])
        if h_diff > 180:
            h_diff = 360 - h_diff
        
        s_diff = abs(target_hsv[1] - reference.hsv[1])
        v_diff = abs(target_hsv[2] - reference.hsv[2])
        
        return (h_diff <= reference.threshold_hsv[0] and 
                s_diff <= reference.threshold_hsv[1] and 
                v_diff <= reference.threshold_hsv[2])
    
    def delta_e_check(self, target_rgb: Tuple[int, int, int], 
                     reference: ColorReference) -> Tuple[bool, float]:
        """ΔE（色差）による判定"""
        target_lab = self.rgb_to_lab(target_rgb)
        delta_e = self.calculate_delta_e(target_lab, reference.lab)
        
        return delta_e <= reference.threshold_delta_e, delta_e
    
    def detect_color(self, frame: np.ndarray) -> Dict:
        """色判別を実行"""
        if len(self.color_references) == 0:
            return {"status": "No Reference", "delta_e": 0.0, "matched_color": None}
        
        # ROI内の平均RGBを取得
        target_rgb = self.get_average_rgb(frame, self.roi_settings)
        
        best_match = None
        min_delta_e = float('inf')
        min_hsv_diff = float('inf')
        min_rgb_diff = float('inf')
        
        # 各基準色との比較
        for ref in self.color_references:
            match = False
            diff_value = 0.0
            
            if self.detection_mode == "Lab":
                # Lab色空間でのΔE比較
                delta_e_match, delta_e = self.delta_e_check(target_rgb, ref)
                # 常にΔEを計算して最小値を追跡
                if delta_e < min_delta_e:
                    min_delta_e = delta_e
                    if delta_e_match:
                        best_match = ref
                        diff_value = delta_e
                        
            elif self.detection_mode == "RGB":
                # RGB差分比較
                rgb_match = self.rgb_difference_check(target_rgb, ref)
                # RGB差分の合計を計算
                r_diff = abs(target_rgb[0] - ref.rgb[0])
                g_diff = abs(target_rgb[1] - ref.rgb[1])
                b_diff = abs(target_rgb[2] - ref.rgb[2])
                rgb_diff = r_diff + g_diff + b_diff
                
                if rgb_diff < min_rgb_diff:
                    min_rgb_diff = rgb_diff
                    if rgb_match:
                        best_match = ref
                        diff_value = rgb_diff
                        
            elif self.detection_mode == "HSV":
                # HSV差分比較
                hsv_match = self.hsv_difference_check(target_rgb, ref)
                # HSV差分の合計を計算
                target_hsv = self.rgb_to_hsv(target_rgb)
                h_diff = abs(target_hsv[0] - ref.hsv[0])
                if h_diff > 180:
                    h_diff = 360 - h_diff
                s_diff = abs(target_hsv[1] - ref.hsv[1])
                v_diff = abs(target_hsv[2] - ref.hsv[2])
                hsv_diff = h_diff + s_diff + v_diff
                
                if hsv_diff < min_hsv_diff:
                    min_hsv_diff = hsv_diff
                    if hsv_match:
                        best_match = ref
                        diff_value = hsv_diff
        
        if best_match:
            return {
                "status": "OK",
                "delta_e": diff_value,
                "matched_color": best_match.name,
                "target_rgb": target_rgb,
                "detection_mode": self.detection_mode
            }
        else:
            # NG判定時は最小差分値を返す
            if self.detection_mode == "Lab":
                final_diff = min_delta_e if min_delta_e != float('inf') else 0.0
            elif self.detection_mode == "RGB":
                final_diff = min_rgb_diff if min_rgb_diff != float('inf') else 0.0
            elif self.detection_mode == "HSV":
                final_diff = min_hsv_diff if min_hsv_diff != float('inf') else 0.0
            else:
                final_diff = 0.0
                
            return {
                "status": "NG",
                "delta_e": final_diff,
                "matched_color": None,
                "target_rgb": target_rgb,
                "detection_mode": self.detection_mode
            }
    
    def add_color_reference(self, name: str, rgb: Tuple[int, int, int], 
                          threshold_rgb: Tuple[int, int, int] = (10, 10, 10),
                          threshold_delta_e: float = 3.0,
                          threshold_hsv: Tuple[int, int, int] = (10, 20, 20)):
        """基準色を追加"""
        lab = self.rgb_to_lab(rgb)
        hsv = self.rgb_to_hsv(rgb)
        ref = ColorReference(name, rgb, lab, hsv, threshold_rgb, threshold_delta_e, threshold_hsv)
        self.color_references.append(ref)
        print(f"基準色 '{name}' を追加しました: RGB{rgb}, Lab{lab}, HSV{hsv}")
    
    def remove_color_reference(self, name: str):
        """基準色を削除"""
        self.color_references = [ref for ref in self.color_references if ref.name != name]
        print(f"基準色 '{name}' を削除しました")
    
    def save_references(self, filename: str):
        """基準色データを保存"""
        data = {
            "references": [
                {
                    "name": ref.name,
                    "rgb": ref.rgb,
                    "threshold_rgb": ref.threshold_rgb,
                    "threshold_delta_e": ref.threshold_delta_e,
                    "threshold_hsv": ref.threshold_hsv
                }
                for ref in self.color_references
            ],
            "roi": {
                "x": self.roi_settings.x,
                "y": self.roi_settings.y,
                "width": self.roi_settings.width,
                "height": self.roi_settings.height,
                "enabled": self.roi_settings.enabled
            },
            "detection_mode": self.detection_mode
        }
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"設定を保存しました: {filename}")
    
    def load_references(self, filename: str):
        """基準色データを読み込み"""
        try:
            with open(filename, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 基準色を読み込み
            self.color_references = []
            for ref_data in data.get("references", []):
                rgb = tuple(ref_data["rgb"])
                lab = self.rgb_to_lab(rgb)
                hsv = self.rgb_to_hsv(rgb)
                ref = ColorReference(
                    ref_data["name"],
                    rgb,
                    lab,
                    hsv,
                    tuple(ref_data.get("threshold_rgb", [10, 10, 10])),
                    ref_data.get("threshold_delta_e", 3.0),
                    tuple(ref_data.get("threshold_hsv", [10, 20, 20]))
                )
                self.color_references.append(ref)
            
            # ROI設定を読み込み
            roi_data = data.get("roi", {})
            self.roi_settings = ROISettings(
                roi_data.get("x", 0),
                roi_data.get("y", 0),
                roi_data.get("width", 100),
                roi_data.get("height", 100),
                roi_data.get("enabled", False)
            )
            
            # 検出モードを読み込み
            self.detection_mode = data.get("detection_mode", "Lab")
            
            print(f"設定を読み込みました: {filename}")
        except Exception as e:
            print(f"設定読み込みエラー: {e}")
    
    def start_detection(self):
        """色判別を開始"""
        if self.cap is None:
            return False
        
        self.is_running = True
        return True
    
    def stop_detection(self):
        """色判別を停止"""
        self.is_running = False
    
    def get_frame(self) -> Optional[np.ndarray]:
        """現在のフレームを取得"""
        if self.cap is None or not self.is_running:
            return None
        
        ret, frame = self.cap.read()
        if ret:
            self.current_frame = frame
            return frame
        return None
    
    def release(self):
        """リソースを解放"""
        self.is_running = False
        if self.cap is not None:
            self.cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    # テスト用の簡単な実行
    system = ColorDetectionSystem()
    
    # サンプル基準色を追加
    system.add_color_reference("赤", (255, 0, 0), (20, 20, 20), 5.0)
    system.add_color_reference("緑", (0, 255, 0), (20, 20, 20), 5.0)
    system.add_color_reference("青", (0, 0, 255), (20, 20, 20), 5.0)
    
    print("色判別システムが初期化されました")
    print("GUIアプリケーションを起動するには、color_detection_gui.pyを実行してください")
