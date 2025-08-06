"""
kidnify_xai  - 신장 질환 판독 AI의 판단 근거 시각화 모듈
Grad-CAM을 사용하여 모델이 주목한 영역을 히트맵으로 표시
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from typing import Tuple, Optional, Union, List
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from kidnify_models import ImprovedFlexibleFusionModel, preprocess_image, CLASS_NAMES

# XAI 설정 상수
DEFAULT_COLORMAP = 'jet'
DEFAULT_ALPHA = 0.5
DEFAULT_TARGET_LAYER_NAMES = ['conv_head', 'conv_pwl']


class KidnifyXAI:
    """
    의료 영상 AI 모델의 판단 근거를 시각화하는 XAI 클래스
    Grad-CAM을 사용하여 모델이 예측에 사용한 영역을 히트맵으로 표시
    """
    
    def __init__(self, model: ImprovedFlexibleFusionModel, device: str = 'cuda'):
        """
        Args:
            model: 학습된 ImprovedFlexibleFusionModel 인스턴스
            device: 연산 디바이스 ('cuda' 또는 'cpu')
        """
        self.model = model
        self.device = device
        self.model.eval()
        
        # 클래스 정보
        self.class_names = CLASS_NAMES
        self.num_classes = len(CLASS_NAMES)
        
    def get_target_layer(self, view_type: str = 'axial') -> nn.Module:
        """Grad-CAM을 위한 타겟 레이어 추출"""
        backbone = (self.model.axial_backbone if view_type == 'axial' 
                   else self.model.coronal_backbone)
        
        # 우선순위에 따라 타겟 레이어 선택
        for layer_name in DEFAULT_TARGET_LAYER_NAMES:
            if hasattr(backbone, layer_name):
                return getattr(backbone, layer_name)
        
        # EfficientNet blocks 구조 확인
        if hasattr(backbone, 'blocks') and len(backbone.blocks) > 0:
            last_block = backbone.blocks[-1]
            if hasattr(last_block[-1], 'conv_pwl'):
                return last_block[-1].conv_pwl
            return last_block[-1]
        
        # 백업: children의 마지막에서 두 번째 레이어
        layers = list(backbone.children())
        return layers[-2] if len(layers) >= 2 else layers[-1]
    
    def create_cam_heatmap(self, cam_weights: np.ndarray, colormap: str = DEFAULT_COLORMAP) -> np.ndarray:
        """CAM 가중치를 컬러 히트맵으로 변환"""
        # 정규화 (0-1 범위)
        cam_min, cam_max = cam_weights.min(), cam_weights.max()
        cam_normalized = ((cam_weights - cam_min) / (cam_max - cam_min) 
                         if cam_max > cam_min else np.zeros_like(cam_weights))
        
        # 컬러맵 적용 후 RGB 변환
        cmap = cm.get_cmap(colormap)
        heatmap_rgba = cmap(cam_normalized)
        return heatmap_rgba[:, :, :3]  # 알파 채널 제거
    
    def overlay_heatmap(self, original_image: np.ndarray, heatmap: np.ndarray, 
                       alpha: float = 0.5) -> np.ndarray:
        """
        원본 이미지에 히트맵 오버레이
        
        Args:
            original_image: 원본 이미지 (H, W, 3), 값 범위 [0, 1]
            heatmap: 히트맵 (H, W, 3), 값 범위 [0, 1]
            alpha: 히트맵 투명도 (0: 완전 투명, 1: 완전 불투명)
            
        Returns:
            오버레이된 이미지 (H, W, 3), uint8 타입 [0, 255]
        """
        # 크기가 다른 경우 히트맵을 원본 이미지 크기에 맞춤
        if original_image.shape[:2] != heatmap.shape[:2]:
            heatmap = cv2.resize(heatmap, (original_image.shape[1], original_image.shape[0]))
        
        # 이미지가 그레이스케일인 경우 RGB로 변환
        if len(original_image.shape) == 2:
            original_image = cv2.cvtColor(original_image, cv2.COLOR_GRAY2RGB)
        
        # 원본 이미지 정규화 확인
        if original_image.max() > 1.0:
            original_image = original_image.astype(np.float32) / 255.0
        
        # 알파 블렌딩
        blended = (1 - alpha) * original_image + alpha * heatmap
        blended = np.clip(blended, 0, 1)
        
        # uint8로 변환 (0-255 범위)
        result = (blended * 255).astype(np.uint8)
        
        return result
    
    def generate_gradcam(self, input_tensor: torch.Tensor, target_class: int, 
                        view_type: str = 'axial') -> np.ndarray:
        """
        Grad-CAM 생성
        
        Args:
            input_tensor: 입력 이미지 텐서 (1, 3, H, W)
            target_class: 분석할 클래스 인덱스
            view_type: 'axial' 또는 'coronal'
            
        Returns:
            Grad-CAM 히트맵 (H, W)
        """
        # 타겟 레이어 가져오기
        target_layer = self.get_target_layer(view_type)
        
        # 단일 뷰 모델 래퍼 생성 (Grad-CAM은 단일 출력이 필요)
        class SingleViewWrapper(nn.Module):
            def __init__(self, model, view_type):
                super().__init__()
                self.model = model
                self.view_type = view_type
                
            def forward(self, x):
                if self.view_type == 'axial':
                    # axial 뷰만 사용
                    output, _, _ = self.model(x, None)
                else:
                    # coronal 뷰만 사용
                    output, _, _ = self.model(None, x)
                return output
        
        # 래퍼 모델 생성
        wrapper_model = SingleViewWrapper(self.model, view_type)
        wrapper_model.eval()
        
        # Grad-CAM 객체 생성
        cam = GradCAM(model=wrapper_model, target_layers=[target_layer])
        
        # 타겟 클래스 설정
        targets = [ClassifierOutputTarget(target_class)]
        
        # Grad-CAM 계산
        input_tensor = input_tensor.to(self.device)
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
        
        # 배치 차원 제거 (첫 번째 이미지만 사용)
        grayscale_cam = grayscale_cam[0, :]
        
        return grayscale_cam
    
    def visualize(self, image_tensor: torch.Tensor, target_class: int,
                 original_image: np.ndarray, view_type: str = 'axial',
                 colormap: str = 'jet', alpha: float = 0.5) -> np.ndarray:
        """
        전체 XAI 시각화 파이프라인
        
        Args:
            image_tensor: 모델 입력 텐서 (1, 3, H, W)
            target_class: 분석할 클래스 인덱스
            original_image: 원본 이미지 (시각화용)
            view_type: 'axial' 또는 'coronal'
            colormap: 'jet' 또는 'coolwarm'
            alpha: 히트맵 투명도
            
        Returns:
            시각화된 이미지 (H, W, 3), uint8 타입
        """
        # Grad-CAM 생성
        cam_weights = self.generate_gradcam(image_tensor, target_class, view_type)
        
        # 컬러 히트맵 생성
        heatmap = self.create_cam_heatmap(cam_weights, colormap)
        
        # 원본 이미지에 오버레이
        visualization = self.overlay_heatmap(original_image, heatmap, alpha)
        
        return visualization
    
    def analyze_image(self, image_path: str, target_class: Optional[int] = None,
                     view_type: str = 'axial', colormap: str = 'jet',
                     alpha: float = 0.5) -> dict:
        """
        이미지 파일을 분석하여 예측 결과와 함께 XAI 시각화 생성
        
        Args:
            image_path: 분석할 이미지 경로
            target_class: 분석할 클래스 (None이면 예측된 클래스 사용)
            view_type: 'axial' 또는 'coronal'
            colormap: 컬러맵 종류
            alpha: 히트맵 투명도
            
        Returns:
            {
                'prediction': 예측 결과 정보,
                'visualization': 시각화된 이미지,
                'cam_weights': 원본 CAM 가중치
            }
        """
        # 이미지 전처리
        input_tensor, original_image = preprocess_image(image_path)
        if input_tensor is None:
            raise ValueError(f"이미지를 로드할 수 없습니다: {image_path}")
        
        # 예측 수행
        with torch.no_grad():
            input_tensor = input_tensor.to(self.device)
            if view_type == 'axial':
                output, _, _ = self.model(input_tensor, None)
            else:
                output, _, _ = self.model(None, input_tensor)
            
            probabilities = F.softmax(output, dim=1)[0]
            predicted_class = torch.argmax(probabilities).item()
            confidence = probabilities[predicted_class].item()
        
        # target_class가 지정되지 않은 경우 예측된 클래스 사용
        if target_class is None:
            target_class = predicted_class
        
        # Grad-CAM 생성 및 시각화
        cam_weights = self.generate_gradcam(input_tensor, target_class, view_type)
        heatmap = self.create_cam_heatmap(cam_weights, colormap)
        visualization = self.overlay_heatmap(original_image, heatmap, alpha)
        
        return {
            'prediction': {
                'class': predicted_class,
                'class_name': self.class_names[predicted_class],
                'confidence': confidence,
                'probabilities': probabilities.cpu().numpy()
            },
            'visualization': visualization,
            'cam_weights': cam_weights,
            'target_class': target_class,
            'target_class_name': self.class_names[target_class]
        }


def create_comparison_visualization(results_list: List[dict], 
                                   save_path: Optional[str] = None) -> np.ndarray:
    """
    여러 클래스에 대한 XAI 결과를 비교 시각화
    
    Args:
        results_list: analyze_image 결과들의 리스트
        save_path: 저장 경로 (선택적)
        
    Returns:
        비교 시각화 이미지
    """
    n_results = len(results_list)
    fig, axes = plt.subplots(1, n_results, figsize=(5 * n_results, 5))
    
    if n_results == 1:
        axes = [axes]
    
    for idx, (ax, result) in enumerate(zip(axes, results_list)):
        ax.imshow(result['visualization'])
        ax.set_title(f"{result['target_class_name']}\n"
                    f"Confidence: {result['prediction']['confidence']:.2%}")
        ax.axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    # 이미지를 numpy 배열로 변환
    fig.canvas.draw()
    img_array = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    img_array = img_array.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    
    plt.close(fig)
    return img_array


# 사용 예시
if __name__ == "__main__":
    # 모델 로드
    from kidnify_models import load_model
    model_path = "./assets/kfold_models/fold_0_best_model.pth"
    model = load_model(model_path)
    
    # XAI 시각화기 생성
    xai = KidnifyXAI(model)
    
    # 이미지 분석
    image_path = "path/to/kidney_ct_image.jpg"
    
    # 예측된 클래스에 대한 분석
    result = xai.analyze_image(image_path, view_type='axial')
    
    # 시각화 결과 저장
    cv2.imwrite("xai_visualization.jpg", result['visualization'])
    
    # 예측 결과는 반환값으로 확인 가능