"""
Kidnify Models - 신장 질환 판독 모델 정의
순수 모델 아키텍처 및 전처리 기능만 포함
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import numpy as np
import cv2
from typing import Tuple, Optional
import albumentations as A
from albumentations.pytorch import ToTensorV2

# 모델 설정 상수
IMAGE_SIZE = 224
NUM_CLASSES = 4
BACKBONE_NAME = 'efficientnet_b3'

# 클래스 정의
CLASS_NAMES = ['Normal', 'Cyst', 'Tumor', 'Stone']

# 이미지 정규화 상수 (ImageNet 표준)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def get_preprocessing_transform():
    """전처리 변환 (추론용)"""
    return A.Compose([
        A.Resize(IMAGE_SIZE, IMAGE_SIZE),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2()
    ])

def load_image_safely(image_path: str) -> Optional[np.ndarray]:
    """안전하게 이미지 로드 (한글 경로 지원)"""
    try:
        image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        return image if image is not None else None
    except Exception as e:
        # 이미지 로드 실패 시 조용히 None 반환
        return None

def preprocess_image(image_path: str) -> Tuple[Optional[torch.Tensor], Optional[np.ndarray]]:
    """이미지 전처리
    Returns:
        - model_input: 모델 입력용 텐서
        - vis_image: 시각화용 이미지 (원본 크기, 0-1 정규화)
    """
    image = load_image_safely(image_path)
    if image is None:
        return None, None
    
    # 전처리 변환 (모델 입력용)
    transform = get_preprocessing_transform()
    transformed = transform(image=image)
    model_input = transformed['image'].unsqueeze(0)  # 배치 차원 추가
    
    # 시각화용 이미지 (원본 크기 유지, 0-1 정규화)
    vis_image = image.astype(np.float32)
    vis_image = (vis_image - vis_image.min()) / (vis_image.max() - vis_image.min() + 1e-8)
    
    return model_input, vis_image

class ImprovedFlexibleFusionModel(nn.Module):
    """개선된 Flexible Fusion 모델 - 원본 구조와 일치"""
    
    def __init__(self, num_classes=NUM_CLASSES, backbone_name=BACKBONE_NAME, pretrained=True):
        super().__init__()
        
        # 백본
        self.axial_backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
        self.coronal_backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
        
        num_features = self.axial_backbone.num_features
        
        # 각 뷰별 독립 분류기
        self.axial_classifier = nn.Sequential(
            nn.Linear(num_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        
        self.coronal_classifier = nn.Sequential(
            nn.Linear(num_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        
        # 융합 분류기
        self.fusion_classifier = nn.Sequential(
            nn.Linear(num_features * 2, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        
        # 학습 가능한 융합 가중치
        self.fusion_weight = nn.Parameter(torch.tensor([0.33, 0.33, 0.34]))
        
    def forward(self, axial_img=None, coronal_img=None):
        if axial_img is None and coronal_img is None:
            raise ValueError("At least one of axial_img or coronal_img must be provided")
        
        axial_feat = None
        axial_pred = None
        coronal_feat = None
        coronal_pred = None
        
        # 각 뷰 처리
        if axial_img is not None:
            axial_feat = self.axial_backbone(axial_img)
            axial_pred = self.axial_classifier(axial_feat)
        
        if coronal_img is not None:
            coronal_feat = self.coronal_backbone(coronal_img)
            coronal_pred = self.coronal_classifier(coronal_feat)
        
        # 상황별 처리
        if axial_img is not None and coronal_img is not None:
            # 융합 예측
            combined_feat = torch.cat([axial_feat, coronal_feat], dim=1)
            fusion_pred = self.fusion_classifier(combined_feat)
            
            # 가중 평균
            weights = F.softmax(self.fusion_weight, dim=0)
            final_pred = weights[0] * axial_pred + weights[1] * coronal_pred + weights[2] * fusion_pred
            return final_pred, axial_pred, coronal_pred
            
        elif axial_img is not None:
            return axial_pred, axial_pred, None
        else:
            return coronal_pred, None, coronal_pred

# 모델 로딩 헬퍼 함수
def load_model(model_path: str, device: str = 'cuda') -> ImprovedFlexibleFusionModel:
    """모델 로딩"""
    model = ImprovedFlexibleFusionModel()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model