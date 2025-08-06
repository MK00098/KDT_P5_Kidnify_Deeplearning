# core.py

# --- 필요한 라이브러리 import ---
import os
import random
import numpy as np
from collections import defaultdict
from typing import List, Tuple, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler, TensorDataset
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.tensorboard import SummaryWriter

import cv2
import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2
import torchmetrics
from tqdm import tqdm

from sklearn.metrics import classification_report, confusion_matrix, roc_curve, roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold
from imblearn.combine import SMOTETomek
from imblearn.over_sampling import SMOTE


def prepare_data_all_slices(root_dir, sets=['train', 'val', 'test']):
    """
    기존 train/val/test 분할을 유지하면서 환자 내 모든 슬라이스 사용
    """
    data = {s: [] for s in sets}
    class_to_idx = {'Normal': 0, 'Cyst': 1, 'Tumor': 2, 'Stone': 3}
    
    for set_type in sets:
        print(f"Processing {set_type} set...")
        temp_samples = {}
        
        for view_type in ['axial', 'coronal']:
            set_path = os.path.join(root_dir, view_type, set_type)
            if not os.path.exists(set_path):
                print(f"Warning: {set_path} does not exist")
                continue
            
            for class_name in os.listdir(set_path):
                if class_name not in class_to_idx:
                    continue
                    
                class_path = os.path.join(set_path, class_name)
                label = class_to_idx[class_name]
                
                for patient_id in os.listdir(class_path):
                    patient_path = os.path.join(class_path, patient_id)
                    image_files = sorted([f for f in os.listdir(patient_path) 
                                        if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
                    
                    print(f"  {class_name}/{patient_id}: {len(image_files)} images in {view_type}")
                    
                    for idx, image_file in enumerate(image_files):
                        image_path = os.path.join(patient_path, image_file)
                        sample_key = f"{class_name}_{patient_id}_slice_{idx:03d}"
                        
                        if sample_key not in temp_samples:
                            temp_samples[sample_key] = {
                                'patient_id': patient_id,
                                'class_name': class_name,
                                'slice_idx': idx,
                                'axial': None,
                                'coronal': None,
                                'label': label
                            }
                        
                        temp_samples[sample_key][view_type] = image_path
        
        data[set_type] = list(temp_samples.values())
        
        print(f"{set_type} set: {len(data[set_type])} samples")
        
        class_counts = defaultdict(int)
        for sample in data[set_type]:
            class_counts[sample['class_name']] += 1
        
        print(f"  Class distribution:")
        for class_name, count in class_counts.items():
            print(f"    {class_name}: {count}")
        print()
    
    return [data[s] for s in sets]

def duplicate_stone_samples(train_samples):
    """
    🎯 핵심 개선: Stone 클래스 물리적 2배 복제
    Stone 샘플을 물리적으로 복제하여 클래스 불균형 완화
    """
    original_count = len(train_samples)
    stone_samples = [s for s in train_samples if s['class_name'] == 'Stone']
    stone_original_count = len(stone_samples)
    
    print(f"🎯 Stone 클래스 물리적 복제 시작...")
    print(f"   - 원본 Stone 샘플: {stone_original_count}개")
    
    # Stone 샘플 복제 (깊은 복사)
    duplicated_stones = []
    for i, sample in enumerate(stone_samples):
        # 원본 샘플에 복제 마크 추가
        duplicate = sample.copy()
        duplicate['is_duplicate'] = True
        duplicate['duplicate_id'] = i
        duplicated_stones.append(duplicate)
    
    # 기존 훈련 샘플 + 복제된 Stone 샘플
    enhanced_train_samples = train_samples + duplicated_stones
    
    final_count = len(enhanced_train_samples)
    final_stone_count = len([s for s in enhanced_train_samples if s['class_name'] == 'Stone'])
    
    print(f"✅ Stone 클래스 물리적 복제 완료!")
    print(f"   - 복제 후 Stone 샘플: {final_stone_count}개 (2.0x 증가)")
    print(f"   - 전체 훈련 샘플: {original_count}개 → {final_count}개")
    
    return enhanced_train_samples

def load_image_safely(image_path, target_size=(224, 224)):
    """안전한 이미지 로딩 함수"""
    if not image_path or not os.path.exists(image_path):
        return None
    
    try:
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            print(f"Warning: Failed to load image {image_path}")
            return None
        
        if image.shape[0] < 10 or image.shape[1] < 10:
            print(f"Warning: Image too small {image_path}: {image.shape}")
            return None
            
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        return image
        
    except Exception as e:
        print(f"Error loading image {image_path}: {e}")
        return None

class KidneyDataset(Dataset):
    """통합된 신장 데이터셋 클래스 (Stone 특화 증강 적용)"""
    def __init__(self, samples, train_transform=None, stone_transform=None):
        self.samples = samples
        self.train_transform = train_transform
        self.stone_transform = stone_transform # Stone 전용 transform 추가
        
        # ... (기존 __init__의 valid_samples 로직은 동일) ...

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        label = sample['label']
        class_name = sample['class_name']

        # 클래스 이름에 따라 적절한 증강 파이프라인 선택
        transform = self.stone_transform if class_name == 'Stone' and self.stone_transform else self.train_transform

        axial_image = load_image_safely(sample.get('axial'))
        if axial_image is not None and transform:
            axial_image = transform(image=axial_image)['image']
        else:
            axial_image = torch.zeros((3, 224, 224), dtype=torch.float32)
        
        coronal_image = load_image_safely(sample.get('coronal'))
        if coronal_image is not None and transform:
            coronal_image = transform(image=coronal_image)['image']
        else:
            coronal_image = torch.zeros((3, 224, 224), dtype=torch.float32)
            
        return axial_image, coronal_image, torch.tensor(label, dtype=torch.long)


def get_augmentation_transforms():
    """증강 변환 정의"""
    
    # Stone 클래스 특화 증강
    stone_specific_transform = A.Compose([
        A.Resize(224, 224),
        A.HorizontalFlip(p=0.7),
        A.ShiftScaleRotate(shift_limit=0.15, scale_limit=0.2, rotate_limit=45, p=0.9),
        A.ElasticTransform(p=0.5, alpha=150, sigma=150 * 0.05),
        A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.4, p=0.9),
        A.RandomGamma(gamma_limit=(60, 140), p=0.5),
        A.Sharpen(alpha=(0.3, 0.7), lightness=(0.3, 1.0), p=0.6),
        #A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=0.4),
        A.GaussNoise(p=0.3),
        A.GridDistortion(num_steps=7, distort_limit=0.15, p=0.4),
        A.OpticalDistortion(distort_limit=0.1, p=0.3),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])

    # 일반 훈련용 증강
    train_transform = A.Compose([
        A.Resize(224, 224),
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.15, rotate_limit=30, p=0.7),
        A.ElasticTransform(p=0.2, alpha=120, sigma=120 * 0.05),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.7),
        A.RandomGamma(gamma_limit=(80, 120), p=0.3),
        A.Sharpen(alpha=(0.2, 0.5), lightness=(0.5, 1.0), p=0.3),
        A.GridDistortion(num_steps=5, distort_limit=0.1, p=0.2),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])

    # 검증/테스트용 (증강 없음)
    val_transform = A.Compose([
        A.Resize(224, 224),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])

    # TTA용 증강
    tta_transform = A.Compose([
        A.Resize(224, 224),
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.05, rotate_limit=15, p=0.5),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])
    
    return {
        'stone': stone_specific_transform,
        'train': train_transform,
        'val': val_transform,
        'tta': tta_transform
    }


class ImprovedFlexibleFusionModel(nn.Module):
    """개선된 Flexible Fusion 모델 - 각 뷰별 독립 분류기 포함"""
    def __init__(self, num_classes=4, backbone_name='efficientnet_b3', pretrained=True):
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

def freeze_backbone(model):
    """백본 동결"""
    for param in model.axial_backbone.parameters():
        param.requires_grad = False
    for param in model.coronal_backbone.parameters():
        param.requires_grad = False


def unfreeze_backbone(model):
    """백본 해제"""
    for param in model.parameters():
        param.requires_grad = True

def mixup_batch(data1, data2, labels, alpha=0.4):
    """배치 레벨 Mixup 증강"""
    batch_size = data1.size(0)
    lam = np.random.beta(alpha, alpha)
    index = torch.randperm(batch_size).to(data1.device)
    
    mixed_data1 = lam * data1 + (1 - lam) * data1[index]
    mixed_data2 = lam * data2 + (1 - lam) * data2[index] if data2 is not None else None
    
    labels_a, labels_b = labels, labels[index]
    
    return mixed_data1, mixed_data2, labels_a, labels_b, lam

def apply_smote_training(model, train_loader, device):
    """SMOTE를 사용한 특징 공간 리샘플링"""
    model.eval()
    features_list = []
    labels_list = []
    
    print("Extracting features for SMOTE...")
    with torch.no_grad():
        for axial, coronal, labels in tqdm(train_loader):
            axial, coronal = axial.to(device), coronal.to(device)
            
            # 백본에서 특징 추출
            axial_feat = model.axial_backbone(axial)
            coronal_feat = model.coronal_backbone(coronal)
            features = torch.cat([axial_feat, coronal_feat], dim=1)
            
            features_list.append(features.cpu().numpy())
            labels_list.append(labels.numpy())
    
    X = np.vstack(features_list)
    y = np.hstack(labels_list)
    
    print("Applying SMOTE...")
    smote_tomek = SMOTETomek(sampling_strategy='auto', random_state=42)
    X_resampled, y_resampled = smote_tomek.fit_resample(X, y)
    
    print(f"Original dataset size: {len(y)}")
    print(f"Resampled dataset size: {len(y_resampled)}")
    
    # 리샘플된 데이터셋 생성
    resampled_dataset = TensorDataset(
        torch.FloatTensor(X_resampled), 
        torch.LongTensor(y_resampled)
    )
    resampled_loader = DataLoader(resampled_dataset, batch_size=64, shuffle=True)
    
    return resampled_loader

def train_classifier_on_smote(model, smote_loader, criterion, optimizer, device):
    """SMOTE로 생성된 특징 벡터로 모델의 분류기만 훈련하는 함수"""
    model.train()
    total_loss = 0
    
    # SMOTE 데이터 로더는 (features, labels)를 반환합니다.
    for features, labels in tqdm(smote_loader, desc="SMOTE Training"):
        features = features.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        
        # 백본을 거치지 않고 바로 융합 분류기로 전달합니다.
        outputs = model.fusion_classifier(features)
        loss = criterion(outputs, labels)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
    return total_loss / len(smote_loader)
    
def train_epoch(model, train_loader, criterion, optimizer, device, epoch, use_mixup=False):
    """한 에포크 훈련 (수정된 버전)"""
    model.train()
    total_loss = 0
    alpha = min(1.0, epoch / 20)
    
    for batch_idx, (axial_imgs, coronal_imgs, labels) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch} [Train]")):
        axial_imgs = axial_imgs.to(device)
        coronal_imgs = coronal_imgs.to(device)
        labels = labels.to(device)
        
        # ⭐️ 해결책 1: 루프 시작 시 Mixup 관련 변수 초기화
        lam = None
        labels_a, labels_b = None, None
        
        # Mixup 적용
        if use_mixup and epoch > 10 and random.random() < 0.3:
            axial_imgs, coronal_imgs, labels_a, labels_b, lam = mixup_batch(
                axial_imgs, coronal_imgs, labels
            )
            
        # 뷰 비활성화
        view_dropout = random.random()
        if view_dropout < 0.2:
            axial_imgs = None
        elif view_dropout < 0.4:
            coronal_imgs = None
            
        optimizer.zero_grad()
        
        # Forward pass
        if axial_imgs is not None and coronal_imgs is not None:
            fusion_pred, axial_pred, coronal_pred = model(axial_imgs, coronal_imgs)
            
            # ⭐️ 해결책 2: 'in locals()' 대신 'is not None'으로 안전하게 확인
            if use_mixup and lam is not None:
                fusion_loss = lam * criterion(fusion_pred, labels_a) + (1 - lam) * criterion(fusion_pred, labels_b)
                axial_loss = lam * criterion(axial_pred, labels_a) + (1 - lam) * criterion(axial_pred, labels_b)
                coronal_loss = lam * criterion(coronal_pred, labels_a) + (1 - lam) * criterion(coronal_pred, labels_b)
            else:
                fusion_loss = criterion(fusion_pred, labels)
                axial_loss = criterion(axial_pred, labels)
                coronal_loss = criterion(coronal_pred, labels)
            
            loss = alpha * fusion_loss + (1 - alpha) * 0.5 * (axial_loss + coronal_loss)
        else:
            pred, _, _ = model(axial_imgs, coronal_imgs)
            # ⭐️ 해결책 2: 'in locals()' 대신 'is not None'으로 안전하게 확인
            if use_mixup and lam is not None:
                loss = lam * criterion(pred, labels_a) + (1 - lam) * criterion(pred, labels_b)
            else:
                loss = criterion(pred, labels)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
        optimizer.step()
        
        total_loss += loss.item()
        
    return total_loss / len(train_loader)


