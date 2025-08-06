"""
Ensemble Predictor - K-Fold 앙상블 예측 시스템
순수 앙상블 예측 기능만 포함
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional
import os
from pathlib import Path
import logging

from kidnify_models import ImprovedFlexibleFusionModel, load_model, preprocess_image, CLASS_NAMES

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 신뢰도 평가 임계값 상수
RELIABILITY_THRESHOLDS = {
    'VERY_HIGH': {'confidence': 0.9, 'agreement': 0.8},
    'HIGH': {'confidence': 0.8, 'agreement': 0.6},
    'MODERATE': {'confidence': 0.7, 'agreement': 0.4}
}

class EnsemblePredictor:
    """K-Fold 앙상블 예측기"""
    
    def __init__(self, model_dir: str = "./assets/kfold_models", device: str = None):
        """
        Args:
            model_dir: K-Fold 모델들이 저장된 디렉토리
            device: 계산 디바이스
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_dir = Path(model_dir)
        self.model_paths = []
        self.models = []
        
        # 모델 경로 찾기 및 로딩
        self._find_model_paths()
        self.analysis = self._load_models()
        
        logger.info(f"✅ {len(self.models)}개 모델 앙상블 준비 완료 (Device: {self.device})")
    
    def _find_model_paths(self):
        """K-Fold 모델 경로 찾기"""
        # fold_X_best_model.pth 패턴의 파일들 찾기
        for i in range(5):  # 0-4 fold
            model_path = self.model_dir / f"fold_{i}_best_model.pth"
            if model_path.exists():
                self.model_paths.append(str(model_path))
            else:
                logger.warning(f"모델 파일 없음: {model_path}")
        
        if not self.model_paths:
            # 대체 패턴 시도
            for model_file in self.model_dir.glob("*.pth"):
                self.model_paths.append(str(model_file))
        
        logger.info(f"📁 모델 파일 {len(self.model_paths)}개 발견")
        for path in self.model_paths:
            logger.info(f"   - {Path(path).name}")
    
    def _load_models(self):
        """모든 모델 로딩"""
        for i, model_path in enumerate(self.model_paths):
            try:
                model = load_model(model_path, self.device)
                self.models.append(model)
                logger.info(f"✅ 모델 {i+1} 로딩 완료: {Path(model_path).name}")
            except Exception as e:
                logger.error(f"❌ 모델 {i+1} 로딩 실패: {e}")
        
        return {
            'num_models': len(self.models),
            'model_paths': self.model_paths,
            'device': self.device
        }
    
    def predict_ensemble(self, axial_path: str = None, coronal_path: str = None) -> Dict:
        """
        앙상블 예측 수행
        
        Args:
            axial_path: Axial 뷰 이미지 경로
            coronal_path: Coronal 뷰 이미지 경로
            
        Returns:
            prediction_result: 앙상블 예측 결과
        """
        if not self.models:
            raise ValueError("로딩된 모델이 없습니다.")
        
        # 이미지 전처리
        axial_tensor, _ = preprocess_image(axial_path) if axial_path else (None, None)
        coronal_tensor, _ = preprocess_image(coronal_path) if coronal_path else (None, None)
        
        if axial_tensor is None and coronal_tensor is None:
            raise ValueError("적어도 하나의 이미지가 필요합니다.")
        
        # 각 모델별 예측
        all_predictions = []
        individual_predictions = []
        
        for i, model in enumerate(self.models):
            try:
                with torch.no_grad():
                    if axial_tensor is not None and coronal_tensor is not None:
                        pred, _, _ = model(
                            axial_tensor.to(self.device), 
                            coronal_tensor.to(self.device)
                        )
                    elif axial_tensor is not None:
                        pred, _, _ = model(axial_tensor.to(self.device), None)
                    else:
                        pred, _, _ = model(None, coronal_tensor.to(self.device))
                
                # 소프트맥스 적용
                prob = F.softmax(pred, dim=1)[0]
                all_predictions.append(prob.cpu().numpy())
                
                # 개별 모델 결과 저장
                predicted_class = int(torch.argmax(prob).item())
                confidence = float(torch.max(prob).item())
                
                individual_predictions.append({
                    'model_id': i,
                    'prediction': CLASS_NAMES[predicted_class],
                    'class_index': predicted_class,
                    'confidence': confidence,
                    'probabilities': prob.cpu().numpy().tolist()
                })
                
            except Exception as e:
                logger.error(f"모델 {i} 예측 실패: {e}")
                continue
        
        if not all_predictions:
            raise RuntimeError("모든 모델 예측이 실패했습니다.")
        
        # 앙상블 결과 계산
        ensemble_probs = np.mean(all_predictions, axis=0)
        ensemble_class = int(np.argmax(ensemble_probs))
        ensemble_confidence = float(np.max(ensemble_probs))
        
        # 모델 일치도 계산
        predicted_classes = [pred['class_index'] for pred in individual_predictions]
        model_agreement = np.sum(np.array(predicted_classes) == ensemble_class) / len(predicted_classes)
        
        # 신뢰도 등급 결정
        reliability = self._assess_reliability(ensemble_confidence, model_agreement)
        
        return {
            'ensemble_prediction': {
                'class': ensemble_class,
                'class_name': CLASS_NAMES[ensemble_class],
                'confidence': ensemble_confidence,
                'probabilities': ensemble_probs.tolist(),
                'class_index': ensemble_class
            },
            'individual_predictions': individual_predictions,
            'analysis': {
                'num_models': len(all_predictions),
                'model_agreement': model_agreement,
                'reliability': reliability,
                'input_info': {
                    'axial_provided': axial_path is not None,
                    'coronal_provided': coronal_path is not None
                }
            }
        }
    
    def _assess_reliability(self, confidence: float, agreement: float) -> str:
        """신뢰도 평가"""
        thresholds = RELIABILITY_THRESHOLDS
        
        if (confidence > thresholds['VERY_HIGH']['confidence'] and 
            agreement > thresholds['VERY_HIGH']['agreement']):
            return "매우 높음"
        elif (confidence > thresholds['HIGH']['confidence'] and 
              agreement > thresholds['HIGH']['agreement']):
            return "높음"
        elif (confidence > thresholds['MODERATE']['confidence'] and 
              agreement > thresholds['MODERATE']['agreement']):
            return "보통"
        else:
            return "낮음"

# 판독별 임계값 상수
DIAGNOSIS_THRESHOLDS = {
    'Stone': 0.8,    # 결석 판독에는 높은 신뢰도 필요
    'Tumor': 0.7,    # 종양 판독에는 보통 이상 신뢰도 필요
    'general': 0.6   # 일반적인 신뢰도 임계값
}

def assess_diagnostic_confidence(prediction_result: Dict) -> Dict:
    """판독 신뢰도 평가"""
    confidence_assessment = {
        'confidence_level': 'HIGH',
        'uncertainty_factors': [],
        'clinical_recommendations': []
    }
    
    pred = prediction_result['ensemble_prediction']
    analysis = prediction_result['analysis']
    class_name = pred['class_name']
    confidence = pred['confidence']
    
    # 클래스별 특별 처리
    if class_name == 'Stone':
        threshold = DIAGNOSIS_THRESHOLDS['Stone']
        if confidence < threshold:
            confidence_assessment['confidence_level'] = 'MODERATE'
            confidence_assessment['uncertainty_factors'].append('결석 판독 신뢰도가 낮습니다.')
            confidence_assessment['clinical_recommendations'].append('추가 영상 검사를 권장합니다.')
        else:
            confidence_assessment['clinical_recommendations'].append('비뇨기과 진료를 권장합니다.')
            
    elif class_name == 'Tumor':
        threshold = DIAGNOSIS_THRESHOLDS['Tumor']
        if confidence < threshold:
            confidence_assessment['confidence_level'] = 'LOW'
            confidence_assessment['uncertainty_factors'].append('종양 판독 신뢰도가 낮습니다.')
            confidence_assessment['clinical_recommendations'].append('즉시 전문의 상담이 필요합니다.')
        else:
            confidence_assessment['clinical_recommendations'].append('긴급 전문의 진료 및 정밀 검사가 필요합니다.')
    
    # 공통 검사항목들
    if analysis['model_agreement'] < 0.6:
        confidence_assessment['confidence_level'] = 'MODERATE'
        confidence_assessment['uncertainty_factors'].append('모델 간 예측 불일치가 높습니다.')
        confidence_assessment['clinical_recommendations'].append('재검사 또는 추가 검사를 고려하세요.')
    
    if confidence < DIAGNOSIS_THRESHOLDS['general']:
        confidence_assessment['confidence_level'] = 'LOW'
        confidence_assessment['uncertainty_factors'].append('전체적인 예측 신뢰도가 낮습니다.')
        confidence_assessment['clinical_recommendations'].append('다른 판독 방법을 병행하세요.')
    
    return confidence_assessment