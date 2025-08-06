# utils.py

# --- 필요한 라이브러리 import ---
import os, time, datetime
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

# ==========================================================
#              함수 및 클래스 '정의' 부분
# ==========================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def calculate_enhanced_class_weights(train_labels, stone_boost_factor=3.0):
    """
    🎯 핵심 개선: Stone 클래스 가중치 강화 (1.5x → 3.0x)
    """
    class_counts = np.bincount(train_labels)
    class_weights = len(train_labels) / (len(class_counts) * class_counts)
    
    # Stone 클래스 (인덱스 3) 가중치 특별 부스팅
    class_weights[3] *= stone_boost_factor  # 3.0x 부스팅
    
    print(f"🎯 클래스 가중치 (Stone {stone_boost_factor}x 부스팅):")
    class_names = ['Normal', 'Cyst', 'Tumor', 'Stone']
    for i, (name, weight) in enumerate(zip(class_names, class_weights)):
        print(f"   - {name}: {weight:.4f}")
    
    return class_weights

print("✅ 손실함수 정의 완료 (Stone 가중치 3.0x 강화)")

class MedicalFocalLoss(nn.Module):
    """의료 영상에 최적화된 Focal Loss"""
    def __init__(self, alpha=None, gamma=2.0, label_smoothing=0.1):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        
    def forward(self, inputs, targets):
        n_classes = inputs.size(-1)
        
        # Label smoothing
        targets_smooth = torch.zeros_like(inputs).scatter_(
            1, targets.unsqueeze(1), 1.0 - self.label_smoothing
        ) + self.label_smoothing / n_classes
        
        # Focal loss 계산
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        
        if self.alpha is not None:
            alpha_t = self.alpha.gather(0, targets)
            focal_loss = alpha_t.unsqueeze(1) * focal_loss
            
        return focal_loss.mean()

class EnhancedPerformanceMonitor:
    """
    성능 모니터링 클래스 (v2.1 + Stone 특화 강화)
    """
    def __init__(self, writer, class_names=['Normal', 'Cyst', 'Tumor', 'Stone']):
        self.writer = writer
        self.class_names = class_names
        self.best_metrics = {
            'val_loss': float('inf'),
            'f1_macro': 0,
            'stone_f1': 0,
            'stone_recall': 0,
            'overall_acc': 0
        }
        self.stone_f1_history = []  # Stone F1 추적
        
    def log_metrics(self, metrics, epoch):
        """메트릭 로깅 및 Stone 특화 모니터링"""
        # TensorBoard 로깅
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                self.writer.add_scalar(f'Metrics/{key}', value, epoch)
        
        # 🎯 Stone 클래스 특별 모니터링 강화
        stone_f1 = metrics.get('stone_f1', 0)
        stone_recall = metrics.get('stone_recall', 0)
        
        self.stone_f1_history.append(stone_f1)
        
        if stone_f1 > self.best_metrics['stone_f1']:
            improvement = stone_f1 - self.best_metrics['stone_f1']
            self.best_metrics['stone_f1'] = stone_f1
            print(f"🎯 새로운 Stone F1 최고기록: {stone_f1:.4f} (+{improvement:.4f})")
        
        # Stone 성능 경고 시스템
        warnings = []
        if epoch > 20:
            if stone_f1 < 0.2:
                warnings.append("⚠️  Stone F1이 너무 낮습니다 (< 0.2)")
            if stone_recall < 0.3:
                warnings.append("⚠️  Stone Recall이 너무 낮습니다 (< 0.3)")
            
            # Stone F1 개선 추세 확인
            if len(self.stone_f1_history) >= 10:
                recent_trend = np.mean(self.stone_f1_history[-5:]) - np.mean(self.stone_f1_history[-10:-5])
                if recent_trend < -0.01:
                    warnings.append("📉 Stone F1이 하락 추세입니다")
        
        for warning in warnings:
            print(warning)
        
        return warnings
    
    def should_save_model(self, metrics):
        """모델 저장 여부 결정 (Stone 성능 우선)"""
        val_loss = metrics.get('val_loss', float('inf'))
        f1_macro = metrics.get('f1_macro', 0)
        stone_f1 = metrics.get('stone_f1', 0)
        overall_acc = metrics.get('acc_fusion', 0)
        
        # 🎯 Stone F1 우선 저장 조건
        if stone_f1 > self.best_metrics['stone_f1'] * 1.05:  # 5% 이상 개선
            return True, "Stone F1 significant improvement"
        
        # 일반적인 저장 조건
        if val_loss < self.best_metrics['val_loss']:
            self.best_metrics['val_loss'] = val_loss
            return True, "Validation loss improvement"
        
        if f1_macro > self.best_metrics['f1_macro']:
            self.best_metrics['f1_macro'] = f1_macro
            return True, "Macro F1 improvement"
        
        if overall_acc > self.best_metrics['overall_acc']:
            self.best_metrics['overall_acc'] = overall_acc
            return True, "Overall accuracy improvement"
            
        return False, "No improvement"


class PerformanceMonitor:
    """성능 모니터링 클래스"""
    def __init__(self, writer, class_names=['Normal', 'Cyst', 'Tumor', 'Stone']):
        self.writer = writer
        self.class_names = class_names
        self.best_metrics = {
            'val_loss': float('inf'),
            'f1_macro': 0,
            'stone_f1': 0,
            'stone_recall': 0
        }
        
    def log_metrics(self, metrics, epoch):
        """메트릭 로깅 및 모니터링"""
        # TensorBoard 로깅
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                self.writer.add_scalar(f'Metrics/{key}', value, epoch)
        
        # Stone 클래스 특별 모니터링
        if 'stone_f1' in metrics and metrics['stone_f1'] > self.best_metrics['stone_f1']:
            self.best_metrics['stone_f1'] = metrics['stone_f1']
            print(f"🎯 New best Stone F1: {metrics['stone_f1']:.4f}")
        
        # 조기 종료 조건 체크
        warnings = []
        if 'stone_recall' in metrics and metrics['stone_recall'] < 0.5 and epoch > 30:
            warnings.append("Stone recall too low")
        
        return warnings
    
    def should_save_model(self, metrics):
        """모델 저장 여부 결정"""
        if metrics.get('val_loss', float('inf')) < self.best_metrics['val_loss']:
            self.best_metrics['val_loss'] = metrics['val_loss']
            return True
        if metrics.get('f1_macro', 0) > self.best_metrics['f1_macro']:
            self.best_metrics['f1_macro'] = metrics['f1_macro']
            return True
        return False

def calculate_medical_metrics(predictions, labels, num_classes=4):
    """의료 진단에 중요한 메트릭 계산"""
    predictions_np = predictions.cpu().numpy()
    labels_np = labels.cpu().numpy()
    
    # One-hot encoding
    labels_one_hot = F.one_hot(labels, num_classes).cpu().numpy()
    
    metrics = {}
    
    # 전체 메트릭
    try:
        metrics['auc_macro'] = roc_auc_score(labels_one_hot, predictions_np, multi_class='ovr', average='macro')
        metrics['auc_weighted'] = roc_auc_score(labels_one_hot, predictions_np, multi_class='ovr', average='weighted')
    except:
        metrics['auc_macro'] = 0
        metrics['auc_weighted'] = 0
    
    # 클래스별 민감도/특이도
    pred_classes = predictions.argmax(1)
    for i in range(num_classes):
        true_positive = ((pred_classes == i) & (labels == i)).sum().item()
        false_negative = ((pred_classes != i) & (labels == i)).sum().item()
        true_negative = ((pred_classes != i) & (labels != i)).sum().item()
        false_positive = ((pred_classes == i) & (labels != i)).sum().item()
        
        metrics[f'sensitivity_class_{i}'] = true_positive / (true_positive + false_negative + 1e-8)
        metrics[f'specificity_class_{i}'] = true_negative / (true_negative + false_positive + 1e-8)
    
    return metrics


def validate_epoch(model, val_loader, criterion, device, num_classes=4):
    """검증 에포크"""
    model.eval()
    total_loss = 0
    
    # 메트릭 초기화
    val_f1 = torchmetrics.F1Score(task="multiclass", num_classes=num_classes, average='macro').to(device)
    val_precision = torchmetrics.Precision(task="multiclass", num_classes=num_classes, average='macro').to(device)
    val_recall = torchmetrics.Recall(task="multiclass", num_classes=num_classes, average='macro').to(device)
    
    class_f1 = torchmetrics.F1Score(task="multiclass", num_classes=num_classes, average=None).to(device)
    class_recall = torchmetrics.Recall(task="multiclass", num_classes=num_classes, average=None).to(device)
    
    all_predictions = []
    all_labels = []
    all_probs = []
    
    correct_fusion = 0
    correct_axial = 0
    correct_coronal = 0
    total = 0
    
    with torch.no_grad():
        for axial_imgs, coronal_imgs, labels in tqdm(val_loader, desc="Validation"):
            axial_imgs = axial_imgs.to(device)
            coronal_imgs = coronal_imgs.to(device)
            labels = labels.to(device)
            
            # Fusion 예측
            fusion_pred, _, _ = model(axial_imgs, coronal_imgs)
            loss = criterion(fusion_pred, labels)
            total_loss += loss.item()
            
            probs = F.softmax(fusion_pred, dim=1)
            preds = torch.argmax(fusion_pred, dim=1)
            
            correct_fusion += (preds == labels).sum().item()
            
            # 개별 뷰 예측
            axial_only, _, _ = model(axial_imgs, None)
            _, _, coronal_only = model(None, coronal_imgs)
            
            correct_axial += (torch.argmax(axial_only, dim=1) == labels).sum().item()
            correct_coronal += (torch.argmax(coronal_only, dim=1) == labels).sum().item()
            
            total += labels.size(0)
            
            # 메트릭 업데이트
            val_f1.update(preds, labels)
            val_precision.update(preds, labels)
            val_recall.update(preds, labels)
            class_f1.update(preds, labels)
            class_recall.update(preds, labels)
            
            all_predictions.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.append(probs.cpu())
    
    # 메트릭 계산
    metrics = {
        'val_loss': total_loss / len(val_loader),
        'acc_fusion': 100 * correct_fusion / total,
        'acc_axial': 100 * correct_axial / total,
        'acc_coronal': 100 * correct_coronal / total,
        'f1_macro': val_f1.compute().item(),
        'precision': val_precision.compute().item(),
        'recall': val_recall.compute().item()
    }
    
    # 클래스별 F1 및 Recall
    class_f1_scores = class_f1.compute()
    class_recall_scores = class_recall.compute()
    class_names = ['Normal', 'Cyst', 'Tumor', 'Stone'] # ⭐️ 대문자로 시작하도록 변경
    
    for i, class_name in enumerate(class_names):
        # ⭐️ .lower()를 사용하여 키를 소문자로 통일
        metrics[f'{class_name.lower()}_f1'] = class_f1_scores[i].item()
        metrics[f'{class_name.lower()}_recall'] = class_recall_scores[i].item()
    # 의료 메트릭 추가
    all_probs = torch.cat(all_probs)
    medical_metrics = calculate_medical_metrics(all_probs, torch.tensor(all_labels), num_classes)
    metrics.update(medical_metrics)
    
    return metrics, all_predictions, all_labels


# utils.py에 추가할 K-Fold 관련 클래스
# 기존 utils.py 파일 맨 아래에 추가하세요

class KFoldProgressMonitor:
    """K-Fold 진행 상황 모니터링 클래스"""
    
    def __init__(self, k_folds=5):
        self.k_folds = k_folds
        self.fold_results = []
        self.start_time = None
        
    def start_kfold(self):
        """K-Fold 시작"""
        self.start_time = time.time()
        print(f"🔄 {self.k_folds}-Fold Cross Validation 시작")
        print(f"⏰ 시작 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
    def log_fold_completion(self, fold_num, fold_result):
        """Fold 완료 로깅"""
        self.fold_results.append(fold_result)
        
        elapsed_time = time.time() - self.start_time
        avg_time_per_fold = elapsed_time / (fold_num + 1)
        estimated_total_time = avg_time_per_fold * self.k_folds
        remaining_time = estimated_total_time - elapsed_time
        
        print(f"\n📊 Fold {fold_num + 1}/{self.k_folds} 완료")
        print(f"   소요 시간: {fold_result['training_time']/60:.1f}분")
        print(f"   누적 시간: {elapsed_time/60:.1f}분")
        print(f"   예상 잔여 시간: {remaining_time/60:.1f}분")
        print(f"   Val F1: {fold_result['val_metrics']['f1_macro']:.4f}")
        print(f"   Test Stone F1: {fold_result['test_metrics'].get('stone_f1', 0):.4f}")
        
        # 진행률 바
        progress = (fold_num + 1) / self.k_folds
        bar_length = 30
        filled_length = int(bar_length * progress)
        bar = '█' * filled_length + '-' * (bar_length - filled_length)
        print(f"   진행률: |{bar}| {progress*100:.1f}%")
        
    def get_intermediate_summary(self):
        """중간 요약 통계"""
        if len(self.fold_results) < 2:
            return None
            
        completed_folds = len(self.fold_results)
        
        # 현재까지의 평균 성능
        test_f1_scores = [r['test_metrics']['f1_macro'] for r in self.fold_results]
        stone_f1_scores = [r['test_metrics'].get('stone_f1', 0) for r in self.fold_results]
        
        summary = {
            'completed_folds': completed_folds,
            'avg_test_f1': np.mean(test_f1_scores),
            'std_test_f1': np.std(test_f1_scores),
            'avg_stone_f1': np.mean(stone_f1_scores),
            'std_stone_f1': np.std(stone_f1_scores),
            'avg_training_time': np.mean([r['training_time'] for r in self.fold_results])
        }
        
        return summary

def create_kfold_visualization(kfold_results, save_dir=None):
    """K-Fold 결과 시각화"""
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    fold_results = kfold_results['fold_results']
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('K-Fold Cross Validation Results', fontsize=16)
    
    # 1. Fold별 Test F1 점수
    ax1 = axes[0, 0]
    folds = range(1, len(fold_results) + 1)
    test_f1_scores = [fold['test_metrics']['f1_macro'] for fold in fold_results]
    stone_f1_scores = [fold['test_metrics'].get('stone_f1', 0) for fold in fold_results]
    
    ax1.plot(folds, test_f1_scores, 'o-', linewidth=2, markersize=8, label='Macro F1')
    ax1.plot(folds, stone_f1_scores, 's-', linewidth=2, markersize=8, label='Stone F1')
    ax1.axhline(y=np.mean(test_f1_scores), color='blue', linestyle='--', alpha=0.7)
    ax1.axhline(y=np.mean(stone_f1_scores), color='orange', linestyle='--', alpha=0.7)
    ax1.set_title('Test F1 Scores Across Folds')
    ax1.set_xlabel('Fold')
    ax1.set_ylabel('F1 Score')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. 메트릭 분포 박스플롯
    ax2 = axes[0, 1]
    metrics_data = [
        [fold['test_metrics']['f1_macro'] for fold in fold_results],
        [fold['test_metrics'].get('stone_f1', 0) for fold in fold_results],
        [fold['test_metrics']['acc_fusion'] for fold in fold_results]
    ]
    
    box_plot = ax2.boxplot(metrics_data, labels=['Macro F1', 'Stone F1', 'Accuracy'])
    ax2.set_title('Metrics Distribution')
    ax2.set_ylabel('Score')
    ax2.grid(True, alpha=0.3)
    
    # 3. 훈련 시간 분석
    ax3 = axes[0, 2]
    training_times = [fold['training_time']/60 for fold in fold_results]  # 분 단위
    final_epochs = [fold['final_epoch'] for fold in fold_results]
    
    ax3.bar(folds, training_times, alpha=0.7, color='skyblue', label='Training Time (min)')
    ax3_twin = ax3.twinx()
    ax3_twin.plot(folds, final_epochs, 'ro-', label='Final Epoch')
    
    ax3.set_title('Training Time & Epochs')
    ax3.set_xlabel('Fold')
    ax3.set_ylabel('Training Time (minutes)', color='blue')
    ax3_twin.set_ylabel('Final Epoch', color='red')
    ax3.legend(loc='upper left')
    ax3_twin.legend(loc='upper right')
    
    # 4. 앙상블 vs 개별 Fold 성능
    ax4 = axes[1, 0]
    individual_accuracies = [fold['test_metrics']['acc_fusion'] for fold in fold_results]
    ensemble_accuracy = kfold_results['ensemble_results']['accuracy']
    
    ax4.bar(folds, individual_accuracies, alpha=0.7, label='Individual Folds')
    ax4.axhline(y=ensemble_accuracy, color='red', linestyle='-', linewidth=3, 
               label=f'Ensemble: {ensemble_accuracy:.3f}')
    ax4.set_title('Individual vs Ensemble Performance')
    ax4.set_xlabel('Fold')
    ax4.set_ylabel('Accuracy')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 5. 전체 혼동 행렬 (모든 fold 통합)
    ax5 = axes[1, 1]
    all_test_preds = []
    all_test_labels = []
    for fold in fold_results:
        all_test_preds.extend(fold['test_predictions'])
        all_test_labels.extend(fold['test_labels'])
    
    cm = confusion_matrix(all_test_labels, all_test_preds)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    sns.heatmap(cm_normalized, annot=True, fmt='.3f', cmap='Blues',
               xticklabels=['Normal', 'Cyst', 'Tumor', 'Stone'],
               yticklabels=['Normal', 'Cyst', 'Tumor', 'Stone'],
               ax=ax5)
    ax5.set_title('Overall Confusion Matrix')
    ax5.set_xlabel('Predicted')
    ax5.set_ylabel('Actual')
    
    # 6. 성능 안정성 분석
    ax6 = axes[1, 2]
    metrics_names = ['F1 Macro', 'Stone F1', 'Accuracy']
    cv_scores = [
        np.std([fold['test_metrics']['f1_macro'] for fold in fold_results]) / 
        np.mean([fold['test_metrics']['f1_macro'] for fold in fold_results]),
        
        np.std([fold['test_metrics'].get('stone_f1', 0) for fold in fold_results]) / 
        np.mean([fold['test_metrics'].get('stone_f1', 0) for fold in fold_results]),
        
        np.std([fold['test_metrics']['acc_fusion'] for fold in fold_results]) / 
        np.mean([fold['test_metrics']['acc_fusion'] for fold in fold_results])
    ]
    
    colors = ['green' if cv < 0.1 else 'orange' if cv < 0.2 else 'red' for cv in cv_scores]
    bars = ax6.bar(metrics_names, cv_scores, color=colors, alpha=0.7)
    ax6.set_title('Model Stability (Coefficient of Variation)')
    ax6.set_ylabel('CV Score (lower is better)')
    ax6.axhline(y=0.1, color='green', linestyle='--', alpha=0.7, label='Good (<0.1)')
    ax6.axhline(y=0.2, color='orange', linestyle='--', alpha=0.7, label='Fair (<0.2)')
    ax6.legend()
    
    # 값 표시
    for bar, cv in zip(bars, cv_scores):
        ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{cv:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    
    if save_dir:
        plt.savefig(f"{save_dir}/kfold_analysis.png", dpi=300, bbox_inches='tight')
        print(f"📊 K-Fold 시각화 저장: {save_dir}/kfold_analysis.png")
    
    plt.show()

def print_kfold_summary(kfold_results):
    """K-Fold 결과 요약 출력"""
    fold_results = kfold_results['fold_results']
    summary_metrics = kfold_results['summary_metrics']
    ensemble_results = kfold_results['ensemble_results']
    
    print("\n" + "="*80)
    print("📊 K-Fold Cross Validation 최종 요약")
    print("="*80)
    
    # 전체 성능 요약
    print(f"\n🎯 전체 성능 요약:")
    print(f"   수행된 Fold 수: {len(fold_results)}")
    print(f"   총 소요 시간: {kfold_results['total_time']/3600:.2f}시간")
    print(f"   평균 Fold 시간: {np.mean([f['training_time'] for f in fold_results])/60:.1f}분")
    
    # 주요 메트릭
    print(f"\n📈 주요 메트릭 (Test Set):")
    for metric_name, stats in summary_metrics.items():
        print(f"   {metric_name.upper()}:")
        print(f"      평균: {stats['test_mean']:.4f} ± {stats['test_std']:.4f}")
        
        # 안정성 평가
        cv = stats['test_std'] / stats['test_mean'] if stats['test_mean'] > 0 else 0
        if cv < 0.05:
            stability = "매우 안정적"
        elif cv < 0.1:
            stability = "안정적"
        elif cv < 0.2:
            stability = "보통"
        else:
            stability = "불안정"
        print(f"      안정성: {stability} (CV: {cv:.3f})")
    
    # 앙상블 성능
    print(f"\n🔮 앙상블 성능:")
    print(f"   앙상블 정확도: {ensemble_results['accuracy']:.4f}")
    print(f"   평균 신뢰도: {np.mean(ensemble_results['confidence']):.4f}")
    print(f"   평균 불확실성: {np.mean(ensemble_results['uncertainty']):.4f}")
    
    # 개별 vs 앙상블 비교
    individual_accuracies = [f['test_metrics']['acc_fusion'] for f in fold_results]
    print(f"   개별 Fold 평균: {np.mean(individual_accuracies):.4f}")
    print(f"   앙상블 개선: {ensemble_results['accuracy'] - np.mean(individual_accuracies):.4f}")
    
    # 의료 안전성 분석
    print(f"\n🏥 의료 안전성 분석:")
    stone_sensitivities = [f['test_metrics'].get('stone_recall', 0) for f in fold_results]
    avg_stone_sensitivity = np.mean(stone_sensitivities)
    
    if avg_stone_sensitivity >= 0.9:
        safety_grade = "SAFE"
        safety_color = "🟢"
    elif avg_stone_sensitivity >= 0.8:
        safety_grade = "ACCEPTABLE"
        safety_color = "🟡"
    elif avg_stone_sensitivity >= 0.7:
        safety_grade = "CAUTION"
        safety_color = "🟠"
    else:
        safety_grade = "UNSAFE"
        safety_color = "🔴"
    
    print(f"   Stone 평균 민감도: {avg_stone_sensitivity:.4f}")
    print(f"   안전성 등급: {safety_color} {safety_grade}")
    
    # 최고/최저 성능 Fold
    f1_scores = [f['test_metrics']['f1_macro'] for f in fold_results]
    best_fold = np.argmax(f1_scores)
    worst_fold = np.argmin(f1_scores)
    
    print(f"\n🏆 성능 분석:")
    print(f"   최고 성능 Fold: {best_fold + 1} (F1: {f1_scores[best_fold]:.4f})")
    print(f"   최저 성능 Fold: {worst_fold + 1} (F1: {f1_scores[worst_fold]:.4f})")
    print(f"   성능 편차: {max(f1_scores) - min(f1_scores):.4f}")
    
    # 권장사항
    print(f"\n💡 권장사항:")
    
    if avg_stone_sensitivity < 0.8:
        print("   🔴 CRITICAL: Stone 민감도가 낮습니다. 즉시 개선이 필요합니다.")
        print("      - Stone 클래스 데이터 추가 수집")
        print("      - 더 강한 증강 기법 적용")
        print("      - 클래스 가중치 재조정")
    
    if summary_metrics['f1_macro']['test_std'] > 0.05:
        print("   🟡 모델 성능의 편차가 큽니다.")
        print("      - 하이퍼파라미터 안정화")
        print("      - 더 많은 fold 수행 고려")
    
    if ensemble_results['accuracy'] - np.mean(individual_accuracies) < 0.01:
        print("   🟡 앙상블 개선 효과가 제한적입니다.")
        print("      - 모델 다양성 증가 방안 고려")
        print("      - 다른 백본 아키텍처 조합")
    
    if ensemble_results['accuracy'] > 0.9 and avg_stone_sensitivity > 0.85:
        print("   ✅ 우수한 성능입니다!")
        print("      - 실제 임상 데이터로 추가 검증 권장")
        print("      - 배포 준비 단계로 진행 가능")
    
    print("\n" + "="*80)