# Kidnify AI - 신장질환 자동 판독 AI 솔루션

## 🎯 프로젝트 개요

Kidnify AI는 CT 영상분석 기반 신장질환 자동 판독 AI 솔루션입니다.  
5-Fold 앙상블 모델, Grad-CAM XAI, MedGemma 판독서 생성을 통합한 종합 의료 AI 시스템입니다.

### 핵심 기능
- **자동 판독**: Normal(정상), Cyst(낭종), Tumor(종양), Stone(결석) 4가지 신장질환 자동 판독
- **앙상블 예측**: K-Fold 교차검증으로 훈련된 5개 모델의 앙상블 예측 (93.33% 정확도)
- **XAI 시각화**: Grad-CAM을 통한 AI 판단 근거 시각화
- **판독서 생성**: MedGemma-4B-IT 기반 전문 의료 판독서 자동 생성

## 📁 프로젝트 구조

```
kidnify_mvp/
├── app.py                          # Streamlit 웹 애플리케이션
├── kidnify_ensemble_predictor.py   # 5-Fold 앙상블 예측 시스템
├── kidnify_models.py               # 신장질환 판독 모델 정의
├── kidnify_xai.py                  # Grad-CAM XAI 시각화 모듈
├── kidnify_medgemma_mvp.py         # MedGemma 판독서 생성 모듈
├── requirements.txt                # 의존성 패키지
└── assets/
    └── kfold_models/              # 5개 학습된 모델 파일
        ├── fold_0_best_model.pth
        ├── fold_1_best_model.pth
        ├── fold_2_best_model.pth
        ├── fold_3_best_model.pth
        └── fold_4_best_model.pth
```

## 🚀 설치 및 실행

### 1. 환경 준비
```bash
# Python 가상환경 생성
python3 -m venv kidney_ai_env
source kidney_ai_env/bin/activate  # Linux/Mac
# kidney_ai_env\Scripts\activate   # Windows

# 의존성 설치
pip install -r requirements.txt
```

### 2. 환경 설정
```bash
# HuggingFace 토큰 설정 (MedGemma 모델 접근용)
export HF_TOKEN='your_huggingface_token'
```

### 3. 실행
```bash
streamlit run app.py
```

### 4. 접속
브라우저에서 `http://localhost:8501` 접속

## 🔄 처리 프로세스

### 1. 이미지 업로드 & AI 판독
**처리단계1: 이미지 업로드 및 전처리**
- 목적: 사용자 업로드 CT 이미지를 AI 모델 처리 가능한 표준 형태로 변환
- Axial/Coronal 뷰 CT 이미지를 웹 인터페이스를 통해 업로드하고 임시 저장
- 224×224 크기 리사이즈 및 ImageNet 표준 정규화로 딥러닝 모델 입력 형태 전처리

**처리단계2: AI 판독 실행**
- 목적: 다단계 AI 파이프라인을 통한 종합적 신장질환 판독 및 해석 제공
- 5개 앙상블 모델 예측 → Grad-CAM XAI 시각화 → MedGemma 판독서 생성 순차 실행
- 판독 확률, 모델 일치도, 신뢰도 등급 포함한 상세 분석 결과를 통합 대시보드로 제공

### 2. 앙상블 모델 구현
**처리단계1: 개별 모델 예측**
- 목적: K-Fold 교차검증으로 훈련된 5개 모델의 독립적 병변 분석
- K-Fold로 생성된 각 모델이 서로 다른 학습 데이터 관점에서 CT 이미지 분석
- 개별 모델마다 Normal/Cyst/Tumor/Stone 4개 클래스에 대한 확률값 계산 수행

**처리단계2: 앙상블 결합**
- 목적: 5개 모델의 예측 결과를 통합하여 안정적이고 정확한 최종 판독 도출
- 개별 모델들의 확률값을 평균내어 편향성과 개별 오차를 상쇄하고 일반화 성능 향상
- 모델 간 일치도 계산을 통해 예측 신뢰도를 정량적으로 평가하고 판독 확실성 제공

### 3. 앙상블 판독 결과 시각화
**처리단계: 앙상블 판독 결과 통합 시각화**
- 목적: 앙상블 모델의 최종 판독 결과와 개별 모델 예측을 종합적으로 시각화하여 판독 신뢰성 평가
- Normal/Cyst/Tumor/Stone 4개 클래스별 확률을 수평 막대그래프로 표시하고 5개 개별 모델의 예측 클래스와 신뢰도를 산점도로 동시 제공
- 클래스별 확률 분포와 모델 간 일치도를 한눈에 파악하여 최종 판독의 안정성과 신뢰성을 종합적으로 검증

### 4. XAI 시각화 & 판독서 생성
**처리단계1: XAI 시각화**
- 목적: AI 모델의 판독 판단 근거를 의료진이 이해할 수 있는 시각적 형태로 제공
- Grad-CAM 알고리즘으로 예측된 클래스에 대해 모델이 주목한 CT 이미지 영역 추출
- 원본 이미지와 컬러 히트맵 오버레이로 병변 위치를 직관적으로 시각화하여 해석 가능성 향상

**처리단계2: 의료 판독서 생성**
- 목적: AI 판독 결과를 의료진 활용 가능한 구조화된 전문 의료 문서로 변환
- MedGemma-4B-IT 모델이 판독명, 임상소견, 임상적 의의, 권고사항으로 구성된 의료 판독서 자동 생성
- 템플릿 기반 백업 시스템과 의료 고지사항 포함으로 안정적이고 안전한 판독서 제공

## 📊 기술 스택

### AI 모델
- **Kidnify Ensemble**: EfficientNet-B3 기반 5-Fold 앙상블 (93.33% 정확도)
- **MedGemma-4B-IT**: Google Health AI 의료 텍스트 생성 모델
- **Grad-CAM**: AI 판독 근거 시각화 기술

### 프레임워크
- **PyTorch**: 딥러닝 모델 인퍼런스 (≥1.13.0)
- **Transformers**: MedGemma 모델 로딩 (≥4.50.0)
- **Streamlit**: 웹 애플리케이션 (≥1.28.0)
- **HuggingFace Hub**: 모델 관리 (≥0.20.0)

## 💻 시스템 요구사항

### 하드웨어
- **CPU**: x86_64 아키텍처 (Intel/AMD)
- **RAM**: 최소 8GB (권장 16GB 이상)
- **GPU**: CUDA 호환 GPU 권장 (MedGemma 4B 모델용)
  - GPU 메모리 8GB 이상 권장
  - CPU 전용 실행 가능 (느린 속도)
- **저장공간**: 15GB 이상 (모델 파일 포함)

### 소프트웨어
- **Python**: 3.8 ~ 3.11
- **운영체제**: Ubuntu 18.04+, Windows 10+, macOS 10.15+
- **CUDA**: 11.8+ (GPU 사용 시)

## 🛡️ 보안 및 성능 최적화

### 보안 기능
- ✅ **환경변수 토큰 관리**: HF_TOKEN 환경변수를 통한 안전한 토큰 관리
- ✅ **입력 검증**: 판독 타입 및 신뢰도 범위 자동 검증
- ✅ **의료 고지사항**: 모든 판독서에 AI 생성 경고 및 전문의 검토 필요성 명시

### 성능 최적화
- ✅ **싱글톤 패턴**: MedGemma 모델 1회만 로딩 (15-30초 → 1-2초)
- ✅ **토큰 축소**: MAX_NEW_TOKENS 512 → 256으로 최적화
- ✅ **템플릿 모드**: MedGemma 비활성화 시 즉시 판독서 생성
- ✅ **Streamlit 캐싱**: 모델 로딩 캐싱으로 재실행 시 속도 향상

## 📋 주요 기능 상세

### 1. 판독 가능 질환
- **Normal (정상)**: 정상 신장 소견
- **Cyst (낭종)**: 신장 낭종 (Bosniak Category I)
- **Tumor (종양)**: 신장 종양 의심 소견
- **Stone (결석)**: 신장 결석

### 2. 판독 신뢰도 평가
- **높음 (🟢)**: 판독 결과의 신뢰도가 높음
- **보통 (🟡)**: 추가 검토 권장
- **낮음 (🔴)**: 전문의 확인 필수

### 3. 의료 판독서 구성
- **판독명**: AI가 판단한 판독명과 의학적 의미
- **일반적 임상 소견**: 해당 질환의 일반적인 CT 소견
- **임상적 의의**: 판독의 임상적 중요성
- **권고사항**: 추가 검사 및 치료 방향

## 🔧 문제 해결

### GPU 메모리 부족
```bash
export CUDA_VISIBLE_DEVICES=""  # CPU 모드로 강제 실행
```

### 포트 충돌
```bash
streamlit run app.py --server.port 8502  # 다른 포트 사용
```

### MedGemma 로딩 실패
- 고급 설정에서 "MedGemma AI 판독서 사용" 체크 해제
- 템플릿 모드로 즉시 판독서 생성 가능

## ⚠️ 중요 고지사항

- **연구 목적 전용**: 본 시스템은 연구 및 개발 목적으로만 사용하세요
- **임상 사용 금지**: 실제 임상 판독에는 절대 사용하지 마세요
- **전문의 검토 필수**: 모든 판독서는 영상의학과 전문의의 최종 검토가 필요합니다
- **약관 준수**: Google Health AI Developer Foundation 약관을 준수하세요

## 📝 사용 예시

```python
# 앙상블 예측
prediction_result = ensemble_model.predict_ensemble(
    axial_path="path/to/axial.jpg",
    coronal_path="path/to/coronal.jpg"
)

# XAI 시각화
xai_result = xai_model.analyze_image(
    image_path,
    target_class=predicted_class,
    view_type='axial'
)

# 판독서 생성
ai_report = generate_kidnify_medgemma_report(
    diagnosis="Tumor",
    confidence=0.87,
    model_agreement=0.82,
    use_medgemma=True  # False 시 템플릿 모드
)
```

## 🔮 향후 개선 방향

1. **성능 최적화**
   - 배치 처리 지원
   - GPU 메모리 최적화
   - 추론 속도 개선

2. **기능 확장**
   - 다국어 판독서 지원
   - 판독 히스토리 관리
   - 3D CT 볼륨 지원

3. **보안 강화**
   - 토큰 암호화 저장
   - 접근 로그 기록
   - 데이터 익명화

---

**Version**: 1.0.0  
**Last Updated**: 2024  
**License**: Research Use Only  
**Contact**: Kidnify AI Team

🏥 **Kidnify AI** - CT 영상분석 기반 신장질환 자동 판독 AI 솔루션
