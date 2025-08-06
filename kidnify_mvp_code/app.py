"""
Kidney AI - CT 영상분석 기반 신장질환 자동 판독 AI 솔루션
Streamlit 웹 애플리케이션
"""

import streamlit as st
from PIL import Image
import plotly.graph_objects as go
import os
import tempfile
import base64
from io import BytesIO
import numpy as np

from kidnify_ensemble_predictor import EnsemblePredictor, assess_diagnostic_confidence
from kidnify_models import CLASS_NAMES
from kidnify_xai import KidnifyXAI
from kidnify_medgemma_mvp import generate_kidnify_medgemma_report

# 클래스명 한국어 매핑
CLASS_NAME_KOREAN = {
    'Normal': 'Normal(정상)',
    'Cyst': 'Cyst(낭종)', 
    'Tumor': 'Tumor(종양)',
    'Stone': 'Stone(결석)'
}

# 페이지 설정
st.set_page_config(
    page_title="Kidnify AI 솔루션",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# 스타일
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #1e3c72 0%, #2a5298 100%);
        padding: 2rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    .metric-card {
        background: #444444;
        border: 1px solid #555555;
        border-radius: 10px;
        padding: 1.5rem;
        margin: 0.5rem 0;
        color: white;
    }
    
    .metric-card h4 {
        color: white;
        margin-bottom: 10px;
    }
    
    .metric-card p {
        color: #e0e0e0 !important;
    }
    
    .diagnosis-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        margin: 1rem 0;
    }
    
</style>
""", unsafe_allow_html=True)

# 앙상블 모델 및 XAI 초기화 (캐싱)
@st.cache_resource
def load_models():
    """앙상블 모델 및 XAI 로딩 (캐싱)"""
    try:
        ensemble_model = EnsemblePredictor()
        # 첫 번째 모델을 사용해서 XAI 초기화
        if ensemble_model.models:
            xai_model = KidnifyXAI(ensemble_model.models[0])
            return ensemble_model, xai_model
        else:
            return ensemble_model, None
    except Exception as e:
        st.error(f"모델 로딩 실패: {str(e)}")
        return None, None

def save_uploaded_file(uploaded_file):
    """업로드된 파일 임시 저장"""
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            return tmp_file.name
    except Exception as e:
        st.error(f"파일 저장 실패: {str(e)}")
        return None

def display_fixed_size_image(image, caption, size=300):
    """고정 크기로 이미지 표시 (300x300 정사각형)"""
    try:
        # PIL 이미지를 base64로 변환
        buffered = BytesIO()
        image.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode()
        
        # CSS로 완전 고정 크기 적용
        st.markdown(
            f'''
            <div style="text-align: center;">
                <img src="data:image/png;base64,{img_str}" 
                     style="width:{size}px; height:{size}px; object-fit:cover; border-radius:8px; border:1px solid #ddd;" 
                     alt="{caption}" />
                <p style="text-align: center; margin-top: 8px; color: #666; font-size: 14px;">{caption}</p>
            </div>
            ''',
            unsafe_allow_html=True
        )
    except Exception as e:
        st.error(f"이미지 표시 실패: {e}")
        # 폴백: 기본 streamlit 이미지
        st.image(image, caption=caption, width=size)

def display_xai_comparison(original_image, xai_image, view_type, size=300):
    """원본과 XAI 이미지를 나란히 표시 (각각 300x300)"""
    try:
        # 원본 이미지 변환
        orig_buffered = BytesIO()
        original_image.save(orig_buffered, format="PNG")
        orig_str = base64.b64encode(orig_buffered.getvalue()).decode()
        
        # XAI 이미지 변환 (numpy array를 PIL로 변환)
        if isinstance(xai_image, np.ndarray):
            xai_pil = Image.fromarray(xai_image.astype('uint8'))
        else:
            xai_pil = xai_image
            
        xai_buffered = BytesIO()
        xai_pil.save(xai_buffered, format="PNG")
        xai_str = base64.b64encode(xai_buffered.getvalue()).decode()
        
        # 나란히 표시
        st.markdown(
            f'''
            <div style="display: flex; justify-content: center; gap: 10px; margin: 10px 0;">
                <div style="text-align: center;">
                    <img src="data:image/png;base64,{orig_str}" 
                         style="width:{size}px; height:{size}px; object-fit:cover; border-radius:8px; border:1px solid #ddd;" 
                         alt="원본 {view_type}" />
                    <p style="text-align: center; margin-top: 5px; color: #666; font-size: 12px;">원본</p>
                </div>
                <div style="text-align: center;">
                    <img src="data:image/png;base64,{xai_str}" 
                         style="width:{size}px; height:{size}px; object-fit:cover; border-radius:8px; border:1px solid #ddd;" 
                         alt="XAI 분석 {view_type}" />
                    <p style="text-align: center; margin-top: 5px; color: #666; font-size: 12px;">XAI 분석</p>
                </div>
            </div>
            ''',
            unsafe_allow_html=True
        )
    except Exception as e:
        st.error(f"XAI 이미지 표시 실패: {e}")
        # 폴백: 기본 streamlit 이미지
        col1, col2 = st.columns(2)
        with col1:
            st.image(original_image, caption=f"원본 {view_type}", width=size)
        with col2:
            st.image(xai_image, caption=f"XAI 분석 {view_type}", width=size)

def create_probability_chart(probabilities, class_names):
    """확률 막대 차트 생성"""
    colors = ['#2E8B57', '#4169E1', '#FF6347', '#DC143C']  # Normal, Cyst, Tumor, Stone
    
    # 클래스명에 한국어 매핑 적용
    korean_class_names = [CLASS_NAME_KOREAN.get(name, name) for name in class_names]
    
    fig = go.Figure(data=[
        go.Bar(
            x=probabilities,
            y=korean_class_names,
            orientation='h',
            marker_color=colors,
            text=[f'{p:.1%}' for p in probabilities],
            textposition='inside'
        )
    ])
    
    fig.update_layout(
        # title="AI 판독 확률",
        xaxis_title="확률",
        yaxis_title="판독 클래스",
        height=300,
        margin=dict(l=20, r=20, t=40, b=20)
    )
    
    return fig

def create_model_agreement_chart(individual_predictions):
    """모델별 예측 일치도 차트"""
    # 모델명을 1-5로 변경 (기존 0-4에서 1을 더함)
    model_names = [f"Model {pred['model_id'] + 1}" for pred in individual_predictions]
    predictions = [pred['prediction'] for pred in individual_predictions]
    confidences = [pred['confidence'] for pred in individual_predictions]
    
    fig = go.Figure(data=[
        go.Scatter(
            x=model_names,
            y=confidences,
            mode='markers+lines',
            marker=dict(size=12, color=confidences, colorscale='Viridis'),
            text=[f'{pred}<br>{conf:.1%}' for pred, conf in zip(predictions, confidences)],
            textposition='top center'
        )
    ])
    
    fig.update_layout(
        # title="모델별 예측 결과",
        xaxis_title="모델",
        yaxis_title="신뢰도",
        # Y축을 0-1로 고정
        yaxis=dict(range=[0, 1]),
        height=300,
        margin=dict(l=20, r=20, t=40, b=20)
    )
    
    return fig

def display_confidence_assessment(confidence):
    """판독 신뢰도 평가 표시"""
    level_config = {
        'HIGH': {
            'message': "🟢 **신뢰도 등급: 높음** - 판독 결과의 신뢰도가 높습니다.",
            'display_func': st.success,
            'factor_icon': "⚠️"
        },
        'MODERATE': {
            'message': "🟡 **신뢰도 등급: 보통** - 추가 검토가 권장됩니다.",
            'display_func': st.warning,
            'factor_icon': "⚠️"
        },
        'LOW': {
            'message': "🔴 **신뢰도 등급: 낮음** - 판독 신뢰도가 낮아 전문의 확인이 필요합니다.",
            'display_func': st.error,
            'factor_icon': "🚨"
        }
    }
    
    level = confidence['confidence_level']
    config = level_config.get(level, level_config['LOW'])
    
    config['display_func'](config['message'])
    
    for factor in confidence['uncertainty_factors']:
        config['display_func'](f"{config['factor_icon']} {factor}")


# 메인 UI
def main():
    # 헤더
    st.markdown("""
    <div class="main-header">
        <h1>🏥 Kidnify AI</h1>
        <h3>CT 영상분석 기반 신장질환 자동 판독 AI 솔루션</h3>
        <p>5-Fold 앙상블 + Grad-CAM XAI + MedGemma 판독서 자동생성 | 93.33% 검증 정확도</p>
    </div>
    """, unsafe_allow_html=True)
    
    # 모델 로딩
    ensemble_model, xai_model = load_models()
    if ensemble_model is None:
        st.error("❌ 모델을 로딩할 수 없습니다. 관리자에게 문의하세요.")
        return
    
    if xai_model is None:
        st.warning("⚠️ XAI 모델 로딩 실패. 기본 기능만 사용 가능합니다.")
    
    # 사이드바 - 파일 업로드
    st.sidebar.header("📁 이미지 업로드")
    
    axial_file = st.sidebar.file_uploader(
        "Axial 뷰 이미지",
        type=['jpg', 'jpeg', 'png'],
        help="신장의 가로 단면 CT 이미지를 업로드하세요"
    )
    
    coronal_file = st.sidebar.file_uploader(
        "Coronal 뷰 이미지",
        type=['jpg', 'jpeg', 'png'],
        help="신장의 세로 단면 CT 이미지를 업로드하세요"
    )
    
    # 고급 설정
    st.sidebar.header("⚙️ 고급 설정")
    
    # MedGemma 사용 옵션 (성능 문제 시 끌 수 있음)
    use_medgemma = st.sidebar.checkbox(
        "MedGemma AI 판독서 사용",
        value=False,  # 기본값을 False로 설정 (빠른 실행)
        help="체크 해제시 템플릿 기반 빠른 판독서를 사용합니다. (로딩 시간 단축)"
    )
    
    if use_medgemma:
        st.sidebar.info("🤖 MedGemma 첫 실행시 모델 로딩에 15-30초가 소요됩니다.")
    else:
        st.sidebar.info("⚡ 템플릿 모드 - 즉시 판독서 생성")
    
    # XAI 기능은 무조건 활성화
    enable_xai = True
    
    # 메인 컨텐츠
    if axial_file or coronal_file:
        # 업로드된 이미지 표시
        col1, col2 = st.columns(2)
        
        axial_path, coronal_path = None, None
        
        with col1:
            if axial_file:
                st.subheader("📸 Axial 뷰")
                image = Image.open(axial_file)
                display_fixed_size_image(image, "Axial CT 이미지", 300)
                axial_path = save_uploaded_file(axial_file)
        
        with col2:
            if coronal_file:
                st.subheader("📸 Coronal 뷰")
                image = Image.open(coronal_file)
                display_fixed_size_image(image, "Coronal CT 이미지", 300)
                coronal_path = save_uploaded_file(coronal_file)
        
        # 판독 실행 버튼
        if st.button("🔍 AI 판독 시작", type="primary", use_container_width=True):
            with st.spinner("AI가 이미지를 분석하고 있습니다..."):
                try:
                    # 앙상블 예측
                    prediction_result = ensemble_model.predict_ensemble(
                        axial_path=axial_path,
                        coronal_path=coronal_path
                    )
                    
                    # 판독 결과 표시
                    pred = prediction_result['ensemble_prediction']
                    analysis = prediction_result['analysis']
                    
                    # 판독 신뢰도 평가
                    confidence_assessment = assess_diagnostic_confidence(prediction_result)
                    
                    # 신뢰도 등급에 따른 아이콘 설정
                    reliability_icons = {
                        'HIGH': '🟢',
                        'MODERATE': '🟡', 
                        'LOW': '🔴'
                    }
                    reliability_names = {
                        'HIGH': '높음',
                        'MODERATE': '보통',
                        'LOW': '낮음'
                    }
                    
                    confidence_level = confidence_assessment['confidence_level']
                    icon = reliability_icons.get(confidence_level, '🟡')
                    level_name = reliability_names.get(confidence_level, '보통')
                    
                    st.markdown(f"""
                    <div class="diagnosis-card">
                        <h2>🎯 AI 판독 결과</h2>
                        <h1>{CLASS_NAME_KOREAN.get(pred['class_name'], pred['class_name'])}</h1>
                        <h3>신뢰도: {pred['confidence']:.1%} | {icon} 신뢰도 등급: {level_name}</h3>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # 상세 분석 결과 (항상 표시)
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.subheader("📊 클래스별 확률")
                        prob_chart = create_probability_chart(pred['probabilities'], CLASS_NAMES)
                        st.plotly_chart(prob_chart, use_container_width=True)
                    
                    with col2:
                        st.subheader("🤖 모델별 예측")
                        model_chart = create_model_agreement_chart(prediction_result['individual_predictions'])
                        st.plotly_chart(model_chart, use_container_width=True)
                    
                    
                    # XAI 분석 (새로운 xai_visualizer 구조)
                    if enable_xai and xai_model is not None:
                        
                        try:
                            xai_results = {}
                            
                            # 고정 설정값
                            colormap = 'jet'
                            alpha = 0.5
                            
                            # Axial 뷰 XAI 분석
                            if axial_path:
                                axial_result = xai_model.analyze_image(
                                    axial_path,
                                    target_class=pred['class_index'],
                                    view_type='axial',
                                    colormap=colormap,
                                    alpha=alpha
                                )
                                xai_results['axial'] = axial_result
                            
                            # Coronal 뷰 XAI 분석
                            if coronal_path:
                                coronal_result = xai_model.analyze_image(
                                    coronal_path,
                                    target_class=pred['class_index'],
                                    view_type='coronal',
                                    colormap=colormap,
                                    alpha=alpha
                                )
                                xai_results['coronal'] = coronal_result
                            
                            # 결과 표시
                            if xai_results:
                                # XAI 결과를 좌우로 나누어 표시
                                xai_col1, xai_col2 = st.columns(2)
                                
                                # Axial 뷰 결과 (좌측)
                                if 'axial' in xai_results:
                                    with xai_col1:
                                        st.subheader("📸 Axial 뷰 분석")
                                        axial_result = xai_results['axial']
                                        # 원본 이미지 로드
                                        axial_original = Image.open(axial_path)
                                        display_xai_comparison(axial_original, axial_result['visualization'], "Axial", 300)
                                
                                # Coronal 뷰 결과 (우측)
                                if 'coronal' in xai_results:
                                    with xai_col2:
                                        st.subheader("📸 Coronal 뷰 분석") 
                                        coronal_result = xai_results['coronal']
                                        # 원본 이미지 로드
                                        coronal_original = Image.open(coronal_path)
                                        display_xai_comparison(coronal_original, coronal_result['visualization'], "Coronal", 300)
                                
                                # 판독서
                                st.subheader("📋 Kidnify 판독서")
                                
                                # AI 판독서 생성 (MedGemma 또는 템플릿)
                                spinner_msg = "MedGemma AI가 판독서를 생성하고 있습니다..." if use_medgemma else "판독서를 생성하고 있습니다..."
                                with st.spinner(spinner_msg):
                                    # use_medgemma 플래그 전달
                                    ai_report = generate_kidnify_medgemma_report(
                                        diagnosis=pred['class_name'],
                                        confidence=pred['confidence'],
                                        model_agreement=analysis.get('model_agreement'),
                                        use_medgemma=use_medgemma
                                    )
                                    
                                    # MedGemma 성공 여부 확인 (MedGemma 특유의 마커 체크)
                                    if "MedGemma로 생성된 보조 자료" in ai_report:
                                        st.info("🤖 Kidnify AI + MedGemma로 생성된 의료 판독서")
                                    else:
                                        st.info("📋 템플릿 기반 의료 판독서")
                                    
                                    st.markdown(ai_report)
                            
                        except Exception as e:
                            st.error(f"XAI 분석 중 오류 발생: {str(e)}")
                            import traceback
                            st.code(traceback.format_exc())
                    elif enable_xai:
                        st.warning("⚠️ XAI 기능을 사용할 수 없습니다. 모델 로딩을 확인해주세요.")
                    
                    
                    # 정리
                    if axial_path and os.path.exists(axial_path):
                        os.unlink(axial_path)
                    if coronal_path and os.path.exists(coronal_path):
                        os.unlink(coronal_path)
                        
                except Exception as e:
                    st.error(f"판독 중 오류 발생: {str(e)}")
                    st.info("이미지 형식이나 품질을 확인해주세요.")
    
    else:
        # 시작 가이드 - 더 눈에 띄게
        st.markdown("""
        <div style="background: linear-gradient(90deg, #e3f2fd 0%, #f3e5f5 100%); 
                    padding: 20px; border-radius: 10px; text-align: center; margin: 20px 0;">
            <h3 style="color: #1565c0; margin-bottom: 10px;">🚀 시작하기</h3>
            <p style="font-size: 16px; color: #333; margin: 0;">
                좌측 사이드바에서 신장 CT 이미지를 업로드하세요
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        # 메인 기능 소개 - 2x2 그리드로 변경
        st.markdown("### ✨ 주요 기능")
        
        # 첫 번째 행
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            <div class="metric-card">
                <h4>🎯 판독 가능 질환</h4>
                <p style="margin: 8px 0;">
                    ✅ <strong>Normal</strong> (정상) | 🔵 <strong>Cyst</strong> (낭종) | 🔴 <strong>Tumor</strong> (종양) | 🟡 <strong>Stone</strong> (결석)
                </p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="metric-card">
                <h4>📸 지원 이미지</h4>
                <p style="margin: 8px 0;">
                    📁 <strong>형식:</strong> JPG, JPEG, PNG | 📐 <strong>권장 크기:</strong> 224×224 이상 | 💾 <strong>파일 크기:</strong> 10MB 이하
                </p>
            </div>
            """, unsafe_allow_html=True)
        
        # 두 번째 행
        col3, col4 = st.columns(2)
        
        with col3:
            st.markdown("""
            <div class="metric-card">
                <h4>🔬 AI 기술</h4>
                <p style="margin: 8px 0;">
                    🧠 <strong>5-Fold 앙상블</strong> 모델<br>
                    🔍 <strong>Grad-CAM XAI</strong> 해석<br>
                    📋 <strong>MedGemma</strong> 판독서 생성<br>
                    📊 <strong>93.33%</strong> 검증 정확도
                </p>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown("""
            <div class="metric-card">
                <h4>💡 사용 팁</h4>
                <p style="margin: 8px 0;">
                    🎯 <strong>두 뷰 업로드</strong> 시 더 정확<br>
                    ⚡ <strong>단일 뷰</strong>도 판독 가능<br>
                    🎨 <strong>XAI 시각화</strong> 제공<br>
                    📝 <strong>자동 판독서</strong> 생성
                </p>
            </div>
            """, unsafe_allow_html=True)

    # 푸터
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666;">
        <p>🏥 Kidnify AI | 연구용 도구 - 의료진 상담 필수</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()