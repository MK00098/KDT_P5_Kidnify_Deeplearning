"""
Kidnify MedGemma MVP Implementation
MVP용 텍스트 전용 의료 판독서 생성
- 환경변수를 통한 토큰 관리 (최소 보안)
- 단순 Streamlit 통합
- 빠른 구현에 최적화
"""

import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from huggingface_hub import login
import streamlit as st
from typing import Optional
import logging

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# MedGemma 설정 상수
MODEL_ID = "google/medgemma-4b-it"
MAX_NEW_TOKENS = 256  # 성능 개선을 위해 512에서 축소
TEMPERATURE = 0.5  # 더 일관된 출력을 위해 0.7에서 감소
TOP_P = 0.85  # 빠른 생성을 위해 0.9에서 감소

# 의료 고지사항
MEDICAL_DISCLAIMER = """
---
⚠️ **중요 고지사항**
- 본 판독서는 Kidnify AI + MedGemma로 생성된 보조 자료입니다.
- 실제 임상 판독 목적으로 사용할 수 없습니다.
- 반드시 영상의학과 전문의의 최종 판독이 필요합니다.
"""

class KidnifyMedGemmaMVP:
    """MVP용 MedGemma 4B-IT 텍스트 전용 구현"""
    
    def __init__(self):
        self.model_id = MODEL_ID
        self.tokenizer = None
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._token = self._get_hf_token()
        logger.info(f"디바이스: {self.device}")
        
    def _get_hf_token(self) -> str:
        """환경변수에서 HuggingFace 토큰 가져오기 (MVP 보안)"""
        token = os.getenv('HF_TOKEN')
        if not token:
            # MVP: 환경변수가 없으면 기본값 사용 (개발용)
            token = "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"
            logger.warning("환경변수 HF_TOKEN이 설정되지 않았습니다. 기본 토큰을 사용합니다.")
        return token
        
    def load_model(self):
        """MedGemma 모델 로딩 - MVP 단순화 버전"""
        try:
            logger.info("MedGemma MVP 모델 로딩 시작...")
            
            # HuggingFace 로그인
            login(token=self._token)
            
            # 토크나이저 로딩
            logger.info(f"토크나이저 로딩: {self.model_id}")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            
            # 모델 로딩
            logger.info(f"모델 로딩: {self.model_id}")
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                device_map="auto"
            )
            
            logger.info("✅ MedGemma MVP 모델 로딩 완료")
            return True
            
        except Exception as e:
            error_msg = f"MedGemma 모델 로딩 실패: {e}"
            logger.error(error_msg)
            if hasattr(st, 'error'):
                st.error(error_msg)
            return False
    
    def generate_kidney_medical_report(self, 
                                     diagnosis: str, 
                                     confidence: float,
                                     model_agreement: Optional[float] = None) -> str:
        """
        신장 CT 판독 기반 의료 판독서 생성 (MVP 버전)
        
        Args:
            diagnosis: Kidnify 판독 결과 (Normal, Cyst, Tumor, Stone)
            confidence: 판독 신뢰도 (0-1)
            model_agreement: 모델 일치도 (선택)
            
        Returns:
            생성된 의료 판독서
        """
        
        if not self.model or not self.tokenizer:
            raise ValueError("모델이 로드되지 않았습니다.")
        
        # 신장 CT 전문 프롬프트 생성
        user_prompt = self._create_kidney_prompt(diagnosis, confidence, model_agreement)
        
        # MedGemma 대화 템플릿 적용
        chat = [
            {"role": "user", "content": user_prompt},
        ]
        prompt = self.tokenizer.apply_chat_template(
            chat, 
            tokenize=False, 
            add_generation_prompt=True
        )
        
        # 텍스트 토크나이징
        inputs = self.tokenizer.encode(
            prompt, 
            add_special_tokens=True, 
            return_tensors="pt"
        )
        inputs = inputs.to(self.model.device)
        
        # 응답 생성
        with torch.no_grad():
            outputs = self.model.generate(
                inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=True,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                num_return_sequences=1
            )
        
        # 응답 디코딩 및 후처리
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # 순수 응답만 추출
        try:
            # 여러 패턴으로 응답 부분 찾기
            patterns = [
                '<start_of_turn>model\n',
                'model\n',
                '### 판독명',
                '## 판독명'
            ]
            
            clean_response = generated_text
            for pattern in patterns:
                if pattern in generated_text:
                    start_idx = generated_text.find(pattern)
                    if pattern.startswith('<start_of_turn>') or pattern == 'model\n':
                        start_idx += len(pattern)
                    clean_response = generated_text[start_idx:].strip()
                    break
                    
            # 프롬프트 텍스트 제거
            prompt_indicators = [
                "당신은 영상의학과 전문의입니다",
                "다음 신장 CT 판독 정보를 바탕으로",
                "다음 형식으로 정확히 12줄",
                "의학적으로 정확하고 간결하게"
            ]
            
            for indicator in prompt_indicators:
                if indicator in clean_response:
                    # 해당 텍스트 이후부터 추출
                    idx = clean_response.find(indicator)
                    if idx != -1:
                        # 해당 문단 전체를 찾아서 제거
                        remaining = clean_response[idx:]
                        # 다음 ### 또는 ## 까지 찾기
                        next_section = -1
                        for pattern in ['### 판독명', '## 판독명']:
                            pos = remaining.find(pattern)
                            if pos != -1:
                                next_section = idx + pos
                                break
                        
                        if next_section != -1:
                            clean_response = clean_response[next_section:]
                            break
                        
        except Exception as e:
            logger.warning(f"응답 추출 실패: {e}")
            clean_response = generated_text
        
        return self._post_process_kidney_report(clean_response)
    
    def _create_kidney_prompt(self, 
                            diagnosis: str, 
                            confidence: float,
                            model_agreement: Optional[float]) -> str:
        """신장 CT 전문 프롬프트 생성"""
        
        # 신장 판독 클래스 정의
        diagnosis_names = {
            'Normal': '정상 신장',
            'Cyst': '신장 낭종',
            'Tumor': '신장 종양',
            'Stone': '신장 결석'
        }
        
        diagnosis_korean = diagnosis_names.get(diagnosis, '알 수 없음')
        
        # 신뢰도에 따른 추가 지침
        confidence_guidance = ""
        if confidence < 0.7:
            confidence_guidance = "신뢰도가 낮으므로 추가 검사의 필요성을 강조해주세요."
        elif confidence > 0.9:
            confidence_guidance = "높은 신뢰도로 확진된 소견입니다."
        
        # MedGemma용 프롬프트 생성
        prompt = f"""당신은 영상의학과 전문의입니다.
        AI 시스템이 신장 CT를 분석한 결과를 바탕으로 의료 소견서를 작성해주세요.

        AI 판독 결과: {diagnosis} ({diagnosis_korean})
        AI 신뢰도: {confidence:.1%}
        모델 일치도: {model_agreement:.1%} (5개 모델 앙상블 결과)

        다음 형식으로 정확히 12줄(각 섹션 3줄씩)로 작성해주세요:

        ### 판독명
        - (1줄째: AI가 판단한 판독명과 의학적 의미)
        - (2줄째: 해당 질환의 일반적인 특성)
        - (3줄째: AI 신뢰도 기반 판독 확실성)

        ### 일반적 임상 소견
        - (1줄째: {diagnosis_korean}의 일반적인 CT 소견)
        - (2줄째: 통상적으로 관찰되는 특징들)
        - (3줄째: 감별 판독이 필요한 유사 질환)

        ### 임상적 의의
        - (1줄째: 해당 판독의 임상적 중요성)
        - (2줄째: 일반적인 예후와 경과)
        - (3줄째: 환자 관리에서 고려사항)

        ### 권고사항
        - (1줄째: 추가 확인이 필요한 검사)
        - (2줄째: 전문의 진료 및 상담 필요성)
        - (3줄째: 일반적인 치료 방향 및 관리)

        {confidence_guidance}

        주의: 이는 AI 분석 결과를 바탕으로 한 참고 자료입니다.
        의학적으로 정확하고 간결하게 각 항목당 정확히 3줄씩만 작성해주세요."""

        return prompt
    
    def _post_process_kidney_report(self, generated_text: str) -> str:
        """생성된 판독서 후처리 및 품질 개선"""
        generated_text = generated_text.strip()
        
        # 1. 프롬프트 중복 제거 - 더 강력한 패턴 매칭
        unwanted_patterns = [
            "당신은 영상의학과 전문의입니다",
            "다음 신장 CT 진단 정보를 바탕으로",
            "전문적인 판독서를 작성해주세요",
            "다음 형식으로 정확히 12줄",
            "각 섹션 3줄씩",
            "의학적으로 정확하고 간결하게",
            "각 항목당 정확히 3줄씩만 작성해주세요",
            "영상의학과 전문의로서",
            "판독서를 작성하세요",
            "AI 신뢰도:",
            "모델 일치도:",
            "5개 모델 앙상블 결과",
            "판독 결과:"
        ]
        
        lines = generated_text.split('\n')
        filtered_lines = []
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
                
            # 불필요한 패턴이 포함된 라인 제거
            skip_line = False
            for pattern in unwanted_patterns:
                if pattern in line:
                    skip_line = True
                    break
            
            if not skip_line:
                filtered_lines.append(line)
        
        # 2. 마크다운 헤더 정규화 (## -> ###)
        normalized_lines = []
        for line in filtered_lines:
            # ## 판독명 -> ### 판독명
            if line.startswith('## '):
                line = line.replace('## ', '### ')
            # 헤더가 아닌 경우 그대로 유지
            normalized_lines.append(line)
        
        # 3. 섹션별 정리 및 형식 통일
        result = []
        current_section = None
        section_content = []
        
        for line in normalized_lines:
            if line.startswith('### '):
                # 이전 섹션 저장
                if current_section and section_content:
                    result.append(f"**{current_section}**")
                    result.append("")
                    result.extend(section_content)
                    result.append("")
                
                # 새 섹션 시작
                current_section = line.replace('### ', '').strip()
                section_content = []
            else:
                # 섹션 내용 추가
                if line and not line.startswith('-'):
                    line = f"- {line}"
                section_content.append(line)
        
        # 마지막 섹션 저장
        if current_section and section_content:
            result.append(f"**{current_section}**")
            result.append("")
            result.extend(section_content)
        
        # 4. 최종 텍스트 생성
        final_text = '\n'.join(result).strip()
        
        # 5. 빈 줄 정리
        final_lines = []
        prev_empty = False
        for line in final_text.split('\n'):
            if line.strip() == '':
                if not prev_empty:
                    final_lines.append('')
                prev_empty = True
            else:
                final_lines.append(line)
                prev_empty = False
        
        final_text = '\n'.join(final_lines).strip()
        
        return final_text + "\n\n" + MEDICAL_DISCLAIMER


# 템플릿 기반 판독서 생성 (MedGemma 우회)
def generate_template_report(diagnosis: str) -> str:
    """템플릿 기반 신장 CT 판독서 생성"""
    templates = {
        'Normal': """### 판독명
- AI 판독: 정상 신장 (Normal kidney)
- 신장 실질과 구조가 정상 범위 내에 있는 상태
- AI 신뢰도가 높아 정상 소견으로 판단됨

### 일반적 임상 소견
- 정상 신장은 CT에서 균일한 실질 음영과 명확한 피수질 경계를 보임
- 양측 신장의 크기가 대칭적이며 신우신배계의 확장 없음
- 낭종, 종양, 결석 등의 병변과 구별이 명확함

### 임상적 의의
- 신기능이 정상적으로 유지되고 있음을 시사
- 만성 신질환의 위험 요인이 관찰되지 않음
- 정기적인 검진으로 충분한 상태

### 권고사항
- 연 1회 정기 건강검진으로 신기능 모니터링
- 영상의학과 전문의의 최종 판독 확인 필요
- 고혈압, 당뇨 등 위험인자 관리 지속""",
        
        'Cyst': """### 판독명
- AI 판독: 신장 낭종 (Renal cyst)
- 단순 낭종(Bosniak Category I)으로 분류되는 양성 병변
- AI 분석상 양성 낭종으로 판단됨

### 일반적 임상 소견
- 단순 낭종은 CT에서 균질한 저음영의 원형 병변으로 나타남
- 얇은 벽, 격벽 없음, 석회화 없음, 조영증강 없음이 특징
- 신세포암, 복합성 낭종과의 감별이 중요함

### 임상적 의의
- 양성 병변으로 악성화 가능성 극히 낮음 (< 1%)
- 대부분 무증상이며 우연히 발견됨
- 크기에 따라 주변 구조 압박 가능

### 권고사항
- 6-12개월 후 초음파로 크기 변화 추적
- 영상의학과 전문의의 Bosniak 분류 확인 필요
- 증상 발생시 비뇨기과 진료 권장""",
        
        'Tumor': """### 판독명
- AI 판독: 신장 종양 의심 (Suspicious renal mass)
- 신세포암(RCC) 가능성이 있는 종괴성 병변
- AI 분석상 악성 가능성을 배제할 수 없음

### 일반적 임상 소견
- 신장 종양은 CT에서 불균일한 조영증강을 보이는 종괴로 나타남
- 신세포암은 동맥기 강한 조영증강과 정맥기 wash-out이 특징
- 양성 종양(혈관근지방종 등)과의 감별 필요

### 임상적 의의
- 악성 종양 가능성이 있어 신속한 평가 필요
- 조기 발견시 수술적 치료로 완치 가능
- 병기와 조직형에 따라 예후 결정

### 권고사항
- 즉시 비뇨기과 전문의 진료 필요
- 조영 CT/MRI로 정확한 평가 및 병기 설정
- 필요시 조직검사 또는 수술적 치료 고려""",
        
        'Stone': """### 판독명
- AI 판독: 신장 결석 (Nephrolithiasis)
- 요로계 결석으로 AI가 판단함
- 폐색 정도에 따른 긴급도 평가 필요

### 일반적 임상 소견
- 결석은 CT에서 고음영의 석회화 병변으로 나타남
- 요로 폐색시 근위부 요관 확장과 수신증 동반
- 요산석 등 일부 결석은 CT에서 저음영일 수 있음

### 임상적 의의
- 요로 폐색시 신기능 저하 위험
- 감염 합병시 급성 신우신염 가능
- 결석 크기와 위치가 치료 방법 결정

### 권고사항
- 비뇨기과 전문의 진료로 치료 방침 결정
- 영상의학과 전문의의 결석 크기/위치 확인 필요
- 크기에 따라 ESWL, 내시경, 경피적 치료 선택"""
    }
    
    return templates.get(diagnosis, templates['Normal']) + "\n\n" + MEDICAL_DISCLAIMER

# 전역 MedGemma 인스턴스 (성능 최적화)
_medgemma_client = None
_medgemma_loaded = False

def _get_medgemma_client():
    """싱글톤 패턴으로 MedGemma 클라이언트 관리"""
    global _medgemma_client, _medgemma_loaded
    
    if _medgemma_client is None:
        _medgemma_client = KidnifyMedGemmaMVP()
        _medgemma_loaded = _medgemma_client.load_model()
        if not _medgemma_loaded:
            logger.warning("MedGemma 모델 로딩 실패 - 템플릿 모드로 작동")
    
    return _medgemma_client, _medgemma_loaded

# Streamlit 통합을 위한 간단한 함수형 인터페이스
def generate_kidnify_medgemma_report(diagnosis: str, 
                                   confidence: float,
                                   model_agreement: Optional[float] = None,
                                   use_medgemma: bool = True) -> str:
    """
    Streamlit app.py에서 직접 호출할 수 있는 함수
    
    Args:
        diagnosis: Kidnify 판독 결과 (Normal, Cyst, Tumor, Stone)
        confidence: 신뢰도 (0-1)
        model_agreement: 모델 일치도 (선택)
        use_medgemma: MedGemma 사용 여부 (성능 문제시 False로 설정 가능)
    
    Returns:
        생성된 의료 판독서
    """
    
    # 빠른 템플릿 모드 옵션
    if not use_medgemma:
        logger.info("템플릿 모드로 빠른 판독서 생성")
        return generate_template_report(diagnosis)
    
    try:
        # 싱글톤 MedGemma 클라이언트 사용
        client, loaded = _get_medgemma_client()
        
        if loaded:
            # MedGemma로 실제 생성
            logger.info("MedGemma로 판독서 생성 시작")
            return client.generate_kidney_medical_report(diagnosis, confidence, model_agreement)
        else:
            # 모델 로딩 실패 시 템플릿 폴백
            return generate_template_report(diagnosis)
        
    except Exception as e:
        error_msg = f"MedGemma 생성 실패: {str(e)}"
        logger.error(error_msg)
        # 에러 시 템플릿 폴백
        logger.info("템플릿 판독서로 폴백")
        return generate_template_report(diagnosis)


# MVP 테스트 코드
if __name__ == "__main__":
    print("=== Kidnify MedGemma MVP 테스트 ===")
    
    # 환경변수 설정 안내
    if not os.getenv('HF_TOKEN'):
        print("💡 환경변수 HF_TOKEN을 설정하면 더 안전합니다:")
        print("   export HF_TOKEN='your_huggingface_token'")
    
    client = KidnifyMedGemmaMVP()
    
    if client.load_model():
        print("✅ 모델 로딩 성공")
        
        # Kidnify 판독 시나리오 테스트
        test_cases = [
            ("Normal", 0.95, 0.98),
            ("Tumor", 0.87, 0.82),
            ("Cyst", 0.91, 0.89),
            ("Stone", 0.93, 0.91)
        ]
        
        for diagnosis, confidence, agreement in test_cases:
            print(f"\n--- {diagnosis} 케이스 테스트 ---")
            try:
                report = client.generate_kidney_medical_report(diagnosis, confidence, agreement)
                print(report[:400] + "..." if len(report) > 400 else report)
            except Exception as e:
                print(f"❌ 오류: {e}")
    else:
        print("❌ 모델 로딩 실패")