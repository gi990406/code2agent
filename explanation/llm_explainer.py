"""
LLM 기반 설명 생성 모듈
"""
import os
from typing import Dict, List, Optional
from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()

from log2code_agent.config import Config


def create_openai_client(api_key: Optional[str] = None) -> OpenAI:
    """
    OpenAI 클라이언트 생성
    
    Args:
        api_key: OpenAI API 키 (None이면 Config 또는 환경변수에서 가져옴)
        
    Returns:
        OpenAI 클라이언트 인스턴스
    """
    api_key = api_key or Config.OPENAI_API_KEY or os.getenv("OPENAI_API_KEY")
    
    if api_key is None:
        raise ValueError(
            "OpenAI API 키가 필요합니다. "
            "환경변수 OPENAI_API_KEY를 설정하거나 api_key 파라미터를 제공하세요."
        )
    
    return OpenAI(api_key=api_key)


def generate_explanation(
    log_text: str,
    code_snippet: str,
    metadata: Dict,
    openai_client: OpenAI,
    model: str = None,
    max_lines: int = 5
) -> str:
    """
    로그와 코드 스니펫을 기반으로 설명 생성
    
    Args:
        log_text: 로그 텍스트
        code_snippet: 코드 스니펫
        metadata: 메타데이터 딕셔너리 (file_path, symbol, score 등)
        openai_client: OpenAI 클라이언트 인스턴스
        model: 사용할 모델 이름 (None이면 Config 사용)
        max_lines: 최대 설명 줄 수 (기본값: 5)
        
    Returns:
        설명 텍스트 (3~5줄)
    """
    model = model or Config.LLM_MODEL
    
    # System 프롬프트
    system_prompt = (
        "당신은 소프트웨어 로그를 분석하여 어느 코드 위치가 버그와 연관 있는지 설명하는 전문가입니다. "
        "사용자가 제공한 로그와 코드 조각을 기반으로, 왜 이 코드가 해당 로그와 관련 있어 보이는지 한국어로 간결하게 설명하세요. "
        "직설적인 기술 설명 위주로, 추측이 섞인 표현은 피합니다. "
        f"설명은 {max_lines}줄 이내로 작성하세요."
    )
    
    # User 프롬프트 구성
    file_path = metadata.get("file_path", "알 수 없음")
    symbol = metadata.get("symbol", "알 수 없음")
    score = metadata.get("score", 0.0)
    
    # 코드 스니펫이 너무 길면 자르기
    max_code_length = 1000
    if len(code_snippet) > max_code_length:
        code_snippet = code_snippet[:max_code_length] + "\n... (코드 일부 생략)"
    
    # 로그 텍스트가 너무 길면 자르기
    max_log_length = 500
    if len(log_text) > max_log_length:
        log_text = log_text[:max_log_length] + "\n... (로그 일부 생략)"
    
    user_prompt = f"""다음 로그와 코드를 분석하여, 왜 이 코드가 해당 로그와 관련 있어 보이는지 설명해주세요.

## 로그:
{log_text}

## 코드 정보:
- 파일 경로: {file_path}
- 함수/심볼: {symbol}
- 코사인 유사도 점수: {score:.4f}

## 코드 스니펫:
```python
{code_snippet}
```

위 정보를 바탕으로, 이 코드가 로그와 관련 있는 이유를 {max_lines}줄 이내로 간결하게 설명해주세요. 
핵심 근거(함수명, 예외 이름, 로그 메시지 키워드 등)를 중심으로 서술하세요."""

    try:
        response = openai_client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            max_completion_tokens=Config.OPENAI_MAX_COMPLETION_TOKENS,
            temperature=Config.OPENAI_TEMPERATURE
        )
        
        explanation = response.choices[0].message.content.strip()
        return explanation
        
    except Exception as e:
        return f"설명 생성 중 오류 발생: {str(e)}"


def generate_explanations_for_candidates(
    log_text: str,
    candidates: List[Dict],
    openai_client: OpenAI,
    model: str = None,
    max_lines: int = 5
) -> List[Dict]:
    """
    여러 코드 후보에 대한 설명 일괄 생성
    
    각 candidate는 다음 키를 포함해야 합니다:
    - "file_path": 파일 경로
    - "symbol": 함수/심볼 이름
    - "score": 코사인 유사도 점수
    - "code": 코드 스니펫 (또는 "start_line", "end_line"로 코드를 추출 가능)
    
    Args:
        log_text: 로그 텍스트
        candidates: 코드 후보 리스트 (각 항목은 메타데이터와 코드 정보 포함)
        openai_client: OpenAI 클라이언트 인스턴스
        model: 사용할 모델 이름 (None이면 Config 사용)
        max_lines: 최대 설명 줄 수
        
    Returns:
        각 candidate에 "explanation" 필드가 추가된 새 리스트
    """
    results = []
    
    for i, candidate in enumerate(candidates, 1):
        # 코드 스니펫 추출
        code_snippet = candidate.get("code", "")
        
        # 코드가 없고 파일 경로와 라인 정보가 있으면 파일에서 읽기 시도
        if not code_snippet and "file_path" in candidate:
            try:
                file_path = candidate["file_path"]
                start_line = candidate.get("start_line", 1)
                end_line = candidate.get("end_line", start_line + 10)
                
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    lines = f.readlines()
                    code_snippet = ''.join(lines[start_line-1:end_line])
            except Exception:
                code_snippet = "# 코드를 읽을 수 없습니다."
        
        if not code_snippet:
            code_snippet = "# 코드 정보가 없습니다."
        
        # 메타데이터 구성
        metadata = {
            "file_path": candidate.get("file_path", ""),
            "symbol": candidate.get("symbol", ""),
            "score": candidate.get("score", 0.0),
            "start_line": candidate.get("start_line", 0),
            "end_line": candidate.get("end_line", 0)
        }
        
        # 설명 생성
        print(f"설명 생성 중 ({i}/{len(candidates)})...")
        explanation = generate_explanation(
            log_text=log_text,
            code_snippet=code_snippet,
            metadata=metadata,
            openai_client=openai_client,
            model=model,
            max_lines=max_lines
        )
        
        # 결과에 설명 추가
        result = candidate.copy()
        result["explanation"] = explanation
        results.append(result)
    
    return results


class LLMExplainer:
    """OpenAI API를 사용하여 버그 위치 추정 이유를 설명하는 클래스"""
    
    def __init__(self, api_key: Optional[str] = None, model: str = None):
        """
        LLM 설명 생성기 초기화
        
        Args:
            api_key: OpenAI API 키 (None이면 Config 또는 환경변수 사용)
            model: 사용할 모델 이름 (None이면 Config 사용)
        """
        self.api_key = api_key
        self.model = model or Config.LLM_MODEL
        self.client = create_openai_client(api_key)
    
    def generate_explanation(
        self,
        log_text: str,
        function_info: Dict,
        similarity: float = None
    ) -> str:
        """
        왜 해당 함수가 버그 위치로 추정되는지 설명 생성
        
        Args:
            log_text: 로그 텍스트
            function_info: 함수 정보 딕셔너리 (file_path, symbol, code 등 포함)
            similarity: 유사도 점수 (None이면 function_info에서 가져옴)
            
        Returns:
            설명 텍스트 (3~5줄)
        """
        code_snippet = function_info.get("code", "")
        metadata = {
            "file_path": function_info.get("file_path", ""),
            "symbol": function_info.get("symbol", ""),
            "score": similarity or function_info.get("score", 0.0)
        }
        
        return generate_explanation(
            log_text=log_text,
            code_snippet=code_snippet,
            metadata=metadata,
            openai_client=self.client,
            model=self.model
        )
    
    def generate_explanations_batch(
        self,
        log_text: str,
        results: List,
        max_results: int = None
    ) -> List[str]:
        """
        여러 검색 결과에 대한 설명 일괄 생성
        
        Args:
            log_text: 로그 텍스트
            results: 검색 결과 리스트 (각 항목은 딕셔너리 또는 (Dict, float) 튜플)
            max_results: 최대 설명 생성 개수 (None이면 Config 사용)
            
        Returns:
            설명 텍스트 리스트
        """
        max_results = max_results or Config.DEFAULT_TOP_K
        
        # 결과를 딕셔너리 리스트로 변환
        candidates = []
        for result in results[:max_results]:
            if isinstance(result, tuple):
                # (Dict, float) 튜플인 경우
                func_info, similarity = result
                candidate = func_info.copy()
                candidate["score"] = similarity
            else:
                # 딕셔너리인 경우
                candidate = result.copy()
            candidates.append(candidate)
        
        # 설명 생성
        explained_candidates = generate_explanations_for_candidates(
            log_text=log_text,
            candidates=candidates,
            openai_client=self.client,
            model=self.model
        )
        
        # 설명만 추출
        explanations = [candidate["explanation"] for candidate in explained_candidates]
        return explanations

    def rerank_candidates(
        self,
        log_text: str,
        results: List[Dict],
        top_n: int = 5
    ) -> List[Dict]:
        """
        검색 결과를 LLM을 사용하여 재순위화 (Re-ranking)
        
        Args:
            log_text: 로그 텍스트
            results: 초기 검색 결과 리스트
            top_n: 재순위화할 상위 N개 개수
            
        Returns:
            재순위화된 결과 리스트
        """
        # 상위 N개만 선택하여 분석
        candidates = results[:top_n]
        
        # 프롬프트 구성
        candidates_text = ""
        for i, cand in enumerate(candidates, 1):
            code_snippet = cand.get('code', '')
            # 코드가 너무 길면 자르기
            if len(code_snippet) > 1000:
                code_snippet = code_snippet[:1000] + "\n... (생략)"
                
            candidates_text += f"""
[Candidate {i}]
File: {cand['file_path']}
Symbol: {cand['symbol']}
Score: {cand['score']:.4f}
Code:
```
{code_snippet}
```
"""

        system_prompt = (
            "당신은 세계 최고의 버그 분석 전문가입니다. "
            "주어진 로그와 코드 후보들을 분석하여, 실제 버그의 원인이거나 로그와 가장 직접적으로 관련된 코드를 찾아 순위를 매기세요. "
            "스택트레이스에 직접 등장하는 파일이나, 에러 메시지와 논리적으로 가장 연관된 코드를 우선순위에 두어야 합니다."
        )
        
        user_prompt = f"""
다음은 발생한 에러 로그입니다:
```
{log_text[:2000]}
```

다음은 검색된 코드 후보들입니다:
{candidates_text}

할 일:
1. 로그와 코드를 분석하여 가장 관련성이 높은 순서대로 후보를 재정렬하세요.
2. 각 후보에 대해 '왜 이 코드가 관련이 있는지' 한 줄로 요약하세요.
3. 가능하다면 코드 내에서 가장 의심스러운 라인 번호(Suspicious Line)를 추정하세요.

응답 형식 (JSON):
{{
    "ranking": [
        {{
            "original_index": <원래 후보 번호 (1부터 시작)>,
            "rank": <새로운 순위 (1부터 시작)>,
            "confidence": <확신도 (High/Medium/Low)>,
            "reason": <선정 이유 요약>,
            "suspicious_line": <의심 라인 번호 또는 null>
        }},
        ...
    ]
}}
JSON 형식으로만 응답하세요.
"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                response_format={"type": "json_object"},
                temperature=Config.OPENAI_TEMPERATURE
            )
            
            import json
            content = response.choices[0].message.content
            ranking_data = json.loads(content)
            
            # 재정렬된 결과 구성
            reranked_results = []
            for item in ranking_data.get("ranking", []):
                idx = item["original_index"] - 1  # 0-indexed
                if 0 <= idx < len(candidates):
                    candidate = candidates[idx].copy()
                    candidate["rerank_reason"] = item.get("reason", "")
                    candidate["confidence"] = item.get("confidence", "Low")
                    candidate["suspicious_line"] = item.get("suspicious_line")
                    candidate["llm_rank"] = item.get("rank")
                    reranked_results.append(candidate)
            
            # LLM이 누락한 후보가 있다면 뒤에 붙임
            ranked_indices = {item["original_index"] - 1 for item in ranking_data.get("ranking", [])}
            for i, cand in enumerate(candidates):
                if i not in ranked_indices:
                    reranked_results.append(cand)
                    
            return reranked_results
            
        except Exception as e:
            print(f"Re-ranking 실패: {e}")
            return candidates  # 실패 시 원본 반환


if __name__ == "__main__":
    # 테스트 코드
    print("=" * 60)
    print("LLM 설명 생성 모듈 테스트")
    print("=" * 60)
    
    # 테스트용 로그 텍스트
    log_text = """ERROR: Failed to process user data
Traceback (most recent call last):
  File "src/utils.py", line 45, in process_data
    result = data['value'] / data['count']
ZeroDivisionError: division by zero"""
    
    # 테스트용 코드 스니펫
    code_snippet = """def process_data(data):
    '''
    데이터를 처리하는 함수
    
    Args:
        data: 처리할 데이터 딕셔너리
        
    Returns:
        처리된 결과
    '''
    if 'value' not in data or 'count' not in data:
        return None
    
    result = data['value'] / data['count']
    return result"""
    
    # 테스트용 메타데이터
    metadata = {
        "file_path": "src/utils.py",
        "symbol": "process_data",
        "score": 0.8234,
        "start_line": 6,
        "end_line": 20
    }
    
    try:
        # OpenAI 클라이언트 생성
        print("\n[1] OpenAI 클라이언트 생성...")
        client = create_openai_client()
        print("클라이언트 생성 완료")
        
        # 단일 설명 생성
        print("\n[2] 단일 코드 스니펫에 대한 설명 생성...")
        explanation = generate_explanation(
            log_text=log_text,
            code_snippet=code_snippet,
            metadata=metadata,
            openai_client=client
        )
        
        print("\n생성된 설명:")
        print("-" * 60)
        print(explanation)
        print("-" * 60)
        
        # 여러 후보에 대한 설명 생성
        print("\n[3] 여러 코드 후보에 대한 설명 생성...")
        candidates = [
            {
                "file_path": "src/utils.py",
                "symbol": "process_data",
                "score": 0.8234,
                "code": code_snippet,
                "start_line": 6,
                "end_line": 20
            },
            {
                "file_path": "src/api.py",
                "symbol": "handle_request",
                "score": 0.7123,
                "code": """def handle_request(request):
    user_data = request.get('data', {})
    processed = process_data(user_data)
    return {'status': 'success', 'result': processed}""",
                "start_line": 37,
                "end_line": 48
            }
        ]
        
        explained_candidates = generate_explanations_for_candidates(
            log_text=log_text,
            candidates=candidates,
            openai_client=client
        )
        
        print("\n생성된 설명들:")
        for i, candidate in enumerate(explained_candidates, 1):
            print(f"\n[{i}] {candidate['symbol']} (유사도: {candidate['score']:.4f})")
            print("-" * 60)
            print(candidate['explanation'])
            print("-" * 60)
        
        # LLMExplainer 클래스 사용
        print("\n[4] LLMExplainer 클래스 사용...")
        explainer = LLMExplainer()
        
        function_info = {
            "file_path": "src/utils.py",
            "symbol": "process_data",
            "code": code_snippet
        }
        
        explanation = explainer.generate_explanation(
            log_text=log_text,
            function_info=function_info,
            similarity=0.8234
        )
        
        print("\n생성된 설명 (클래스 사용):")
        print("-" * 60)
        print(explanation)
        print("-" * 60)
        
    except ValueError as e:
        print(f"\n오류: {e}")
        print("OpenAI API 키를 환경변수 OPENAI_API_KEY에 설정하거나 Config에서 설정하세요.")
    except Exception as e:
        print(f"\n오류 발생: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 60)
    print("테스트 완료!")
    print("=" * 60)
