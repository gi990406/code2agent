"""
LogAnalysisAgent: 로그 분석 및 버그 위치 추정을 담당하는 메인 에이전트 클래스
"""
import os
from pathlib import Path
from typing import List, Dict, Optional, Union

from log2code_agent.config import Config
from log2code_agent.preprocessing.log_preprocess import LogPreprocessor
from log2code_agent.embedding.log_embedding import LogEmbedder
from log2code_agent.embedding.code_embedding import build_code_embedding_dataset
from log2code_agent.search import search_code_candidates, apply_stacktrace_boost
from log2code_agent.explanation.llm_explainer import LLMExplainer, create_openai_client, generate_explanations_for_candidates
from log2code_agent.datasets import get_bug_log_text


class LogAnalysisAgent:
    """
    로그 분석 에이전트
    
    사용 예시:
        agent = LogAnalysisAgent(code_dir="./src", use_openai=True)
        results = agent.analyze(log_text="ERROR...", top_k=5)
    """
    
    def __init__(self, code_dir: str, use_openai: bool = False, unit: str = "function"):
        """
        에이전트 초기화
        
        Args:
            code_dir: 분석할 코드 루트 디렉토리
            use_openai: OpenAI 임베딩/LLM 사용 여부
            unit: 코드 분석 단위 ('function' or 'file')
        """
        self.code_dir = Path(code_dir)
        if not self.code_dir.exists():
            raise ValueError(f"코드 디렉토리를 찾을 수 없습니다: {code_dir}")
            
        self.unit = unit
        
        # 설정 업데이트
        if use_openai:
            Config.USE_OPENAI_EMBEDDING = True
            if not Config.OPENAI_API_KEY:
                raise ValueError("OpenAI API Key가 설정되지 않았습니다.")
        
        print(f"[{self.__class__.__name__}] 초기화 중...")
        print(f"- 코드 디렉토리: {self.code_dir}")
        print(f"- 분석 단위: {self.unit}")
        print(f"- OpenAI 사용: {use_openai}")
        
        # 컴포넌트 초기화
        self.preprocessor = LogPreprocessor()
        self.log_embedder = LogEmbedder()
        
        # 코드 데이터베이스 구축 (시간이 걸릴 수 있음)
        print("코드 데이터베이스 구축 중...")
        self.code_embeddings, self.code_metadata = build_code_embedding_dataset(
            root_dir=str(self.code_dir),
            unit=self.unit
        )
        print(f"코드 데이터베이스 구축 완료 ({len(self.code_metadata)}개 항목)")
        
        # LLM Explainer (필요 시)
        self.explainer = None
        if use_openai:
            self.explainer = LLMExplainer(api_key=Config.OPENAI_API_KEY)
            
    def analyze(
        self, 
        log_text: str, 
        top_k: int = 5, 
        raw_log_text: str = None
    ) -> List[Dict]:
        """
        로그 텍스트를 분석하여 버그 위치 추정
        
        Args:
            log_text: 전처리된 로그 텍스트 (또는 원본 로그)
            top_k: 반환할 후보 개수
            raw_log_text: 원본 로그 텍스트 (설명 생성용, None이면 log_text 사용)
            
        Returns:
            분석 결과 리스트
        """
        if raw_log_text is None:
            raw_log_text = log_text
            # 전처리 수행
            log_text = self.preprocessor.process_stacktrace(log_text)
            log_text = self.preprocessor.clean(log_text)
            
        print(f"로그 분석 시작 (길이: {len(log_text)}자)...")
        
        # 1. 로그 임베딩
        log_embedding = self.log_embedder.embed(log_text, preprocess=False)
        
        # 2. 벡터 검색
        # 스택트레이스 부스팅을 위해 전체 검색 후 필터링
        initial_k = len(self.code_metadata)
        candidates = search_code_candidates(
            log_embedding=log_embedding,
            code_embeddings=self.code_embeddings,
            meta=self.code_metadata,
            k=initial_k
        )
        
        # 3. 스택트레이스 부스팅 (Hybrid Search)
        # 원본 로그(raw_log_text)를 사용하여 스택트레이스 파싱
        if raw_log_text:
            candidates = apply_stacktrace_boost(
                candidates,
                raw_log_text,
                boost_factor=0.0  # 부스팅 점수 제거 (사용자 요청)
            )
            
        # Top-K 자르기
        candidates = candidates[:top_k]
        
        # 4. LLM Re-ranking & Explanation
        if self.explainer and Config.USE_OPENAI_EMBEDDING:
            print("LLM 지능형 분석 및 재순위화 중...")
            try:
                # 각 후보에 코드 내용 채우기 (이미 있을 수 있지만 확인)
                self._enrich_candidates_with_code(candidates)
                
                # Re-ranking 수행
                reranked_candidates = self.explainer.rerank_candidates(
                    log_text=raw_log_text,
                    results=candidates,
                    top_n=top_k
                )
                candidates = reranked_candidates
            except Exception as e:
                print(f"Warning: LLM 분석 중 오류 발생: {e}")
        
        return candidates

    def analyze_bug_id(
        self,
        bug_id: str,
        json_path: str,
        summary_csv_path: str,
        top_k: int = 5
    ) -> List[Dict]:
        """
        Hadoop 버그 ID로 분석 수행
        """
        print(f"버그 ID 분석: {bug_id}")
        
        # 로그 데이터 로드
        raw_log_text = get_bug_log_text(
            bug_id=bug_id,
            json_path=json_path,
            summary_csv_path=summary_csv_path
        )
        
        if not raw_log_text:
            print(f"Warning: Bug ID '{bug_id}'에 대한 로그가 없습니다.")
            raw_log_text = f"Bug ID: {bug_id}"
            
        # 전처리
        log_text = self.preprocessor.process_stacktrace(raw_log_text)
        log_text = self.preprocessor.clean(log_text)
        
        return self.analyze(log_text, top_k=top_k, raw_log_text=raw_log_text)

    def analyze_file(self, file_path: str, top_k: int = 5) -> List[Dict]:
        """
        로그 파일을 읽어서 분석 수행
        
        Args:
            file_path: 로그 파일 경로
            top_k: 반환할 후보 개수
            
        Returns:
            분석 결과 리스트
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"로그 파일을 찾을 수 없습니다: {file_path}")
            
        print(f"로그 파일 읽기: {file_path}")
        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            raw_log_text = f.read()
            
        # analyze 내부에서 전처리 수행
        return self.analyze(raw_log_text, top_k=top_k)

    def verify_candidate(self, file_path: str, log_text: str, suspicious_line: int = None) -> Dict:
        """
        특정 후보 파일에 대해 심층 검증 수행
        
        Args:
            file_path: 검증할 파일 경로
            log_text: 로그 텍스트
            suspicious_line: 의심되는 라인 번호 (Optional)
            
        Returns:
            검증 결과 (Verdict, Analysis 등)
        """
        if not self.explainer:
            raise ValueError("OpenAI가 활성화되지 않아 검증을 수행할 수 없습니다.")
            
        path = Path(file_path)
        if not path.exists():
            return {"verdict": "Error", "analysis": "파일을 찾을 수 없습니다."}
            
        # 파일 읽기
        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            code_content = f.read()
            
        # LLM에게 검증 요청
        print(f"🕵️‍♂️ 심층 검증 중: {path.name}...")
        
        prompt = f"""
You are an expert software debugger. I have a log snippet and a source code file that is suspected to be the cause of the bug.
Your task is to VERIFY if this file is indeed the root cause or highly relevant to the issue.

[LOG SNIPPET]
{log_text[:2000]}

[TARGET FILE: {path.name}]
{code_content[:10000]}  # Truncated if too long

[SUSPICIOUS LINE]
{suspicious_line if suspicious_line else "Unknown"}

Please analyze the code logic around the suspicious line (or relevant methods in the stack trace).
Trace the execution flow implied by the log.

Return your analysis in JSON format:
{{
    "verdict": "Definite" | "Likely" | "Unlikely" | "Unsure",
    "confidence_score": 0-100,
    "analysis": "Detailed explanation of why this is or isn't the bug...",
    "evidence": "Key code snippet or logic that proves the verdict"
}}
"""
        try:
            response = self.explainer.client.chat.completions.create(
                model=self.explainer.model,
                messages=[
                    {"role": "system", "content": "You are a senior developer verifying a bug report."},
                    {"role": "user", "content": prompt}
                ],
                response_format={"type": "json_object"},
                temperature=0.0
            )
            import json
            return json.loads(response.choices[0].message.content)
        except Exception as e:
            print(f"검증 중 오류: {e}")
            return {"verdict": "Error", "analysis": str(e)}

    def _enrich_candidates_with_code(self, candidates: List[Dict]):
        """후보 리스트에 코드 내용이 없으면 파일에서 읽어옴"""
        for candidate in candidates:
            if 'code' not in candidate or not candidate['code']:
                try:
                    file_path = candidate['file_path']
                    start_line = candidate['start_line']
                    end_line = candidate['end_line']
                    
                    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                        lines = f.readlines()
                        candidate['code'] = ''.join(lines[start_line-1:end_line])
                except Exception:
                    candidate['code'] = "# 코드를 읽을 수 없습니다."
