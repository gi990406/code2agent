"""
설정 관리 모듈
"""
import os
from typing import Optional

# python-dotenv는 선택적 의존성
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv가 없어도 동작 

class Config:
    """프로젝트 설정 클래스"""
    
    # 모델 설정
    LOG_EMBEDDING_MODEL: str = "sentence-transformers/all-mpnet-base-v2"  # 768차원 (CodeBERT와 일치)
    CODE_EMBEDDING_MODEL: str = "microsoft/codebert-base"  # CodeBERT
    LLM_MODEL: str = "gpt-5-mini"
    
    # 검색 설정
    DEFAULT_TOP_K: int = 5
    FAISS_INDEX_TYPE: str = "Flat"  # "Flat" or "IVF"
    
    # 임베딩 설정
    MAX_CODE_LENGTH: int = 512  # CodeBERT의 최대 시퀀스 길이
    BATCH_SIZE: int = 8
    
    # 청킹 설정 (긴 파일 처리)
    USE_CODE_CHUNKING: bool = True  # 긴 파일을 여러 청크로 나누기
    CHUNK_SIZE: int = 450  # 각 청크 크기 (약간 여유 두기)
    CHUNK_OVERLAP: int = 50  # 청크 간 겹치는 토큰 수
    
    # OpenAI API 설정
    OPENAI_API_KEY: Optional[str] = os.getenv("OPENAI_API_KEY")
    OPENAI_MAX_COMPLETION_TOKENS: int = 4096
    OPENAI_TEMPERATURE: float = 1.0  # gpt-5-mini는 temperature=1.0만 지원
    
    # OpenAI 임베딩 설정
    USE_OPENAI_EMBEDDING: bool = False
    OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-small"  # 1536차원
    OPENAI_EMBEDDING_DIM: int = 1536
    
    # 전처리 설정
    MIN_FUNCTION_LENGTH: int = 1  # 최소 함수 길이 (줄 수) - 매우 짧은 함수도 포함
    MAX_FUNCTION_LENGTH: int = 100000  # 최대 함수 길이 (줄 수)
    ENABLE_FUNCTION_FILTERING: bool = False  # 함수 길이 필터링 활성화 여부 (기본값: 비활성화)
    
    # 로그 전처리 설정
    MAX_LOG_LINE_LENGTH: int = 100000  # 최대 로그 라인 길이
    MAX_STACKTRACE_LENGTH: int = 100000  # 최대 스택트레이스 길이
    MASK_LONG_NUMBERS: bool = True  # 긴 숫자 마스킹 여부
    MASK_UUID: bool = True  # UUID 마스킹 여부
    MASK_HASH: bool = True  # 해시 마스킹 여부
    
    @classmethod
    def validate(cls) -> bool:
        """
        설정 유효성 검사
        
        Returns:
            설정이 유효한지 여부
        """
        # TODO: 설정 값 검증 로직 구현
        if cls.OPENAI_API_KEY is None:
            print("Warning: OPENAI_API_KEY가 설정되지 않았습니다. LLM 설명 기능을 사용할 수 없습니다.")
        return True

