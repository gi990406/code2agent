"""
로그 임베딩 모듈
"""
import numpy as np
from typing import List, Union, Optional
from sentence_transformers import SentenceTransformer
from pathlib import Path

from log2code_agent.config import Config
from log2code_agent.preprocessing.log_preprocess import LogPreprocessor
from log2code_agent.explanation.llm_explainer import create_openai_client


def load_log_embedding_model(model_name: Optional[str] = None) -> SentenceTransformer:
    """
    로그 임베딩 모델 로드
    
    Args:
        model_name: 모델 이름 (None이면 Config에서 가져옴)
        
    Returns:
        SentenceTransformer 모델 인스턴스
    """
    model_name = model_name or Config.LOG_EMBEDDING_MODEL
    
    # OpenAI 모델인 경우 None 반환 (API 사용)
    if Config.USE_OPENAI_EMBEDDING:
        print(f"OpenAI 임베딩 모델 사용: {Config.OPENAI_EMBEDDING_MODEL}")
        return None
    
    # sentence-transformers 모델 이름 형식으로 변환
    if not model_name.startswith('sentence-transformers/'):
        model_name = f'sentence-transformers/{model_name}'
    
    print(f"로그 임베딩 모델 로딩 중: {model_name}")
    model = SentenceTransformer(model_name, device='cpu')  # CPU 강제 사용
    print("로그 임베딩 모델 로딩 완료")
    
    return model


def get_openai_embedding(text: Union[str, List[str]], model: str = None) -> np.ndarray:
    """
    OpenAI API를 사용하여 임베딩 생성
    """
    client = create_openai_client()
    model = model or Config.OPENAI_EMBEDDING_MODEL
    
    # 빈 텍스트 처리
    if isinstance(text, str):
        if not text.strip():
            return np.zeros(Config.OPENAI_EMBEDDING_DIM)
        text = [text]
    
    # 빈 리스트 처리
    if not text:
        return np.zeros((0, Config.OPENAI_EMBEDDING_DIM))
        
    try:
        response = client.embeddings.create(
            input=text,
            model=model
        )
        
        embeddings = [data.embedding for data in response.data]
        return np.array(embeddings)
    except Exception as e:
        print(f"OpenAI 임베딩 생성 실패: {e}")
        # 실패 시 0 벡터 반환 (차원 맞춤)
        return np.zeros((len(text), Config.OPENAI_EMBEDDING_DIM))


def embed_log_lines(
    model: SentenceTransformer,
    log_lines: List[str],
    preprocess: bool = True
) -> np.ndarray:
    """
    로그 라인 리스트를 임베딩 벡터로 변환
    
    Args:
        model: SentenceTransformer 모델
        log_lines: 로그 라인 리스트
        preprocess: 전처리 여부
        
    Returns:
        임베딩 벡터 배열 (shape: (num_lines, embedding_dim))
    """
    if preprocess:
        preprocessor = LogPreprocessor()
        log_lines = preprocessor.preprocess_log_lines(log_lines)
    
    if not log_lines:
        raise ValueError("전처리 후 로그 라인이 없습니다.")
    
    # OpenAI 임베딩 사용
    if Config.USE_OPENAI_EMBEDDING:
        return get_openai_embedding(log_lines)
    
    # 임베딩 생성
    embeddings = model.encode(
        log_lines,
        convert_to_numpy=True,
        show_progress_bar=False,
        device='cpu'  # CPU 강제 사용
    )
    
    return embeddings


def embed_single_log(
    model: SentenceTransformer,
    log_text: str,
    preprocess: bool = True,
    aggregation: str = 'max'  # 기본값을 max로 변경
) -> np.ndarray:
    """
    단일 로그 텍스트(여러 줄 포함 가능)를 임베딩 벡터로 변환
    
    Args:
        model: SentenceTransformer 모델
        log_text: 로그 텍스트 (여러 줄 포함 가능)
        preprocess: 전처리 여부
        aggregation: 집계 방법 ('mean', 'max', 'first', 'last')
                    - 'mean': 모든 라인의 평균 임베딩
                    - 'max': 모든 라인의 최대값 임베딩 (권장: 긴 로그에서 신호 희석 방지)
                    - 'first': 첫 번째 라인만
                    - 'last': 마지막 라인만
        
    Returns:
        임베딩 벡터 (shape: (embedding_dim,))
    """
    if preprocess:
        preprocessor = LogPreprocessor()
        log_text = preprocessor.process_stacktrace(log_text)
        log_text = preprocessor.clean(log_text)
    
    # 라인으로 분할
    lines = [line.strip() for line in log_text.split('\n') if line.strip()]
    
    if not lines:
        raise ValueError("전처리 후 로그 라인이 없습니다.")
    
    # 집계 방법에 따라 처리
    if aggregation == 'first':
        lines = [lines[0]]
    elif aggregation == 'last':
        lines = [lines[-1]]
    
    # OpenAI 임베딩 사용
    if Config.USE_OPENAI_EMBEDDING:
        embeddings = get_openai_embedding(lines)
    else:
        # 임베딩 생성
        embeddings = model.encode(
            lines,
            convert_to_numpy=True,
            show_progress_bar=False,
            device='cpu'  # CPU 강제 사용
        )
    
    # 집계
    if aggregation == 'mean':
        result = np.mean(embeddings, axis=0)
    elif aggregation == 'max':
        result = np.max(embeddings, axis=0)
    else:  # 'first' or 'last'
        result = embeddings[0]
    
    return result


class LogEmbedder:
    """로그 텍스트를 임베딩 벡터로 변환하는 클래스"""
    
    def __init__(self, model_name: Optional[str] = None):
        """
        로그 임베더 초기화
        
        Args:
            model_name: Sentence-BERT 모델 이름 (None이면 Config 사용)
        """
        self.model_name = model_name or Config.LOG_EMBEDDING_MODEL
        self.model = load_log_embedding_model(self.model_name)
        self.preprocessor = LogPreprocessor()
    
    def embed(self, log_text: Union[str, List[str]], preprocess: bool = True) -> np.ndarray:
        """
        로그 텍스트를 임베딩 벡터로 변환
        
        Args:
            log_text: 로그 텍스트 (문자열 또는 문자열 리스트)
            preprocess: 전처리 여부
            
        Returns:
            임베딩 벡터 (numpy array)
            - 단일 문자열인 경우: shape (embedding_dim,)
            - 리스트인 경우: shape (num_logs, embedding_dim)
        """
        if isinstance(log_text, str):
            return embed_single_log(self.model, log_text, preprocess=preprocess)
        else:
            return embed_log_lines(self.model, log_text, preprocess=preprocess)
    
    def embed_file(self, log_file_path: str, preprocess: bool = True) -> np.ndarray:
        """
        로그 파일을 읽어서 임베딩 벡터로 변환
        
        Args:
            log_file_path: 로그 파일 경로
            preprocess: 전처리 여부
            
        Returns:
            로그 파일의 평균 임베딩 벡터 (shape: (embedding_dim,))
        """
        log_file_path = Path(log_file_path)
        if not log_file_path.exists():
            raise FileNotFoundError(f"로그 파일을 찾을 수 없습니다: {log_file_path}")
        
        with open(log_file_path, 'r', encoding='utf-8', errors='ignore') as f:
            log_text = f.read()
        
        return embed_single_log(self.model, log_text, preprocess=preprocess, aggregation='max')


if __name__ == "__main__":
    # 단위 테스트 예제
    import sys
    from pathlib import Path
    
    # demo/sample_log.txt 경로 찾기
    current_dir = Path(__file__).parent.parent
    sample_log_path = current_dir / "demo" / "sample_log.txt"
    
    if not sample_log_path.exists():
        print(f"Warning: 샘플 로그 파일을 찾을 수 없습니다: {sample_log_path}")
        print("대신 간단한 테스트 로그를 사용합니다.")
        test_log = """ERROR: Failed to process user data
Traceback (most recent call last):
  File "src/utils.py", line 45, in process_data
    result = data['value'] / data['count']
ZeroDivisionError: division by zero"""
    else:
        print(f"샘플 로그 파일 사용: {sample_log_path}")
        with open(sample_log_path, 'r', encoding='utf-8') as f:
            test_log = f.read()
    
    print("\n" + "=" * 60)
    print("로그 임베딩 모듈 테스트")
    print("=" * 60)
    
    # 모델 로드
    print("\n[1] 모델 로딩...")
    model = load_log_embedding_model()
    
    # 단일 로그 임베딩
    print("\n[2] 단일 로그 임베딩 테스트...")
    single_embedding = embed_single_log(model, test_log, preprocess=True)
    print(f"단일 로그 임베딩 shape: {single_embedding.shape}")
    print(f"임베딩 벡터 (처음 10개 값): {single_embedding[:10]}")
    
    # 로그 라인별 임베딩
    print("\n[3] 로그 라인별 임베딩 테스트...")
    lines = test_log.split('\n')
    line_embeddings = embed_log_lines(model, lines, preprocess=True)
    print(f"로그 라인 수: {len(lines)}")
    print(f"라인별 임베딩 shape: {line_embeddings.shape}")
    print(f"각 라인 임베딩 shape: {line_embeddings[0].shape}")
    
    # LogEmbedder 클래스 사용
    print("\n[4] LogEmbedder 클래스 테스트...")
    embedder = LogEmbedder()
    
    # 문자열 임베딩
    str_embedding = embedder.embed(test_log)
    print(f"문자열 임베딩 shape: {str_embedding.shape}")
    
    # 리스트 임베딩
    list_embedding = embedder.embed(lines)
    print(f"리스트 임베딩 shape: {list_embedding.shape}")
    
    # 파일 임베딩
    if sample_log_path.exists():
        print("\n[5] 파일 임베딩 테스트...")
        file_embedding = embedder.embed_file(str(sample_log_path))
        print(f"파일 임베딩 shape: {file_embedding.shape}")
    
    print("\n" + "=" * 60)
    print("테스트 완료!")
    print("=" * 60)
