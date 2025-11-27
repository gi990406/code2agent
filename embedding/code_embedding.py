"""
코드 임베딩 모듈
"""
import numpy as np
import torch
from typing import List, Dict, Tuple, Optional
from transformers import AutoTokenizer, AutoModel
from pathlib import Path
from tqdm import tqdm

from log2code_agent.config import Config
from log2code_agent.preprocessing.code_split import CodeSplitter
from log2code_agent.explanation.llm_explainer import create_openai_client


def load_code_embedding_model(
    model_name: Optional[str] = None
) -> Tuple[AutoTokenizer, AutoModel]:
    """
    코드 임베딩 모델 및 토크나이저 로드
    
    Args:
        model_name: 모델 이름 (None이면 Config에서 가져옴)
        
    Returns:
        (tokenizer, model) 튜플
    """
    model_name = model_name or Config.CODE_EMBEDDING_MODEL
    
    # OpenAI 모델인 경우 None 반환
    if Config.USE_OPENAI_EMBEDDING:
        print(f"OpenAI 코드 임베딩 모델 사용: {Config.OPENAI_EMBEDDING_MODEL}")
        return None, None
    
    print(f"코드 임베딩 모델 로딩 중: {model_name}")
    
    # 토크나이저 로드
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # 모델 로드
    model = AutoModel.from_pretrained(model_name)
    
    # CPU로 설정 (GPU 의존성 제거)
    device = torch.device('cpu')
    model.to(device)
    model.eval()
    
    print(f"코드 임베딩 모델 로딩 완료 (device: {device})")
    
    return tokenizer, model


def get_openai_code_embedding(code: str, model: str = None) -> np.ndarray:
    """
    OpenAI API를 사용하여 코드 임베딩 생성
    """
    client = create_openai_client()
    model = model or Config.OPENAI_EMBEDDING_MODEL
    
    if not code or not code.strip():
        return np.zeros(Config.OPENAI_EMBEDDING_DIM)
        
    try:
        # OpenAI는 8191 토큰 제한이 있음. 안전하게 12000자 정도로 자름 (토큰 != 글자수지만 대략)
        # 더 정교하게 하려면 tiktoken 사용해야 함
        if len(code) > 12000:  # 대략 3-4k 토큰 (안전하게)
            code = code[:12000]
            
        response = client.embeddings.create(
            input=code,
            model=model
        )
        
        return np.array(response.data[0].embedding)
    except Exception as e:
        print(f"OpenAI 코드 임베딩 생성 실패: {e}")
        return np.zeros(Config.OPENAI_EMBEDDING_DIM)


def truncate_code_to_max_tokens(
    code: str,
    tokenizer: AutoTokenizer,
    max_tokens: int = None
) -> str:
    """
    코드를 최대 토큰 수에 맞게 자르기
    
    Args:
        code: 코드 문자열
        tokenizer: 토크나이저
        max_tokens: 최대 토큰 수 (None이면 Config 사용)
        
    Returns:
        잘린 코드 문자열
    """
    max_tokens = max_tokens or Config.MAX_CODE_LENGTH
    
    # 토큰화하여 길이 확인
    tokens = tokenizer.encode(code, add_special_tokens=False, truncation=False)
    
    if len(tokens) <= max_tokens:
        return code
    
    # 토큰을 자르고 다시 디코딩
    truncated_tokens = tokens[:max_tokens]
    truncated_code = tokenizer.decode(truncated_tokens, skip_special_tokens=True)
    
    return truncated_code


def embed_code_snippet(
    tokenizer: AutoTokenizer,
    model: AutoModel,
    code: str,
    max_tokens: int = None
) -> np.ndarray:
    """
    단일 코드 스니펫을 임베딩 벡터로 변환
    
    Args:
        tokenizer: 토크나이저
        model: 모델
        code: 코드 문자열
        max_tokens: 최대 토큰 수 (None이면 Config 사용)
        
    Returns:
        임베딩 벡터 (numpy array, shape: (embedding_dim,))
    """
    max_tokens = max_tokens or Config.MAX_CODE_LENGTH
    
    # OpenAI 임베딩 사용
    if Config.USE_OPENAI_EMBEDDING:
        return get_openai_code_embedding(code)
    
    # 토큰화하여 길이 확인
    tokens = tokenizer.encode(code, add_special_tokens=True)
    
    # 청킹이 필요한 경우
    if Config.USE_CODE_CHUNKING and len(tokens) > max_tokens:
        chunk_size = Config.CHUNK_SIZE
        overlap = Config.CHUNK_OVERLAP
        
        # 청크로 나누기
        chunk_embeddings = []
        for start_idx in range(0, len(tokens), chunk_size - overlap):
            end_idx = min(start_idx + chunk_size, len(tokens))
            chunk_tokens = tokens[start_idx:end_idx]
            
            # 청크를 임베딩
            inputs = tokenizer.prepare_for_model(
                chunk_tokens,
                return_tensors='pt',
                max_length=max_tokens,
                truncation=True,
                padding=True
            )
            
            # token_type_ids 제거
            inputs = {k: v.to('cpu') for k, v in inputs.items() if k != 'token_type_ids'}
            
            with torch.no_grad():
                outputs = model(**inputs)
                chunk_embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy()[0]
                chunk_embeddings.append(chunk_embedding)
            
            # 마지막 청크면 종료
            if end_idx >= len(tokens):
                break
        
        # 청크 임베딩의 최대값(Max Pooling) 반환
        # 평균(Mean)은 긴 파일에서 신호가 희석되는 문제가 있음
        return np.max(chunk_embeddings, axis=0)
    
    # 일반적인 경우 (청킹 불필요)
    truncated_code = truncate_code_to_max_tokens(code, tokenizer, max_tokens)
    
    inputs = tokenizer(
        truncated_code,
        return_tensors='pt',
        truncation=True,
        max_length=max_tokens,
        padding=True
    )
    
    # token_type_ids 제거
    inputs = {k: v.to('cpu') for k, v in inputs.items() if k != 'token_type_ids'}
    
    with torch.no_grad():
        outputs = model(**inputs)
        embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy()
    
    return embedding[0]  # (embedding_dim,)


def embed_code_snippets(
    tokenizer: AutoTokenizer,
    model: AutoModel,
    snippets: List[Dict],
    batch_size: int = None,
    max_tokens: int = None
) -> np.ndarray:
    """
    코드 스니펫 리스트를 임베딩 벡터로 변환
    
    Args:
        tokenizer: 토크나이저
        model: 모델
        snippets: 코드 스니펫 리스트 (각 항목은 'code' 키를 가진 딕셔너리)
        batch_size: 배치 크기 (None이면 Config 사용)
        max_tokens: 최대 토큰 수 (None이면 Config 사용)
        
    Returns:
        임베딩 벡터 배열 (numpy array, shape: (num_snippets, embedding_dim))
    """
    batch_size = batch_size or Config.BATCH_SIZE
    max_tokens = max_tokens or Config.MAX_CODE_LENGTH
    
    # CodeBERT는 최대 512 토큰만 지원 (청킹은 embed_code_snippet에서 처리)
    if max_tokens > 512:
        max_tokens = 512
    
    if not snippets:
        raise ValueError("임베딩할 코드 스니펫이 없습니다.")
    
    embeddings = []
    code_texts = [snippet['code'] for snippet in snippets]
    
    # 빈 코드 제거
    valid_code_texts = []
    valid_indices = []
    for i, code in enumerate(code_texts):
        if code and code.strip():
            valid_code_texts.append(code)
            valid_indices.append(i)
    
    if not valid_code_texts:
        raise ValueError("유효한 코드 스니펫이 없습니다. 모든 코드가 비어있습니다.")
    
    # 배치 단위로 처리
    for i in tqdm(range(0, len(valid_code_texts), batch_size), desc="코드 임베딩 중"):
        batch = valid_code_texts[i:i + batch_size]
        
        # 각 코드를 최대 토큰 수에 맞게 자르기
        truncated_batch = [
            truncate_code_to_max_tokens(code, tokenizer, max_tokens)
            for code in batch
        ]
        
        # 토크나이징
        inputs = tokenizer(
            truncated_batch,
            return_tensors='pt',
            truncation=True,
            max_length=max_tokens,
            padding=True
        )
        
        # CPU로 이동 (token_type_ids 제거 - CodeBERT 버그 회피)
        inputs = {k: v.to('cpu') for k, v in inputs.items() if k != 'token_type_ids'}
        
        # 임베딩 생성
        with torch.no_grad():
            outputs = model(**inputs)
            # [CLS] 토큰의 임베딩 사용
            batch_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        
        embeddings.append(batch_embeddings)
    
    if not embeddings:
        raise ValueError("임베딩 생성에 실패했습니다. 코드 스니펫을 확인하세요.")
    
    return np.vstack(embeddings)


def embed_code_snippets_openai(
    snippets: List[Dict],
    batch_size: int = 20  # OpenAI API 배치 제한 고려
) -> np.ndarray:
    """
    OpenAI API를 사용하여 코드 스니펫 리스트 임베딩
    """
    client = create_openai_client()
    model = Config.OPENAI_EMBEDDING_MODEL
    
    code_texts = [snippet['code'] for snippet in snippets]
    embeddings = []
    
    # 배치 처리
    for i in tqdm(range(0, len(code_texts), batch_size), desc="OpenAI 코드 임베딩 중"):
        batch = code_texts[i:i + batch_size]
        
        # 길이 제한 처리 (간단하게)
        processed_batch = []
        for code in batch:
            if len(code) > 12000:
                code = code[:12000]
            if not code.strip():
                code = " "  # 빈 문자열 방지
            processed_batch.append(code)
            
        try:
            response = client.embeddings.create(
                input=processed_batch,
                model=model
            )
            batch_embeddings = [data.embedding for data in response.data]
            embeddings.extend(batch_embeddings)
        except Exception as e:
            print(f"OpenAI 배치 임베딩 실패: {e}")
            # 실패 시 0 벡터 채움
            zeros = [np.zeros(Config.OPENAI_EMBEDDING_DIM) for _ in range(len(batch))]
            embeddings.extend(zeros)
            
    return np.array(embeddings)


def build_code_embedding_dataset(
    root_dir: str,
    unit: str = "function",
    model_name: Optional[str] = None,
    extensions: List[str] = None,
    batch_size: int = None
) -> Tuple[np.ndarray, List[Dict]]:
    """
    코드 디렉토리에서 임베딩 데이터셋 구축
    
    Args:
        root_dir: 코드 루트 디렉토리 경로
        unit: 분할 단위 ("file" 또는 "function")
        model_name: 모델 이름 (None이면 Config 사용)
        extensions: 파일 확장자 리스트 (None이면 ['.py', '.java'])
        batch_size: 배치 크기 (None이면 Config 사용)
        
    Returns:
        (embeddings, metadata) 튜플
        - embeddings: 임베딩 벡터 배열 (shape: (num_units, embedding_dim))
        - metadata: 각 코드 단위의 메타데이터 리스트
    """
    # 기본 확장자 설정
    if extensions is None:
        extensions = ['.py', '.java']
    
    # 코드 분할
    splitter = CodeSplitter()
    code_units = splitter.split_directory(root_dir, unit=unit, extensions=extensions)
    
    if not code_units:
        raise ValueError(
            f"코드 단위를 찾을 수 없습니다: {root_dir}\n"
            f"확인사항:\n"
            f"  1. 디렉토리 경로가 올바른지 확인\n"
            f"  2. 해당 디렉토리에 코드 파일(.py, .java)이 있는지 확인\n"
            f"  3. 파일 확장자가 올바른지 확인"
        )
    
    print(f"코드 단위 추출 완료: {len(code_units)}개")
    
    # 필터링 (함수인 경우만, 그리고 필터링이 활성화된 경우만)
    if unit == "function" and Config.ENABLE_FUNCTION_FILTERING:
        original_count = len(code_units)
        
        # 디버깅: 함수 길이 정보 출력
        if original_count > 0:
            print(f"\n함수 길이 정보 (처음 5개):")
            for i, func in enumerate(code_units[:5]):
                line_count = func['end_line'] - func['start_line'] + 1
                print(f"  [{i+1}] {func['symbol']}: {func['start_line']}-{func['end_line']} ({line_count}줄)")
        
        code_units = splitter.filter_functions(code_units)
        filtered_count = len(code_units)
        
        if filtered_count < original_count:
            print(f"길이 필터링: {original_count}개 → {filtered_count}개")
            if filtered_count == 0:
                # 필터링된 함수들의 길이 정보 출력
                print(f"\n필터링된 함수들의 길이:")
                for func in code_units[:original_count]:
                    line_count = func['end_line'] - func['start_line'] + 1
                    status = "✓" if Config.MIN_FUNCTION_LENGTH <= line_count <= Config.MAX_FUNCTION_LENGTH else "✗"
                    print(f"  {status} {func['symbol']}: {line_count}줄 (범위: {Config.MIN_FUNCTION_LENGTH}-{Config.MAX_FUNCTION_LENGTH})")
    elif unit == "function":
        # 필터링 비활성화 시 함수 길이 정보만 출력
        if len(code_units) > 0:
            print(f"\n함수 길이 정보 (처음 5개, 필터링 비활성화):")
            for i, func in enumerate(code_units[:5]):
                line_count = func['end_line'] - func['start_line'] + 1
                print(f"  [{i+1}] {func['symbol']}: {func['start_line']}-{func['end_line']} ({line_count}줄)")
    
    if not code_units:
        # 필터링 없이 다시 시도하거나 에러 메시지 개선
        raise ValueError(
            f"필터링 후 코드 단위가 없습니다: {root_dir}\n"
            f"확인사항:\n"
            f"  1. 함수 길이가 Config.MIN_FUNCTION_LENGTH({Config.MIN_FUNCTION_LENGTH}) ~ "
            f"Config.MAX_FUNCTION_LENGTH({Config.MAX_FUNCTION_LENGTH}) 범위 내인지 확인\n"
            f"  2. --unit file 옵션을 사용해보세요\n"
            f"  3. Config.MIN_FUNCTION_LENGTH를 더 작은 값으로 설정해보세요"
        )
    
    # 모델 로드
    tokenizer, model = load_code_embedding_model(model_name)
    
    # 임베딩 생성
    if Config.USE_OPENAI_EMBEDDING:
        embeddings = embed_code_snippets_openai(code_units)
    else:
        embeddings = embed_code_snippets(
            tokenizer,
            model,
            code_units,
            batch_size=batch_size
        )
    
    return embeddings, code_units


class CodeEmbedder:
    """코드를 임베딩 벡터로 변환하는 클래스"""
    
    def __init__(self, model_name: Optional[str] = None):
        """
        코드 임베더 초기화
        
        Args:
            model_name: CodeBERT 모델 이름 (None이면 Config 사용)
        """
        self.model_name = model_name or Config.CODE_EMBEDDING_MODEL
        self.tokenizer, self.model = load_code_embedding_model(self.model_name)
        self.device = torch.device('cpu')
    
    def embed(self, code_text: str) -> np.ndarray:
        """
        단일 코드 텍스트를 임베딩 벡터로 변환
        
        Args:
            code_text: 코드 텍스트
            
        Returns:
            임베딩 벡터 (numpy array)
        """
        return embed_code_snippet(self.tokenizer, self.model, code_text)
    
    def embed_batch(self, code_texts: List[str], batch_size: int = None) -> np.ndarray:
        """
        여러 코드 텍스트를 배치로 임베딩
        
        Args:
            code_texts: 코드 텍스트 리스트
            batch_size: 배치 크기 (None이면 Config 사용)
            
        Returns:
            임베딩 벡터 배열 (numpy array)
        """
        snippets = [{'code': code} for code in code_texts]
        return embed_code_snippets(
            self.tokenizer,
            self.model,
            snippets,
            batch_size=batch_size
        )
    
    def embed_functions(self, functions: List[Dict]) -> np.ndarray:
        """
        함수 리스트를 임베딩
        
        Args:
            functions: 함수 정보 리스트 (code_split 모듈에서 반환된 형식)
            
        Returns:
            임베딩 벡터 배열
        """
        return embed_code_snippets(
            self.tokenizer,
            self.model,
            functions
        )


if __name__ == "__main__":
    # 단위 테스트 예제
    import sys
    from pathlib import Path
    
    # demo/sample_project 경로 찾기
    current_dir = Path(__file__).parent.parent
    sample_project_path = current_dir / "demo" / "sample_project"
    
    if not sample_project_path.exists():
        print(f"Error: 샘플 프로젝트를 찾을 수 없습니다: {sample_project_path}")
        sys.exit(1)
    
    print("=" * 60)
    print("코드 임베딩 모듈 테스트")
    print("=" * 60)
    
    # 함수 단위 임베딩
    print("\n[1] 함수 단위 임베딩 테스트...")
    try:
        embeddings, metadata = build_code_embedding_dataset(
            str(sample_project_path),
            unit="function"
        )
        
        print(f"임베딩 shape: {embeddings.shape}")
        print(f"메타데이터 개수: {len(metadata)}")
        print("\n처음 5개 함수 정보:")
        for i, meta in enumerate(metadata[:5]):
            print(f"  [{i+1}] {meta['symbol']} ({meta['type']})")
            print(f"      파일: {Path(meta['file_path']).name}")
            print(f"      라인: {meta['start_line']}-{meta['end_line']}")
            print(f"      코드 길이: {len(meta['code'])} 문자")
    except Exception as e:
        print(f"오류 발생: {e}")
        import traceback
        traceback.print_exc()
    
    # 파일 단위 임베딩
    print("\n[2] 파일 단위 임베딩 테스트...")
    try:
        embeddings, metadata = build_code_embedding_dataset(
            str(sample_project_path),
            unit="file"
        )
        
        print(f"임베딩 shape: {embeddings.shape}")
        print(f"메타데이터 개수: {len(metadata)}")
        print("\n파일 정보:")
        for i, meta in enumerate(metadata):
            print(f"  [{i+1}] {meta['symbol']}")
            print(f"      경로: {meta['file_path']}")
            print(f"      라인: {meta['start_line']}-{meta['end_line']}")
    except Exception as e:
        print(f"오류 발생: {e}")
        import traceback
        traceback.print_exc()
    
    # CodeEmbedder 클래스 사용
    print("\n[3] CodeEmbedder 클래스 테스트...")
    try:
        embedder = CodeEmbedder()
        
        # 단일 코드 임베딩
        test_code = "def hello_world():\n    print('Hello, World!')"
        embedding = embedder.embed(test_code)
        print(f"단일 코드 임베딩 shape: {embedding.shape}")
        
        # 배치 임베딩
        test_codes = [
            "def func1():\n    return 1",
            "def func2():\n    return 2"
        ]
        batch_embeddings = embedder.embed_batch(test_codes)
        print(f"배치 임베딩 shape: {batch_embeddings.shape}")
        
    except Exception as e:
        print(f"오류 발생: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 60)
    print("테스트 완료!")
    print("=" * 60)
