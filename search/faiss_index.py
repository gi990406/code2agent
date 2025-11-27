"""
Faiss 인덱스 생성 및 검색 모듈
"""
import faiss
import numpy as np
import pickle
from pathlib import Path
from typing import List, Dict, Tuple, Optional

from log2code_agent.config import Config


def normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    """
    벡터를 L2 정규화 (코사인 유사도 계산용)
    
    코사인 유사도 = (A · B) / (||A|| * ||B||)
    L2 정규화 후 Inner Product = 코사인 유사도와 동치
    
    Args:
        vectors: 정규화할 벡터 배열 (shape: (n, dim) 또는 (dim,))
        
    Returns:
        정규화된 벡터 배열 (같은 shape)
    """
    # 1차원 벡터인 경우 2차원으로 변환
    original_shape = vectors.shape
    if len(original_shape) == 1:
        vectors = vectors.reshape(1, -1)
    
    # L2 norm 계산
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    # 0으로 나누기 방지
    norms[norms == 0] = 1.0
    
    # 정규화
    normalized = vectors / norms
    
    # 원래 shape로 복원
    if len(original_shape) == 1:
        normalized = normalized.reshape(-1)
    
    return normalized.astype('float32')  # Faiss는 float32 요구


def build_faiss_index(embeddings: np.ndarray, use_gpu: bool = False) -> faiss.Index:
    """
    Faiss 인덱스 구축
    
    코사인 유사도를 위해 L2 정규화 후 Inner Product 인덱스 사용
    
    Args:
        embeddings: 임베딩 벡터 배열 (shape: (n, dim))
        use_gpu: GPU 사용 여부 (기본값: False, CPU 사용)
        
    Returns:
        Faiss 인덱스 객체
    """
    if len(embeddings.shape) != 2:
        raise ValueError(f"임베딩은 2차원 배열이어야 합니다. 현재 shape: {embeddings.shape}")
    
    embedding_dim = embeddings.shape[1]
    
    # L2 정규화
    normalized_embeddings = normalize_vectors(embeddings)
    
    # Inner Product 인덱스 생성 (정규화된 벡터의 Inner Product = 코사인 유사도)
    index = faiss.IndexFlatIP(embedding_dim)
    
    # GPU 사용 옵션
    if use_gpu and faiss.get_num_gpus() > 0:
        res = faiss.StandardGpuResources()
        index = faiss.index_cpu_to_gpu(res, 0, index)
        print(f"GPU 인덱스 생성 (GPU {0} 사용)")
    else:
        print("CPU 인덱스 생성")
    
    # 인덱스에 벡터 추가
    index.add(normalized_embeddings)
    
    print(f"인덱스 구축 완료: {index.ntotal}개 벡터")
    
    return index


def save_faiss_index(index: faiss.Index, path: str) -> None:
    """
    Faiss 인덱스를 파일로 저장
    
    Args:
        index: 저장할 Faiss 인덱스
        path: 저장할 파일 경로
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    # GPU 인덱스인 경우 CPU로 변환
    if isinstance(index, faiss.GpuIndex):
        index = faiss.index_gpu_to_cpu(index)
    
    # 인덱스 저장
    faiss.write_index(index, str(path))
    print(f"인덱스 저장 완료: {path}")


def load_faiss_index(path: str, use_gpu: bool = False) -> faiss.Index:
    """
    파일에서 Faiss 인덱스 로드
    
    Args:
        path: 인덱스 파일 경로
        use_gpu: GPU 사용 여부 (기본값: False)
        
    Returns:
        Faiss 인덱스 객체
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"인덱스 파일을 찾을 수 없습니다: {path}")
    
    # 인덱스 로드
    index = faiss.read_index(str(path))
    
    # GPU 사용 옵션
    if use_gpu and faiss.get_num_gpus() > 0:
        res = faiss.StandardGpuResources()
        index = faiss.index_cpu_to_gpu(res, 0, index)
        print(f"GPU 인덱스 로드 (GPU {0} 사용)")
    else:
        print("CPU 인덱스 로드")
    
    print(f"인덱스 로드 완료: {index.ntotal}개 벡터")
    
    return index


def search_top_k(
    index: faiss.Index,
    query_vec: np.ndarray,
    k: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Top-K 검색
    
    코사인 유사도 점수를 반환합니다.
    (L2 정규화된 벡터의 Inner Product = 코사인 유사도)
    
    Args:
        index: Faiss 인덱스
        query_vec: 쿼리 벡터 (shape: (dim,) 또는 (1, dim))
        k: 반환할 상위 K개
        
    Returns:
        (indices, scores) 튜플
        - indices: 검색된 벡터의 인덱스 배열 (shape: (k,))
        - scores: 코사인 유사도 점수 배열 (shape: (k,))
                  값 범위: [-1, 1] (1에 가까울수록 유사)
    """
    if index.ntotal == 0:
        raise ValueError("인덱스가 비어있습니다.")
    
    # 쿼리 벡터 정규화
    query_vec = normalize_vectors(query_vec)
    
    # 2차원으로 변환 (Faiss 요구사항)
    if len(query_vec.shape) == 1:
        query_vec = query_vec.reshape(1, -1)
    
    # k가 인덱스 크기보다 크면 조정
    k = min(k, index.ntotal)
    
    # 검색
    scores, indices = index.search(query_vec, k)
    
    # 1차원으로 변환
    indices = indices[0]
    scores = scores[0]
    
    return indices, scores


def align_embedding_dimensions(
    query_embedding: np.ndarray,
    target_embeddings: np.ndarray
) -> np.ndarray:
    """
    쿼리 임베딩의 차원을 타겟 임베딩의 차원에 맞춤
    
    Args:
        query_embedding: 쿼리 임베딩 벡터
        target_embeddings: 타겟 임베딩 벡터 배열
        
    Returns:
        차원이 맞춰진 쿼리 임베딩 벡터
    """
    query_dim = query_embedding.shape[-1]
    target_dim = target_embeddings.shape[-1]
    
    if query_dim == target_dim:
        return query_embedding
    
    # 차원이 다른 경우 처리
    if query_dim < target_dim:
        # 쿼리 차원이 작으면 zero padding으로 확장
        padding = np.zeros(target_dim - query_dim, dtype=query_embedding.dtype)
        aligned = np.concatenate([query_embedding, padding])
        print(f"Warning: 로그 임베딩 차원({query_dim})이 코드 임베딩 차원({target_dim})보다 작습니다. "
              f"Zero padding으로 확장합니다.")
    else:
        # 쿼리 차원이 크면 잘라냄
        aligned = query_embedding[:target_dim]
        print(f"Warning: 로그 임베딩 차원({query_dim})이 코드 임베딩 차원({target_dim})보다 큽니다. "
              f"앞부분만 사용합니다.")
    
    return aligned


def search_code_candidates(
    log_embedding: np.ndarray,
    code_embeddings: np.ndarray,
    meta: List[Dict],
    k: int
) -> List[Dict]:
    """
    로그 임베딩을 쿼리로 코드 후보 검색
    
    Args:
        log_embedding: 로그 임베딩 벡터 (shape: (dim,))
        code_embeddings: 코드 임베딩 벡터 배열 (shape: (n, dim))
        meta: 각 코드 임베딩에 대응하는 메타데이터 리스트
        k: 반환할 상위 K개
        
    Returns:
        Top-K 후보 리스트, 각 항목은 다음 키를 포함:
        - "file_path": 파일 경로
        - "symbol": 함수/메서드 이름
        - "score": 코사인 유사도 점수
        - "start_line": 시작 라인 번호
        - "end_line": 끝 라인 번호
    """
    if len(code_embeddings) != len(meta):
        raise ValueError(f"임베딩 개수({len(code_embeddings)})와 메타데이터 개수({len(meta)})가 일치하지 않습니다.")
    
    if len(code_embeddings) == 0:
        return []
    
    # 차원 확인 및 맞춤
    log_embedding = align_embedding_dimensions(log_embedding, code_embeddings)
    
    # 인덱스 구축
    index = build_faiss_index(code_embeddings, use_gpu=False)
    
    # 검색
    indices, scores = search_top_k(index, log_embedding, k)
    
    # 결과 구성
    results = []
    for idx, score in zip(indices, scores):
        if idx < len(meta):
            result = {
                "file_path": meta[idx].get("file_path", ""),
                "symbol": meta[idx].get("symbol", ""),
                "score": float(score),  # numpy float를 Python float로 변환
                "start_line": meta[idx].get("start_line", 0),
                "end_line": meta[idx].get("end_line", 0),
            }
            results.append(result)
    
    return results


class FaissIndex:
    """Faiss를 사용한 벡터 검색 클래스"""
    
    def __init__(self, embedding_dim: int, index_type: str = None, use_gpu: bool = False):
        """
        Faiss 인덱스 초기화
        
        Args:
            embedding_dim: 임베딩 벡터의 차원
            index_type: 인덱스 타입 (현재는 "Flat"만 지원)
            use_gpu: GPU 사용 여부
        """
        self.embedding_dim = embedding_dim
        self.index_type = index_type or Config.FAISS_INDEX_TYPE
        self.use_gpu = use_gpu
        self.index = None
        self.metadata = []  # 함수 정보 저장용
    
    def normalize_vectors(self, vectors: np.ndarray) -> np.ndarray:
        """
        벡터를 L2 정규화 (코사인 유사도 계산용)
        
        Args:
            vectors: 정규화할 벡터 배열
            
        Returns:
            정규화된 벡터 배열
        """
        return normalize_vectors(vectors)
    
    def build_index(self, embeddings: np.ndarray, metadata: List[Dict]):
        """
        임베딩 벡터로 인덱스 구축
        
        Args:
            embeddings: 임베딩 벡터 배열
            metadata: 각 벡터에 대응하는 메타데이터 (함수 정보 등)
        """
        if len(embeddings) != len(metadata):
            raise ValueError(f"임베딩 개수({len(embeddings)})와 메타데이터 개수({len(metadata)})가 일치하지 않습니다.")
        
        self.index = build_faiss_index(embeddings, use_gpu=self.use_gpu)
        self.metadata = metadata
    
    def search(self, query_embedding: np.ndarray, top_k: int = None) -> List[Tuple[Dict, float]]:
        """
        쿼리 임베딩과 유사한 벡터 검색
        
        Args:
            query_embedding: 쿼리 임베딩 벡터
            top_k: 반환할 상위 K개 (None이면 Config 사용)
            
        Returns:
            (메타데이터, 유사도 점수) 튜플 리스트
        """
        if self.index is None:
            raise ValueError("인덱스가 구축되지 않았습니다. build_index()를 먼저 호출하세요.")
        
        top_k = top_k or Config.DEFAULT_TOP_K
        indices, scores = search_top_k(self.index, query_embedding, top_k)
        
        results = []
        for idx, score in zip(indices, scores):
            if idx < len(self.metadata):
                results.append((self.metadata[idx], float(score)))
        
        return results
    
    def save(self, filepath: str):
        """
        인덱스를 파일로 저장
        
        Args:
            filepath: 저장할 파일 경로
        """
        if self.index is None:
            raise ValueError("저장할 인덱스가 없습니다.")
        
        # 인덱스 저장
        save_faiss_index(self.index, filepath)
        
        # 메타데이터 저장 (별도 파일)
        metadata_path = Path(filepath).with_suffix('.meta.pkl')
        with open(metadata_path, 'wb') as f:
            pickle.dump(self.metadata, f)
        print(f"메타데이터 저장 완료: {metadata_path}")
    
    def load(self, filepath: str):
        """
        파일에서 인덱스 로드
        
        Args:
            filepath: 로드할 파일 경로
        """
        # 인덱스 로드
        self.index = load_faiss_index(filepath, use_gpu=self.use_gpu)
        
        # 메타데이터 로드
        metadata_path = Path(filepath).with_suffix('.meta.pkl')
        if metadata_path.exists():
            with open(metadata_path, 'rb') as f:
                self.metadata = pickle.load(f)
            print(f"메타데이터 로드 완료: {len(self.metadata)}개 항목")
        else:
            print(f"Warning: 메타데이터 파일을 찾을 수 없습니다: {metadata_path}")


if __name__ == "__main__":
    # 간단한 테스트
    print("=" * 60)
    print("Faiss 인덱스 테스트")
    print("=" * 60)
    
    # 테스트 파라미터
    embedding_dim = 384  # MiniLM 모델 차원
    num_vectors = 100
    k = 5
    
    print(f"\n[1] 랜덤 벡터 생성 (차원: {embedding_dim}, 개수: {num_vectors})")
    np.random.seed(42)
    embeddings = np.random.randn(num_vectors, embedding_dim).astype('float32')
    print(f"임베딩 shape: {embeddings.shape}")
    
    print("\n[2] 인덱스 구축")
    index = build_faiss_index(embeddings, use_gpu=False)
    print(f"인덱스에 저장된 벡터 수: {index.ntotal}")
    
    print("\n[3] 쿼리 벡터 생성 및 검색")
    query_vec = np.random.randn(embedding_dim).astype('float32')
    print(f"쿼리 벡터 shape: {query_vec.shape}")
    
    indices, scores = search_top_k(index, query_vec, k)
    print(f"\nTop-{k} 검색 결과:")
    for i, (idx, score) in enumerate(zip(indices, scores), 1):
        print(f"  [{i}] 인덱스: {idx}, 코사인 유사도: {score:.4f}")
    
    print("\n[4] 메타데이터와 함께 검색 테스트")
    # 가상의 메타데이터 생성
    metadata = [
        {
            "file_path": f"file_{i}.py",
            "symbol": f"function_{i}",
            "start_line": i * 10,
            "end_line": i * 10 + 5
        }
        for i in range(num_vectors)
    ]
    
    results = search_code_candidates(query_vec, embeddings, metadata, k)
    print(f"\nTop-{k} 코드 후보:")
    for i, result in enumerate(results, 1):
        print(f"  [{i}] {result['symbol']} (파일: {result['file_path']})")
        print(f"      유사도: {result['score']:.4f}, 라인: {result['start_line']}-{result['end_line']}")
    
    print("\n[5] FaissIndex 클래스 테스트")
    faiss_index = FaissIndex(embedding_dim)
    faiss_index.build_index(embeddings, metadata)
    
    search_results = faiss_index.search(query_vec, top_k=k)
    print(f"\nTop-{k} 검색 결과 (클래스 사용):")
    for i, (meta, score) in enumerate(search_results, 1):
        print(f"  [{i}] {meta['symbol']} - 유사도: {score:.4f}")
    
    print("\n[6] 인덱스 저장/로드 테스트")
    test_index_path = "test_faiss_index.idx"
    faiss_index.save(test_index_path)
    
    # 새 인덱스 객체로 로드
    loaded_index = FaissIndex(embedding_dim)
    loaded_index.load(test_index_path)
    
    # 검색 결과 비교
    loaded_results = loaded_index.search(query_vec, top_k=k)
    print(f"\n로드된 인덱스로 검색한 Top-{k} 결과:")
    for i, (meta, score) in enumerate(loaded_results, 1):
        print(f"  [{i}] {meta['symbol']} - 유사도: {score:.4f}")
    
    # 테스트 파일 정리
    import os
    if os.path.exists(test_index_path):
        os.remove(test_index_path)
    metadata_path = Path(test_index_path).with_suffix('.meta.pkl')
    if metadata_path.exists():
        os.remove(metadata_path)
    print("\n테스트 파일 정리 완료")
    
    print("\n" + "=" * 60)
    print("테스트 완료!")
    print("=" * 60)
