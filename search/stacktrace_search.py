"""
스택트레이스 파싱 및 하이브리드 검색 모듈
"""
import re
from pathlib import Path
from typing import List, Dict, Tuple, Set
import numpy as np


def extract_filenames_from_stacktrace(log_text: str) -> Set[str]:
    """
    스택트레이스에서 파일명 추출
    
    패턴:
    - at org.apache.hadoop.fs.FileStatus.getSymlink(FileStatus.java:266)
    - FileUtil.java:symLink(829)
    - (FileName.java:123)
    
    Args:
        log_text: 로그 텍스트 (스택트레이스 포함)
        
    Returns:
        추출된 파일명 집합 (예: {'FileStatus.java', 'FileUtil.java'})
    """
    filenames = set()
    
    # 패턴 1: (FileName.java:lineNumber)
    pattern1 = r'\((\w+\.java):\d+\)'
    matches1 = re.findall(pattern1, log_text)
    filenames.update(matches1)
    
    # 패턴 2: at package.Class.method(FileName.java:lineNumber)
    pattern2 = r'at\s+[\w.]+\((\w+\.java):\d+\)'
    matches2 = re.findall(pattern2, log_text)
    filenames.update(matches2)
    
    # 패턴 3: FileName.java:method(lineNumber)
    pattern3 = r'(\w+\.java):[\w]+\(\d+\)'
    matches3 = re.findall(pattern3, log_text)
    filenames.update(matches3)
    
    # 패턴 4: file:/path/to/FileName.java 형태
    pattern4 = r'file:/[^\s]*?/(\w+\.java)'
    matches4 = re.findall(pattern4, log_text)
    filenames.update(matches4)
    
    return filenames


def extract_classnames_from_stacktrace(log_text: str) -> Set[str]:
    """
    스택트레이스에서 클래스명 추출
    
    패턴:
    - at org.apache.hadoop.fs.FileStatus.getSymlink
    - FileStatus.getSymlink
    
    Args:
        log_text: 로그 텍스트
        
    Returns:
        추출된 클래스명 집합 (예: {'FileStatus', 'FileUtil'})
    """
    classnames = set()
    
    # 패턴 1: at package.ClassName.methodName
    pattern1 = r'at\s+(?:[\w.]+\.)?(\w+)\.\w+\('
    matches1 = re.findall(pattern1, log_text)
    classnames.update(matches1)
    
    # 패턴 2: ClassName.methodName (단순 형태)
    pattern2 = r'(?:^|\s)([A-Z]\w+)\.\w+\('
    matches2 = re.findall(pattern2, log_text, re.MULTILINE)
    classnames.update(matches2)
    
    return classnames


def calculate_filename_match_score(
    code_filepath: str,
    stacktrace_filenames: Set[str]
) -> float:
    """
    코드 파일명과 스택트레이스 파일명의 매칭 점수 계산
    
    Args:
        code_filepath: 코드 파일 경로
        stacktrace_filenames: 스택트레이스에서 추출한 파일명 집합
        
    Returns:
        매칭 점수 (0.0 ~ 1.0)
    """
    if not stacktrace_filenames:
        return 0.0
    
    filename = Path(code_filepath).name
    
    # 정확히 일치하는 경우
    if filename in stacktrace_filenames:
        return 1.0
    
    # 부분 일치 (예: FileStatus.java vs TestFileStatus.java)
    for st_filename in stacktrace_filenames:
        base_name = st_filename.replace('.java', '')
        if base_name in filename:
            return 0.5
    
    return 0.0


def calculate_classname_match_score(
    code_filepath: str,
    stacktrace_classnames: Set[str]
) -> float:
    """
    코드 파일명과 스택트레이스 클래스명의 매칭 점수 계산
    
    Args:
        code_filepath: 코드 파일 경로
        stacktrace_classnames: 스택트레이스에서 추출한 클래스명 집합
        
    Returns:
        매칭 점수 (0.0 ~ 1.0)
    """
    if not stacktrace_classnames:
        return 0.0
    
    filename = Path(code_filepath).stem  # 확장자 제거
    
    # 정확히 일치
    if filename in stacktrace_classnames:
        return 0.8
    
    # 부분 일치
    for classname in stacktrace_classnames:
        if classname in filename or filename in classname:
            return 0.4
    
    return 0.0


def hybrid_search_with_stacktrace(
    embedding_results: List[Tuple[Dict, float]],
    log_text: str,
    embedding_weight: float = 0.3,
    filename_weight: float = 0.5,
    classname_weight: float = 0.2
) -> List[Tuple[Dict, float]]:
    """
    임베딩 검색 결과에 스택트레이스 기반 점수를 추가하여 재정렬
    
    Args:
        embedding_results: (metadata, embedding_score) 튜플 리스트
        log_text: 로그 텍스트
        embedding_weight: 임베딩 점수 가중치
        filename_weight: 파일명 매칭 가중치
        classname_weight: 클래스명 매칭 가중치
        
    Returns:
        재정렬된 (metadata, hybrid_score) 튜플 리스트
    """
    # 스택트레이스에서 파일명/클래스명 추출
    stacktrace_filenames = extract_filenames_from_stacktrace(log_text)
    stacktrace_classnames = extract_classnames_from_stacktrace(log_text)
    
    print(f"\n스택트레이스에서 추출한 파일명: {stacktrace_filenames}")
    print(f"스택트레이스에서 추출한 클래스명: {stacktrace_classnames}")
    
    # 각 결과에 대해 하이브리드 점수 계산
    hybrid_results = []
    for metadata, emb_score in embedding_results:
        filepath = metadata.get('file_path', '')
        
        # 파일명 매칭 점수
        filename_score = calculate_filename_match_score(filepath, stacktrace_filenames)
        
        # 클래스명 매칭 점수
        classname_score = calculate_classname_match_score(filepath, stacktrace_classnames)
        
        # 하이브리드 점수 계산
        hybrid_score = (
            embedding_weight * emb_score +
            filename_weight * filename_score +
            classname_weight * classname_score
        )
        
        # 디버깅 정보 추가
        metadata['debug'] = {
            'embedding_score': emb_score,
            'filename_score': filename_score,
            'classname_score': classname_score,
            'hybrid_score': hybrid_score
        }
        
        hybrid_results.append((metadata, hybrid_score))
    
    # 하이브리드 점수로 재정렬
    hybrid_results.sort(key=lambda x: x[1], reverse=True)
    
    return hybrid_results


def apply_stacktrace_boost(
    search_results: List[Dict],
    log_text: str,
    boost_factor: float = 10.0
) -> List[Dict]:
    """
    간단한 부스팅: 스택트레이스에 언급된 파일에 점수 추가
    
    Args:
        search_results: 딕셔너리 리스트 (각각 'file_path', 'score' 등 포함)
        log_text: 로그 텍스트
        boost_factor: 부스팅 계수
        
    Returns:
        부스팅된 딕셔너리 리스트 (score로 재정렬됨)
    """
    stacktrace_filenames = extract_filenames_from_stacktrace(log_text)
    
    if not stacktrace_filenames:
        print("Warning: 스택트레이스에서 파일명을 추출하지 못했습니다.")
        return search_results
    
    print(f"\n파일명 부스팅 적용: {stacktrace_filenames}")
    print(f"검색 결과 개수: {len(search_results)}개")
    
    # 디버깅: 처음 10개와 마지막 10개 파일명 출력
    print(f"\n처음 10개 파일명:")
    for i, result in enumerate(search_results[:10], 1):
        filepath = result.get('file_path', '')
        filename = Path(filepath).name
        print(f"  {i}. {filename}")
    
    print(f"\n마지막 10개 파일명:")
    for i, result in enumerate(search_results[-10:], len(search_results)-9):
        filepath = result.get('file_path', '')
        filename = Path(filepath).name
        print(f"  {i}. {filename}")
    
    # 각 결과에 부스팅 적용
    boosted_count = 0
    for result in search_results:
        filepath = result.get('file_path', '')
        filename = Path(filepath).name
        original_score = result.get('score', 0.0)
        
        # 스택트레이스에 언급된 파일이면 부스팅
        if filename in stacktrace_filenames:
            result['score'] = original_score + boost_factor
            print(f"  ✓ {filename}: {original_score:.4f} → {result['score']:.4f}")
            boosted_count += 1
    
    if boosted_count == 0:
        print(f"\n⚠️  경고: {len(search_results)}개 결과 중 스택트레이스 파일과 매칭된 것이 없습니다!")
        print(f"   스택트레이스 파일: {stacktrace_filenames}")
    else:
        print(f"\n✅ {boosted_count}개 파일에 부스팅 적용됨")
    
    # score로 재정렬
    search_results_sorted = sorted(search_results, key=lambda x: x.get('score', 0.0), reverse=True)
    
    return search_results_sorted
