"""
Hadoop 버그 데이터셋 처리 모듈

이 모듈은 JSON + CSV 형식으로 저장된 Hadoop 버그 데이터셋을 읽고 처리합니다.
"""
import json
import csv
from typing import Dict, List, Iterator, Optional


def load_hadoop_bug_data(
    json_path: str,
    summary_csv_path: str
) -> Dict[str, Dict]:
    """
    JSON + CSV 파일에서 Hadoop 버그 데이터를 로드합니다.
    
    Args:
        json_path: bug_id -> {stack_traces: [...], log_snippets: [...]} 형식의 JSON 파일 경로
        summary_csv_path: bug_summary.csv 파일 경로
    
    Returns:
        bug_id를 키로 하는 딕셔너리. 각 값은:
        {
            "bug_id": str,
            "project": str,
            "text": str,                  # bug_summary의 text
            "has_logs": bool,
            "num_stack_traces": int,
            "num_log_snippets": int,
            "stack_traces": list[str],
            "log_snippets": list[str],
        }
    """
    # JSON 파일 로드
    with open(json_path, 'r', encoding='utf-8') as f:
        logs_data = json.load(f)
    
    # CSV 파일 로드 및 데이터 통합
    result = {}
    with open(summary_csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            bug_id = row['bug_id']
            
            # JSON에서 stack_traces와 log_snippets 가져오기
            log_info = logs_data.get(bug_id, {
                "stack_traces": [],
                "log_snippets": []
            })
            
            # has_logs 문자열을 bool로 변환
            has_logs = row['has_logs'].lower() == 'true'
            
            # 통합 데이터 구성
            result[bug_id] = {
                "bug_id": bug_id,
                "project": row['project'],
                "text": row['text'],
                "has_logs": has_logs,
                "num_stack_traces": int(row['num_stack_traces']),
                "num_log_snippets": int(row['num_log_snippets']),
                "stack_traces": log_info.get("stack_traces", []),
                "log_snippets": log_info.get("log_snippets", [])
            }
    
    return result


def build_log_text_for_bug(bug_record: Dict) -> str:
    """
    bug_record에서 log_text를 생성합니다.
    
    규칙:
      1) stack_traces 또는 log_snippets 중 하나라도 비어있지 않으면:
         - stack_traces + log_snippets를 줄 단위로 이어붙임
      2) 둘 다 비어있고, bug_summary.text가 존재하면:
         - text (버그 요약 설명)를 대신 사용
      3) 위 둘 다 없으면:
         - 빈 문자열("") 반환
    
    Args:
        bug_record: load_hadoop_bug_data에서 반환된 dict 중 하나
    
    Returns:
        log_text (str) - 임베딩 입력으로 쓸 최종 로그/텍스트
    """
    stack_traces = bug_record.get("stack_traces", [])
    log_snippets = bug_record.get("log_snippets", [])
    
    # 1) stack_traces 또는 log_snippets가 있으면 사용
    if stack_traces or log_snippets:
        lines = []
        
        # log_snippets를 먼저 추가
        if log_snippets:
            lines.extend(log_snippets)
        
        # stack_traces 추가
        if stack_traces:
            lines.extend(stack_traces)
        
        # 중복 제거 및 정리
        unique_lines = []
        seen = set()
        for line in lines:
            line = line.strip()
            if line and line not in seen:
                unique_lines.append(line)
                seen.add(line)
        
        return '\n'.join(unique_lines)
    
    # 2) logs가 없으면 bug summary text 사용
    text = bug_record.get("text", "").strip()
    if text:
        return text
    
    # 3) 둘 다 없으면 빈 문자열
    return ""


def get_bug_log_text(
    bug_id: str,
    json_path: str,
    summary_csv_path: str
) -> str:
    """
    주어진 bug_id에 대한 log_text를 한 번에 얻는 헬퍼 함수.
    
    Args:
        bug_id: 조회할 버그 ID
        json_path: Hadoop logs JSON 파일 경로
        summary_csv_path: bug summary CSV 파일 경로
    
    Returns:
        log_text (str)
    
    Raises:
        KeyError: bug_id가 데이터셋에 존재하지 않을 때
    """
    # 전체 데이터 로드
    all_data = load_hadoop_bug_data(json_path, summary_csv_path)
    
    # bug_id 조회
    if bug_id not in all_data:
        raise KeyError(f"Bug ID '{bug_id}' not found in dataset")
    
    # log_text 생성
    bug_record = all_data[bug_id]
    return build_log_text_for_bug(bug_record)


def iter_all_bug_log_texts(
    json_path: str,
    summary_csv_path: str
) -> Iterator[Dict]:
    """
    전체 bug_id에 대해 (bug_id, log_text, meta)를 순회할 수 있는 제너레이터.
    
    Args:
        json_path: Hadoop logs JSON 파일 경로
        summary_csv_path: bug summary CSV 파일 경로
    
    Yields:
        각 버그에 대한 딕셔너리:
        {
            "bug_id": str,
            "log_text": str,
            "project": str,
            "has_logs": bool,
            "num_stack_traces": int,
            "num_log_snippets": int,
        }
    """
    # 전체 데이터 로드
    all_data = load_hadoop_bug_data(json_path, summary_csv_path)
    
    # 각 버그에 대해 순회
    for bug_id, bug_record in all_data.items():
        log_text = build_log_text_for_bug(bug_record)
        
        yield {
            "bug_id": bug_id,
            "log_text": log_text,
            "project": bug_record["project"],
            "has_logs": bug_record["has_logs"],
            "num_stack_traces": bug_record["num_stack_traces"],
            "num_log_snippets": bug_record["num_log_snippets"],
        }


if __name__ == "__main__":
    # 테스트 코드
    import os
    
    print("=" * 60)
    print("Hadoop Bug Dataset Module Test")
    print("=" * 60)
    
    # 데모 파일 경로 (상대 경로)
    demo_dir = os.path.join(os.path.dirname(__file__), "..", "demo")
    json_path = os.path.join(demo_dir, "Hadoop_logs.json")
    csv_path = os.path.join(demo_dir, "Hadoop_bug_summary.csv")
    
    if not os.path.exists(json_path) or not os.path.exists(csv_path):
        print("\n오류: 데모 파일을 찾을 수 없습니다.")
        print(f"JSON: {json_path}")
        print(f"CSV: {csv_path}")
        exit(1)
    
    # 테스트 1: 전체 데이터 로드
    print("\n[1] 전체 데이터 로드 테스트...")
    all_data = load_hadoop_bug_data(json_path, csv_path)
    print(f"총 {len(all_data)}개의 버그 로드됨")
    
    # 테스트 2: logs가 있는 버그 조회
    print("\n[2] Logs가 있는 버그 테스트 (HADOOP-10780)...")
    try:
        log_text = get_bug_log_text("HADOOP-10780", json_path, csv_path)
        print(f"Log text 길이: {len(log_text)} 문자")
        print("첫 200자:")
        print("-" * 60)
        print(log_text[:200])
        print("-" * 60)
    except KeyError as e:
        print(f"오류: {e}")
    
    # 테스트 3: logs가 없는 버그 조회 (summary text 사용)
    print("\n[3] Logs가 없는 버그 테스트 (HADOOP-10)...")
    try:
        log_text = get_bug_log_text("HADOOP-10", json_path, csv_path)
        print(f"Log text 길이: {len(log_text)} 문자")
        print("내용:")
        print("-" * 60)
        print(log_text)
        print("-" * 60)
    except KeyError as e:
        print(f"오류: {e}")
    
    # 테스트 4: 전체 버그 순회
    print("\n[4] 전체 버그 순회 테스트 (처음 5개만)...")
    count = 0
    for bug_info in iter_all_bug_log_texts(json_path, csv_path):
        count += 1
        if count <= 5:
            print(f"\n- {bug_info['bug_id']}:")
            print(f"  has_logs: {bug_info['has_logs']}")
            print(f"  log_text 길이: {len(bug_info['log_text'])} 문자")
        if count == 5:
            break
    
    # 통계 출력
    print("\n[5] 데이터셋 통계...")
    total_bugs = len(all_data)
    bugs_with_logs = sum(1 for b in all_data.values() if b['has_logs'])
    bugs_with_stack_traces = sum(1 for b in all_data.values() if b['stack_traces'])
    bugs_with_log_snippets = sum(1 for b in all_data.values() if b['log_snippets'])
    
    print(f"전체 버그 수: {total_bugs}")
    print(f"has_logs=True: {bugs_with_logs}")
    print(f"stack_traces 있음: {bugs_with_stack_traces}")
    print(f"log_snippets 있음: {bugs_with_log_snippets}")
    
    print("\n" + "=" * 60)
    print("테스트 완료!")
    print("=" * 60)
