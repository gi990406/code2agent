"""
CLI 메인 엔트리포인트
"""
import argparse
import sys
from pathlib import Path
from typing import List, Dict

from log2code_agent.config import Config
from log2code_agent.preprocessing.log_preprocess import LogPreprocessor
from log2code_agent.embedding.log_embedding import LogEmbedder
from log2code_agent.embedding.code_embedding import build_code_embedding_dataset
from log2code_agent.search import search_code_candidates, apply_stacktrace_boost
from log2code_agent.explanation.llm_explainer import generate_explanation, create_openai_client, generate_explanations_for_candidates, LLMExplainer
from log2code_agent.datasets import get_bug_log_text


def parse_args():
    """
    CLI 인자 파싱
    
    Returns:
        파싱된 인자 객체
    """
    parser = argparse.ArgumentParser(
        description="로그 기반 버그 위치 추정기",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
사용 예시:
  # 로그 파일 사용
  python -m log2code_agent.cli --log-path demo/sample_log.txt --code-dir demo/sample_project --top-k 5 --unit function
  
  # Hadoop 버그 데이터셋 사용
  python -m log2code_agent.cli --bug-id HADOOP-10780 \
    --hadoop-logs-json demo/Hadoop_logs.json \
    --hadoop-summary-csv demo/Hadoop_bug_summary.csv \
    --code-dir demo/sample_project --top-k 5
        """
    )
    
    # 로그 입력 방식: --log-path 또는 --bug-id (상호 배타적)
    log_input_group = parser.add_mutually_exclusive_group(required=True)
    log_input_group.add_argument(
        "--log-path",
        type=str,
        help="로그 파일 경로"
    )
    log_input_group.add_argument(
        "--bug-id",
        type=str,
        help="Hadoop 버그 ID (예: HADOOP-10780)"
    )
    
    # Hadoop 데이터셋 옵션 (--bug-id 사용 시 필요)
    parser.add_argument(
        "--hadoop-logs-json",
        type=str,
        default="demo/Hadoop_logs.json",
        help="Hadoop logs JSON 파일 경로 (기본값: demo/Hadoop_logs.json)"
    )
    parser.add_argument(
        "--hadoop-summary-csv",
        type=str,
        default="demo/Hadoop_bug_summary.csv",
        help="Hadoop bug summary CSV 파일 경로 (기본값: demo/Hadoop_bug_summary.csv)"
    )
    
    parser.add_argument(
        "--code-dir",
        type=str,
        required=True,
        help="코드 루트 디렉토리 경로"
    )
    
    parser.add_argument(
        "--top-k",
        type=int,
        default=Config.DEFAULT_TOP_K,
        help=f"반환할 상위 K개 결과 (기본값: {Config.DEFAULT_TOP_K})"
    )
    
    parser.add_argument(
        "--unit",
        type=str,
        choices=["file", "function"],
        default="function",
        help="코드 임베딩 단위: 'file' 또는 'function' (기본값: function)"
    )
    
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="LLM을 사용한 설명 생성을 건너뜁니다."
    )
    
    parser.add_argument(
        "--use-openai",
        action="store_true",
        help="OpenAI 임베딩 모델을 사용합니다 (API Key 필요)."
    )
    
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="결과를 저장할 파일 경로 (선택사항)"
    )
    
    return parser.parse_args()


def print_results(results: List[Dict], include_explanation: bool = True):
    """
    검색 결과를 보기 좋게 출력
    
    Args:
        results: 검색 결과 리스트
        include_explanation: 설명 포함 여부
    """
    print("\n" + "=" * 100)
    print("검색 결과")
    print("=" * 100)
    print()
    
    # 헤더
    if include_explanation:
        print(f"{'Rank':<6} {'Score':<10} {'File Path':<30} {'Symbol':<25} {'Line Range':<15} {'Explanation'}")
        print("-" * 100)
    else:
        print(f"{'Rank':<6} {'Score':<10} {'File Path':<30} {'Symbol':<25} {'Line Range':<15}")
        print("-" * 85)
    
    # 결과 출력
    for i, result in enumerate(results, 1):
        rank = str(i)
        score = f"{result['score']:.4f}"
        file_path = Path(result['file_path']).name[:28]  # 파일명만, 길이 제한
        symbol = result['symbol'][:23]  # 길이 제한
        line_range = f"{result['start_line']}-{result['end_line']}"
        
        if include_explanation and 'explanation' in result:
            explanation = result['explanation'].replace('\n', ' ')[:50]  # 한 줄로, 길이 제한
            print(f"{rank:<6} {score:<10} {file_path:<30} {symbol:<25} {line_range:<15} {explanation}")
        else:
            print(f"{rank:<6} {score:<10} {file_path:<30} {symbol:<25} {line_range:<15}")
    
    print()
    
    # 상세 정보 출력
    print("=" * 100)
    print("상세 정보")
    print("=" * 100)
    print()
    
    for i, result in enumerate(results, 1):
        print(f"[{i}] {result['symbol']} (유사도: {result['score']:.4f})")
        print(f"    파일: {result['file_path']}")
        print(f"    라인: {result['start_line']}-{result['end_line']}")
        
        if include_explanation:
            if 'rerank_reason' in result:
                print(f"    [LLM 분석] 확신도: {result.get('confidence', 'Low')}")
                print(f"    이유: {result['rerank_reason']}")
                if result.get('suspicious_line'):
                    print(f"    의심 라인: {result['suspicious_line']}")
            elif 'explanation' in result:
                print(f"    설명:")
                explanation_lines = result['explanation'].split('\n')
                for line in explanation_lines:
                    if line.strip():
                        print(f"      {line.strip()}")
        print()


def save_results_to_file(results: List[Dict], filepath: str, include_explanation: bool = True):
    """
    결과를 파일로 저장
    
    Args:
        results: 검색 결과 리스트
        filepath: 저장할 파일 경로
        include_explanation: 설명 포함 여부
    """
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write("=" * 100 + "\n")
        f.write("로그 기반 버그 위치 추정 결과\n")
        f.write("=" * 100 + "\n\n")
        
        for i, result in enumerate(results, 1):
            f.write(f"[{i}] {result['symbol']} (유사도: {result['score']:.4f})\n")
            f.write(f"    파일: {result['file_path']}\n")
            f.write(f"    라인: {result['start_line']}-{result['end_line']}\n")
            
            if include_explanation:
                if 'rerank_reason' in result:
                    f.write(f"    [LLM 분석] 확신도: {result.get('confidence', 'Low')}\n")
                    f.write(f"    이유: {result['rerank_reason']}\n")
                    if result.get('suspicious_line'):
                        f.write(f"    의심 라인: {result['suspicious_line']}\n")
                elif 'explanation' in result:
                    f.write(f"    설명:\n")
                    explanation_lines = result['explanation'].split('\n')
                    for line in explanation_lines:
                        if line.strip():
                            f.write(f"      {line.strip()}\n")
            f.write("\n")
    
    print(f"결과가 저장되었습니다: {filepath}")


def main():
    """
    메인 실행 함수
    """
    args = parse_args()
    
    # --bug-id 사용 시 JSON/CSV 파일 확인
    if args.bug_id:
        hadoop_logs_json = Path(args.hadoop_logs_json)
        hadoop_summary_csv = Path(args.hadoop_summary_csv)
        
        if not hadoop_logs_json.exists():
            print(f"Error: Hadoop logs JSON 파일을 찾을 수 없습니다: {hadoop_logs_json}")
            sys.exit(1)
        
        if not hadoop_summary_csv.exists():
            print(f"Error: Hadoop summary CSV 파일을 찾을 수 없습니다: {hadoop_summary_csv}")
            sys.exit(1)
    
    # 코드 디렉토리 확인
    code_dir = Path(args.code_dir)
    if not code_dir.exists():
        print(f"Error: 코드 디렉토리를 찾을 수 없습니다: {code_dir}")
        sys.exit(1)
    
    print("=" * 100)
    print("로그 기반 버그 위치 추정 에이전트")
    print("=" * 100)
    print()
    
    try:
        # 에이전트 초기화
        from log2code_agent.agent import LogAnalysisAgent
        
        agent = LogAnalysisAgent(
            code_dir=str(code_dir),
            use_openai=args.use_openai,
            unit=args.unit
        )
        
        # 분석 수행
        if args.bug_id:
            results = agent.analyze_bug_id(
                bug_id=args.bug_id,
                json_path=args.hadoop_logs_json,
                summary_csv_path=args.hadoop_summary_csv,
                top_k=args.top_k
            )
        else:
            # 로그 파일에서 읽기
            log_path = Path(args.log_path)
            if not log_path.exists():
                print(f"Error: 로그 파일을 찾을 수 없습니다: {log_path}")
                sys.exit(1)
            
            with open(log_path, 'r', encoding='utf-8', errors='ignore') as f:
                raw_log_text = f.read()
                
            results = agent.analyze(
                log_text=raw_log_text,  # analyze 내부에서 전처리 수행
                top_k=args.top_k
            )
        
        # 결과 출력
        include_explanation = not args.no_llm
        print_results(results, include_explanation=include_explanation)
        
        # 결과를 파일로 저장 (선택적)
        if args.output:
            save_results_to_file(results, args.output, include_explanation=include_explanation)
        
        print("=" * 100)
        print("완료!")
        print("=" * 100)
        
    except KeyboardInterrupt:
        print("\n\n작업이 중단되었습니다.")
        sys.exit(1)
    except Exception as e:
        print(f"\n오류 발생: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
