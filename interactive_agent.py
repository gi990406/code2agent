
import os
import sys
from pathlib import Path
from log2code_agent.agent import LogAnalysisAgent
from log2code_agent.datasets import get_bug_log_text

# 데모 데이터 경로 설정
DEMO_ROOT = Path("./demo")
HADOOP_PREFIX = DEMO_ROOT / "prefix/Hadoop"
LOGS_JSON = DEMO_ROOT / "Hadoop_logs.json"
SUMMARY_CSV = DEMO_ROOT / "Hadoop_bug_summary.csv"

def get_available_bugs():
    """사용 가능한 버그 ID 목록 반환"""
    if not HADOOP_PREFIX.exists():
        return []
    return [d.name for d in HADOOP_PREFIX.iterdir() if d.is_dir() and d.name.startswith("HADOOP-")]

def main():
    print("="*60)
    print("🤖 Log2Code Interactive Agent (Multi-Bug Support)")
    print("="*60)
    
    while True:
        try:
            print("\n" + "-"*60)
            print("분석할 버그 ID를 입력하세요 (종료: exit)")
            print(f"참고: {HADOOP_PREFIX} 내의 버그만 분석 가능")
            print("-" * 60)
            
            bug_id = input("🐛 Bug ID > ").strip()
            
            if bug_id.lower() in ['exit', 'quit']:
                print("안녕히 가세요! 👋")
                break
                
            if not bug_id:
                continue
                
            # 코드 디렉토리 확인
            code_dir = HADOOP_PREFIX / bug_id
            if not code_dir.exists():
                print(f"❌ '{bug_id}'에 대한 코드 디렉토리를 찾을 수 없습니다.")
                print(f"경로 확인: {code_dir}")
                continue
                
            print(f"\n✅ 코드 디렉토리 확인됨: {code_dir}")
            print("에이전트를 초기화하는 중입니다... (잠시만 기다려주세요)")
            
            try:
                agent = LogAnalysisAgent(
                    code_dir=str(code_dir),
                    use_openai=True
                )
            except Exception as e:
                print(f"❌ 에이전트 초기화 실패: {e}")
                continue

            # 로그 소스 선택
            while True:
                print("\n로그를 어떻게 입력하시겠습니까?")
                print("1. 📄 공식 데이터셋에서 로드 (Hadoop_logs.json)")
                print("2. 📝 파일 경로 직접 입력")
                print("3. 🔙 뒤로 가기 (다른 버그 선택)")
                
                choice = input("선택 > ").strip()
                
                if choice == '3':
                    break
                
                log_text = ""
                raw_log_text = None # 설명 생성용
                
                if choice == '1':
                    print(f"\n데이터셋에서 {bug_id} 로그 로드 중...")
                    try:
                        raw_log_text = get_bug_log_text(
                            bug_id=bug_id,
                            json_path=str(LOGS_JSON),
                            summary_csv_path=str(SUMMARY_CSV)
                        )
                        if not raw_log_text:
                            print("❌ 해당 버그 ID에 대한 로그 데이터가 없습니다.")
                            continue
                        log_text = raw_log_text
                        print(f"로그 로드 완료 ({len(log_text)}자)")
                    except Exception as e:
                        print(f"❌ 로그 로드 실패: {e}")
                        continue
                        
                elif choice == '2':
                    path_input = input("\n📝 로그 파일 경로 입력 > ").strip().strip('"').strip("'")
                    if not os.path.exists(path_input):
                        print("❌ 파일을 찾을 수 없습니다.")
                        continue
                    
                    with open(path_input, 'r', encoding='utf-8', errors='ignore') as f:
                        raw_log_text = f.read()
                    log_text = raw_log_text
                    
                else:
                    print("잘못된 선택입니다.")
                    continue
                
                # 분석 수행
                print(f"\n🚀 {bug_id} 분석 시작...")
                results = agent.analyze(log_text, top_k=3, raw_log_text=raw_log_text)
                
                # 결과 출력
                print("\n" + "="*50)
                print(f"✅ {bug_id} 분석 결과")
                print("="*50)
                
                for i, res in enumerate(results, 1):
                    print(f"\n[ {i}등 후보 ]")
                    print(f"📂 파일: {res['file_path']}")
                    print(f"⭐ 유사도: {res.get('score', 0.0):.4f}")
                    print(f"🧐 이유: {res.get('rerank_reason', '설명 없음')}")
                    print(f"📍 의심 라인: {res.get('suspicious_line', '모름')}")
                    print(f"📊 확신도: {res.get('confidence', 'Low')}")
                    print("-" * 30)
                
                # 심층 검증 메뉴
                while True:
                    print("\n🕵️‍♂️ 심층 검증을 원하시면 후보 번호를 입력하세요 (엔터: 건너뛰기, 0: 처음으로)")
                    verify_input = input("선택 > ").strip()
                    
                    if not verify_input:
                        break
                    
                    if verify_input == '0':
                        break
                        
                    try:
                        idx = int(verify_input) - 1
                        if 0 <= idx < len(results):
                            target = results[idx]
                            print(f"\n🔬 '{os.path.basename(target['file_path'])}' 정밀 분석 중...")
                            
                            verification = agent.verify_candidate(
                                file_path=target['file_path'],
                                log_text=log_text, # 원본 로그 사용
                                suspicious_line=target.get('suspicious_line')
                            )
                            
                            print("\n" + "="*50)
                            print(f"📋 검증 리포트: {os.path.basename(target['file_path'])}")
                            print("="*50)
                            print(f"⚖️  판정: {verification.get('verdict', 'Unknown')} (확신도: {verification.get('confidence_score', 0)}%)")
                            print(f"\n📝 분석:\n{verification.get('analysis', '내용 없음')}")
                            print(f"\n🔍 증거:\n{verification.get('evidence', '내용 없음')}")
                            print("="*50)
                        else:
                            print("❌ 올바른 번호를 입력해주세요.")
                    except ValueError:
                        print("❌ 숫자를 입력해주세요.")
                
                # 검증 루프 종료 후 버그 선택으로 돌아감
                break

        except (KeyboardInterrupt, EOFError):
            print("\n\n작업이 취소되었거나 종료되었습니다. 안녕히 가세요! 👋")
            break
        except Exception as e:
            print(f"\n❌ 오류 발생: {e}")
            import time
            time.sleep(1)

if __name__ == "__main__":
    main()
