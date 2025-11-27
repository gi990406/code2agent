# log2code_agent

로그 기반 버그 위치 추정기 - 로그 텍스트를 분석하여 버그가 발생했을 가능성이 높은 코드 위치(파일/함수)를 Top-K로 예측하는 도구입니다.

## 프로젝트 목적

소프트웨어 실행 중 발생한 로그를 분석하여, 해당 로그와 관련된 버그가 발생했을 가능성이 높은 코드 위치를 자동으로 추정합니다. 이를 통해 개발자가 버그를 더 빠르게 찾고 수정할 수 있도록 돕습니다.

## 주요 기능

- **벡터 검색**: Faiss를 사용한 유사도 기반 Top-K 검색
- **Hybrid Search**: 스택트레이스 기반 부스팅으로 정확도 향상
- **OpenAI Embedding**: `text-embedding-3-small`을 사용한 고성능 의미 검색 (Optional)
- **LLM Re-ranking**: GPT-4o를 활용한 지능형 결과 재순위화 및 정밀 분석 (Pinpointing)

## 설치

### 방법 1: 개발 모드로 설치 (권장)

```bash
# 프로젝트 루트 디렉토리에서 실행
pip install -e .
```

### 방법 2: 의존성만 설치

```bash
pip install -r requirements.txt
```

### Windows에서 PyTorch DLL 오류 발생 시

만약 `OSError: [WinError 1114] DLL 초기화 루틴을 실행할 수 없습니다` 오류가 발생하면:

1. **PyTorch CPU 전용 버전 재설치** (권장):
   ```bash
   # 기존 PyTorch 제거
   pip uninstall torch torchvision torchaudio
   
   # CPU 전용 버전 설치
   pip install torch --index-url https://download.pytorch.org/whl/cpu
   
   # 나머지 패키지 설치
   pip install -r requirements.txt
   ```

2. **Visual C++ Redistributable 설치**:
   - [Microsoft Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe) 다운로드 및 설치
   - x64 버전 설치 권장

3. **가상환경 재생성**:
   ```bash
   # 가상환경 삭제 후 재생성
   deactivate
   rmdir /s venv  # Windows
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```

## 실행 방법

### 중요: 프로젝트 루트 디렉토리에서 실행

프로젝트 루트 디렉토리(`log_parser`)에서 다음 명령을 실행하세요:

### 1. 기본 사용 (로컬 모델)
```bash
python -m log2code_agent.cli --log-path demo/sample_log.txt --code-dir demo/sample_project --top-k 5
```

### 2. Hadoop 버그 데이터셋 + OpenAI 임베딩 (권장)
**"야무진" 검색 결과를 위한 최종 명령어입니다.**

```bash
python -m log2code_agent.cli \
  --bug-id HADOOP-10866 \
  --hadoop-logs-json ./log2code_agent/demo/Hadoop_logs.json \
  --hadoop-summary-csv ./log2code_agent/demo/Hadoop_bug_summary.csv \
  --code-dir ./log2code_agent/demo/prefix/Hadoop/HADOOP-10866 \
  --top-k 5 \
  --use-openai
```
- `--use-openai`: OpenAI 임베딩 및 LLM Re-ranking 활성화 (API Key 필요)
- `--bug-id`: Hadoop 버그 ID 지정

### 3. 기타 옵션
- `--no-llm`: LLM 설명/Re-ranking 건너뛰기 (속도 향상)
- `--output <file>`: 결과를 파일로 저장
- `--unit file`: 함수 단위 대신 파일 단위로 임베딩

## 프로젝트 구조

```
log2code_agent/
├── __init__.py
├── config.py              # 설정 관리 (OpenAI 키, 모델 설정 등)
├── cli.py                 # CLI 엔트리포인트
├── embedding/             # 임베딩 모듈
│   ├── log_embedding.py
│   └── code_embedding.py
├── search/                # 검색 모듈
│   ├── faiss_index.py
│   └── stacktrace_search.py # 스택트레이스 부스팅
├── explanation/           # 설명 생성 모듈
│   └── llm_explainer.py   # LLM 설명 및 Re-ranking
├── preprocessing/         # 전처리 모듈
│   ├── log_preprocess.py
│   └── code_split.py
├── datasets/              # 데이터셋 모듈
│   └── hadoop_bug_dataset.py
└── demo/                  # 데모 파일
    ├── sample_log.txt
    └── sample_project/
```

## 환경 변수

- `OPENAI_API_KEY`: OpenAI API 키 (필수: `--use-openai` 사용 시)

python interactive_agent.py 실행