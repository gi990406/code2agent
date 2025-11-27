"""
코드 분할 모듈: 파일/함수 단위로 코드를 쪼갭니다
"""
import re
import ast
from pathlib import Path
from typing import List, Dict, Optional

from log2code_agent.config import Config


class CodeSplitter:
    """코드를 함수/메서드 단위로 분할하는 클래스"""
    
    def __init__(self):
        """코드 분할기 초기화"""
        # (이제 함수 추출은 AST 기반으로 하지만, 패턴은 필요하면 다른 용도로 쓸 수 있으니 남겨둠)
        # Python 함수 정의 패턴 (def function_name(...):)
        self.function_pattern = re.compile(
            r'^(\s*)def\s+(\w+)\s*\([^)]*\)\s*:',
            re.MULTILINE
        )
        
        # Python 클래스 정의 패턴
        self.class_pattern = re.compile(
            r'^class\s+(\w+).*?:',
            re.MULTILINE
        )
        
        # 제외할 디렉토리 패턴
        self.exclude_dirs = {'venv', '__pycache__', '.git', '.pytest_cache', 'node_modules', '.venv'}
    
    def find_code_files(self, root_dir: str, extensions: List[str] = None) -> List[Path]:
        """
        디렉토리에서 특정 확장자를 가진 파일을 재귀적으로 탐색
        
        Args:
            root_dir: 루트 디렉토리 경로
            extensions: 파일 확장자 리스트 (예: ['.py', '.java'])
                       None이면 ['.py'] 기본값 사용
        
        Returns:
            찾은 파일 경로 리스트
        """
        if extensions is None:
            extensions = ['.py']
        
        root_path = Path(root_dir)
        if not root_path.exists():
            raise FileNotFoundError(f"디렉토리를 찾을 수 없습니다: {root_dir}")
        
        code_files = []
        for ext in extensions:
            for file_path in root_path.rglob(f'*{ext}'):
                # 제외할 디렉토리 체크
                if any(excluded in file_path.parts for excluded in self.exclude_dirs):
                    continue
                code_files.append(file_path)
        
        return sorted(code_files)
    
    def extract_functions_from_code(self, code: str, file_path: str = "") -> List[Dict]:
        """
        코드 문자열에서 함수와 메서드를 추출 (AST 기반)
        
        Args:
            code: Python 코드 문자열
            file_path: 파일 경로 (메타데이터용)
            
        Returns:
            함수 정보 리스트: [
                {
                    'file_path': str,
                    'symbol': str,  # 함수명 또는 클래스.함수명
                    'code': str,
                    'start_line': int,
                    'end_line': int,
                    'type': str  # 'function' or 'method'
                },
                ...
            ]
        """
        functions: List[Dict] = []

        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            print(f"Warning: AST 파싱 실패 ({file_path}): {e}")
            return []

        lines = code.split('\n')

        # 부모 노드 맵 만들기 (메서드 판별용)
        parent_map = {}
        for parent in ast.walk(tree):
            for child in ast.iter_child_nodes(parent):
                parent_map[child] = parent

        def get_class_name(node: ast.AST) -> Optional[str]:
            """주어진 노드가 속한 클래스 이름을 찾는다 (없으면 None)"""
            parent = parent_map.get(node)
            while parent is not None:
                if isinstance(parent, ast.ClassDef):
                    return parent.name
                parent = parent_map.get(parent)
            return None

        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                start_line = node.lineno
                end_line = getattr(node, "end_lineno", node.lineno)

                # 라인 범위로 코드 잘라오기
                snippet_lines = lines[start_line - 1:end_line]
                func_code = "\n".join(snippet_lines)

                # 메서드/함수 타입 판별
                class_name = get_class_name(node)
                if class_name is not None:
                    func_type = "method"
                    symbol = f"{class_name}.{node.name}"
                else:
                    func_type = "function"
                    symbol = node.name

                # 코드가 비어있으면 스킵
                if not func_code.strip():
                    continue

                functions.append({
                    'file_path': file_path,
                    'symbol': symbol,
                    'code': func_code,
                    'start_line': start_line,
                    'end_line': end_line,
                    'type': func_type
                })

        return functions
    
    def extract_functions_from_file(self, file_path: str) -> List[Dict]:
        """
        파일에서 함수와 메서드를 추출 (AST 기반)
        
        Args:
            file_path: Python 파일 경로
            
        Returns:
            함수 정보 리스트
        """
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                code = f.read()
            
            functions = self.extract_functions_from_code(code, str(file_path))
            
            # 간단 디버깅용 로그
            if len(functions) == 0:
                print(f"Info: {file_path}에서 함수/메서드를 찾지 못했습니다.")
            
            return functions
            
        except Exception as e:
            print(f"Warning: {file_path} 파싱 중 오류 발생: {e}")
            import traceback
            traceback.print_exc()
            return []
    
    def extract_file_as_unit(self, file_path: str) -> Optional[Dict]:
        """
        파일 전체를 하나의 단위로 추출
        
        Args:
            file_path: 파일 경로
            
        Returns:
            파일 정보 딕셔너리
        """
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                code = f.read()
            
            lines = code.split('\n')
            file_name = Path(file_path).name
            
            return {
                'file_path': str(file_path),
                'symbol': file_name,
                'code': code,
                'start_line': 1,
                'end_line': len(lines),
                'type': 'file'
            }
            
        except Exception as e:
            print(f"Warning: {file_path} 읽기 중 오류 발생: {e}")
            return None
    
    def split_directory(
        self, 
        code_dir: str, 
        unit: str = "function",
        extensions: List[str] = None
    ) -> List[Dict]:
        """
        디렉토리 내의 모든 코드 파일을 파싱
        
        Args:
            code_dir: 코드 디렉토리 경로
            unit: 분할 단위 ("file" 또는 "function")
                 - Java 파일은 항상 파일 단위로 처리됨
            extensions: 파일 확장자 리스트 (None이면 ['.py'])
            
        Returns:
            코드 단위 정보 리스트
        """
        code_files = self.find_code_files(code_dir, extensions)
        all_units: List[Dict] = []
        
        print(f"총 {len(code_files)}개의 코드 파일을 찾았습니다.")
        
        for file_path in code_files:
            file_ext = Path(file_path).suffix.lower()
            
            # Java 파일은 항상 파일 단위로 처리
            if file_ext == '.java':
                file_unit = self.extract_file_as_unit(str(file_path))
                if file_unit:
                    all_units.append(file_unit)
            # Python 파일은 unit 파라미터에 따라 처리
            elif file_ext == '.py':
                if unit == "function":
                    functions = self.extract_functions_from_file(str(file_path))
                    all_units.extend(functions)
                elif unit == "file":
                    file_unit = self.extract_file_as_unit(str(file_path))
                    if file_unit:
                        all_units.append(file_unit)
                else:
                    raise ValueError(f"지원하지 않는 단위: {unit} (지원: 'file', 'function')")
            else:
                # 기타 파일은 파일 단위로 처리
                file_unit = self.extract_file_as_unit(str(file_path))
                if file_unit:
                    all_units.append(file_unit)
        
        print(f"총 {len(all_units)}개의 코드 단위를 추출했습니다.")
        return all_units
    
    def filter_functions(
        self, 
        functions: List[Dict], 
        min_length: int = None, 
        max_length: int = None
    ) -> List[Dict]:
        """
        함수 리스트 필터링 (길이 기준)
        
        Args:
            functions: 함수 정보 리스트
            min_length: 최소 함수 길이 (줄 수, None이면 Config 사용)
            max_length: 최대 함수 길이 (줄 수, None이면 Config 사용)
            
        Returns:
            필터링된 함수 리스트
        """
        min_length = min_length or Config.MIN_FUNCTION_LENGTH
        max_length = max_length or Config.MAX_FUNCTION_LENGTH
        
        filtered = []
        for func in functions:
            line_count = func['end_line'] - func['start_line'] + 1
            if min_length <= line_count <= max_length:
                filtered.append(func)
        
        return filtered
