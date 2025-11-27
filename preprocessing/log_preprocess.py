"""
로그 전처리 모듈
"""
import re
from typing import List, Optional

from log2code_agent.config import Config


class LogPreprocessor:
    """로그 텍스트 전처리 클래스"""
    
    def __init__(self):
        """로그 전처리기 초기화"""
        # UUID 패턴 (8-4-4-4-12 형식)
        self.uuid_pattern = re.compile(
            r'[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}',
            re.IGNORECASE
        )
        
        # 해시 패턴 (32자 이상의 16진수 문자열)
        self.hash_pattern = re.compile(r'\b[0-9a-fA-F]{32,}\b')
        
        # 긴 숫자 패턴 (10자 이상의 연속된 숫자)
        self.long_number_pattern = re.compile(r'\b\d{10,}\b')
        
        # IP 주소 패턴 (간단한 버전)
        self.ip_pattern = re.compile(r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b')
    
    def mask_sensitive_info(self, log_text: str) -> str:
        """
        로그에서 민감한 정보(긴 숫자, UUID, 해시)를 마스킹
        
        Args:
            log_text: 원본 로그 텍스트
            
        Returns:
            마스킹된 로그 텍스트
        """
        text = log_text
        
        if Config.MASK_UUID:
            text = self.uuid_pattern.sub('[UUID]', text)
        
        if Config.MASK_HASH:
            text = self.hash_pattern.sub('[HASH]', text)
        
        if Config.MASK_LONG_NUMBERS:
            text = self.long_number_pattern.sub('[NUM]', text)
        
        return text
    
    def clean(self, log_text: str) -> str:
        """
        로그 텍스트 정리 (불필요한 문자 제거 등)
        
        Args:
            log_text: 원본 로그 텍스트
            
        Returns:
            정리된 로그 텍스트
        """
        # 민감한 정보 마스킹
        text = self.mask_sensitive_info(log_text)
        
        # 타임스탬프 패턴 제거 (YYYY-MM-DD HH:MM:SS 형식)
        timestamp_pattern = re.compile(r'\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}')
        text = timestamp_pattern.sub('', text)
        
        # 로그 레벨 제거 (ERROR, WARN, INFO, DEBUG 등)
        log_level_pattern = re.compile(r'\b(ERROR|WARN|WARNING|INFO|DEBUG|TRACE)\b', re.IGNORECASE)
        text = log_level_pattern.sub('', text)
        
        # 연속된 공백 정리
        text = re.sub(r'\s+', ' ', text)
        
        return text.strip()
    
    def extract_error_message(self, log_text: str) -> Optional[str]:
        """
        로그에서 에러 메시지 추출
        
        Args:
            log_text: 로그 텍스트
            
        Returns:
            추출된 에러 메시지 (없으면 None)
        """
        lines = log_text.split('\n')
        error_lines = []
        
        # ERROR, Exception 키워드가 있는 라인 찾기
        for i, line in enumerate(lines):
            if re.search(r'\b(ERROR|Exception|Error|Traceback)', line, re.IGNORECASE):
                # 해당 라인과 다음 몇 줄 포함
                error_lines.extend(lines[i:i+5])
                break
        
        if error_lines:
            return '\n'.join(error_lines)
        
        return None
    
    def split_into_lines(self, log_text: str) -> List[str]:
        """
        로그를 라인 단위로 분할
        
        Args:
            log_text: 로그 텍스트
            
        Returns:
            로그 라인 리스트
        """
        lines = log_text.split('\n')
        # 빈 줄 제거 및 전처리
        processed_lines = []
        for line in lines:
            line = line.strip()
            if line:
                # 너무 긴 라인은 자르기
                if len(line) > Config.MAX_LOG_LINE_LENGTH:
                    line = line[:Config.MAX_LOG_LINE_LENGTH] + '...'
                processed_lines.append(line)
        return processed_lines
    
    def process_stacktrace(self, log_text: str, max_length: int = None) -> str:
        """
        스택트레이스를 하나의 문자열로 합치거나 길이 제한
        
        Args:
            log_text: 로그 텍스트 (스택트레이스 포함 가능)
            max_length: 최대 길이 (None이면 Config 사용)
            
        Returns:
            처리된 로그 텍스트
        """
        max_length = max_length or Config.MAX_STACKTRACE_LENGTH
        
        # 스택트레이스가 너무 길면 자르기
        if len(log_text) > max_length:
            # 스택트레이스 시작 부분과 끝 부분을 유지
            lines = log_text.split('\n')
            if len(lines) > 20:  # 라인이 많으면 중간 생략
                first_lines = lines[:10]
                last_lines = lines[-10:]
                log_text = '\n'.join(first_lines) + '\n... (중간 생략) ...\n' + '\n'.join(last_lines)
            else:
                log_text = log_text[:max_length] + '...'
        
        return log_text
    
    def preprocess_file(self, log_file_path: str) -> str:
        """
        로그 파일을 읽어서 전처리
        
        Args:
            log_file_path: 로그 파일 경로
            
        Returns:
            전처리된 로그 텍스트
        """
        with open(log_file_path, 'r', encoding='utf-8', errors='ignore') as f:
            log_text = f.read()
        
        # 스택트레이스 처리
        log_text = self.process_stacktrace(log_text)
        
        # 정리
        log_text = self.clean(log_text)
        
        return log_text
    
    def preprocess_log_lines(self, log_lines: List[str]) -> List[str]:
        """
        로그 라인 리스트를 전처리
        
        Args:
            log_lines: 로그 라인 리스트
            
        Returns:
            전처리된 로그 라인 리스트
        """
        processed_lines = []
        for line in log_lines:
            # 각 라인을 정리
            cleaned = self.clean(line)
            if cleaned:
                processed_lines.append(cleaned)
        return processed_lines

