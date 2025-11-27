"""
유틸리티 함수 모듈
"""


def process_data(data):
    """
    데이터를 처리하는 함수
    
    Args:
        data: 처리할 데이터 딕셔너리
        
    Returns:
        처리된 결과
    """
    if 'value' not in data or 'count' not in data:
        return None
    
    result = data['value'] / data['count']
    return result


def validate_input(data):
    """
    입력 데이터 검증
    
    Args:
        data: 검증할 데이터
        
    Returns:
        검증 결과 (bool)
    """
    if not isinstance(data, dict):
        return False
    return True



