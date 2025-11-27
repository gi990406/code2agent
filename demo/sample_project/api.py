"""
API 핸들러 모듈
"""
from utils import process_data


class UserHandler:
    """사용자 요청 처리 클래스"""
    
    def handle_request(self, request):
        """
        사용자 요청 처리
        
        Args:
            request: 요청 객체
            
        Returns:
            처리 결과
        """
        user_data = request.get('data', {})
        processed = process_data(user_data)
        return {'status': 'success', 'result': processed}
    
    def validate_request(self, request):
        """
        요청 검증
        
        Args:
            request: 요청 객체
            
        Returns:
            검증 결과
        """
        return 'data' in request


def handle_request(request):
    """
    요청 처리 함수
    
    Args:
        request: 요청 딕셔너리
        
    Returns:
        응답 딕셔너리
    """
    handler = UserHandler()
    return handler.handle_request(request)



