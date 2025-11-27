"""
메인 실행 파일
"""
from api import handle_request


def main():
    """메인 함수"""
    request = {
        'data': {
            'value': 100,
            'count': 0  # 버그: 0으로 나누기
        }
    }
    
    response = handle_request(request)
    print(response)


if __name__ == "__main__":
    main()



