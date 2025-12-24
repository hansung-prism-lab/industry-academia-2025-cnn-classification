class CNNException(Exception):
    """CNN 분류기 기본 예외 클래스"""
    pass


class AudioLoadError(CNNException):
    """오디오 파일 로드 실패"""

    def __init__(self, message: str = "오디오 파일을 로드할 수 없습니다", path: str = None):
        self.path = path
        if path:
            message = f"{message}: {path}"
        super().__init__(message)


class AudioFormatError(CNNException):
    """지원하지 않는 오디오 포맷"""

    def __init__(self, ext: str, allowed_formats: list = None):
        self.ext = ext
        self.allowed_formats = allowed_formats or ["wav", "mp3", "m4a", "flac", "ogg"]
        message = f"지원하지 않는 오디오 포맷: {ext}. 허용 포맷: {', '.join(self.allowed_formats)}"
        super().__init__(message)


class AudioProcessingError(CNNException):
    """오디오 처리 중 오류"""

    def __init__(self, message: str = "오디오 처리 중 오류가 발생했습니다", cause: Exception = None):
        self.cause = cause
        if cause:
            message = f"{message}: {str(cause)}"
        super().__init__(message)


class ModelNotLoadedError(CNNException):
    """모델이 로드되지 않음"""

    def __init__(self, message: str = "모델이 로드되지 않았습니다. load_model()을 먼저 호출하세요"):
        super().__init__(message)


class ModelLoadError(CNNException):
    """모델 로드 실패"""

    def __init__(self, message: str = "모델을 로드할 수 없습니다", path: str = None, cause: Exception = None):
        self.path = path
        self.cause = cause
        if path:
            message = f"{message}: {path}"
        if cause:
            message = f"{message} ({str(cause)})"
        super().__init__(message)


class InferenceError(CNNException):
    """추론 실행 중 오류"""

    def __init__(self, message: str = "추론 중 오류가 발생했습니다", cause: Exception = None):
        self.cause = cause
        if cause:
            message = f"{message}: {str(cause)}"
        super().__init__(message)


class InvalidAudioDataError(CNNException):
    """유효하지 않은 오디오 데이터"""

    def __init__(self, message: str = "유효하지 않은 오디오 데이터입니다"):
        super().__init__(message)


class FFmpegNotFoundError(CNNException):
    """FFmpeg를 찾을 수 없음"""

    def __init__(self, message: str = "FFmpeg가 설치되어 있지 않습니다. FFmpeg를 설치해주세요"):
        super().__init__(message)
