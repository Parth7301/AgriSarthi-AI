"""
AgriSarthi AI — Custom Exceptions
"""


class AgriSarthiException(Exception):
    def __init__(self, message: str, error_code: str, status_code: int = 400):
        self.message = message
        self.error_code = error_code
        self.status_code = status_code
        super().__init__(self.message)


class ImageQualityError(AgriSarthiException):
    def __init__(self, message: str):
        super().__init__(message, "IMAGE_QUALITY_ERROR", 422)


class LowConfidenceError(AgriSarthiException):
    def __init__(self, message: str):
        super().__init__(message, "LOW_CONFIDENCE", 422)


class CropNotFoundError(AgriSarthiException):
    def __init__(self, crop: str):
        super().__init__(
            f"Crop '{crop}' not found in knowledge base",
            "CROP_NOT_FOUND",
            404,
        )


class KnowledgeBaseError(AgriSarthiException):
    def __init__(self, message: str):
        super().__init__(message, "KB_ERROR", 500)


class LLMError(AgriSarthiException):
    def __init__(self, message: str):
        super().__init__(message, "LLM_ERROR", 502)


class RetrievalError(AgriSarthiException):
    def __init__(self, message: str):
        super().__init__(message, "RETRIEVAL_ERROR", 502)


class ValidationError(AgriSarthiException):
    def __init__(self, message: str):
        super().__init__(message, "VALIDATION_ERROR", 422)
