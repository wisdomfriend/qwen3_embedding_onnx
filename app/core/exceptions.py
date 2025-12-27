"""

"""
import logging
from fastapi import Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)


async def not_found_handler(request: Request, exc):
    """404"""
    return JSONResponse(
        status_code=status.HTTP_404_NOT_FOUND,
        content={
            "error": {
                "message": "Not Found",
                "type": "not_found_error",
                "path": str(request.url.path)
            }
        }
    )


async def global_exception_handler(request: Request, exc: Exception):
    """"""
    logger.exception(f"Unhandled exception: {str(exc)}")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": {
                "message": "Internal server error",
                "type": "internal_server_error",
                "details": str(exc) if logger.level == logging.DEBUG else None
            }
        }
    )


async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """"""
    logger.error("=" * 80)
    logger.error(" !")
    logger.error(f" URL: {request.url}")
    logger.error(f" : {request.method}")
    logger.error(f" IP: {request.client.host if request.client else 'unknown'}")
    
    # 
    logger.error(" :")
    for i, error in enumerate(exc.errors(), 1):
        logger.error(f"   {i}:")
        logger.error(f"    : {error.get('loc', 'unknown')}")
        logger.error(f"    : {error.get('type', 'unknown')}")
        logger.error(f"    : {error.get('msg', 'unknown')}")
        logger.error(f"    : {error.get('input', 'unknown')}")
    
    logger.error("=" * 80)
    
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "error": {
                "message": "Request validation failed",
                "type": "invalid_request_error",
                "details": exc.errors()
            }
        }
    )

