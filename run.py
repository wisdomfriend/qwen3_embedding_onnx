"""

"""
import uvicorn
from app.core.config import ServerConfig

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=ServerConfig.HOST,
        port=ServerConfig.PORT,
        workers=ServerConfig.WORKERS,
        reload=ServerConfig.RELOAD,
        timeout_keep_alive=ServerConfig.TIMEOUT_KEEP_ALIVE,
        loop="asyncio"
    )

