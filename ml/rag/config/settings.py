import os
from typing import Dict, Any
from dataclasses import dataclass
import logging
from pathlib import Path
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

@dataclass
class RAGConfig:
    """Configuration for RAG service."""
    model_name: str = "gemma3:4b"
    text_embedding_model: str = "LazarusNLP/all-indo-e5-small-v4"
    multimodal_embedding_model: str = "jinaai/jina-embeddings-v4"
    embedding_device: str = "xpu"
    vector_store_dir: str = ""  # Will be set to absolute path
    multimodal_vector_store_dir: str = ""  # Will be set to absolute path
    knowledge_dir: str = ""  # Will be set to absolute path
    retrieval_k: int = 4
    temperature: float = 0.1
    enable_multimodal: bool = False  # Default is off

@dataclass
class LoggingConfig:
    """Configuration for logging."""
    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    log_dir: str = "../logs"
    max_file_size: int = 10 * 1024 * 1024  # 10MB
    backup_count: int = 5

class RAGSettings:
    """Settings class for RAG service."""
    
    def __init__(self):
        # Get the rag module directory (where this config file is located)
        self.rag_dir = Path(__file__).parent.parent
        
        # Initialize configs with default absolute paths
        self.rag = RAGConfig()
        self.logging = LoggingConfig()
        
        # Set default absolute paths
        self._set_default_absolute_paths()
        
        # Load .env file from rag directory
        self._load_dotenv()
        
        # Load environment variables and convert to absolute paths
        self._load_from_env()
    
    def _set_default_absolute_paths(self) -> None:
        """Set default absolute paths based on rag module location."""
        self.rag.vector_store_dir = str(self.rag_dir / "vector_store")
        self.rag.multimodal_vector_store_dir = str(self.rag_dir / "multimodal_vector_store")
        self.rag.knowledge_dir = str(self.rag_dir / "knowledge")
        self.logging.log_dir = str(self.rag_dir.parent / "logs")
    
    def _load_dotenv(self) -> None:
        """Load environment variables from .env file."""
        try:
            env_path = Path(__file__).parent.parent / ".env"
            if env_path.exists():
                load_dotenv(env_path)
                logger.info(f"RAG .env file loaded from {env_path}")
            else:
                logger.warning(f"RAG .env file not found at {env_path}")
        except Exception as e:
            logger.warning(f"Error loading RAG .env file: {str(e)}")
    
    def _load_from_env(self) -> None:
        """Load configuration from environment variables and convert to absolute paths."""
        try:
            # RAG settings
            self.rag.model_name = os.getenv("RAG_MODEL_NAME", self.rag.model_name)
            
            # Path settings - convert to absolute paths
            if os.getenv("RAG_VECTOR_STORE_DIR"):
                path = os.getenv("RAG_VECTOR_STORE_DIR")
                self.rag.vector_store_dir = self._to_absolute_path(path)
            
            if os.getenv("RAG_MULTIMODAL_VECTOR_STORE_DIR"):
                path = os.getenv("RAG_MULTIMODAL_VECTOR_STORE_DIR")
                self.rag.multimodal_vector_store_dir = self._to_absolute_path(path)
            
            if os.getenv("RAG_KNOWLEDGE_DIR"):
                path = os.getenv("RAG_KNOWLEDGE_DIR")
                self.rag.knowledge_dir = self._to_absolute_path(path)
            
            # Logging settings
            self.logging.level = os.getenv("LOG_LEVEL", self.logging.level)
            if os.getenv("LOG_DIR"):
                path = os.getenv("LOG_DIR")
                self.logging.log_dir = self._to_absolute_path(path)
            
            # Numeric environment variables
            if os.getenv("RAG_RETRIEVAL_K"):
                self.rag.retrieval_k = int(os.getenv("RAG_RETRIEVAL_K"))
            
            if os.getenv("RAG_TEMPERATURE"):
                self.rag.temperature = float(os.getenv("RAG_TEMPERATURE"))
            
            # Boolean environment variables
            if os.getenv("RAG_ENABLE_MULTIMODAL"):
                self.rag.enable_multimodal = os.getenv("RAG_ENABLE_MULTIMODAL").lower() == "true"
            
            logger.info("RAG configuration loaded from environment variables")
            
        except Exception as e:
            logger.warning(f"Error loading environment variables: {str(e)}")
    
    def _to_absolute_path(self, path: str) -> str:
        """Convert relative path to absolute path based on rag module location."""
        if os.path.isabs(path):
            return path
        
        # If path starts with 'rag/', it's relative to ml/ directory
        if path.startswith('rag/'):
            return str(self.rag_dir.parent / path)
        
        # Otherwise it's relative to rag/ directory
        return str(self.rag_dir / path)
    
    def validate(self) -> bool:
        """Validate the configuration settings."""
        errors = []
        
        # Check if knowledge directory exists
        if not os.path.exists(self.rag.knowledge_dir):
            errors.append(f"Knowledge directory '{self.rag.knowledge_dir}' does not exist")
        
        if errors:
            for error in errors:
                logger.error(f"RAG configuration validation error: {error}")
            return False
        
        logger.info("RAG configuration validation passed")
        return True
    
    def setup_logging(self) -> None:
        """Setup logging configuration."""
        try:
            # Create log directory if it doesn't exist
            if not os.path.exists(self.logging.log_dir):
                os.makedirs(self.logging.log_dir)
            
            # Configure logging
            log_level = getattr(logging, self.logging.level.upper(), logging.INFO)
            
            # Basic configuration
            logging.basicConfig(
                level=log_level,
                format=self.logging.format,
                handlers=[
                    logging.StreamHandler(),  # Console output
                    logging.FileHandler(
                        os.path.join(self.logging.log_dir, "rag_service.log"),
                        encoding='utf-8'
                    )
                ]
            )
            
            logger.info(f"RAG logging configured with level: {self.logging.level}")
            
        except Exception as e:
            print(f"Error setting up RAG logging: {str(e)}")
    
    def get_dict(self) -> Dict[str, Any]:
        """Get configuration as dictionary."""
        return {
            "rag": {
                "model_name": self.rag.model_name,
                "text_embedding_model": self.rag.text_embedding_model,
                "multimodal_embedding_model": self.rag.multimodal_embedding_model,
                "embedding_device": self.rag.embedding_device,
                "vector_store_dir": self.rag.vector_store_dir,
                "multimodal_vector_store_dir": self.rag.multimodal_vector_store_dir,
                "knowledge_dir": self.rag.knowledge_dir,
                "retrieval_k": self.rag.retrieval_k,
                "temperature": self.rag.temperature
            },
            "logging": {
                "level": self.logging.level,
                "log_dir": self.logging.log_dir
            }
        }

# Global settings instance
rag_settings = RAGSettings()