import os
from typing import Dict, Any
from dataclasses import dataclass
import logging
from pathlib import Path
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

@dataclass
class STTConfig:
    """Configuration for Speech-to-Text service."""
    model_id: str = "openai/whisper-large-v3-turbo"
    device: str = "xpu"
    language: str = "indonesian"
    chunk_size_threshold: int = 4096

@dataclass
class TTSConfig:
    """Configuration for Text-to-Speech service."""
    model_id: str = "facebook/seamless-m4t-v2-large"
    device: str = "xpu"
    language: str = "ind"
    sample_rate: int = 16000
    max_chunk_chars: int = 150

@dataclass
class LiveKitConfig:
    """Configuration for LiveKit service."""
    server_url: str = "ws://localhost:7880"
    api_key: str = ""
    api_secret: str = ""
    room_name: str = "voice-agent-room"
    agent_name: str = "Indonesian-Voice-Agent"
    
    # VAD settings
    use_vad: bool = True
    vad_threshold: float = 0.6
    vad_prefix_padding_ms: int = 200
    vad_suffix_padding_ms: int = 200
    
    # Turn detection settings
    use_turn_detection: bool = True
    turn_detection_model: str = "multilingual"  # or "english"
    min_silence_duration: float = 0.5
    max_silence_duration: float = 2.0

@dataclass
class LoggingConfig:
    """Configuration for logging."""
    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    log_dir: str = "../logs"
    max_file_size: int = 10 * 1024 * 1024  # 10MB
    backup_count: int = 5

class AgentSettings:
    """Settings class for the voice agent application."""
    
    def __init__(self):
        self.stt = STTConfig()
        self.tts = TTSConfig()
        self.livekit = LiveKitConfig()
        self.logging = LoggingConfig()
        
        # Load .env file from agent directory
        self._load_dotenv()
        
        # Load environment variables
        self._load_from_env()
    
    def _load_dotenv(self) -> None:
        """Load environment variables from .env file."""
        try:
            env_path = Path(__file__).parent.parent / ".env"
            if env_path.exists():
                load_dotenv(env_path)
                logger.info(f"Agent .env file loaded from {env_path}")
            else:
                logger.warning(f"Agent .env file not found at {env_path}")
        except Exception as e:
            logger.warning(f"Error loading Agent .env file: {str(e)}")
    
    def _load_from_env(self) -> None:
        """Load configuration from environment variables."""
        try:
            # LiveKit settings
            self.livekit.server_url = os.getenv("LIVEKIT_URL", self.livekit.server_url)
            self.livekit.api_key = os.getenv("LIVEKIT_API_KEY", self.livekit.api_key)
            self.livekit.api_secret = os.getenv("LIVEKIT_API_SECRET", self.livekit.api_secret)
            self.livekit.room_name = os.getenv("LIVEKIT_ROOM_NAME", self.livekit.room_name)
            
            # STT settings
            self.stt.model_id = os.getenv("STT_MODEL_ID", self.stt.model_id)
            self.stt.device = os.getenv("STT_DEVICE", self.stt.device)
            self.stt.language = os.getenv("STT_LANGUAGE", self.stt.language)
            
            # TTS settings
            self.tts.model_id = os.getenv("TTS_MODEL_ID", self.tts.model_id)
            self.tts.device = os.getenv("TTS_DEVICE", self.tts.device)
            self.tts.language = os.getenv("TTS_LANGUAGE", self.tts.language)
            
            # Logging settings
            self.logging.level = os.getenv("LOG_LEVEL", self.logging.level)
            self.logging.log_dir = os.getenv("LOG_DIR", self.logging.log_dir)
            
            # Numeric environment variables
            if os.getenv("TTS_SAMPLE_RATE"):
                self.tts.sample_rate = int(os.getenv("TTS_SAMPLE_RATE"))
            
            if os.getenv("STT_CHUNK_SIZE_THRESHOLD"):
                self.stt.chunk_size_threshold = int(os.getenv("STT_CHUNK_SIZE_THRESHOLD"))
            
            if os.getenv("TTS_MAX_CHUNK_CHARS"):
                self.tts.max_chunk_chars = int(os.getenv("TTS_MAX_CHUNK_CHARS"))
            
            # Float environment variables
            if os.getenv("LIVEKIT_VAD_THRESHOLD"):
                self.livekit.vad_threshold = float(os.getenv("LIVEKIT_VAD_THRESHOLD"))
            
            if os.getenv("MIN_SILENCE_DURATION"):
                self.livekit.min_silence_duration = float(os.getenv("MIN_SILENCE_DURATION"))
            
            if os.getenv("MAX_SILENCE_DURATION"):
                self.livekit.max_silence_duration = float(os.getenv("MAX_SILENCE_DURATION"))
            
            # String environment variables with fallback
            self.livekit.turn_detection_model = os.getenv("LIVEKIT_TURN_DETECTION_MODEL", self.livekit.turn_detection_model)
            
            # Boolean environment variables
            if os.getenv("LIVEKIT_USE_VAD"):
                self.livekit.use_vad = os.getenv("LIVEKIT_USE_VAD").lower() == "true"
            
            if os.getenv("LIVEKIT_USE_TURN_DETECTION"):
                self.livekit.use_turn_detection = os.getenv("LIVEKIT_USE_TURN_DETECTION").lower() == "true"
            
            logger.info("Agent configuration loaded from environment variables")
            
        except Exception as e:
            logger.warning(f"Error loading environment variables: {str(e)}")
    
    def validate(self) -> bool:
        """Validate the configuration settings."""
        errors = []
        
        # Check required LiveKit settings
        if not self.livekit.api_key:
            errors.append("LIVEKIT_API_KEY is required")
        
        if not self.livekit.api_secret:
            errors.append("LIVEKIT_API_SECRET is required")
        
        # Check device availability
        if self.stt.device == "xpu" or self.tts.device == "xpu":
            try:
                import torch
                if not hasattr(torch, 'xpu') or not torch.xpu.is_available():
                    errors.append("XPU device not available, consider using 'cuda' or 'cpu'")
            except ImportError:
                errors.append("PyTorch not available for device validation")
        
        if errors:
            for error in errors:
                logger.error(f"Agent configuration validation error: {error}")
            return False
        
        logger.info("Agent configuration validation passed")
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
                        os.path.join(self.logging.log_dir, "voice_agent.log"),
                        encoding='utf-8'
                    )
                ]
            )
            
            logger.info(f"Agent logging configured with level: {self.logging.level}")
            
        except Exception as e:
            print(f"Error setting up agent logging: {str(e)}")
    
    def get_dict(self) -> Dict[str, Any]:
        """Get configuration as dictionary."""
        return {
            "stt": {
                "model_id": self.stt.model_id,
                "device": self.stt.device,
                "language": self.stt.language,
                "chunk_size_threshold": self.stt.chunk_size_threshold
            },
            "tts": {
                "model_id": self.tts.model_id,
                "device": self.tts.device,
                "language": self.tts.language,
                "sample_rate": self.tts.sample_rate,
                "max_chunk_chars": self.tts.max_chunk_chars
            },
            "livekit": {
                "server_url": self.livekit.server_url,
                "room_name": self.livekit.room_name,
                "agent_name": self.livekit.agent_name,
                "use_vad": self.livekit.use_vad,
                "use_turn_detection": self.livekit.use_turn_detection,
                "turn_detection_model": self.livekit.turn_detection_model
            },
            "logging": {
                "level": self.logging.level,
                "log_dir": self.logging.log_dir
            }
        }

# Global settings instance
agent_settings = AgentSettings()