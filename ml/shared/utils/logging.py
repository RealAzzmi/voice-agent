import os
import logging
from typing import Optional

def setup_logging(
    level: str = "INFO",
    log_dir: str = "logs",
    log_filename: str = "application.log",
    format_str: Optional[str] = None
) -> None:
    """
    Setup shared logging configuration.
    
    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_dir: Directory for log files
        log_filename: Name of the log file
        format_str: Custom format string for log messages
    """
    try:
        # Create log directory if it doesn't exist
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)
        
        # Default format
        if format_str is None:
            format_str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        
        # Configure logging
        log_level = getattr(logging, level.upper(), logging.INFO)
        
        # Basic configuration
        logging.basicConfig(
            level=log_level,
            format=format_str,
            handlers=[
                logging.StreamHandler(),  # Console output
                logging.FileHandler(
                    os.path.join(log_dir, log_filename),
                    encoding='utf-8'
                )
            ]
        )
        
        logger = logging.getLogger(__name__)
        logger.info(f"Logging configured with level: {level}")
        
    except Exception as e:
        print(f"Error setting up logging: {str(e)}")

def get_logger(name: str) -> logging.Logger:
    """
    Get a logger with the specified name.
    
    Args:
        name: Logger name
        
    Returns:
        Logger instance
    """
    return logging.getLogger(name)