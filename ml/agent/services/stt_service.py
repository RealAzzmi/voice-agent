import torch
import librosa
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
import asyncio
import tempfile
import os
import logging
from typing import Optional, Union, Tuple
import time

logger = logging.getLogger(__name__)

class STTService:
    """Speech-to-Text service using Indonesian Whisper model."""
    
    def __init__(self, model_id: str = "openai/whisper-large-v3-turbo", device: str = "xpu"):
        self.model_id = model_id
        self.device = device
        self.pipe = None
        self._is_loaded = False
        
    def load_model(self) -> None:
        """Load the Whisper model and pipeline."""
        try:
            logger.info(f"Loading Whisper model: {self.model_id}")
            
            model = AutoModelForSpeechSeq2Seq.from_pretrained(
                self.model_id,
                torch_dtype=torch.float16,
                low_cpu_mem_usage=True,
                use_safetensors=True
            )
            model.to(self.device)
            
            processor = AutoProcessor.from_pretrained(self.model_id)
            
            self.pipe = pipeline(
                "automatic-speech-recognition",
                model=model,
                tokenizer=processor.tokenizer,
                feature_extractor=processor.feature_extractor,
                device=self.device,
                torch_dtype=torch.float16,
            )
            
            self._is_loaded = True
            logger.info("STT model loaded successfully!")
            
        except Exception as e:
            logger.error(f"Error loading STT model: {str(e)}")
            raise
    
    @property
    def is_loaded(self) -> bool:
        """Check if the model is loaded."""
        return self._is_loaded
    
    def transcribe(self, audio_input: Union[str, bytes], language: str = "indonesian") -> Tuple[str, float]:
        """
        Transcribe audio to text.
        
        Args:
            audio_input: Either file path (str) or audio bytes
            language: Language for transcription (default: indonesian)
            
        Returns:
            Tuple of (transcription_text, processing_time)
        """
        if not self.is_loaded:
            raise RuntimeError("STT model not loaded. Call load_model() first.")
        
        start_time = time.time()
        
        try:
            # Handle bytes input by creating temporary file
            if isinstance(audio_input, bytes):
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
                    temp_file.write(audio_input)
                    temp_path = temp_file.name
                
                try:
                    result = self.pipe(temp_path, generate_kwargs={"language": language})
                    transcription = result["text"]
                finally:
                    # Clean up temporary file
                    if os.path.exists(temp_path):
                        os.unlink(temp_path)
            else:
                # Handle file path input
                result = self.pipe(audio_input, generate_kwargs={"language": language})
                transcription = result["text"]
            
            processing_time = time.time() - start_time
            logger.info(f"Transcription completed in {processing_time:.2f}s: {transcription[:100]}...")
            
            return transcription.strip(), processing_time
            
        except Exception as e:
            logger.error(f"Error during transcription: {str(e)}")
            raise
    
    async def transcribe_async(self, audio_input: Union[str, bytes], language: str = "indonesian") -> Tuple[str, float]:
        """
        Async version of transcribe method.
        
        Args:
            audio_input: Either file path (str) or audio bytes
            language: Language for transcription (default: indonesian)
            
        Returns:
            Tuple of (transcription_text, processing_time)
        """
        # Run transcription in thread pool to avoid blocking event loop
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.transcribe, audio_input, language)
    
    def transcribe_stream(self, audio_chunk: bytes, language: str = "indonesian") -> Optional[str]:
        """
        Transcribe streaming audio chunk (for real-time processing).
        
        Args:
            audio_chunk: Audio data chunk as bytes
            language: Language for transcription
            
        Returns:
            Transcription text or None if chunk too small
        """
        if not self.is_loaded:
            raise RuntimeError("STT model not loaded. Call load_model() first.")
        
        try:
            # Only process chunks with sufficient audio data
            if len(audio_chunk) < 1024:  # Minimum chunk size
                return None
                
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
                temp_file.write(audio_chunk)
                temp_path = temp_file.name
            
            try:
                result = self.pipe(temp_path, generate_kwargs={"language": language})
                transcription = result["text"].strip()
                
                # Only return non-empty transcriptions
                return transcription if transcription else None
                
            finally:
                if os.path.exists(temp_path):
                    os.unlink(temp_path)
                    
        except Exception as e:
            logger.warning(f"Error transcribing stream chunk: {str(e)}")
            return None
    
    def get_model_info(self) -> dict:
        """Get information about the loaded model."""
        return {
            "model_id": self.model_id,
            "device": self.device,
            "is_loaded": self.is_loaded,
            "supports_streaming": True,
            "supported_languages": ["indonesian", "english"],
            "model_type": "whisper"
        }