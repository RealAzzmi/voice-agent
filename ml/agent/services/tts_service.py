from transformers import AutoProcessor, SeamlessM4Tv2Model
import torch
import torchaudio
import scipy.io.wavfile as wavfile
import numpy as np
import re
import asyncio
import tempfile
import os
import logging
from typing import Union, List, Optional
import time

logger = logging.getLogger(__name__)

class TTSService:
    """Text-to-Speech service using Indonesian SeamlessM4T model."""
    
    def __init__(self, model_id: str = "facebook/seamless-m4t-v2-large", device: str = "xpu"):
        self.model_id = model_id
        self.device = device
        self.processor = None
        self.model = None
        self._is_loaded = False
        self.sample_rate = 16000
        
    def load_model(self) -> None:
        """Load the SeamlessM4T model and processor."""
        try:
            logger.info(f"Loading TTS model: {self.model_id}")
            
            self.processor = AutoProcessor.from_pretrained(self.model_id)
            self.model = SeamlessM4Tv2Model.from_pretrained(self.model_id)
            self.model = self.model.to(self.device)
            
            self._is_loaded = True
            logger.info("TTS model loaded successfully!")
            
        except Exception as e:
            logger.error(f"Error loading TTS model: {str(e)}")
            raise
    
    @property
    def is_loaded(self) -> bool:
        """Check if the model is loaded."""
        return self._is_loaded
    
    def chunk_text(self, text: str, max_chars: int = 300) -> List[str]:
        """
        Split text into chunks at sentence boundaries to avoid token limit issues.
        
        Args:
            text: Input text to chunk
            max_chars: Maximum characters per chunk
            
        Returns:
            List of text chunks
        """
        # Split by sentences (periods, exclamation marks, question marks)
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        
        chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            # If adding this sentence would exceed max_chars, start a new chunk
            if len(current_chunk) + len(sentence) + 1 > max_chars and current_chunk:
                chunks.append(current_chunk.strip())
                current_chunk = sentence
            else:
                if current_chunk:
                    current_chunk += " " + sentence
                else:
                    current_chunk = sentence
        
        # Add the last chunk if it's not empty
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        return chunks
    
    def synthesize(self, text: str, output_path: Optional[str] = None, language: str = "ind") -> str:
        """
        Convert text to speech.
        
        Args:
            text: Text to synthesize
            output_path: Optional output file path. If None, creates temporary file
            language: Target language code (default: "ind" for Indonesian)
            
        Returns:
            Path to generated audio file
        """
        if not self.is_loaded:
            raise RuntimeError("TTS model not loaded. Call load_model() first.")
        
        start_time = time.time()
        
        try:
            # Create output path if not provided
            if output_path is None:
                temp_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
                output_path = temp_file.name
                temp_file.close()
            
            logger.info(f"Synthesizing text: {text[:100]}...")
            
            # Chunk the text to handle long inputs
            text_chunks = self.chunk_text(text)
            logger.info(f"Text split into {len(text_chunks)} chunks")
            
            all_audio_arrays = []
            
            for i, chunk in enumerate(text_chunks):
                logger.debug(f"Processing chunk {i+1}/{len(text_chunks)}: '{chunk[:50]}...'")
                
                # Process each chunk
                text_inputs = self.processor(text=chunk, src_lang=language, return_tensors="pt")
                text_inputs = {k: v.to(self.device) for k, v in text_inputs.items()}
                
                # Generate speech audio for this chunk
                with torch.no_grad():
                    audio_array = self.model.generate(**text_inputs, tgt_lang=language)[0].cpu().numpy().squeeze()
                
                all_audio_arrays.append(audio_array)
            
            # Concatenate all audio chunks
            logger.info("Concatenating audio chunks...")
            final_audio = np.concatenate(all_audio_arrays)
            
            # Save the audio file
            logger.info(f"Saving audio to {output_path}")
            wavfile.write(output_path, self.sample_rate, (final_audio * 32767).astype(np.int16))
            
            processing_time = time.time() - start_time
            logger.info(f"TTS synthesis completed in {processing_time:.2f}s")
            
            return output_path
            
        except Exception as e:
            logger.error(f"Error during TTS synthesis: {str(e)}")
            raise
    
    async def synthesize_async(self, text: str, output_path: Optional[str] = None, language: str = "ind") -> str:
        """
        Async version of synthesize method.
        
        Args:
            text: Text to synthesize
            output_path: Optional output file path
            language: Target language code
            
        Returns:
            Path to generated audio file
        """
        # Run synthesis in thread pool to avoid blocking event loop
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.synthesize, text, output_path, language)
    
    def synthesize_to_bytes(self, text: str, language: str = "ind") -> bytes:
        """
        Synthesize text to audio bytes (for streaming or direct use).
        
        Args:
            text: Text to synthesize
            language: Target language code
            
        Returns:
            Audio data as bytes
        """
        if not self.is_loaded:
            raise RuntimeError("TTS model not loaded. Call load_model() first.")
        
        try:
            # Create temporary file for synthesis
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
                temp_path = temp_file.name
            
            try:
                # Synthesize to temporary file
                self.synthesize(text, temp_path, language)
                
                # Read file content as bytes
                with open(temp_path, "rb") as f:
                    audio_bytes = f.read()
                
                return audio_bytes
                
            finally:
                # Clean up temporary file
                if os.path.exists(temp_path):
                    os.unlink(temp_path)
                    
        except Exception as e:
            logger.error(f"Error synthesizing to bytes: {str(e)}")
            raise
    
    def synthesize_to_raw_pcm(self, text: str, language: str = "ind") -> bytes:
        """
        Synthesize text directly to raw PCM bytes (16-bit signed integers).
        
        Args:
            text: Text to synthesize
            language: Target language code
            
        Returns:
            Raw PCM audio data as bytes (16-bit signed integers)
        """
        if not self.is_loaded:
            raise RuntimeError("TTS model not loaded. Call load_model() first.")
        
        try:
            logger.info(f"Starting raw PCM synthesis for text: {text[:100]}...")
            start_time = time.time()
            
            # Try raw PCM synthesis first
            try:
                # Chunk the text to handle long inputs
                text_chunks = self.chunk_text(text)
                logger.info(f"Text split into {len(text_chunks)} chunks")
                
                all_audio_arrays = []
                
                for i, chunk in enumerate(text_chunks):
                    logger.debug(f"Processing chunk {i+1}/{len(text_chunks)}: '{chunk[:50]}...'")
                    
                    try:
                        # Process each chunk with proper error handling
                        text_inputs = self.processor(text=chunk, src_lang=language, return_tensors="pt")
                        text_inputs = {k: v.to(self.device) for k, v in text_inputs.items()}
                        
                        # Generate speech audio for this chunk
                        with torch.no_grad():
                            audio_array = self.model.generate(**text_inputs, tgt_lang=language)[0].cpu().numpy().squeeze()
                            
                        # Validate audio array
                        if len(audio_array) == 0:
                            logger.warning(f"Empty audio array for chunk {i+1}")
                            continue
                            
                        # Ensure audio_array is properly shaped
                        if audio_array.ndim > 1:
                            audio_array = audio_array.flatten()
                            
                        all_audio_arrays.append(audio_array)
                        logger.debug(f"Chunk {i+1} generated {len(audio_array)} samples")
                        
                    except Exception as chunk_error:
                        logger.error(f"Error processing chunk {i+1}: {str(chunk_error)}")
                        # Continue with other chunks instead of failing completely
                        continue
                
                if not all_audio_arrays:
                    raise ValueError("No audio data generated from any chunks")
                
                # Concatenate all audio chunks
                logger.info(f"Concatenating {len(all_audio_arrays)} audio chunks...")
                final_audio = np.concatenate(all_audio_arrays)
                logger.info(f"Final audio shape: {final_audio.shape}, samples: {len(final_audio)}")
                
                # Validate final audio
                if len(final_audio) == 0:
                    raise ValueError("Final concatenated audio is empty")
                
                # Convert to 16-bit signed integers (PCM format) with bounds checking
                logger.debug(f"Audio range: min={final_audio.min():.6f}, max={final_audio.max():.6f}")
                
                # Clip audio to prevent overflow
                final_audio = np.clip(final_audio, -1.0, 1.0)
                pcm_audio = (final_audio * 32767).astype(np.int16)
                
                processing_time = time.time() - start_time
                logger.info(f"TTS synthesis to raw PCM completed in {processing_time:.2f}s")
                logger.info(f"Generated {len(pcm_audio)} PCM samples ({len(pcm_audio) * 2} bytes)")
                
                # Return raw PCM bytes
                pcm_bytes = pcm_audio.tobytes()
                logger.info(f"Raw PCM conversion successful: {len(pcm_bytes)} bytes")
                return pcm_bytes
                
            except Exception as pcm_error:
                logger.warning(f"Raw PCM synthesis failed: {str(pcm_error)}, falling back to WAV method")
                
                # Fallback to WAV method
                logger.info("Using WAV fallback method...")
                wav_bytes = self.synthesize_to_bytes(text, language)
                
                if not wav_bytes or len(wav_bytes) < 44:
                    raise ValueError("WAV fallback also failed or returned invalid data")
                
                # Extract PCM from WAV (skip 44-byte header)
                pcm_from_wav = wav_bytes[44:]
                logger.info(f"WAV fallback successful: extracted {len(pcm_from_wav)} PCM bytes")
                return pcm_from_wav
                
        except Exception as e:
            logger.error(f"Error during TTS synthesis to raw PCM: {str(e)}")
            import traceback
            logger.error(f"Full traceback: {traceback.format_exc()}")
            raise
    
    async def synthesize_to_bytes_async(self, text: str, language: str = "ind") -> bytes:
        """Async version of synthesize_to_bytes method."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.synthesize_to_bytes, text, language)
    
    def synthesize_streaming(self, text_chunks: List[str], language: str = "ind") -> List[bytes]:
        """
        Synthesize multiple text chunks for streaming output.
        
        Args:
            text_chunks: List of text chunks to synthesize
            language: Target language code
            
        Returns:
            List of audio data as bytes for each chunk
        """
        if not self.is_loaded:
            raise RuntimeError("TTS model not loaded. Call load_model() first.")
        
        audio_chunks = []
        
        try:
            for i, chunk in enumerate(text_chunks):
                logger.debug(f"Synthesizing streaming chunk {i+1}/{len(text_chunks)}")
                audio_bytes = self.synthesize_to_bytes(chunk, language)
                audio_chunks.append(audio_bytes)
            
            return audio_chunks
            
        except Exception as e:
            logger.error(f"Error in streaming synthesis: {str(e)}")
            raise
    
    def get_model_info(self) -> dict:
        """Get information about the loaded model."""
        return {
            "model_id": self.model_id,
            "device": self.device,
            "is_loaded": self.is_loaded,
            "sample_rate": self.sample_rate,
            "supports_streaming": True,
            "supported_languages": ["ind", "eng"],
            "model_type": "seamless_m4t_v2"
        }