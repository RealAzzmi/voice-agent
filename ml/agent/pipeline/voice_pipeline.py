import asyncio
import logging
from typing import AsyncIterator, Optional, Union
from livekit import agents, rtc
from livekit.agents import WorkerOptions, cli, APIConnectOptions, NotGivenOr, NOT_GIVEN, DEFAULT_API_CONNECT_OPTIONS
from livekit.agents.voice import Agent as VoiceAgent
from livekit.agents.stt import StreamAdapter
from livekit.agents.llm import ChatChunk, ChoiceDelta
from livekit.plugins import silero, turn_detector
from livekit.plugins.turn_detector import EOUPlugin
import torch

from services.stt_service import STTService
from services.tts_service import TTSService
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from rag.core.rag_service import RAGService
from config.settings import agent_settings

logger = logging.getLogger(__name__)

class CustomSTT(agents.stt.STT):
    """Custom STT implementation using local Indonesian Whisper model."""
    
    def __init__(self, stt_service: STTService):
        super().__init__(
            capabilities=agents.stt.STTCapabilities(
                streaming=False,
                interim_results=False
            )
        )
        self.stt_service = stt_service
        self._current_audio_buffer = bytearray()
        
    async def _recognize_impl(
        self, 
        buffer: rtc.AudioFrame, 
        *, 
        language: NotGivenOr[str] = NOT_GIVEN, 
        conn_options: APIConnectOptions
    ) -> agents.stt.SpeechEvent:
        """Implement speech recognition."""
        try:
            # Validate buffer input
            if not buffer or not buffer.data:
                logger.warning("Received empty audio buffer")
                return agents.stt.SpeechEvent(
                    type=agents.stt.SpeechEventType.INTERIM_TRANSCRIPT,
                    alternatives=[]
                )
            
            # Convert audio frame to bytes safely
            try:
                # Create a copy to avoid buffer reference issues
                audio_data = bytes(buffer.data.tobytes())
            except Exception as e:
                logger.error(f"Error converting audio buffer to bytes: {str(e)}")
                return agents.stt.SpeechEvent(
                    type=agents.stt.SpeechEventType.INTERIM_TRANSCRIPT,
                    alternatives=[]
                )
            
            # Accumulate audio data
            self._current_audio_buffer.extend(audio_data)
            
            # Only process when we have enough data
            if len(self._current_audio_buffer) >= agent_settings.stt.chunk_size_threshold:
                # Convert raw PCM data to WAV format for transcription
                import numpy as np
                import io
                import wave
                
                try:
                    # Create a copy of the buffer data to avoid "cannot be re-sized" error
                    buffer_copy = bytes(self._current_audio_buffer)
                    
                    # Convert bytes to numpy array (assuming 16-bit PCM) with writable copy
                    audio_array = np.frombuffer(buffer_copy, dtype=np.int16).copy()
                    
                    # Validate audio array
                    if len(audio_array) == 0:
                        logger.warning("Empty audio array after conversion")
                        self._current_audio_buffer.clear()
                        return agents.stt.SpeechEvent(
                            type=agents.stt.SpeechEventType.INTERIM_TRANSCRIPT,
                            alternatives=[]
                        )
                    
                    # Create WAV file in memory
                    wav_buffer = io.BytesIO()
                    with wave.open(wav_buffer, 'wb') as wav_file:
                        wav_file.setnchannels(1)  # Mono
                        wav_file.setsampwidth(2)  # 16-bit
                        wav_file.setframerate(buffer.sample_rate)  # Use buffer's sample rate
                        wav_file.writeframes(audio_array.tobytes())
                    
                    wav_data = wav_buffer.getvalue()
                    
                    # Clear buffer before processing to free memory
                    self._current_audio_buffer.clear()
                    
                    # Handle NotGiven language parameter
                    if language is NOT_GIVEN:
                        transcription_language = agent_settings.stt.language
                    else:
                        transcription_language = language
                        
                    transcription, processing_time = await self.stt_service.transcribe_async(
                        wav_data,
                        language=transcription_language
                    )
                    
                    if transcription and transcription.strip():
                        logger.info(f"STT transcription: {transcription}")
                        return agents.stt.SpeechEvent(
                            type=agents.stt.SpeechEventType.FINAL_TRANSCRIPT,
                            alternatives=[
                                agents.stt.SpeechData(
                                    text=transcription,
                                    confidence=0.9,
                                    language=agent_settings.stt.language
                                )
                            ]
                        )
                    
                except Exception as buffer_error:
                    logger.error(f"Error processing audio buffer: {str(buffer_error)}")
                    # Clear buffer on error to prevent accumulation of bad data
                    self._current_audio_buffer.clear()
                    return agents.stt.SpeechEvent(
                        type=agents.stt.SpeechEventType.INTERIM_TRANSCRIPT,
                        alternatives=[]
                    )
            
            # Return interim result for partial audio
            return agents.stt.SpeechEvent(
                type=agents.stt.SpeechEventType.INTERIM_TRANSCRIPT,
                alternatives=[]
            )
            
        except Exception as e:
            logger.error(f"STT recognition error: {str(e)}")
            # Clear buffer on any error to prevent state corruption
            self._current_audio_buffer.clear()
            return agents.stt.SpeechEvent(
                type=agents.stt.SpeechEventType.FINAL_TRANSCRIPT,
                alternatives=[]
            )

class CustomChunkedStream(agents.tts.ChunkedStream):
    """Custom ChunkedStream implementation for our TTS service."""
    
    def __init__(self, tts_service, language: str = "ind", **kwargs):
        # Extract required parameters for base class
        tts = kwargs.pop('tts')
        input_text = kwargs.pop('input_text')
        conn_options = kwargs.pop('conn_options', None)
        
        # Call base class constructor with required parameters
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        
        # Store our custom parameters
        self.tts_service = tts_service
        self.language = language
        
    async def _run(self, output_emitter) -> None:
        """Implement the required abstract _run method using LiveKit's AudioEmitter pattern."""
        logger.info(f"=== CustomChunkedStream._run() STARTED ===")
        logger.info(f"Input text: '{self.input_text}'")
        logger.info(f"Language: '{self.language}'")
        
        try:
            logger.info(f"CustomChunkedStream synthesizing: {self.input_text[:100]}...")
            
            # Generate audio using TTS service with raw PCM
            try:
                # Use the new raw PCM method in a thread executor
                loop = asyncio.get_event_loop()
                raw_pcm_bytes = await loop.run_in_executor(
                    None, 
                    lambda: self.tts_service.synthesize_to_raw_pcm(
                        self.input_text,
                        language=self.language
                    )
                )
            except Exception as tts_error:
                logger.error(f"TTS synthesis failed: {str(tts_error)}")
                return
            
            # Validate audio data
            if not raw_pcm_bytes:
                logger.error("TTS returned empty raw_pcm_bytes")
                return
                
            logger.info(f"TTS generated {len(raw_pcm_bytes)} bytes of raw PCM data")
            
            # Initialize AudioEmitter with proper metadata
            logger.info("=== INITIALIZING AUDIOEMITTER ===")
            try:
                output_emitter.initialize(
                    request_id="tts_request",
                    sample_rate=agent_settings.tts.sample_rate,
                    num_channels=1,
                    mime_type="audio/pcm"
                )
                logger.info("AudioEmitter initialized successfully")
            except Exception as init_error:
                logger.error(f"Failed to initialize AudioEmitter: {str(init_error)}")
                raise
            
            # Push raw audio bytes directly to AudioEmitter (not AudioFrame)
            logger.info("=== PUSHING RAW AUDIO BYTES TO AUDIOEMITTER ===")
            try:
                output_emitter.push(raw_pcm_bytes)
                logger.info(f"Pushed {len(raw_pcm_bytes)} bytes to AudioEmitter successfully")
            except Exception as push_error:
                logger.error(f"Failed to push audio bytes to AudioEmitter: {str(push_error)}")
                raise
            
            # Flush the AudioEmitter to complete audio emission
            logger.info("=== FLUSHING AUDIOEMITTER ===")
            try:
                output_emitter.flush()
                logger.info("AudioEmitter flushed successfully")
            except Exception as flush_error:
                logger.error(f"Failed to flush AudioEmitter: {str(flush_error)}")
                raise
            
            logger.info("=== AUDIO SUCCESSFULLY EMITTED VIA AUDIOEMITTER! ===")
            
        except Exception as e:
            logger.error(f"=== CustomChunkedStream._run() EXCEPTION ===")
            logger.error(f"Exception type: {type(e)}")
            logger.error(f"Exception message: {str(e)}")
            import traceback
            logger.error(f"Full traceback: {traceback.format_exc()}")
        finally:
            logger.info(f"=== CustomChunkedStream._run() FINISHED ===")

class CustomTTS(agents.tts.TTS):
    """Custom TTS implementation using local Indonesian SeamlessM4T model."""
    
    def __init__(self, tts_service: TTSService):
        super().__init__(
            capabilities=agents.tts.TTSCapabilities(
                streaming=False
            ),
            sample_rate=agent_settings.tts.sample_rate,
            num_channels=1
        )
        self.tts_service = tts_service
        
    def synthesize(self, text: str, *, conn_options=None) -> agents.tts.ChunkedStream:
        """Implement the required abstract synthesize method."""
        logger.info(f"TTS synthesis: {text[:100]}...")
        
        # Return our custom ChunkedStream implementation
        return CustomChunkedStream(
            tts_service=self.tts_service,
            input_text=text,
            language=agent_settings.tts.language,
            tts=self,
            conn_options=conn_options
        )

class CustomLLMStream(agents.llm.LLMStream):
    """Custom LLM stream that properly implements the abstract _run method."""
    
    def __init__(self, llm, chat_ctx):
        super().__init__(
            llm=llm,
            chat_ctx=chat_ctx,
            tools=[],  # No function tools for our use case
            conn_options=DEFAULT_API_CONNECT_OPTIONS
        )
        self.custom_llm = llm
        self.chat_context = chat_ctx
    
    async def _run(self) -> None:
        """Implement the required abstract _run method."""
        try:
            # Get the latest user message
            user_message = ""
            for message in reversed(self.chat_context.items):
                if message.role == "user":
                    # Handle both string content and list content
                    if isinstance(message.content, str):
                        user_message = message.content
                    elif isinstance(message.content, list):
                        # Extract text from list content (ignoring images/audio for now)
                        text_parts = [item for item in message.content if isinstance(item, str)]
                        user_message = " ".join(text_parts) if text_parts else ""
                    else:
                        user_message = str(message.content) if message.content else ""
                    break
            
            if not user_message:
                user_message = "Hello"
            
            # Update conversation history
            self.custom_llm.conversation_history.append({"role": "user", "content": user_message})
            
            # Query RAG service with conversation history
            rag_response = await self.custom_llm.rag_service.query_async(user_message)
            
            if rag_response["success"]:
                response_text = rag_response["answer"]
            else:
                response_text = "Maaf, saya mengalami kesulitan mengakses basis pengetahuan saat ini. Silakan coba lagi nanti."
            
            # Update conversation history
            self.custom_llm.conversation_history.append({"role": "assistant", "content": response_text})
            
            # Keep only recent conversation history
            if len(self.custom_llm.conversation_history) > 20:
                self.custom_llm.conversation_history = self.custom_llm.conversation_history[-20:]
            
            # Send response as ChatChunk through the event channel
            chat_chunk = ChatChunk(
                id="custom_llm_response",
                delta=ChoiceDelta(
                    role="assistant",
                    content=response_text
                )
            )
            self._event_ch.send_nowait(chat_chunk)
            
        except Exception as e:
            logger.error(f"LLM stream error: {str(e)}")
            # Send error response
            error_chunk = ChatChunk(
                id="custom_llm_error",
                delta=ChoiceDelta(
                    role="assistant",
                    content="Maaf, saya mengalami kesalahan dalam memproses permintaan Anda. Silakan coba lagi."
                )
            )
            self._event_ch.send_nowait(error_chunk)

class CustomLLM(agents.llm.LLM):
    """Custom LLM implementation integrating RAG service."""
    
    def __init__(self, rag_service: RAGService):
        super().__init__()
        self.rag_service = rag_service
        self.conversation_history = []
        
    def chat(self, *, chat_ctx, tools=None, conn_options=None, parallel_tool_calls=None, tool_choice=None, extra_kwargs=None):
        """Implement the required abstract chat method."""
        # Return CustomLLMStream that properly implements _run method
        return CustomLLMStream(llm=self, chat_ctx=chat_ctx)

class IndonesianVoicePipeline:
    """Custom voice pipeline for Indonesian language processing."""
    
    def __init__(self):
        self.stt_service = STTService(
            model_id=agent_settings.stt.model_id,
            device=agent_settings.stt.device
        )
        self.tts_service = TTSService(
            model_id=agent_settings.tts.model_id,
            device=agent_settings.tts.device
        )
        # Import RAG settings
        from rag.config.settings import rag_settings
        self.rag_service = RAGService(
            vector_store_dir=rag_settings.rag.vector_store_dir,
            multimodal_vector_store_dir=rag_settings.rag.multimodal_vector_store_dir,
            model_name=rag_settings.rag.model_name
        )
        
        # LiveKit components
        self.custom_stt = None
        self.custom_tts = None
        self.custom_llm = None
        self.vad = None
        self.turn_detector_plugin = None
        
    async def initialize(self) -> None:
        """Initialize all pipeline components."""
        try:
            logger.info("Initializing Indonesian voice pipeline...")
            
            # Load AI models
            logger.info("Loading STT model...")
            self.stt_service.load_model()
            
            logger.info("Loading TTS model...")
            self.tts_service.load_model()
            
            logger.info("Loading RAG service...")
            self.rag_service.load_vector_stores()
            
            # Initialize LiveKit components
            base_stt = CustomSTT(self.stt_service)
            self.custom_tts = CustomTTS(self.tts_service)
            self.custom_llm = CustomLLM(self.rag_service)
            
            # Setup VAD if enabled
            if agent_settings.livekit.use_vad:
                logger.info("Loading VAD model...")
                self.vad = silero.VAD.load(
                    activation_threshold=agent_settings.livekit.vad_threshold,
                    prefix_padding_duration=agent_settings.livekit.vad_prefix_padding_ms / 1000.0,
                    min_silence_duration=agent_settings.livekit.vad_suffix_padding_ms / 1000.0
                )
                
                # Wrap STT with StreamAdapter for streaming support
                self.custom_stt = StreamAdapter(
                    stt=base_stt,
                    vad=self.vad
                )
            else:
                # Use base STT directly if no VAD
                self.custom_stt = base_stt
            
            # Setup turn detection if enabled
            if agent_settings.livekit.use_turn_detection:
                logger.info(f"Loading turn detection model: {agent_settings.livekit.turn_detection_model}")
                self.turn_detector_plugin = EOUPlugin()
            
            logger.info("Indonesian voice pipeline initialized successfully!")
            
        except Exception as e:
            logger.error(f"Error initializing voice pipeline: {str(e)}")
            raise
    
    def _create_initial_chat_context(self) -> agents.llm.ChatContext:
        """Create initial chat context with system message."""
        chat_ctx = agents.llm.ChatContext.empty()
        chat_ctx.add_message(
            role="system",
            content="""Anda adalah asisten AI yang membantu menjawab pertanyaan menggunakan basis pengetahuan yang tersedia.
            Anda berkomunikasi HANYA dalam bahasa Indonesia. Selalu berikan respons dalam bahasa Indonesia.
            Berikan jawaban yang membantu, singkat, dan akurat.
            Jika Anda tidak mengetahui sesuatu, akui saja daripada menebak.
            PENTING: Semua respons Anda harus dalam bahasa Indonesia, bukan bahasa Inggris."""
        )
        return chat_ctx
    
    def create_voice_assistant(self) -> VoiceAgent:
        """Create and configure the voice assistant."""
        try:
            # Voice assistant configuration
            voice_assistant = VoiceAgent(
                instructions="""Anda adalah asisten AI yang membantu menjawab pertanyaan menggunakan basis pengetahuan yang tersedia.
                Anda berkomunikasi HANYA dalam bahasa Indonesia. Selalu berikan respons dalam bahasa Indonesia.
                Berikan jawaban yang membantu, singkat, dan akurat.
                Jika Anda tidak mengetahui sesuatu, akui saja daripada menebak.
                PENTING: Semua respons Anda harus dalam bahasa Indonesia, bukan bahasa Inggris.""",
                vad=self.vad,
                stt=self.custom_stt,
                llm=self.custom_llm,
                tts=self.custom_tts,
                chat_ctx=self._create_initial_chat_context(),
                allow_interruptions=True
            )
            
            logger.info("Voice assistant created successfully")
            return voice_assistant
            
        except Exception as e:
            logger.error(f"Error creating voice assistant: {str(e)}")
            raise
    
    def get_pipeline_info(self) -> dict:
        """Get information about the pipeline components."""
        return {
            "stt": self.stt_service.get_model_info() if self.stt_service.is_loaded else {"status": "not_loaded"},
            "tts": self.tts_service.get_model_info() if self.tts_service.is_loaded else {"status": "not_loaded"},
            "rag": self.rag_service.get_service_info() if self.rag_service.is_loaded else {"status": "not_loaded"},
            "vad_enabled": agent_settings.livekit.use_vad,
            "turn_detection_enabled": agent_settings.livekit.use_turn_detection,
            "pipeline_status": "initialized" if all([
                self.stt_service.is_loaded,
                self.tts_service.is_loaded,
                self.rag_service.is_loaded
            ]) else "partial"
        }