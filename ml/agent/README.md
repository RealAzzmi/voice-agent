# Agent - Indonesian Voice Agent

This module provides real-time voice processing capabilities with Indonesian language support, integrating Speech-to-Text, Text-to-Speech, and LiveKit WebRTC for seamless voice interactions.

## Directory Structure

```
agent/
├── config/                 # Agent configuration and settings
├── services/               # STT and TTS service implementations
├── pipeline/               # Voice processing pipeline
├── scripts/                # Setup and utility scripts
├── livekit_agent.py        # Main LiveKit agent entry point
└── .env                    # Environment variables
```

## Components

### Services (`services/`)
- **`stt_service.py`**: Indonesian Speech-to-Text using Whisper Large V3 Turbo
- **`tts_service.py`**: Indonesian Text-to-Speech using SeamlessM4T v2

### Pipeline (`pipeline/`)
- **`voice_pipeline.py`**: Orchestrates STT, TTS, and LLM with LiveKit integration
- Custom LiveKit implementations for real-time processing
- VAD (Voice Activity Detection) and turn detection

### Configuration (`config/`)
- **`settings.py`**: Agent-specific configuration management
- **`.env`**: Environment variables for agent settings

### Main Entry Point
- **`livekit_agent.py`**: LiveKit WebRTC agent for real-time voice sessions

## Quick Start

### Setup
1. **Configure environment:**
   ```bash
   cd agent
   cp .env.example .env
   # Edit .env with your LiveKit credentials and settings
   ```

2. **Start external dependencies:**
   ```bash
   # Start LiveKit server
   livekit-server --dev
   
   # Start Ollama (for RAG integration)
   ollama serve
   ollama pull gemma3:4b
   ```

3. **Run the agent:**
   ```bash
   python livekit_agent.py dev
   ```

### Usage
The agent runs as a LiveKit WebRTC service that can be accessed through:
- Web interface (see `web/ai-chat/`)
- LiveKit client applications
- Custom integrations using LiveKit SDKs

## Configuration

### Environment Variables (.env)
```bash
# LiveKit Configuration
LIVEKIT_URL=ws://localhost:7880
LIVEKIT_API_KEY=devkey
LIVEKIT_API_SECRET=secret
LIVEKIT_ROOM_NAME=voice-agent-room

# VAD Configuration
LIVEKIT_USE_VAD=true
LIVEKIT_VAD_THRESHOLD=0.6

# Turn Detection Configuration
LIVEKIT_USE_TURN_DETECTION=false
LIVEKIT_TURN_DETECTION_MODEL=multilingual
MIN_SILENCE_DURATION=0.5
MAX_SILENCE_DURATION=2.0

# STT Configuration
STT_MODEL_ID=openai/whisper-large-v3-turbo
STT_DEVICE=xpu
STT_LANGUAGE=indonesian
STT_CHUNK_SIZE_THRESHOLD=1024

# TTS Configuration
TTS_MODEL_ID=facebook/seamless-m4t-v2-large
TTS_DEVICE=xpu
TTS_LANGUAGE=ind
TTS_SAMPLE_RATE=16000
TTS_MAX_CHUNK_CHARS=150

# Logging Configuration
LOG_LEVEL=DEBUG
LOG_DIR=../logs
```

## Features

### Speech Processing
- **Indonesian STT**: Optimized Whisper model for Indonesian speech recognition
- **Indonesian TTS**: SeamlessM4T v2 for natural Indonesian speech synthesis
- **Real-time Processing**: Low-latency audio streaming via WebRTC
- **Device Optimization**: XPU/CUDA/CPU support for optimal performance

### Voice Features
- **VAD (Voice Activity Detection)**: Automatic speech detection using Silero VAD
- **Turn Detection**: Semantic understanding of conversation turns
- **Interruption Handling**: Natural conversation flow with interruption support
- **Audio Quality**: 16kHz sampling rate for clear audio reproduction

### LiveKit Integration
- **WebRTC**: Real-time audio streaming with low latency
- **Room Management**: Automatic participant handling
- **Session Management**: Persistent conversation contexts
- **Browser Compatible**: Works with standard web browsers

## API Reference

### STTService
```python
from agent.services.stt_service import STTService

# Initialize STT service
stt = STTService(
    model_id="openai/whisper-large-v3-turbo",
    device="xpu"
)

# Load model (blocking operation)
stt.load_model()

# Transcribe audio file
transcription, time = stt.transcribe("audio.wav", language="indonesian")

# Async transcription
transcription, time = await stt.transcribe_async("audio.wav")

# Stream transcription
result = stt.transcribe_stream(audio_chunk_bytes)

# Get model information
info = stt.get_model_info()
```

### TTSService
```python
from agent.services.tts_service import TTSService

# Initialize TTS service
tts = TTSService(
    model_id="facebook/seamless-m4t-v2-large",
    device="xpu"
)

# Load model (blocking operation)
tts.load_model()

# Synthesize to file
audio_path = tts.synthesize("Halo, apa kabar?", language="ind")

# Async synthesis
audio_path = await tts.synthesize_async("Text to speak")

# Synthesize to bytes
audio_bytes = tts.synthesize_to_bytes("Text to speak")

# Raw PCM synthesis (for LiveKit)
pcm_bytes = tts.synthesize_to_raw_pcm("Text to speak")

# Get model information
info = tts.get_model_info()
```

### IndonesianVoicePipeline
```python
from agent.pipeline.voice_pipeline import IndonesianVoicePipeline

# Initialize pipeline
pipeline = IndonesianVoicePipeline()

# Initialize all components (async)
await pipeline.initialize()

# Create voice assistant (for LiveKit)
voice_assistant = pipeline.create_voice_assistant()

# Get pipeline information
info = pipeline.get_pipeline_info()
```

## Architecture

### Voice Processing Flow
```
Audio Input → VAD → STT → RAG Query → LLM Response → TTS → Audio Output
     ↓         ↓     ↓        ↓            ↓         ↓        ↓
WebRTC → Detection → Text → Knowledge → Answer → Audio → WebRTC
```

### LiveKit Components
- **CustomSTT**: Wraps STTService for LiveKit compatibility
- **CustomTTS**: Wraps TTSService with streaming support
- **CustomLLM**: Integrates RAG service for knowledge-based responses
- **AgentSession**: Modern LiveKit session management

### Device Support
- **XPU (Intel Arc GPU)**: Optimal performance for both STT and TTS
- **CUDA (NVIDIA GPU)**: Good fallback for GPU acceleration
- **CPU**: Reliable but slower performance

## Scripts

### setup.py
System verification and setup script:
```bash
# Must be run from agent/ directory
cd agent  # If not already in agent directory
python scripts/setup.py
```

## Performance

### Model Requirements
- **STT Model**: ~6GB VRAM (Whisper Large V3 Turbo)
- **TTS Model**: ~4GB VRAM (SeamlessM4T v2 Large)
- **Total**: ~10GB VRAM recommended for optimal performance

### Latency Targets
- **STT Latency**: <500ms for real-time processing
- **TTS Latency**: <1s for natural conversation flow
- **End-to-End**: <2s from speech to response audio

### Optimization Tips
- Use XPU/CUDA for faster inference
- Adjust chunk sizes for optimal streaming
- Configure VAD sensitivity for better turn detection
- Use appropriate device settings based on hardware

## Troubleshooting

### Common Issues
1. **XPU not available**: Set `STT_DEVICE=cpu` and `TTS_DEVICE=cpu`
2. **LiveKit connection fails**: Check server is running and credentials are correct
3. **Audio quality issues**: Verify sample rate settings match
4. **Model loading slow**: First run downloads models (~18GB total)
5. **Memory errors**: Reduce model sizes or use CPU devices

### Debugging
**Note: Must run from agent/ directory to load correct .env file**
```bash
cd agent  # Important: must be in agent directory

# Run with debug logging (LOG_LEVEL=DEBUG already set in agent/.env)
python livekit_agent.py dev

# Test individual services
python -c "from services.stt_service import STTService; stt = STTService(); stt.load_model()"
python -c "from services.tts_service import TTSService; tts = TTSService(); tts.load_model()"
```

## Dependencies

- **LiveKit Agents**: Real-time communication framework
- **Transformers**: Hugging Face model implementations
- **PyTorch**: Deep learning framework with XPU support
- **Whisper**: OpenAI speech recognition models
- **SeamlessM4T**: Meta text-to-speech models
- **Silero VAD**: Voice activity detection

## Integration

This agent integrates with:
- **RAG System** (`../rag/`): For knowledge-based responses
- **Web Frontend** (`../../web/ai-chat/`): Browser-based interface
- **LiveKit Infrastructure**: For WebRTC communication