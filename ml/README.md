# ML - Indonesian Voice Agent System

This directory contains the machine learning components for the Indonesian Voice Agent system, organized into modular components for better maintainability and separation of concerns.

## Features

- **Indonesian Language Support**: Native STT and TTS models optimized for Indonesian language
- **Real-time Voice Interaction**: LiveKit-powered WebRTC for low-latency audio streaming
- **RAG Integration**: Knowledge base querying with multimodal support (text + images)
- **Local Processing**: All AI models run locally for privacy and control
- **Modern Web Interface**: React-based frontend with real-time audio controls
- **Advanced Voice Features**: VAD (Voice Activity Detection) and semantic turn detection
- **Modular Architecture**: Separated RAG and Agent components for independent development

## Directory Structure

```
ml/
├── rag/                    # RAG (Retrieval-Augmented Generation) system
│   ├── config/            # RAG-specific configuration
│   ├── core/              # Main RAG services and chains
│   ├── processors/        # Document processing pipeline
│   ├── scripts/           # Utility scripts
│   ├── knowledge/         # Source documents
│   ├── vector_store/      # Text embeddings database
│   ├── multimodal_vector_store/ # Multimodal embeddings database
│   ├── .env               # RAG environment variables
│   └── .env.example       # RAG environment template
├── agent/                  # Voice agent with LiveKit integration
│   ├── config/            # Agent-specific configuration
│   ├── services/          # STT and TTS services
│   ├── pipeline/          # Voice processing pipeline
│   ├── scripts/           # Setup and utility scripts
│   ├── .env               # Agent environment variables
│   └── .env.example       # Agent environment template
├── shared/                 # Shared utilities and common code
├── logs/                   # Application logs
├── requirements.txt        # Python dependencies
├── CLAUDE.md              # Development guidance
└── README.md              # This file
```

## Components

### RAG System (`rag/`)
**Independent module** for document processing and knowledge-based question answering:
- Document processors for text and multimodal content
- Vector store management with Chroma (stored within rag/ folder)
- LLM integration with Ollama
- Complete independence with its own `.env` configuration

### Voice Agent (`agent/`)
**Independent module** for real-time voice processing with Indonesian language support:
- Speech-to-Text using Whisper Large V3 Turbo
- Text-to-Speech using SeamlessM4T v2
- LiveKit WebRTC integration for real-time communication
- Complete independence with its own `.env` configuration

### Shared Utilities (`shared/`)
Common functionality used across both systems:
- Logging utilities
- Helper functions

## Quick Start

### Prerequisites

- Python 3.9+
- Node.js 18+
- Intel XPU (or modify config for CPU/CUDA)
- Ollama with `gemma3:4b` model
- LiveKit server

### Installation

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure environment variables for each module:**
   ```bash
   # Configure RAG environment
   cd rag
   cp .env.example .env  # Edit .env with your RAG settings
   
   # Configure Agent environment  
   cd ../agent
   cp .env.example .env  # Edit .env with your LiveKit credentials
   ```

3. **Setup knowledge base:**
   - Add PDF files and images to `ml/rag/knowledge/` directory
   - Build vector stores: `cd ml && python -m rag.scripts.build_vector_stores`

### Running the System

1. **Start Ollama and LiveKit server:**
   ```bash
   # Start Ollama
   ollama serve
   ollama pull gemma3:4b

   # Start LiveKit server (see LiveKit documentation)
   livekit-server --dev
   ```

2. **Start the voice agent:**
   ```bash
   cd agent
   python livekit_agent.py dev
   ```

3. **Start the web frontend:**
   ```bash
   cd web/ai-chat
   npm run dev
   ```

4. **Access the application:**
   - Open http://localhost:3000
   - Enter your LiveKit credentials
   - Click "Start Voice Agent" to begin

## Configuration

### Independent Module Configuration

Each module has its own `.env` file for complete independence:

**RAG Configuration (`rag/.env`):**
```bash
# LLM Model Settings
RAG_MODEL_NAME=gemma3:4b
RAG_TEMPERATURE=0.1

# Embedding Model Settings  
RAG_EMBEDDING_MODEL=all-MiniLM-L6-v2

# Vector Store Paths (relative to rag/ directory)
RAG_VECTOR_STORE_DIR=vector_store
RAG_MULTIMODAL_VECTOR_STORE_DIR=multimodal_vector_store

# Knowledge Directory
RAG_KNOWLEDGE_DIR=knowledge
```

**Agent Configuration (`agent/.env`):**
```bash
# LiveKit Configuration
LIVEKIT_URL=ws://localhost:7880
LIVEKIT_API_KEY=devkey
LIVEKIT_API_SECRET=secret
LIVEKIT_ROOM_NAME=voice-agent-room

# Model Configuration
STT_MODEL_ID=openai/whisper-large-v3-turbo
TTS_MODEL_ID=facebook/seamless-m4t-v2-large

# Device Configuration
STT_DEVICE=xpu
TTS_DEVICE=xpu

# Voice Features
LIVEKIT_USE_VAD=true
LIVEKIT_USE_TURN_DETECTION=false
```

### Model Requirements

- **STT**: OpenAI Whisper Large V3 Turbo (~6GB VRAM)
- **TTS**: SeamlessM4T v2 Large (~4GB VRAM)  
- **RAG LLM**: Ollama Gemma3 12B (~8GB VRAM)
- **Embeddings**: all-MiniLM-L6-v2 (~400MB)

Total: ~18GB VRAM for optimal performance

## Usage

### Voice Interaction

1. Connect to the voice agent through the web interface
2. Speak in Indonesian for best results
3. The agent will:
   - Transcribe your speech using local Whisper model
   - Query the knowledge base using RAG
   - Respond with relevant information
   - Synthesize response to speech using local TTS

### Knowledge Base Management

- Add documents to `ml/rag/knowledge/` directory
- Supported formats: PDF, PNG, JPG, JPEG
- Vector stores are stored in `ml/rag/vector_store/` and `ml/rag/multimodal_vector_store/`
- Rebuild with: `cd ml && python -m rag.scripts.build_vector_stores`
- Multimodal processing extracts text from images

### Development

**Each module must be run from its own directory to load the correct `.env` file:**

```bash
# Test RAG services (from rag/ directory)
cd rag
python -c "from core.rag_service import RAGService; rag = RAGService(); rag.load_vector_stores()"

# Test Agent services (from agent/ directory)
cd agent
python -c "from services.stt_service import STTService; stt = STTService(); stt.load_model()"
python -c "from services.tts_service import TTSService; tts = TTSService(); tts.load_model()"

# Run agent with debug logging (from agent/ directory)
cd agent
python livekit_agent.py dev  # Uses LOG_LEVEL=DEBUG from agent/.env
```

## API Reference

### Services

#### STTService
```python
from agent.services.stt_service import STTService

stt = STTService(model_id="openai/whisper-large-v3-turbo", device="xpu")
stt.load_model()
transcription, time = stt.transcribe("audio.wav", language="indonesian")
```

#### TTSService
```python
from agent.services.tts_service import TTSService

tts = TTSService(model_id="facebook/seamless-m4t-v2-large", device="xpu")
tts.load_model()
audio_path = tts.synthesize("Halo, apa kabar?", language="ind")
```

#### RAGService
```python
from rag.core.rag_service import RAGService

rag = RAGService(model_name="gemma3:4b")
rag.load_vector_stores()
response = rag.query("What is the capital of Indonesia?")
```

## Troubleshooting

### Common Issues

1. **XPU not available**: Set `STT_DEVICE=cpu` and `TTS_DEVICE=cpu` in `.env`
2. **Ollama connection error**: Ensure Ollama is running and model is pulled
3. **LiveKit connection fails**: Check LiveKit server is running and credentials are correct
4. **Audio issues**: Verify microphone permissions in browser
5. **Model loading slow**: First run downloads models, subsequent runs are faster

### Performance Optimization

- Use XPU/CUDA for faster inference
- Reduce model sizes if needed (e.g., whisper-base vs whisper-large)
- Adjust VAD sensitivity for better turn detection
- Optimize chunk sizes for streaming

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make changes following the existing patterns
4. Test with the development setup
5. Submit a pull request

## License

This project is licensed under the MIT License.

## Acknowledgments

- [LiveKit](https://livekit.io/) for real-time communication infrastructure
- [OpenAI Whisper](https://github.com/openai/whisper) for speech recognition
- [SeamlessM4T](https://github.com/facebookresearch/seamless_communication) for text-to-speech
- [LangChain](https://langchain.com/) for RAG implementation
- [Ollama](https://ollama.ai/) for local LLM serving