# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Development Commands

### Core System Commands
```bash
# Install all dependencies
cd ml && pip install -r requirements.txt
cd ../web/ai-chat && npm install

# Start complete development environment (4 terminals required)
ollama serve                                    # Terminal 1: LLM server
livekit-server --dev                           # Terminal 2: WebRTC server  
cd ml/agent && python livekit_agent.py dev    # Terminal 3: Voice agent
cd web/ai-chat && npm run dev                 # Terminal 4: Web frontend

# Test individual components (RAG) - Run from rag/ directory  
cd ml/rag
python -c "from core.rag_service import RAGService; rag = RAGService(); rag.load_vector_stores()"

# Build RAG vector stores - Run as module from ml/ directory
cd ml && python -m rag.scripts.build_vector_stores

# Test individual components (Agent) - Run from agent/ directory
cd ml/agent
python -c "from services.stt_service import STTService; stt = STTService(); stt.load_model()"
python -c "from services.tts_service import TTSService; tts = TTSService(); tts.load_model()"

# Build and test web frontend
cd web/ai-chat
npm run build
npm run lint

# Run automated setup verification
cd ml/agent
python scripts/setup.py
```

### Key External Dependencies
- **Ollama**: Must be running with `ollama pull gemma3:4b`
- **LiveKit Server**: Native binary installation required (not Docker)
- **Intel XPU/NVIDIA GPU**: For optimal performance (fallback to CPU available)

## Architecture Overview

This is a **real-time Indonesian voice agent system** with modular architecture separated into two main components:

### 1. RAG System (`ml/rag/`)
**Retrieval-Augmented Generation** for knowledge-based question answering:

- **`core/`**: Main RAG services and chains
  - `rag_service.py`: Primary RAG service with async interface
  - `rag_chain.py`: Standard LangChain RAG implementation  
  - `multimodal_rag_chain.py`: Enhanced multimodal support
- **`processors/`**: Document processing pipeline
  - `document_processor.py`: Text document processing
  - `multimodal_processor.py`: Image and PDF processing with OCR
- **`config/`**: RAG-specific configuration and settings
- **`knowledge/`**: Source documents (PDFs, images)
- **`vector_store/`**: Text embeddings database
- **`multimodal_vector_store/`**: Multimodal embeddings database

### 2. Voice Agent System (`ml/agent/`)
**Real-time voice processing** with LiveKit WebRTC integration:

- **`services/`**: AI service components
  - `stt_service.py`: Indonesian Whisper Large V3 Turbo on XPU
  - `tts_service.py`: SeamlessM4T v2 Indonesian model on XPU
- **`pipeline/`**: LiveKit integration layer
  - `voice_pipeline.py`: Orchestrates STT, TTS, LLM with VAD and turn detection
- **`config/`**: Agent-specific configuration and settings
- **`livekit_agent.py`**: Main WebRTC agent entry point
- **`scripts/`**: Setup and utility scripts

### 3. Web Frontend Layer (`web/ai-chat/`)
**Next.js application** with real-time voice interface:

- **JWT Token Generation**: Browser-compatible using `jose` library (NOT Node.js `jsonwebtoken`)
- **LiveKit Client Integration**: Real-time audio streaming with permission management
- **Connection Management**: Handles LiveKit authentication and room joining

### 4. Shared Components (`ml/shared/`)
**Common utilities** used across both systems:

- **`utils/`**: Logging and helper functions

## Critical Architecture Patterns

### Service Integration Pattern
Each AI service (STT, TTS, RAG) implements:
```python
class Service:
    def load_model(self) -> None           # Blocking model initialization
    async def process_async(self) -> Any   # Non-blocking inference
    def get_service_info(self) -> dict     # Status and metadata
```

### Configuration Management Pattern
**Independent modular configuration** - each component is completely self-contained:
- **RAG Config**: `ml/rag/config/settings.py` loads **only** `ml/rag/.env`
- **Agent Config**: `ml/agent/config/settings.py` loads **only** `ml/agent/.env`  
- **No shared .env file** - maintains strict module independence
- **Shared Logging**: `ml/shared/utils/logging.py`

**Important**: Each module must be run from its own directory to load the correct `.env` file:
```bash
# RAG operations - from rag/ directory
cd ml/rag && python -c "from core.rag_service import RAGService..."

# Agent operations - from agent/ directory  
cd ml/agent && python -c "from services.stt_service import STTService..."

# Cross-module scripts - from ml/ directory (uses module imports)
cd ml && python -m rag.scripts.build_vector_stores
```

### LiveKit Integration Pattern (v1.2.5)
Services are wrapped into LiveKit components using modern patterns:
```python
# Custom implementations with AgentSession pattern:
- CustomSTT (wrapped with StreamAdapter for streaming)
- CustomTTS (native streaming implementation)
- CustomLLMStream (extends agents.llm.LLMStream with _run method)
- AgentSession for automatic room management
```

### Frontend Authentication Pattern
**Browser-compatible JWT signing** critical requirements:
- Use `jose` library (browser-compatible), never `jsonwebtoken` (Node.js only)
- LiveKit expects specific JWT payload structure

## Data Flow Architecture

### Voice Processing Pipeline
```
User Speech → VAD → Indonesian STT → RAG Query → LLM Response → Indonesian TTS → Audio Response
     ↓              ↓                    ↓              ↓              ↓              ↓
LiveKit WebRTC → Audio Frames → Service APIs → Vector Search → Ollama → Audio Synthesis
```

### Document Processing Pipeline  
```
PDF/Images → Multimodal Processor → Text + Vision Extraction → Text Splitter → Embeddings → Vector Store
     ↓              ↓                         ↓                    ↓             ↓            ↓
Knowledge Dir → Automatic Detection → OCR + Text Parsing → Semantic Chunks → SentenceTransformer → Chroma DB
```

### Real-time Session Flow
```
Web Client → JWT Token → LiveKit Room → Voice Agent → AI Processing → Response Stream
     ↓           ↓            ↓             ↓              ↓              ↓
Browser → Authentication → WebRTC Session → Pipeline → Service Orchestration → Audio Output
```

## Development Workflow Patterns

### RAG Development
1. **Modify RAG components** in `ml/rag/core/` and `ml/rag/processors/`
2. **Update configuration** in `ml/rag/config/settings.py`
3. **Rebuild vector stores** with `cd ml && python -m rag.scripts.build_vector_stores`
4. **Test RAG service** with import tests
5. **Configure environment** in `ml/rag/.env`

### Agent Development  
1. **Modify services** in `ml/agent/services/` with async interfaces
2. **Update pipeline** in `ml/agent/pipeline/voice_pipeline.py` if interface changes
3. **Test integration** with `python ml/agent/livekit_agent.py dev`
4. **Configure environment** in `ml/agent/.env`

### Frontend Development  
1. **Modify components** in `web/ai-chat/app/components/`
2. **Test build** with `npm run build` (catches TypeScript/LiveKit API issues)
3. **Test JWT authentication** - common source of runtime errors
4. **Verify LiveKit integration** with live voice agent

## Common Development Pitfalls

### Import Path Changes
With the new modular structure:
```python
# RAG imports
from rag.core.rag_service import RAGService
from rag.config.settings import rag_settings

# Agent imports  
from agent.services.stt_service import STTService
from agent.config.settings import agent_settings

# Cross-module imports (agent using RAG)
from ...rag.core.rag_service import RAGService
from ...rag.config.settings import rag_settings
```

### Configuration Management
- **Separate .env files**: `ml/rag/.env` and `ml/agent/.env`
- **Separate settings**: `rag_settings` and `agent_settings`
- **Shared logging**: Use `ml/shared/utils/logging.py`

### LiveKit API Compatibility (v1.2.5)
- **AgentSession Pattern**: Use modern `AgentSession` instead of manual room management
- **ChatContext API**: Use `items` not `messages`, `add_message()` for adding
- **Method Signatures**: STT `_recognize_impl` requires `language` and `conn_options` parameters
- **LLMStream Implementation**: Must extend abstract class and implement `_run()` method

### Environment Variable Separation
- **RAG Variables**: `RAG_MODEL_NAME`, `RAG_VECTOR_STORE_DIR`, `RAG_KNOWLEDGE_DIR`
- **Agent Variables**: `STT_MODEL_ID`, `TTS_MODEL_ID`, `LIVEKIT_API_KEY`
- **Shared Variables**: `LOG_LEVEL`, `DEVICE` (xpu/cuda/cpu)

This modular architecture prioritizes **separation of concerns** (RAG and Agent can be developed independently), **maintainability** (clear boundaries and responsibilities), **configurability** (separate configs and environments), and **API compliance** (full compatibility with LiveKit Agents v1.2.5).