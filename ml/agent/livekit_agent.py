#!/usr/bin/env python3

import asyncio
import logging
import signal
import sys
from typing import Annotated
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

from livekit import agents, rtc
from livekit.agents import AgentSession, Agent, AutoSubscribe, JobContext, WorkerOptions, cli

from pipeline.voice_pipeline import IndonesianVoicePipeline
from config.settings import agent_settings

logger = logging.getLogger(__name__)

class IndonesianAssistant(Agent):
    """Indonesian AI Assistant using local models."""
    
    def __init__(self) -> None:
        super().__init__(
            instructions="""Anda adalah asisten AI yang membantu menjawab pertanyaan menggunakan basis pengetahuan yang tersedia.
            Anda berkomunikasi HANYA dalam bahasa Indonesia. Selalu berikan respons dalam bahasa Indonesia.
            Berikan jawaban yang membantu, singkat, dan akurat.
            Jika Anda tidak mengetahui sesuatu, akui saja daripada menebak.
            PENTING: Semua respons Anda harus dalam bahasa Indonesia, bukan bahasa Inggris."""
        )

# Configure worker options
def get_worker_options() -> WorkerOptions:
    """Get worker configuration options."""
    return WorkerOptions(
        entrypoint_fnc=agent_entrypoint,
        prewarm_fnc=prewarm_agent,
    )

async def agent_entrypoint(ctx: JobContext) -> None:
    """Entry point function for the agent worker using modern AgentSession pattern."""
    logger.info(f"AGENT_ENTRYPOINT CALLED: Room={ctx.room.name}")
    
    # Initialize the voice pipeline
    pipeline = IndonesianVoicePipeline()
    await pipeline.initialize()
    
    # Create AgentSession with custom components and transcript forwarding
    session = AgentSession(
        stt=pipeline.custom_stt,
        llm=pipeline.custom_llm,
        tts=pipeline.custom_tts,
        vad=pipeline.vad,
        use_tts_aligned_transcript=True,  # Enable transcript forwarding
    )
    
    # Start the session with our custom agent
    await session.start(
        room=ctx.room,
        agent=IndonesianAssistant(),
    )
    
    # Send welcome message - temporarily disabled for debugging
    # await session.generate_reply(
    #     instructions="Sapa pengguna dalam bahasa Indonesia dan tawarkan bantuan Anda. Gunakan bahasa Indonesia yang sopan dan ramah."
    # )
    
    logger.info("Indonesian voice agent started successfully with AgentSession")

async def prewarm_agent(ctx: JobContext) -> None:
    """Prewarm function to initialize models before handling requests."""
    try:
        logger.info("PREWARM_AGENT CALLED: Starting prewarming process...")
        
        # Initialize pipeline to load models
        pipeline = IndonesianVoicePipeline()
        logger.info("PREWARM: About to initialize pipeline...")
        await pipeline.initialize()
        logger.info("PREWARM: Pipeline initialized successfully")
        
        # Log prewarming status
        pipeline_info = pipeline.get_pipeline_info()
        logger.info(f"Agent prewarmed successfully. Pipeline info: {pipeline_info}")
        
    except Exception as e:
        logger.error(f"Error during agent prewarming: {str(e)}")
        logger.exception("PREWARM ERROR TRACEBACK:")
        # Don't raise here to allow agent to start even if prewarming fails

def setup_signal_handlers() -> None:
    """Setup signal handlers for graceful shutdown."""
    def signal_handler(signum, frame):
        logger.info(f"Received signal {signum}, shutting down gracefully...")
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

async def main() -> None:
    """Main function to run the voice agent."""
    try:
        # Setup logging
        agent_settings.setup_logging()
        logger.info("Starting Indonesian Voice Agent...")
        
        # Validate configuration
        if not agent_settings.validate():
            logger.error("Configuration validation failed. Please check your settings.")
            sys.exit(1)
        
        # Setup signal handlers
        setup_signal_handlers()
        
        # Log configuration (without sensitive data)
        config_dict = agent_settings.get_dict()
        logger.info(f"Agent configuration: {config_dict}")
        
        # Run the agent using LiveKit CLI
        cli.run_app(get_worker_options())
        
    except KeyboardInterrupt:
        logger.info("Agent stopped by user")
    except Exception as e:
        logger.error(f"Error running voice agent: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    # Check if running in CLI mode or direct execution
    if len(sys.argv) > 1:
        # Running with CLI arguments (development/production)
        cli.run_app(get_worker_options())
    else:
        # Direct execution for testing
        asyncio.run(main())