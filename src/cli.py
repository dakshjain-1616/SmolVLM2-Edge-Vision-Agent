"""CLI module for SmolVLM2 Edge Vision Agent."""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv


def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None) -> None:
    """Configure logging for the application."""
    handlers = [logging.StreamHandler(sys.stdout)]
    
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=handlers
    )


def create_parser() -> argparse.ArgumentParser:
    """Create the argument parser."""
    parser = argparse.ArgumentParser(
        prog="edge-vision",
        description="SmolVLM2 Edge Vision Agent - Real-time video analysis with VLM",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --mode agent --input 0                    # Use camera
  %(prog)s --mode agent --input ./images/            # Process image folder
  %(prog)s --mode dashboard --port 8080            # Run dashboard
  %(prog)s --mode agent --mock                     # Use mock VLM
        """
    )
    
    parser.add_argument(
        "--mode",
        choices=["agent", "dashboard"],
        default="agent",
        help="Run mode: agent (process video) or dashboard (web UI)"
    )
    
    parser.add_argument(
        "--input",
        "-i",
        default="0",
        help="Input source: camera index (0, 1, ...) or path to image folder"
    )
    
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use mock VLM mode (no model loading)"
    )
    
    parser.add_argument(
        "--model",
        default="HuggingFaceTB/SmolVLM2-2.2B-Instruct",
        help="HuggingFace model name"
    )
    
    parser.add_argument(
        "--db-path",
        default="./data/observations.db",
        help="Path to SQLite database"
    )
    
    parser.add_argument(
        "--output-dir",
        default="./data/observations/",
        help="Directory for saving observations"
    )
    
    parser.add_argument(
        "--thumbnail-dir",
        default="./data/thumbnails/",
        help="Directory for saving thumbnails"
    )
    
    parser.add_argument(
        "--motion-threshold",
        type=float,
        default=0.15,
        help="Motion detection threshold (0.0-1.0)"
    )
    
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.5,
        help="Minimum confidence for observations (0.0-1.0)"
    )
    
    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Minimum seconds between VLM calls"
    )
    
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Duration to run in seconds (default: infinite)"
    )
    
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Dashboard port"
    )
    
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Dashboard host"
    )
    
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging level"
    )
    
    parser.add_argument(
        "--log-file",
        default=None,
        help="Log file path"
    )
    
    parser.add_argument(
        "--env-file",
        default=".env",
        help="Path to .env file"
    )
    
    return parser


def run_agent_mode(args: argparse.Namespace) -> int:
    """Run the agent mode."""
    from .agent import VisionAgent
    from .db import Database
    from .vision import VisionEngine
    
    db = Database(args.db_path)
    vision_engine = VisionEngine(
        model_name=args.model,
        use_mock=args.mock
    )
    
    agent = VisionAgent(
        db=db,
        vision_engine=vision_engine,
        motion_threshold=args.motion_threshold,
        min_confidence=args.min_confidence,
        processing_interval=args.interval,
        output_dir=args.output_dir,
        thumbnail_dir=args.thumbnail_dir
    )
    
    input_path = Path(args.input)
    
    if input_path.is_dir():
        logging.info(f"Processing image folder: {input_path}")
        agent.process_image_folder(input_path)
    else:
        try:
            source = int(args.input)
            logging.info(f"Using camera {source}")
        except ValueError:
            source = args.input
            logging.info(f"Using video file: {source}")
        
        agent.process_video_stream(source, duration=args.duration)
    
    return 0


def run_dashboard_mode(args: argparse.Namespace) -> int:
    """Run the dashboard mode."""
    from .dashboard import run_dashboard
    
    run_dashboard(
        db_path=args.db_path,
        thumbnail_dir=args.thumbnail_dir,
        host=args.host,
        port=args.port
    )
    
    return 0


def main(argv: Optional[list] = None) -> int:
    """Main entry point for the CLI."""
    env_file = ".env"
    if argv:
        for i, arg in enumerate(argv):
            if arg == "--env-file" and i + 1 < len(argv):
                env_file = argv[i + 1]
                break
            elif arg.startswith("--env-file="):
                env_file = arg.split("=", 1)[1]
                break
    
    if Path(env_file).exists():
        load_dotenv(env_file)
        logging.debug(f"Loaded environment from {env_file}")
    
    parser = create_parser()
    args = parser.parse_args(argv)
    
    if os.getenv("DB_PATH"):
        args.db_path = os.getenv("DB_PATH")
    if os.getenv("MODEL_NAME"):
        args.model = os.getenv("MODEL_NAME")
    if os.getenv("USE_MOCK_MODE", "").lower() == "true":
        args.mock = True
    if os.getenv("LOG_LEVEL"):
        args.log_level = os.getenv("LOG_LEVEL")
    if os.getenv("DASHBOARD_PORT"):
        args.port = int(os.getenv("DASHBOARD_PORT"))
    if os.getenv("DASHBOARD_HOST"):
        args.host = os.getenv("DASHBOARD_HOST")
    
    setup_logging(args.log_level, args.log_file)
    
    logger = logging.getLogger(__name__)
    logger.info(f"Starting edge-vision in {args.mode} mode")
    
    try:
        if args.mode == "agent":
            return run_agent_mode(args)
        elif args.mode == "dashboard":
            return run_dashboard_mode(args)
        else:
            logger.error(f"Unknown mode: {args.mode}")
            return 1
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
        return 0
    except Exception as e:
        logger.error(f"Error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
