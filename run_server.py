"""Runner for the FastAPI backend server."""

import argparse
import uvicorn

def main():
    parser = argparse.ArgumentParser(description="Start the Chunk-Level Language Attribution Backend Server")
    parser.add_argument("--host", default="127.0.0.1", help="Host address to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind (default: 8000)")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    args = parser.parse_args()

    print(f"Starting API server on http://{args.host}:{args.port}")
    uvicorn.run("src.api:app", host=args.host, port=args.port, reload=args.reload)

if __name__ == "__main__":
    main()
