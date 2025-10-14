"""Utility script to validate an OpenAI API key.

This script performs a simple request to the OpenAI REST API and reports
whether the provided API key is accepted.  It can receive the key either via
command line argument or the ``OPENAI_API_KEY`` environment variable.
"""
from __future__ import annotations

import argparse
import os
import sys
import urllib.error
import urllib.request
from http.client import HTTPResponse
from typing import Tuple

OPENAI_MODELS_ENDPOINT = "https://api.openai.com/v1/models"


def check_api_key(api_key: str, timeout: float = 10.0) -> Tuple[bool, str]:
    """Return a tuple indicating whether the key is valid and an explanatory message."""
    request = urllib.request.Request(OPENAI_MODELS_ENDPOINT)
    request.add_header("Authorization", f"Bearer {api_key}")

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return _handle_success(response)
    except urllib.error.HTTPError as err:
        if err.code == 401:
            return False, "API key rejected (HTTP 401 Unauthorized)."
        return False, f"OpenAI API returned HTTP {err.code}: {err.reason}"
    except urllib.error.URLError as err:
        return False, f"Failed to reach OpenAI API: {err.reason}"


def _handle_success(response: HTTPResponse) -> Tuple[bool, str]:
    status_code = response.getcode()
    if status_code == 200:
        return True, "API key is valid."
    return False, f"Unexpected HTTP status {status_code} received."


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--api-key",
        "-k",
        dest="api_key",
        default=os.environ.get("OPENAI_API_KEY"),
        help="OpenAI API key. If omitted, the OPENAI_API_KEY environment variable is used.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=10.0,
        help="Timeout for the HTTP request in seconds (default: 10).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])

    if not args.api_key:
        print("Error: no API key provided. Use --api-key or set OPENAI_API_KEY.", file=sys.stderr)
        return 2

    is_valid, message = check_api_key(args.api_key, timeout=args.timeout)
    print(message)
    return 0 if is_valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
