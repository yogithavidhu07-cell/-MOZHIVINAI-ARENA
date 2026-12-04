# MOZHIVINAI ARENA — Voice Module

Offline voice-command recognition and parsing for the MOZHIVINAI ARENA project.

## Features

- Offline speech recognition using Vosk
- Microphone input using SoundDevice
- Fuzzy matching for supported card names and aliases
- Structured command output
- Unknown card names are not intentionally guessed
- Unit tests for command parsing

## Requirements

- Python
- A downloaded Vosk speech-recognition model
- Dependencies listed in `requirements.txt`

Install dependencies:

```bash
pip install -r requirements.txt