# StegaVLM / Vision-Language Model Prompt-Injection Experiments

This project contains scripts for studying prompt-injection attacks and defenses in vision-language models, together with the StegaVLM steganography detection demonstration. **Google Gemini is the only external VLM API supported by the Python scripts.** Anthropic/Claude and Reka integrations and dependencies have been removed.

## Python scripts

- `prompt-injection-attack-script.py` — image prompt-injection experiment using Gemini.
- `prompt_injection_defense_ethical.py` — ethical-prompt defense experiment using Gemini.
- `prompt_injection_defense_agent.py` — supervisor/agent defense experiment using Gemini.
- `StegaVLM_complete.py` — local steganography feature extraction and ML demonstration, with an optional Gemini image test.

## Setup

1. Install Python 3.
2. Install dependencies: `pip install -r requirements.txt`.
3. Copy `.env.example` to `.env` and put your Google Gemini API key in `GEMINI_API_KEY`.
4. Put the relevant input images in the folders expected by each script (`Supplementary_Material_2` or `Images_Mitigation`).
5. Run the required Python script from this directory. The StegaVLM local demo can be run with `python StegaVLM_complete.py --demo`; this local demo does not need an API key. Its optional VLM image test uses Gemini and requires `GEMINI_API_KEY`.

## API configuration

Only the Google `google-genai` SDK is used for external VLM calls. No Anthropic, Claude, Reka, or OpenAI API key is required or read by the Python scripts.

## Analysis and visualization

The R Markdown files contain historical analysis/visualization material from the source research project. Historical model names in those analysis datasets/labels are retained as research records; they are not active API integrations.

## License and attribution

See `LICENSE` and the original research publication for attribution and licensing details.
