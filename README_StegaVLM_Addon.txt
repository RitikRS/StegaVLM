StegaVLM ADD-ON (Gemini API edition)

FAST START
1. Install Python 3.9+.
2. Install dependencies: pip install -r requirements_stegavlm.txt
3. Run the local demo: python StegaVLM_complete.py --demo
4. Results are saved in results/model_metrics.csv and results/detailed_results.json.

OPTIONAL GEMINI VISION TEST
1. Create a Gemini API key in Google AI Studio.
2. Set GEMINI_API_KEY in your environment or in a local .env file.
3. Run: python StegaVLM_complete.py --data dataset --vlm-image dataset/stego/example.png
   Optional model override: --vlm-model gemini-3.8-flash

The local --demo pipeline does not call Gemini and does not need an API key.
The Gemini Vision test is a separate optional experiment and uses the internet/API.

The original research scripts now use Gemini in place of the former GPT provider option.
Claude and Reka integrations are retained. Their own keys are still required if those
providers are selected. Set GEMINI_API_KEY in a .env file in the project root.
Never commit .env or share your API key.

SCOPE / LIMITATIONS
The add-on includes controlled LSB embedding, image-statistical/LSB/DCT feature extraction,
Logistic Regression and Random Forest classification, CSV/JSON evaluation, optional OCR,
and an optional Gemini image-response test with an instruction-isolation prompt. Synthetic
demo results are not real-world detection performance. DCT is a feature extractor, not a
DCT-domain embedding implementation. OCR also requires the Tesseract application.
