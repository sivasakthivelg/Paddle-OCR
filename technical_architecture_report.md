# Regulatory OCR API: Technical Architecture and Documentation

## 1. System Overview

The **Regulatory OCR API** is a FastAPI-based web application designed to extract structured text and medical named entities from regulatory documents, such as pediatric and neonatal drug charts. The system leverages OCR technology (PaddleOCR) to read text from PDFs or images and applies Natural Language Processing (NLP) models (spaCy) to parse out critical medical information like drug names, dosages, and administration rules.

### Core Objectives
- **Text Extraction:** Extract raw text segments and bounding boxes from uploaded clinical documents.
- **Named Entity Recognition (NER):** Identify medical entities (e.g., MEDICINE names like "Fentanyl", "Propofol") while ignoring non-clinical structural terms (e.g., "Batch No.", "Signature").
- **Structured Output:** Provide parsed regulatory rules in a clean, queryable JSON format.

---

## 2. Architecture & Components

The application architecture is modular, splitting responsibilities between text extraction, NLP inference, and API routing.

### 2.1 Backend Framework
- **FastAPI:** Used to build a high-performance asynchronous REST API.
- **Uvicorn:** ASGI server used to serve the FastAPI application locally on port 8000.

### 2.2 Extraction Pipeline (`RegulatoryExtractor`)
Defined primarily in `extraction.ipynb` (which is imported seamlessly into the application using `ipynb.fs.full`), the extraction pipeline consists of:
- **PaddleOCR:** Utilized for detecting and recognizing text regions within the documents.
- **spaCy:** Used for the Named Entity Recognition (NER) stage to classify recognized text strings into clinical entities.

### 2.3 Named Entity Recognition (NER) Models
The system operates using two configurable NER models:
1. **Clinical Model:** A baseline model optimized for general clinical text extraction.
2. **Custom Model:** A specialized spaCy model trained locally (`train_ner.py`) on specific neonatal/pediatric drug vocabularies and negative structural examples to minimize false positives.

### 2.4 Data Storage
- **`structured_rules.json`**: Acts as a lightweight persistence layer for the most recently extracted rules.

---

## 3. API Endpoints Documentation

The application exposes several endpoints for interaction, extraction, and maintenance.

### 3.1 Frontend & Health Checks

#### `GET /`
- **Description:** Serves the main frontend interface (`index.html`).
- **Response:** HTML file content.

#### `GET /api/health`
- **Description:** Basic health check to ensure the API is running.
- **Response:** `{"status": "ok", "message": "API is available"}`

### 3.2 Data Retrieval & Extraction

#### `GET /api/rules`
- **Description:** Retrieves the latest structured rules cached in the system.
- **Response:** Returns the parsed content from `structured_rules.json`.

#### `POST /api/extract`
- **Description:** Upload a document (PDF/Image) to extract text and medical rules dynamically.
- **Payload (Form-Data):** 
  - `file`: The document file.
  - `model` (Optional, string): The spaCy model to use (`"clinical"` or `"custom"`). Defaults to `"clinical"`.
- **Behavior:** Saves the file temporarily, runs OCR, parses rules, saves them to `structured_rules.json`, and cleans up the temporary file.
- **Response:** `{"status": "success", "data": {"rules": [...]}}`

#### `POST /api/extract_path`
- **Description:** Extract rules from a document already residing on the server.
- **Payload (JSON):** `{"path": "relative/path/to/file.pdf"}`
- **Response:** `{"status": "success", "data": {"rules": [...]}}`

### 3.3 Utility & Maintenance

#### `POST /api/train`
- **Description:** Triggers the training of the custom NER model based on the hardcoded training data in `train_ner.py`.
- **Behavior:** Trains a custom `spacy.blank("en")` model for 20 iterations and outputs it to the `custom_med_ner` directory.
- **Response:** `{"status": "success", "message": "Model trained successfully."}`

#### `GET /api/test_speed`
- **Description:** Runs a diagnostic profiling script (`test_speed.py`) to measure the performance of OCR initialization, PaddleOCR extraction, and NER parsing times.
- **Behavior:** Logs performance metrics to the server console.
- **Response:** `{"status": "success", "message": "Diagnostic completed. Check server logs."}`

---

## 4. Key Files and Scripts

- **`app.py`**: The main FastAPI application file handling all API routing and middleware (CORS) configurations.
- **`train_ner.py`**: Contains the training loop, positive (medical) and negative (non-medical) training examples, and logic to export the `custom_med_ner` spaCy model.
- **`test_speed.py`**: Diagnostic utility for benchmarking system bottlenecks.
- **`extraction.ipynb`**: Contains the core `RegulatoryExtractor` class. Using a Jupyter Notebook as a source module requires the `ipynb` import hook.
- **`index.html`**: A web frontend for users to interact with the API directly from their browser.
