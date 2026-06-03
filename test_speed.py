import time
import logging
from ipynb.fs.full.extraction import RegulatoryExtractor

def run_diagnostic():
    target_file = "Neonatal-Drug-Chart.pdf"
    
    logging.info("--- Starting Speed Diagnostic ---")
    
    # 1. Measure Extractor Initialization
    t0 = time.time()
    extractor = RegulatoryExtractor()
    t1 = time.time()
    logging.info(f"Extractor initialized in {t1 - t0:.2f} seconds.")
    
    # 2. Measure PDF Extraction (PaddleOCR)
    logging.info(f"Running extract_text on '{target_file}'...")
    t2 = time.time()
    raw_ocr_data = extractor.extract_text(target_file)
    t3 = time.time()
    logging.info(f"Text extraction completed in {t3 - t2:.2f} seconds. Extracted {len(raw_ocr_data)} text boxes.")
    
    # 3. Measure Rule Parsing with Clinical NER
    logging.info("Running parse_structured_rules (Clinical NER)...")
    t4 = time.time()
    rules_clinical = extractor.parse_structured_rules(raw_ocr_data, spacy_model="clinical")
    t5 = time.time()
    logging.info(f"Clinical parsing completed in {t5 - t4:.2f} seconds. Found {len(rules_clinical)} rules.")
    
    # 4. Measure Rule Parsing with Custom NER
    logging.info("Running parse_structured_rules (Custom NER)...")
    t6 = time.time()
    rules_custom = extractor.parse_structured_rules(raw_ocr_data, spacy_model="custom")
    t7 = time.time()
    logging.info(f"Custom parsing completed in {t7 - t6:.2f} seconds. Found {len(rules_custom)} rules.")





from train_ner import train_spacy_ner

if __name__ == '__main__':
    run_diagnostic()
