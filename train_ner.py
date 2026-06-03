import spacy
from spacy.training import Example
import random
import os

def create_training_data():
    # Format: (text, {"entities": [(start, end, label)]})
    TRAIN_DATA = [
        # Positive Examples (Medicines)
        ("Administer Fentanyl 10 micrograms/ml", {"entities": [(11, 19, "MEDICINE")]}),
        ("Fentanyl", {"entities": [(0, 8, "MEDICINE")]}),
        ("Give Adrenaline 0.2 ml/kg", {"entities": [(5, 15, "MEDICINE")]}),
        ("Adrenaline", {"entities": [(0, 10, "MEDICINE")]}),
        ("Start Propofol 2 mg/kg", {"entities": [(6, 14, "MEDICINE")]}),
        ("Propofol", {"entities": [(0, 8, "MEDICINE")]}),
        ("Atracurium 2.5 mg/ml", {"entities": [(0, 10, "MEDICINE")]}),
        ("Atropine 60 micrograms", {"entities": [(0, 8, "MEDICINE")]}),
        ("Naloxone 200 mcg", {"entities": [(0, 8, "MEDICINE")]}),
        ("Neostigmine/Glycopyrolate", {"entities": [(0, 25, "MEDICINE")]}),
        ("Sodium Bicarbonate", {"entities": [(0, 18, "MEDICINE")]}),
        ("Glucose 2.5 ml", {"entities": [(0, 7, "MEDICINE")]}),
        ("Hydrocortisone 2.5 mg/kg", {"entities": [(0, 14, "MEDICINE")]}),
        ("Phenobarbital", {"entities": [(0, 13, "MEDICINE")]}),
        ("Dinoprostone 300 mcg", {"entities": [(0, 12, "MEDICINE")]}),
        ("Morphine 50 mcg/ml", {"entities": [(0, 8, "MEDICINE")]}),
        ("Heparin 50 units", {"entities": [(0, 7, "MEDICINE")]}),
        ("Dopamine 60 mg", {"entities": [(0, 8, "MEDICINE")]}),
        ("Dobutamine 60mg In 50 ml total", {"entities": [(0, 10, "MEDICINE")]}),
        ("Noradrenaline 20 micrograms/", {"entities": [(0, 13, "MEDICINE")]}),
        ("Vasopressin 10 units in 50 ml total", {"entities": [(0, 11, "MEDICINE")]}),
        ("(Argipressin) 10 units in 50 ml total", {"entities": [(1, 12, "MEDICINE")]}),
        ("Milrinone 200 micrograms/", {"entities": [(0, 9, "MEDICINE")]}),
        ("Glucose 10%", {"entities": [(0, 11, "MEDICINE")]}),
        ("Sodium Bicarbonate 4.2%", {"entities": [(0, 23, "MEDICINE")]}),
        ("Rocuronium", {"entities": [(0, 10, "MEDICINE")]}),
        ("Ketamine", {"entities": [(0, 8, "MEDICINE")]}),
        ("Paracetamol", {"entities": [(0, 11, "MEDICINE")]}),
        ("Calcium Gluconate 10%", {"entities": [(0, 17, "MEDICINE")]}),
        ("Lorazepam", {"entities": [(0, 9, "MEDICINE")]}),
        ("Mannitol 20%", {"entities": [(0, 8, "MEDICINE")]}),
        ("Amiodarone (for cardiac arrest)", {"entities": [(0, 10, "MEDICINE")]}),
        ("Sugammadex", {"entities": [(0, 10, "MEDICINE")]}),
        ("Thiopentone", {"entities": [(0, 11, "MEDICINE")]}),
        
        # Negative Examples (Headers, non-medicines that were causing issues)
        ("Name:", {"entities": []}),
        ("DOB", {"entities": []}),
        ("NHS No.", {"entities": []}),
        ("UAC", {"entities": []}),
        ("CGA", {"entities": []}),
        ("Lip", {"entities": []}),
        ("Term", {"entities": []}),
        ("Day", {"entities": []}),
        ("mmol/L", {"entities": []}),
        ("Half correction", {"entities": []}),
        ("Full correction", {"entities": []}),
        ("Embrace", {"entities": []}),
        ("NHS", {"entities": []}),
        ("Age:", {"entities": []}),
        ("Corrected gestational age:", {"entities": []}),
        ("Embrace number:", {"entities": []}),
        ("Date / Time", {"entities": []}),
        ("Infusion fluid", {"entities": []}),
        ("REVERSAL AGENTS", {"entities": []}),
        ("emergency opiod overdose", {"entities": []}),
        ("MISCELLANEOUS", {"entities": []}),
        ("DILUTE", {"entities": []}),
        ("CONCENTRATED", {"entities": []}),
        ("Vasoactive agents", {"entities": []}),
        ("Concentration", {"entities": []}),
        ("Ideally CENTRAL", {"entities": []}),
        ("CENTRAL", {"entities": []}),
        ("PERIPHERAL", {"entities": []}),
        ("Amount in 50ml", {"entities": []}),
        ("Amount in 20ml", {"entities": []}),
        ("Strength", {"entities": []}),
        ("Double", {"entities": []}),
        ("Dose range", {"entities": []}),
        ("Date/time", {"entities": []}),
        ("signature", {"entities": []}),
        ("Batch No.", {"entities": []}),
        ("Weight", {"entities": []}),
        ("Description", {"entities": []}),
        ("ALLERGY", {"entities": []}),
        ("Patient name", {"entities": []}),
        ("Drug", {"entities": []}),
        ("Route", {"entities": []}),
        ("INDUCTION AGENTS", {"entities": []}),
        ("Length", {"entities": []}),
        ("Straight", {"entities": []}),
        ("Fluid", {"entities": []}),
        ("Birth", {"entities": []}),
        ("Sheffield Children", {"entities": []}),
        ("Neonatal Prescription Chart", {"entities": []}),
        ("Trust", {"entities": []}),
        ("Unconfirmed", {"entities": []}),
        ("Signature", {"entities": []}),
        ("Batch", {"entities": []}),
        ("Prescribers", {"entities": []}),
        ("Umbilical", {"entities": []}),
        ("-", {"entities": []}),
        ("6", {"entities": []}),
        ("7", {"entities": []}),
        ("T6 -", {"entities": []}),
        ("- L5", {"entities": []}),
        ("ml/kg", {"entities": []}),
        ("<", {"entities": []}),
        (">", {"entities": []}),
        ("=", {"entities": []}),
        ("Trust", {"entities": []}),
        ("Prescriber", {"entities": []}),
        ("signa-", {"entities": []})
    ]
    return TRAIN_DATA

def train_spacy_ner(model_output_dir="custom_med_ner", iterations=40):
    train_data = create_training_data()
    
    # Shuffle for train/validation split
    random.seed(42)
    random.shuffle(train_data)
    split_idx = int(len(train_data) * 0.8)
    train_set = train_data[:split_idx]
    val_set = train_data[split_idx:]

    print("Initializing blank 'en' model...")
    nlp = spacy.blank("en")
    
    print("Setting up NER pipeline...")
    if "ner" not in nlp.pipe_names:
        ner = nlp.add_pipe("ner", last=True)
    else:
        ner = nlp.get_pipe("ner")
        
    for _, annotations in train_data:
        for ent in annotations.get("entities"):
            ner.add_label(ent[2])
            
    # Disable other pipelines if any
    other_pipes = [pipe for pipe in nlp.pipe_names if pipe != "ner"]
    with nlp.disable_pipes(*other_pipes):
        optimizer = nlp.begin_training()
        for itn in range(iterations):
            random.shuffle(train_set)
            losses = {}
            for text, annotations in train_set:
                doc = nlp.make_doc(text)
                example = Example.from_dict(doc, annotations)
                nlp.update([example], drop=0.35, sgd=optimizer, losses=losses)
            # print(f"Iteration {itn + 1}/{iterations} - Losses: {losses}")
            
    print("\n--- Validation ---")
    correct = 0
    for text, annotations in val_set:
        doc = nlp(text)
        pred_ents = [(ent.start_char, ent.end_char, ent.label_) for ent in doc.ents]
        true_ents = annotations.get("entities", [])
        
        # Sort them to compare easily
        pred_ents.sort()
        true_ents.sort()
        
        is_correct = pred_ents == true_ents
        if is_correct:
            correct += 1
        print(f"Text: '{text}'")
        print(f"  True: {true_ents}")
        print(f"  Pred: {pred_ents}")
        print(f"  Result: {'CORRECT' if is_correct else 'INCORRECT'}")
        
    print(f"\nValidation Accuracy: {correct}/{len(val_set)} ({correct/len(val_set)*100:.2f}%)")
    
    # Extra hard-coded test
    print("\n--- Testing problematic examples ---")
    tests = ["Concentration", "Ideally CENTRAL", "Fentanyl 5mcg", "Embrace number:", "Start Propofol now"]
    for text in tests:
        doc = nlp(text)
        ents = [(ent.text, ent.label_) for ent in doc.ents]
        print(f"'{text}' -> {ents}")

    print(f"\nSaving model to {model_output_dir}")
    if not os.path.exists(model_output_dir):
        os.makedirs(model_output_dir)
    nlp.to_disk(model_output_dir)
    print("Model saved successfully.")

if __name__ == "__main__":
    train_spacy_ner()
