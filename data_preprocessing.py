import os
import csv
import glob
from bs4 import BeautifulSoup

def clean_html_segment(html_segment):
    """Removes HTML tags and returns clean text."""
    soup = BeautifulSoup(html_segment, "html.parser")
    text = soup.get_text(separator=" ", strip=True)
    return text

def create_dataset():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    opp_dir = os.path.join(base_dir, "OPP-115")
    annotations_dir = os.path.join(opp_dir, "annotations")
    policies_dir = os.path.join(opp_dir, "sanitized_policies")
    
    output_file = os.path.join(base_dir, "privacy_policy_dataset.csv")
    
    # Store policy texts: { policy_id: { segment_id: text } }
    policy_texts = {}
    
    print("Loading sanitized policies...")
    for policy_file in glob.glob(os.path.join(policies_dir, "*.html")):
        filename = os.path.basename(policy_file)
        policy_id = filename.split('_')[0]
        
        with open(policy_file, 'r', encoding='utf-8') as f:
            content = f.read()
            
        # Segments are separated by '|||'
        segments = content.split("|||")
        policy_texts[policy_id] = {}
        for i, segment in enumerate(segments):
            clean_text = clean_html_segment(segment)
            if clean_text:
                policy_texts[policy_id][str(i)] = clean_text

    print("Parsing annotations and building dataset...")
    
    dataset_rows = []
    # To avoid duplicate rows (multiple annotators might annotate the same segment with the same category)
    seen = set()
    
    for ann_file in glob.glob(os.path.join(annotations_dir, "*.csv")):
        ann_filename = os.path.basename(ann_file)
        policy_id = ann_filename.split('_')[0]
        with open(ann_file, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) < 6:
                    continue
                # Segment ID is still row[4], Category is row[5]
                segment_id = row[4]
                category = row[5]
                
                # We only want specific categories or all valid ones
                # We exclude "Other" to keep the dataset focused on specific practices
                if category.lower() == "other":
                    continue
                
                text_clause = policy_texts.get(policy_id, {}).get(segment_id, "")
                
                if text_clause:
                    import nltk
                    try:
                        nltk.data.find('tokenizers/punkt')
                    except LookupError:
                        nltk.download('punkt')
                    
                    sentences = nltk.sent_tokenize(text_clause)
                    for sent_idx, sentence in enumerate(sentences):
                        if len(sentence.split()) > 3: # Ignore very short clauses
                            # Signature at sentence level to avoid duplicate annotator labels for same sentence
                            sig = f"{policy_id}_{segment_id}_{sent_idx}_{category}"
                            if sig not in seen:
                                seen.add(sig)
                                dataset_rows.append([sentence, category])
                        
    print(f"Total unique samples extracted: {len(dataset_rows)}")
    
    print("Writing to CSV...")
    with open(output_file, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["text", "category"])
        writer.writerows(dataset_rows)
        
    print(f"Dataset successfully created at: {output_file}")

if __name__ == "__main__":
    create_dataset()
