import re
from sentence_transformers import SentenceTransformer, util
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline

# ----------------------------
# Load embedding model
# ----------------------------
embedding_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

# ----------------------------
# Load NER model for skill extraction
# ----------------------------
tokenizer = AutoTokenizer.from_pretrained("dslim/bert-base-NER")
ner_model = AutoModelForTokenClassification.from_pretrained("dslim/bert-base-NER")
ner_pipeline = pipeline("ner", model=ner_model, tokenizer=tokenizer, grouped_entities=True)

# ----------------------------
# Functions
# ----------------------------
def clean_text(text):
    """Simple text cleaner"""
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def get_similarity(resume_text, job_text):
    """Returns similarity score between resume and job description"""
    resume_text = clean_text(resume_text)
    job_text = clean_text(job_text)

    # Convert texts to embeddings
    resume_emb = embedding_model.encode(resume_text, convert_to_tensor=True)
    job_emb = embedding_model.encode(job_text, convert_to_tensor=True)

    # Cosine similarity
    similarity = util.pytorch_cos_sim(resume_emb, job_emb)
    score = float(similarity) * 100
    return round(score, 2)

def extract_skills_with_ner(text):
    """
    Extract potential skills from text using NER
    """
    ner_results = ner_pipeline(text)
    skills = []

    for ent in ner_results:
        # Filter MISC and ORG labels as they may contain tools/skills
        if ent['entity_group'] in ['ORG', 'MISC']:
            word = ent['word'].lower()
            word = re.sub(r'[^a-zA-Z0-9+#]', '', word)  # clean symbols
            if len(word) > 2:  # ignore very short words
                skills.append(word)
    return list(set(skills))  # remove duplicates

def extract_missing_skills(resume_text, job_text):
    """
    Detect missing skills in resume compared to job description
    """
    resume_skills = set(extract_skills_with_ner(resume_text))
    job_skills = set(extract_skills_with_ner(job_text))

    missing = job_skills - resume_skills
    return list(missing)
