import pandas as pd
import spacy
import wikipedia
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sentence_transformers import SentenceTransformer, util
from transformers import pipeline
import requests
import easyocr
from PIL import Image
from serpapi import GoogleSearch

# ---------------- LOAD MODELS ---------------- #

nli_model = pipeline("text-classification", model="facebook/bart-large-mnli")

fake = pd.read_csv("Fake.csv")
true = pd.read_csv("True.csv")

fake["label"] = 0
true["label"] = 1

data = pd.concat([fake, true])

X = data["text"]
y = data["label"]

vectorizer = TfidfVectorizer(stop_words="english")
X_vector = vectorizer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_vector, y, test_size=0.2, random_state=42
)

model = LogisticRegression()
model.fit(X_train, y_train)

print("Model Trained")

nlp = spacy.load("en_core_web_sm")
similarity_model = SentenceTransformer('all-MiniLM-L6-v2')

# 🔥 OCR MODEL
ocr_reader = easyocr.Reader(['en'])

# ---------------- FUNCTIONS ---------------- #

def predict_news(news):
    news_vector = vectorizer.transform([news])
    prediction = model.predict(news_vector)
    return "Fake" if prediction[0] == 0 else "Real"

def extract_entities(text):
    doc = nlp(text)

    important_labels = {"PERSON", "ORG", "GPE", "EVENT", "DATE"}
    entities = []

    # 🔥 Named entities
    for ent in doc.ents:
        if ent.label_ in important_labels and len(ent.text) > 2:
            entities.append(ent.text.strip())

    # 🔥 ADD noun phrases (VERY IMPORTANT)
    for chunk in doc.noun_chunks:
        chunk_text = chunk.text.strip()

        if len(chunk_text) > 3 and chunk_text.lower() not in entities:
            entities.append(chunk_text)

    # 🔥 remove duplicates
    entities = list(dict.fromkeys(entities))

    # 🔥 fallback
    if not entities:
        words = text.split()
        entities = [w for w in words if len(w) > 4][:3]

    return entities

    # 🔥 remove duplicates + preserve order
    seen = set()
    final_entities = []
    for e in entities:
        if e.lower() not in seen:
            seen.add(e.lower())
            final_entities.append(e)

    # 🔥 fallback (VERY IMPORTANT)
    if not final_entities:
        words = text.split()
        final_entities = [w for w in words if len(w) > 4][:3]

    return final_entities

def get_wikipedia_info(query):
    try:
        results = wikipedia.search(query)

        if not results:
            return "No info found"

        for result in results[:5]:
            try:
                summary = wikipedia.summary(result, sentences=2)
                if "Iran" in summary or "India" in summary:
                    return summary
            except:
                continue

        return "No reliable info found"

    except:
        return "No info found"
    
    # ---------------- OCR FUNCTION ---------------- #

def extract_text_from_image(image):
    try:
        result = ocr_reader.readtext(image)

        # extract only text
        text = " ".join([item[1] for item in result])

        return text.strip()

    except Exception as e:
        print("OCR ERROR:", e)
        return ""

def clean_ocr_text(text):
    import re

    # remove line breaks
    text = text.replace("\n", " ")

    # remove extra spaces
    text = re.sub(r"\s+", " ", text)

    # remove weird characters
    text = re.sub(r"[^\w\s.,!?]", "", text)

    return text.strip()
# ---------------- NEWS API ---------------- #

NEWS_API_KEY = "914d7cd7eef040b394c062614024d297"

def get_news_info(query):
    url = f"https://newsapi.org/v2/everything?q={query}&apiKey={NEWS_API_KEY}"

    headers = {"User-Agent": "Mozilla/5.0"}

    try:
        response = requests.get(url, headers=headers)
        data = response.json()

        articles = data.get("articles", [])

        if not articles:
            return "⚠️ No relevant news found from NewsAPI"

        texts = []

        for article in articles[:3]:
            title = article.get("title", "")
            description = article.get("description", "")

            if title:
                texts.append(f"{title}. {description}")

        return " ".join(texts)

    except Exception as e:
        return "⚠️ News API error"

# ---------------- SERPAPI ---------------- #

SERP_API_KEY = "403645b9032c7acc5dd3acb1820e113a795487115585c9b5afa4d58ddef7cc53"

def get_serpapi_results(query):
    params = {
        "engine": "google_news",
        "q": query,
        "api_key": SERP_API_KEY,
        "num": 5
    }

    links = []
    texts = []

    try:
        search = GoogleSearch(params)
        results = search.get_dict()

        articles = results.get("news_results", [])

        for res in articles[:3]:
            title = res.get("title", "")
            snippet = res.get("snippet", "") or title
            link = res.get("link", "")

            links.append(link)
            texts.append(f"{title}. {snippet}")

        return links, " ".join(texts)

    except:
        return [], "No SERP results found"

# ---------------- AI LOGIC ---------------- #

def check_similarity(claim, evidence):
    claim_emb = similarity_model.encode(claim, convert_to_tensor=True)
    evidence_emb = similarity_model.encode(evidence, convert_to_tensor=True)
    score = util.cos_sim(claim_emb, evidence_emb)
    return score.item()

def verify_claim(claim, evidence):
    result = nli_model(f"{claim} </s> {evidence}")
    return result[0]['label'], result[0]['score']

# ---------------- FINAL PIPELINE ---------------- #
def final_prediction(news):

    ml_result = predict_news(news)
    entities = extract_entities(news)

    # ---------------- QUERY ---------------- #
    wiki_query = news
    news_query = news + " breaking news"
    serp_query = news + " news"

    # ---------------- EVIDENCE ---------------- #
    wiki_text = get_wikipedia_info(wiki_query)
    news_text = get_news_info(news_query)
    serp_links, serp_text = get_serpapi_results(serp_query)

    # ---------------- CLEAN ---------------- #
    if "No info" in wiki_text or len(wiki_text) < 40:
        wiki_text = ""

    if "No news found" in news_text:
        news_text = ""

    # ---------------- 🔥 BEST EVIDENCE SELECTION ---------------- #
    evidence_sources = []

    if serp_text.strip():
        evidence_sources.append(serp_text)

    if news_text.strip():
        evidence_sources.append(news_text)

    if wiki_text.strip():
        evidence_sources.append(wiki_text)

    # 🚨 No data
    if not evidence_sources:
        return {
            "ML Prediction": ml_result,
            "Entities": entities,
            "Search Query": serp_query,
            "Similarity Score": 0,
            "NLI Result": "No Data",
            "Confidence": 0,
            "Wikipedia Evidence": wiki_text,
            "News Evidence": news_text,
            "Top Articles": serp_links,
            "Final Result": "No Data Found ❌",
            "Best Evidence": ""
        }

    # ---------------- 🔥 PICK BEST EVIDENCE ---------------- #
    best_evidence = ""
    best_score = 0

    for text in evidence_sources:
        score = check_similarity(news, text)
        if score > best_score:
            best_score = score
            best_evidence = text

    # ---------------- 🔥 EXTRACT BEST SENTENCE ---------------- #
    sentences = best_evidence.split(".")
    best_sentence = ""
    best_sentence_score = 0

    for sent in sentences:
        if len(sent.strip()) < 20:
            continue
        score = check_similarity(news, sent)
        if score > best_sentence_score:
            best_sentence_score = score
            best_sentence = sent.strip()

    # ---------------- ANALYSIS ---------------- #
    similarity = best_score
    label, confidence = verify_claim(news, best_evidence)

    # ---------------- 🔥 FINAL DECISION ---------------- #
    if label == "ENTAILMENT" and confidence > 0.75:
        final = "Real News ✅"

    elif label == "CONTRADICTION" and confidence > 0.75:
        final = "Fake News ❌"

    else:
        if similarity > 0.7:
            final = "Real News ✅"

        elif similarity > 0.55:
            final = "Likely Real News 🟡"

        elif similarity < 0.35:
            final = "Likely Fake News 🔴"

        else:
            final = "Not Enough Info ⚠️"

    # ---------------- RETURN ---------------- #
    return {
        "ML Prediction": ml_result,
        "Entities": entities,
        "Search Query": serp_query,
        "Similarity Score": round(similarity, 3),
        "NLI Result": label,
        "Confidence": round(confidence, 3),
        "Wikipedia Evidence": wiki_text,
        "News Evidence": news_text,
        "Top Articles": serp_links,
        "Best Evidence": best_sentence,   # 🔥 NEW FEATURE
        "Final Result": final
    }