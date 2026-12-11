from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import random

app = FastAPI()

class PolicyClause(BaseModel):
    text: str

# In a real deployment, you would load your trained model here:
# model = load_model('model.pkl')
# vectorizer = load_model('tfidf.pkl')

@app.post("/api/predict")
async def predict_category(clause: PolicyClause):
    # Dummy implementation representing a trained model's prediction
    categories = [
        "First Party Collection/Use",
        "Third Party Sharing/Collection",
        "Data Security",
        "Data Retention",
        "User Access, Edit and Deletion",
        "Policy Change"
    ]
    
    # Normally: 
    # features = vectorizer.transform([clause.text])
    # pred = model.predict(features)[0]
    
    pred = random.choice(categories)
    return {"category": pred}

@app.get("/", response_class=HTMLResponse)
async def serve_index():
    with open("public/index.html", "r") as f:
        return f.read()
