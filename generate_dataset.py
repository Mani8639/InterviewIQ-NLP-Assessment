import pandas as pd
import random

questions = {
    "What is overfitting?": {
        "high": "Overfitting occurs when a model learns noise and specific patterns in training data, leading to poor generalization on unseen data. It can be reduced using regularization and cross-validation.",
        "medium": "Overfitting happens when model performs well on training data but poorly on test data.",
        "low": "Overfitting means the model is wrong."
    },
    "Explain p-value.": {
        "high": "P-value is the probability of obtaining results at least as extreme as observed assuming the null hypothesis is true. It helps determine statistical significance.",
        "medium": "P-value tells probability under null hypothesis.",
        "low": "P-value is some statistical value."
    },
    "What is gradient descent?": {
        "high": "Gradient descent is an iterative optimization algorithm that minimizes loss by updating parameters in direction of negative gradient.",
        "medium": "Gradient descent reduces error step by step.",
        "low": "It decreases loss."
    },
    "What is TF-IDF?": {
        "high": "TF-IDF is a statistical measure that evaluates importance of a word in a document relative to corpus by combining term frequency and inverse document frequency.",
        "medium": "TF-IDF measures word importance.",
        "low": "It counts words."
    }
}

rows = []

def score_answer(level):
    if level == "high":
        tech = random.randint(3,4)
        depth = random.randint(2,3)
        clarity = random.randint(1,2)
        keyword = 1
        grammar = random.randint(1,2)
        confidence = random.randint(1,2)
    elif level == "medium":
        tech = random.randint(2,3)
        depth = random.randint(1,2)
        clarity = random.randint(1,2)
        keyword = random.randint(0,1)
        grammar = random.randint(1,2)
        confidence = random.randint(0,1)
    else:
        tech = random.randint(0,1)
        depth = random.randint(0,1)
        clarity = random.randint(0,1)
        keyword = 0
        grammar = random.randint(0,1)
        confidence = 0
    
    total = tech + depth + clarity + keyword + grammar + confidence
    
    if total <= 5:
        label = "Low"
    elif total <= 10:
        label = "Medium"
    else:
        label = "High"
    
    return tech, depth, clarity, keyword, grammar, confidence, total, label

for q, levels in questions.items():
    for level, answer in levels.items():
        for _ in range(20):
            scores = score_answer(level)
            rows.append([q, answer] + list(scores))

columns = [
    "question",
    "answer",
    "technical_score",
    "depth_score",
    "clarity_score",
    "keyword_score",
    "grammar_score",
    "confidence_score",
    "total_score",
    "label"
]

df = pd.DataFrame(rows, columns=columns)
df.to_csv("data/interview_dataset.csv", index=False)

print("Dataset generated successfully!")