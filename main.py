from flask import Flask, render_template, url_for, request, jsonify, session
import pickle
import numpy as np
import pandas as pd
import random
import time
import json
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(BASE_DIR, "questions.json"), "r", encoding="utf-8") as f:
    ALL_QUESTIONS = json.load(f)
with open(os.path.join(BASE_DIR, "careers.json"), "r", encoding="utf-8") as f:
    careers = json.load(f)
with open(os.path.join(BASE_DIR, "career_personality_requirements.json")) as f:
    career_requirements = json.load(f)



app = Flask(__name__)
app.secret_key = "your_secret_key"
with open(os.path.join(BASE_DIR, "gmm.pkl"), "rb") as f:
    gmm = pickle.load(f)

with open(os.path.join(BASE_DIR, "scaler.pkl"), "rb") as f:
    scaler = pickle.load(f)



labels = ["EXT", "OPN", "AGR", "CSN", "EST"]

@app.route('/')
def home():
    return "CraftYourPath backend is running!"
@app.route('/quiz')
def quiz():
    return render_template('Quiz.html')
@app.route('/open')
def open():
    return render_template('open.html')
@app.route('/conscientioussness')
def conscientioussness():
    return render_template('conscientioussness.html')
@app.route('/extraversion')
def extraversion():
    return render_template('extraversion.html')
@app.route('/agreeable')
def agreeable():
    return render_template('agreeable.html')
@app.route('/neuroticism')
def neuroticism():
    return render_template('neuroticism.html')
@app.route('/aviation')
def aviation():
    return render_template('aviation.html')

@app.route('/philosophy')
def philosophy():
    return render_template('philosophy.html')

@app.route('/law')
def law():
    return render_template('law.html')

@app.route('/design')
def design():
    return render_template('design.html')

@app.route('/art')
def art():
    return render_template('art.html')

@app.route('/EVENTMANAGEMENT')
def EVENTMANAGEMENT():
    return render_template('EVENTMANAGEMENT.html')

@app.route('/tourism')
def tourism():
    return render_template('tourism.html')

@app.route('/marketing')
def marketing():
    return render_template('marketing.html')

@app.route('/teaching')
def teaching():
    return render_template('teaching.html')

@app.route('/law2')
def law2():
    return render_template('law.html')

@app.route('/nursing')
def nursing():
    return render_template('nursing.html')

@app.route('/psych')
def psych():
    return render_template('psych.html')

@app.route('/surgeon')
def surgeon():
    return render_template('surgeon.html')

@app.route('/psych1')
def psych1():
    return render_template('psych.html')

@app.route('/law3')
def law3():
    return render_template('law.html')

@app.route('/yoga')
def yoga():
    return render_template('yoga.html')

@app.route('/design1')
def design1():
    return render_template('design.html')

@app.route('/art1')
def art1():
    return render_template('art.html')

@app.route('/conscient')
def conscient():
    return render_template('conscient.html')

@app.route('/surveyor')
def surveyor():
    return render_template('surveyor.html')

@app.route('/financialanalyst')
def financialanalyst():
    return render_template('financialanalyst.html')

@app.route('/itmanager')
def itmanager():
    return render_template('itmanager.html')

@app.route('/managementconsultant')
def managementconsultant():
    return render_template('managementconsultant.html')

@app.route('/writer')
def writer():
    return render_template('writer.html')

@app.route('/clinicalpsychologist')
def clinicalpsychologist():
    return render_template('clinicalpsychologist.html')

@app.route('/nutritionist')
def nutritionist():
    return render_template('nutritionist.html')


@app.route('/veterinarian')
def veterinarian():
    return render_template('veterinarian.html')


@app.route('/kindergarden')
def kindergarden():
    return render_template('kindergarden.html')


@app.route('/socialworker')
def socialworker():
    return render_template('socialworker.html')


@app.route('/pharmist')
def pharmist():
    return render_template('pharmist.html')

@app.route('/career/<career_name>')
def career(career_name):
    normalized_name = career_name.replace('-', ' ').lower()
    if normalized_name in careers:
        return render_template('career.html', career=careers[normalized_name], career_name=normalized_name.title())
    return "Career not found", 404


# iq test.py
@app.route('/iq', methods=['GET', 'POST'])
def iq_quiz():
    # Start quiz
    if request.method == 'GET':
        questions = ALL_QUESTIONS.copy()
        random.shuffle(questions)

        session['questions'] = questions
        session['score'] = 0
        session['q_no'] = 0

        q = questions[0]
        return render_template(
            'iq.html',
            question=q['question'],
            options=q['options'],
            score=0,
            question_number=0
        )
        # Handle answer
    answer = request.form.get('answer')
    q_no = session['q_no']
    questions = session['questions']

    if answer == questions[q_no]['answer']:
        session['score'] += 1

    session['q_no'] += 1
    q_no = session['q_no']

    # More questions
    if q_no < len(questions):
        q = questions[q_no]
        return render_template(
            'iq.html',
            question=q['question'],
            options=q['options'],
            score=session['score'],
            question_number=q_no
        )

    # Quiz finished → show numeric score
    total = len(questions)
    score = session['score']
    percentage = round((score / total) * 100, 2)

    return render_template(
        'iq.html',
        final_score=score,
        total=total,
        percentage=percentage
    )



#skill analyzer

skill_recommendations = {
    "EXT": [
        "Public speaking",
        "Client interaction",
        "Leadership skills"
    ],
    "OPN": [
        "Creative thinking",
        "Problem solving",
        "Research skills"
    ],
    "CSN": [
        "Time management",
        "Planning & organization",
        "Attention to detail"
    ],
    "AGR": [
        "Teamwork",
        "Empathy",
        "Negotiation skills"
    ],
    "EST": [
        "Stress management",
        "Decision making under pressure",
        "Emotional regulation"
    ]
}

@app.route('/skillgap')
def skillgap():
    return render_template(
        'skillgap.html',
        careers=career_requirements.keys()
    )
@app.route('/analyze_skills', methods=['POST'])
def analyze_skills():
    data = request.json

    career = data.get("career")
    user_personality = data.get("personality", {})

    required_personality = career_requirements.get(career, {})

    gaps = {}
    recommended_skills = set()

    for trait, required_value in required_personality.items():
        user_value = user_personality.get(trait, 0)

        if user_value < required_value:
            gaps[trait] = required_value - user_value
            recommended_skills.update(skill_recommendations[trait])

    return jsonify({
        "career": career,
        "personality_gaps": gaps,
        "recommended_skills": list(recommended_skills)
    })

#chatbot
@app.route("/chatbot")
def chatbot():
    session.clear()  # Reset session on page load
    return render_template("chatbot.html")

@app.route("/chat", methods=["POST"])
def chat():
    user_input = request.json.get("user_input", "").strip().lower()
    response = {"message": "", "end_conversation": False}

    if "current_state" not in session:
        session["current_state"] = "ask_career"

    if session["current_state"] == "ask_career":
        if user_input in careers:
            session["selected_career"] = user_input
            session["current_state"] = "provide_details"
            response["message"] = (
                f"Great! You selected <b>{user_input.title()}</b>.<br>"
                "What would you like to know?<br>"
                "(education, skills, certifications, job_roles, salary_range)"
            )
        else:
            response["message"] = "Career not found. Please enter a valid career."

    elif session["current_state"] == "provide_details":
        if user_input == "exit":
            response["message"] = "Thank you for using the Career Roadmap Chatbot. Goodbye! 👋"
            response["end_conversation"] = True
            session.clear()
            return jsonify(response)

        selected_career = session["selected_career"]
        career_info = careers[selected_career]

        if user_input in career_info:
            value = career_info[user_input]

            if isinstance(value, list):
                value = ", ".join(value)

            response["message"] = (
                f"<b>{user_input.replace('_', ' ').title()}:</b> {value}<br>"
                "Would you like to know more? (education, skills, certifications, job_roles, salary_range)<br>"
                "Type <b>exit</b> to end."
            )
        else:
            response["message"] = (
                "Invalid option. Please choose from:<br>"
                "education, skills, certifications, job_roles, salary_range"
            )

    return jsonify(response)

#technical skills mapping
df = pd.read_csv(os.path.join(BASE_DIR, "job_dataset.csv"))

df["Skills"] = df["Skills"].fillna("")
df["Responsibilities"] = df["Responsibilities"].fillna("")


# -------- SKILL NORMALIZATION --------
def clean_skill(skill):

    skill = skill.lower().strip()

    remove_words = [
        "basics", "basic", "fundamentals",
        "knowledge", "understanding"
    ]

    for word in remove_words:
        skill = skill.replace(word, "")

    skill = re.sub(r"\s+", " ", skill)

    return skill.strip()


# -------- EXTRACT UNIQUE SKILLS --------
unique_skills = {}

for skill_list in df["Skills"]:
    skills = skill_list.split(";")

    for skill in skills:

        cleaned = clean_skill(skill)

        if cleaned not in unique_skills:
            unique_skills[cleaned] = skill.strip()

skills_display = sorted(unique_skills.values())


# -------- TFIDF MODEL --------
vectorizer = TfidfVectorizer()
job_vectors = vectorizer.fit_transform(df["Skills"])


@app.route("/cs_skills")
def cs_skills():
    return render_template("cs_skills.html", skills=skills_display)


@app.route("/recommend", methods=["POST"])
def recommend():

    selected_skills = request.form.getlist("skills")

    if not selected_skills:
        return render_template("result.html", careers=[])

    student_profile = " ".join(selected_skills)

    student_vector = vectorizer.transform([student_profile])

    similarity = cosine_similarity(student_vector, job_vectors)

    df["score"] = similarity.flatten()

    top_jobs = df.sort_values(by="score", ascending=False).head(5)

    careers = []

    for _, row in top_jobs.iterrows():

        careers.append({
            "title": row["Title"],
            "responsibilities": row["Responsibilities"],
            "score": round(row["score"], 3)
        })

    return render_template("result.html", careers=careers)


#personality prediction
FEATURE_COLUMNS = [
    'EXT1','EXT2','EXT3','EXT4','EXT5','EXT6','EXT7','EXT8','EXT9','EXT10',
    'EST1','EST2','EST3','EST4','EST5','EST6','EST7','EST8','EST9','EST10',
    'AGR1','AGR2','AGR3','AGR4','AGR5','AGR6','AGR7','AGR8','AGR9','AGR10',
    'CSN1','CSN2','CSN3','CSN4','CSN5','CSN6','CSN7','CSN8','CSN9','CSN10',
    'OPN1','OPN2','OPN3','OPN4','OPN5','OPN6','OPN7','OPN8','OPN9','OPN10'
]

TRAIT_GROUPS = {
    "EXT": [f"EXT{i}" for i in range(1, 11)],
    "EST": [f"EST{i}" for i in range(1, 11)],
    "AGR": [f"AGR{i}" for i in range(1, 11)],
    "CSN": [f"CSN{i}" for i in range(1, 11)],
    "OPN": [f"OPN{i}" for i in range(1, 11)]
}

TRAIT_ORDER = ["EXT", "EST", "AGR", "CSN", "OPN"]


@app.route('/predict', methods=['POST'])
def predict():
    TRAIT_NAMES = {
    "EXT": "Extraversion",
    "EST": "Neuroticism",
    "AGR": "Agreeableness",
    "CSN": "Conscientiousness",
    "OPN": "Openness"
}

    # 1️⃣ Read raw questionnaire responses
    responses = {}
    for col in FEATURE_COLUMNS:
        responses[col] = int(request.form[col])



    # 2️⃣ Aggregate into Big Five trait scores
    trait_scores = {}
    for trait, questions in TRAIT_GROUPS.items():
        values = [responses[q] for q in questions]
        trait_scores[trait] = np.mean(values)

    # 3️⃣ Create DataFrame in SAME ORDER as training
    trait_df = pd.DataFrame(
        [[trait_scores[t] for t in TRAIT_ORDER]],
        columns=TRAIT_ORDER
    )

    # 4️⃣ Scale (scaler trained on 5 traits!)
    X_scaled = scaler.transform(trait_df)

    # 5️⃣ GMM Probabilities
    probs = gmm.predict_proba(X_scaled)[0]

 
    # 6️⃣ All 5 personality percentages
    labels = TRAIT_ORDER

    trait_percentages = {
    labels[i]: round(probs[i] * 100, 2)
    for i in range(len(labels))
}

# Sort by percentage (high → low)
    trait_percentages = dict(
    sorted(trait_percentages.items(), key=lambda x: x[1], reverse=True)
)



    # (Optional) Debug prints
    print("Trait scores:", trait_scores)
    print("Probabilities:", probs)

    return render_template(
    "after.html",
    trait_percentages=trait_percentages,
    trait_names=TRAIT_NAMES
)





if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000))
    )
