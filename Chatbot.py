import nltk
import string
import random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

nltk.download('punkt')
nltk.download('wordnet')

lemmer = WordNetLemmatizer()

greeting_inputs = ["hello", "hi", "hey", "good morning", "good evening"]
greeting_responses = [
    "Hello! How can I help you today?",
    "Hi there! What would you like to know?",
    "Hey! Ask me anything about NLP or AI.",
    "Greetings! How may I assist you?"
]

def check_greeting(user_input):
    for word in user_input.lower().split():
        if word in greeting_inputs:
            return random.choice(greeting_responses)
    return None

qa_pairs = {
    "what is artificial intelligence": 
        "Artificial Intelligence is the simulation of human intelligence in machines.",
    
    "what is machine learning": 
        "Machine Learning is a subset of Artificial Intelligence that allows systems to learn from data.",
    
    "what is natural language processing": 
        "Natural Language Processing enables computers to understand and process human language.",
    
    "what is nltk": 
        "NLTK is a Python library used for Natural Language Processing tasks.",
    
    "what is spacy": 
        "spaCy is an advanced NLP library designed for production applications.",
    
    "what is a chatbot": 
        "A chatbot is a software application that simulates human conversation."
}

questions = list(qa_pairs.keys())
def preprocess(text):
    tokens = word_tokenize(text.lower())
    tokens = [lemmer.lemmatize(word) for word in tokens if word not in string.punctuation]
    return " ".join(tokens)

def chatbot_response(user_input):

    greeting = check_greeting(user_input)
    if greeting:
        return greeting

    processed_input = preprocess(user_input)
    processed_questions = [preprocess(q) for q in questions]

    vectorizer = TfidfVectorizer()
    tfidf = vectorizer.fit_transform(processed_questions + [processed_input])

    similarity = cosine_similarity(tfidf[-1], tfidf[:-1])
    index = similarity.argmax()
    score = similarity[0][index]

    if score < 0.3:
        return "Sorry, I don't understand your question."
    else:
        return qa_pairs[questions[index]]


print("🤖 Welcome to the QA Chatbot!")
print("Bot: Hello! I am your NLP chatbot. Ask me something (type 'exit' to quit).")

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        print("Bot: Goodbye! Have a nice day 😊")
        break

    print("Bot:", chatbot_response(user_input))
