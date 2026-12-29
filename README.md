# Domain-Specific AI Chatbot

## Domain
Artificial Intelligence

## Project Description
This project implements a domain-specific chatbot using Retrieval-Augmented Generation (RAG). 
The chatbot reads information from a PDF document and answers user questions based on that knowledge.

## Technologies Used
- Python
- LangChain
- Google Gemini API
- Chroma Vector Database

## Setup Instructions

1. Install required libraries:

pip install -r requirements.txt

2. Copy `.env.example` to `.env` and put your Google API key in it. Never commit `.env`.

3. Make sure the PDF file is in the same folder.

4. Run the chatbot:

python chatbot_for_ai.py

## Example Questions

1. What is Artificial Intelligence?
2. What is Machine Learning?
3. What are the applications of AI?